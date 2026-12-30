"""the ground kit: roads, pavements, river, meadow, plaza. Everything meets at the ends of its module: road 7 m wide and 8 m long, junction 7 x 7,
pavement 2.4 m deep and 4 m long, lane and dirt track 4 m wide and 8 m long, river and ground sheets 16 x 16 m. Road edge = z 0, pavement top = z 0.15"""
import numpy as np, math
from .geo import *
from .assets import asset
from .a_nature import grassblades
GR = 'Ground'; YL = (1.0, .73, .17); WH = (.88, .87, .83); RD_ = (.80, .10, .07); up = (0, 0, 1)
def face_up(g): return g if normals(g)[:, 2].sum() > 0 else g.flip()
def per(x, y, Lx, Ly, seed, k=(1, 2, 3, 5), a=1.):
    """smooth noise that repeats every Lx, Ly metres, so that sheets join without a step"""
    g = np.random.default_rng(seed); s = 0
    for i, f in enumerate(k):
        for _ in range(3): u, v = g.integers(-f, f + 1), g.integers(-f, f + 1); s = s + np.sin(2 * np.pi * (u * x / Lx + v * y / Ly) + g.uniform(0, 6.28)) / (f ** a)
    return s / 3.2
def field(x0, x1, y0, y1, d, z, m, tint=None, k=None):
    """height field on a regular net; z(x, y), tint(x, y) -> rgb"""
    X, Y = np.meshgrid(np.linspace(x0, x1, max(2, round((x1 - x0) / d) + 1)), np.linspace(y0, y1, max(2, round((y1 - y0) / d) + 1)), indexing='ij'); P = np.stack([X, Y, z(X, Y)], -1); g = face_up(grid(P, m, uv=np.stack([X, Y], -1)))
    if tint is not None: c = np.asarray(tint(g.v[:, 0], g.v[:, 1]), float); g = g.cp(c=g.c * (c if c.ndim == 2 else c[:, None]))
    return g
def crown(x, y=0): return .07 * (1 - (np.asarray(x) / 3.5) ** 2)
def worn(st, g_, x, y): return 1 + st.pick(.16, .30, .05) * vnoise(np.stack([x * .5, y * .22, 0 * x], -1).reshape(-1, 3), 1., g_, 3).reshape(np.shape(x))
def tracks(x): return .10 * (np.exp(-((np.abs(np.abs(x) - 1.75) - .78) / .30) ** 2))
def line(st, pts, w, z, col, seed=0, h=.0028):
    """road paint: a thin film on the surface, cut out of the sheet `roadpaint` (worn through on the stones, gone in fields); nothing stands up. The horror set has lost whole pieces of it"""
    p = np.asarray(pts, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(L[-1] / (st.pick(.25, .125, .12) if st.lod == 0 else .6))); t = np.linspace(0, L[-1], n + 1); q = np.stack([np.interp(t, L, p[:, i]) for i in (0, 1)], 1); d = nz(np.gradient(q, axis=0)); s = np.stack([-d[:, 1], d[:, 0]], 1); g = np.random.default_rng(seed); u = np.linspace(-.5, .5, 3 if w < .3 else 5); bar = w > .2
    v0, vw = (1. + .47 * int(g.integers(2)), .47) if bar else (.125 * int(g.integers(8)), .125); sw = 1 + st.pick(.02, .05, 0) * vnoise(np.c_[t * 2.3, 0 * t + seed, 0 * t], 1., seed + 2, 2); V = np.stack([q + s * (w * k * sw)[:, None] for k in u], 1); P = np.concatenate([V, (z(V[..., 0], V[..., 1]) + (h if st.lod == 0 else .005))[..., None]], -1); uv = np.stack(np.broadcast_arrays(t[:, None] + g.uniform(0, 2), v0 + (u[None] + .5) * vw), -1)
    gd = face_up(grid(P, 'roadpaint', uv=uv)); c = np.asarray(col, float); c = c * st.pick(1.28, .86, 1.); c = c + (c.mean() - c) * st.pick(.06, .26, 0); k = 1 - st.pick(.34, .42, 0) * np.clip(vnoise(gd.v * [2.2, 2.2, 1], 1., seed + 3, 4) * 1.5 + .12, 0, 1); return gd.cp(c=gd.c * c * k[:, None])
def cracks(st, n, z, seed, x=3.2, y=3.8):
    """thin open cracks with side branches; more and wider in the horror set"""
    if st.lod == 2: return []
    g = np.random.default_rng(seed); o = []
    def run(p, w0):
        p = np.array(p); p = p[(np.abs(p[:, 0]) < x + .1) & (np.abs(p[:, 1]) < y)]
        if len(p) < 4: return
        q = resample(catmull(np.c_[p, 0 * p[:, 0]], 3), int(len(p) * st.pick(3.2, 3.2, 5)))[:, :2]; q = q + g.normal(0, st.pick(.009, .010, 0), q.shape); d = nz(np.gradient(q, axis=0)); s = np.stack([-d[:, 1], d[:, 0]], 1); w = w0 * (1 + st.pick(.50, .55, 0) * g.normal(size=len(q))).clip(.25, 2.2) * np.sin(np.linspace(.1, np.pi - .1, len(q))) ** .5; P = np.stack([np.c_[q + s * (w * k)[:, None], z(*(q + s * (w * k)[:, None]).T) + .0036] for k in (-1, 0, 1)], 1); gr = face_up(grid(P, 'asphalt')); o.append(gr.tint(st.pick((.30, .29, .29), (.09, .085, .08), 1)))
    for i in range(n):
        p = [np.array([g.uniform(-x, x), g.uniform(-y, y)])]; a = g.uniform(0, 6.28); H_ = st.k != 'S'; st_ = .17 if H_ else .28
        for _ in range(int(g.integers(7, 16)) * (2 if H_ else 1)): a += g.normal() * (.34 if H_ else .45); p.append(p[-1] + st_ * np.array([math.cos(a), math.sin(a)]))
        run(p, st.pick(.0055, .0065, .02))
        for j in g.integers(2, len(p) - 2, 3) if H_ else ():                    # side branches
            b = g.uniform(0, 6.28); r = [p[j]]
            for _ in range(int(g.integers(4, 7))): b += g.normal() * .5; r.append(r[-1] + .11 * np.array([math.cos(b), math.sin(b)]))
            run(r, st.pick(.0034, .0045, 0))
    return o
def holes(st, seed, n, x=2.9, y=3.0):
    """pot holes: (x, y, radius, depth); only where nobody mends them"""
    if st.k != 'H': return []
    g = np.random.default_rng(seed); return [(g.uniform(-x, x), g.uniform(-y, y), g.uniform(.25, .55), g.uniform(.035, .06)) for _ in range(max(1, n - 1))]
def sink(H, x, y):
    s = 0 * x
    for a, b, r, d in H: q = np.hypot(x - a, (y - b) * .8) / r + .18 * np.sin(5 * np.arctan2(y - b, x - a) + a); s = s - d * (1 - sstep(.86, 1.0, q))
    return s
def gutter(st, seed, n, z, h=.15): return weeds(st, seed, n, (-3.4, -3.2, -3.8, 3.8), z, h) + weeds(st, seed + 1, n, (3.2, 3.4, -3.8, 3.8), z, h) if st.k == 'N' else weeds(st, seed, n, (-3.4, 3.4, -3.8, 3.8), z, h)
def weeds(st, seed, n, box_, z, h=.22):
    if st.k == 'N' and n > 6: n = n // 3
    if st.lod == 2 or n < 1: return []
    g = np.random.default_rng(seed); m = n * (26 if st.lod == 0 else 9); c = np.repeat(np.arange(n), m // n); a = np.stack([g.uniform(box_[0], box_[1], n), g.uniform(box_[2], box_[3], n)], 1)[c] + g.normal(0, .06, (len(c), 2)); p = np.c_[a, z(a[:, 0], a[:, 1]) - .01]; return [grassblades(st, g, p, h * g.uniform(.4, 1.2, len(c)) * g.uniform(.6, 1.15, n)[c], .007 if st.lod == 0 else .013, .40, .45, 4 if st.lod == 0 else 3, st.pick(.3, .10, .3)).tint(st.pick((1, 1, 1), (.44, .50, .37), (1, 1, 1)))]
def asphalt(st, seed, lines, H=(), L=4., z0=crown, W=3.5):
    d = (.10 if H else .25, .5, 1.75)[st.lod]; wn = lambda y: np.clip((L - np.abs(y)) * 2.2, 0, 1); z = lambda x, y: z0(x, y) + sink(H, x, y) + st.pick(.002, .0025, 0) * per(x, y, 7, 2 * L, seed, (1, 2)) * wn(y) * np.clip((W - np.abs(x)) * 2, 0, 1)
    def tint(x, y): t = 1 + (worn(st, seed, x, y) - 1) * st.pick(1., .45, 1) - tracks(x) * st.pick(1., .5, 0); s = -sink(H, x, y); return np.clip(t, .4, 1.4)[:, None] * np.array(st.pick((1., 1., 1.), (.98, .97, .94), 1)) * (1 + np.clip(s * 24, 0, 1)[:, None] * np.array((.30, .20, .09)))
    o = [field(-W, W, -L, L, d, z, 'asphalt', tint)]; nx, ny = max(2, round(2 * W / d) + 1), max(2, round(2 * L / d) + 1); gx, gy = np.linspace(-W, W, nx), np.linspace(-L, L, ny); Z = z(*np.meshgrid(gx, gy, indexing='ij'))
    def zi(x, y):                                                               # height of the real facets, so that paint never dips under them
        a, b = np.clip((np.asarray(x, float) + W) / (2 * W) * (nx - 1), 0, nx - 1.001), np.clip((np.asarray(y, float) + L) / (2 * L) * (ny - 1), 0, ny - 1.001); i, j = a.astype(int), b.astype(int); u, v = a - i, b - j; return np.maximum(Z[i, j] * (1 - u) * (1 - v) + Z[i + 1, j] * u * (1 - v) + Z[i, j + 1] * (1 - u) * v + Z[i + 1, j + 1] * u * v, np.maximum(Z[i, j] * (1 - np.maximum(u, v)) + Z[i + 1, j + 1] * np.minimum(u, v) + np.where(u > v, Z[i + 1, j] * (u - v), Z[i, j + 1] * (v - u)), -9))
    o += mended(st, seed, zi, tint, H, W, L, lines); o += [line(st, p, w, zi, c, seed + 11 * i) for i, (p, w, c) in enumerate(lines)]; return o, zi
def mended(st, seed, z, tint, H, W, L, lines=()):
    """what years of traffic leave on a road: squares cut out and filled with newer, darker asphalt, and oil that has dripped from parked cars. Both lie flat on the surface, with the same grain"""
    if st.k == 'S' or st.lod == 2: return []
    g = np.random.default_rng(seed + 700); o = []; k = 1 if st.lod == 0 else 2; far = lambda x, y, r: all(math.hypot(x - a, y - b) > r + q for a, b, q, _ in H)
    def lay(x, y, rx, ry, rz, m, fn, h, off=(0, 0)):
        """sheet over an area m x m squares; fn(u, v in -1..1) -> factor on the colour of the road under it"""
        m = max(4, m // k); u, v = np.meshgrid(np.linspace(-1, 1, m + 1), np.linspace(-1, 1, m + 1), indexing='ij'); c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz)); X = x + u * rx * c - v * ry * s; Y = y + u * rx * s + v * ry * c; p = face_up(grid(np.stack([X, Y, z(X, Y) + h], -1), 'asphalt', uv=np.stack([X + off[0], Y + off[1]], -1))); f = fn(u, v).reshape(len(p.v), -1); p = p.cp(c=tint(p.v[:, 0], p.v[:, 1]) * f); return p
    for i in range(st.pick(2, 3, 0)):                                           # repairs, cut along the lane
        for _ in range(20):
            rx, ry = g.uniform(.28, .62), g.uniform(.40, 1.15); x, y = g.choice([-1, 1]) * g.uniform(.75, 2.35), g.uniform(-L + 1.5, L - 1.5)
            if far(x, y, max(rx, ry) + .15) and not any(w_ > .2 and (np.min(q, 0) - w_ / 2 - .04 < (x + rx, y + ry)).all() and (np.max(q, 0) + w_ / 2 + .04 > (x - rx, y - ry)).all() for q, w_, _ in lines): break
        else: continue
        a = st.pick(.80, .70, 1) * g.uniform(.9, 1.08); o.append(lay(x, y, rx, ry, g.normal() * 1.5, 10, lambda u, v: a * (1 + .10 * vnoise(np.stack([u * 2, v * 3, 0 * u + i], -1).reshape(-1, 3), 1., seed + i, 2)), .0014, g.uniform(0, 3, 2)))
        q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]) * [rx, ry]; P = resample(np.c_[q, 0 * q[:, 0]], 60 // k)[:, :2]; D = nz(np.gradient(P, axis=0)); S = np.stack([-D[:, 1], D[:, 0]], 1); w = .011 * (1 + .45 * vnoise(np.c_[np.arange(len(P)) * .7, 0 * P[:, 0], 0 * P[:, 0]], 1., seed + 5 + i, 2)); V = np.stack([P + S * (w * e)[:, None] + [x, y] for e in (-1, 1)], 1); o.append(face_up(grid(np.concatenate([V, (z(V[..., 0], V[..., 1]) + .0021)[..., None]], -1), 'asphalt')).tint(st.pick((.46, .46, .48), (.26, .25, .24), 1)))          # the seam
    for i in range(st.pick(4, 7, 0)):                                           # oil: a dark heart, drops round it
        x, y, r = g.choice([-1, 1]) * g.normal(1.75, .28), g.uniform(-L + .6, L - .6), g.uniform(.10, .34)
        if not far(x, y, r + .1): continue
        def oil(u, v, i=i): e = np.hypot(u, v) + .40 * vnoise(np.stack([u * 2.4, v * 2.4, 0 * u + 3.1 * i], -1).reshape(-1, 3), 1., seed + 40 + i, 3).reshape(u.shape); f = sstep(.95, .25, e) * sstep(1., .8, np.maximum(np.abs(u), np.abs(v))); return 1 - f[..., None] * st.pick(np.array((.50, .52, .53)), np.array((.62, .64, .66)), 0)
        o.append(lay(x, y, r, r * g.uniform(1., 1.8), g.uniform(-20, 20), 10, oil, .0010))
    return o
def manhole(st, x, y, z):
    zz = float(z(np.array(x), np.array(y))) + .004; r = .34; o = [lathe([(r + .07, 0), (r + .07, .006), (r + .01, .007)], st.n(40, 12), 'concrete', cap=False).tint((.7, .7, .68)), lathe([(r, .0), (r, .006), (r - .02, .009), (.004, .009)], st.n(40, 12), 'paint', cap=False).tint((.085, .080, .074))]
    if st.lod == 0: o += [lathe([(q - .012, .009), (q - .008, .013), (q + .008, .013), (q + .012, .009)], 40, 'paint', cap=False).tint((.12, .115, .108)) for q in (.10, .18, .26)]
    return [p.mv(x, y, zz) for p in o]
@asset('Road_Straight', GR, 'ถนนสองเลน ช่วงตรง 8 เมตร')
def r_str(st):
    """two lanes with a broken yellow line, white edges, wheel tracks and a cover"""
    o, z = asphalt(st, 11, [([(0, -3.5 + 4 * i), (0, -1.5 + 4 * i)], .12, YL) for i in (0, 1)] + [([(s * 3.12, -4), (s * 3.12, 4)], .11, WH) for s in (-1, 1)], holes(st, 5, 4)); return join(o + cracks(st, st.pick(5, 11, 0), z, 3) + manhole(st, 1.72, 1.1, z) + gutter(st, 4, 9, z))
@asset('Road_Crossing', GR, 'ถนน ช่วงทางม้าลาย')
def r_cr(st):
    """zebra crossing with stop lines on both sides"""
    o, z = asphalt(st, 23, [([(x, -1.75), (x, 1.75)], .46, WH) for x in np.arange(-2.85, 2.9, .95)] + [([(-3.1, -2.75), (-.15, -2.75)], .30, WH), ([(.15, 2.75), (3.1, 2.75)], .30, WH)] + [([(0, a), (0, b)], .12, YL) for a, b in ((-4, -2.9), (2.9, 4))] + [([(s * 3.12, a), (s * 3.12, b)], .11, WH) for s in (-1, 1) for a, b in ((-4, -2.2), (2.2, 4))], holes(st, 8, 3)); return join(o + cracks(st, st.pick(4, 9, 0), z, 13) + gutter(st, 14, 7, z))
@asset('Road_Junction', GR, 'สี่แยก')
def r_jn(st):
    """the crossing of two roads, 7 x 7 m, with the yellow box that must stay clear"""
    c = lambda x, y: .07 * (1 - (np.asarray(x) / 3.5) ** 2 * (np.asarray(y) / 3.5) ** 2); q = 3.05; ln = [([(-q, -q), (q, -q)], .12, YL), ([(-q, q), (q, q)], .12, YL), ([(-q, -q), (-q, q)], .12, YL), ([(q, -q), (q, q)], .12, YL)]
    for t in (-3.05, 0, 3.05): a, b = max(-q, -q - t), min(q, q - t); ln += [([(a, a + t), (b, b + t)], .10, YL), ([(a, -a - t), (b, -b - t)], .10, YL)]
    o, z = asphalt(st, 31, ln, holes(st, 15, 3), L=3.5, z0=c); return join(o + cracks(st, st.pick(4, 9, 0), z, 33, 3.1, 3.2) + manhole(st, -1.4, .4, z) + (weeds(st, 34, 7, (-3.2, 3.2, -3.2, 3.2), z, .15) if st.k == 'H' else []))
def kerb(st, path, col, seed=0):
    """kerb stones of a metre with worn corners; col: list of tints that take turns"""
    p = np.asarray(path, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(1, round(L[-1])); g = np.random.default_rng(seed); o = []
    for i in range(n):
        t = np.linspace(L[-1] * i / n + .004, L[-1] * (i + 1) / n - .004, 2 if len(p) == 2 else 6); q = np.stack([np.interp(t, L, p[:, k]) for k in (0, 1)], 1); j = st.pick(.002, .014, 0); q = np.c_[q, np.full(len(q), g.normal() * j)]; b = .022; sec = np.array([(-.075, -.10), (.075, -.10), (.075, .15), (-.045, .15), (-.066, .142), (-.075, .12)]) if st.lod < 2 else np.array([(-.075, -.10), (.075, -.10), (.075, .15), (-.075, .15)])
        k = sweep(q, sec, 'paint' if col[i % len(col)] is not None else 'concrete', up=up); c = np.asarray(col[i % len(col)] if col[i % len(col)] is not None else (.86, .85, .81)); w = 1 - st.pick(.22, .48, 0) * np.clip(vnoise(k.v * 2.3, 1., seed + i, 3) + .25, 0, 1); o.append(k.tint(c * st.pick(1, .7, 1)).tint(w[:, None] * np.ones(3)))
    return o
def slabs(st, x0, x1, y0, y1, a, seed, keep=None, m='slab', z=.15):
    """paving of loose slabs, bevelled, each at its own height"""
    if st.lod == 2: return [box(x1 - x0, y1 - y0, .02, 0, m, True).mv((x0 + x1) / 2, (y0 + y1) / 2, z - .02)] if keep is None else []
    g = np.random.default_rng(seed); X, Y = np.meshgrid(np.arange(x0 + a / 2, x1, a), np.arange(y0 + a / 2, y1, a), indexing='ij'); c = np.stack([X.ravel(), Y.ravel()], 1); k = np.ones(len(c), bool) if keep is None else keep(c[:, 0], c[:, 1]); k &= g.random(len(c)) > st.pick(0, .06, 0); c = c[k]; n = len(c); s = box(a - .015, a - .015, .06, .008 if st.lod == 0 else 0, m); j = st.pick(.0022, .011, 0); t = st.tints(n, st.pick(.11, .18, .05), st.pick(.035, .04, .02)) * (np.array(st.pick((1.0, .955, .90), (.92, .90, .84), 1)) if m in ('concrete', 'slab') else 1)
    R = np.stack([rotm('x', x) @ rotm('y', y) @ rotm('z', q) for x, y, q in zip(g.normal(0, st.pick(.25, 1.7, 0), n), g.normal(0, st.pick(.25, 1.7, 0), n), g.normal(0, st.pick(.15, 1.3, 0), n))]); w = 1 + st.pick(.14, .30, .03) * vnoise(np.c_[c * .8, 0 * c[:, 0]], 1., seed, 3); return [arr(s, R, np.c_[c, z - .03 + g.normal(0, j, n)], tint=t * w[:, None], uvo=g.uniform(0, 4, (n, 2)))]
def pav(st, seed, col, blind=True):
    o = [box(4., 2.25, st.pick(.1395, .120, .105), 0, st.pick('slab', 'slab', 'soil'), True).mv(0, 1.275, 0).tint(st.pick((.50, .46, .41), (.26, .28, .21), (.32, .29, .26)))] + kerb(st, [(-2, .075), (2, .075)], col, seed); o += slabs(st, -2, 2, .15, 1.15, 1 / 3, seed); o += slabs(st, -2, 2, 1.15, 1.483, 1 / 3, seed + 1) if not blind else [p.tint((1.25, .92, .30)) for p in slabs(st, -2, 2, 1.15, 1.483, 1 / 3, seed + 1)]; o += slabs(st, -2, 2, 1.483, 2.4, .3056, seed + 2)
    if blind and st.lod == 0:                                                     # raised bars that lead blind people
        X = np.array([(x + (i - 1.5) * .07, y) for x in np.arange(-2 + 1 / 6, 2, 1 / 3) for i in (0, 1, 2, 3) for y in (1.316,)]); b = box(.024, .27, .012, .004, 'slab'); o.append(arr(b, np.stack([rotm('z', 90)] * 0 + [np.eye(3)] * len(X)), np.c_[X, np.full(len(X), .154)], tint=np.tile(np.array([[1.25, .92, .30]]) * st.pick(1, .6, 1), (len(X), 1))).rot('z', 0))
    return o
@asset('Pavement_Straight', GR, 'ทางเท้า ช่วง 4 เมตร')
def p_str(st):
    """pavement with plain kerb, slabs of a third of a metre and the yellow row for the blind"""
    return join(pav(st, 41, [None]) + weeds(st, 42, 12, (-1.9, 1.9, .2, 2.3), lambda x, y: 0 * x + .14, .14))
@asset('Pavement_RedWhite', GR, 'ทางเท้า ขอบขาวแดง (ห้ามจอด)')
def p_rw(st):
    """the same with the red and white kerb of the no-stopping zone and a drain grate"""
    g = [box(.62, .30, .02, .004, 'paint').tint((.10, .095, .09)).mv(.5, -.17, .012)] + ([box(.026, .24, .012, .003, 'paint').tint((.02, .02, .02)).mv(.5 - .26 + .058 * i, -.17, .022) for i in range(10)] if st.lod == 0 else []); return join(pav(st, 47, [RD_, WH]) + g + weeds(st, 48, 10, (-1.9, 1.9, .2, 2.3), lambda x, y: 0 * x + .14, .14))
@asset('Pavement_Corner', GR, 'ทางเท้า มุมถนน')
def p_cor(st):
    """corner of a pavement, 2.4 x 2.4 m; the kerb turns round the outer corner in an arc. The street lies towards -x and -y"""
    a = np.radians(np.linspace(0, 90, 13)); C_ = np.array([2.4, 2.4]); arc = lambda r: C_ - r * np.stack([np.sin(a), np.cos(a)], 1); q = arc(2.40); fl = ngon(np.array([(2.4, 2.4, .11), *[(x, y, .11) for x, y in arc(2.27)]]), 'concrete'); fl = face_up(fl).tint((.72, .70, .66)); o = [fl] + kerb(st, arc(2.325)[::-1], [RD_, WH], 51)
    o += slabs(st, 0, 2.4, 0, 2.4, .30, 53, lambda x, y: np.hypot(x - 2.4, y - 2.4) < 2.06); sk = grid(np.stack([np.c_[arc(2.42), np.full(13, .012)], np.c_[np.minimum(arc(2.42), 9) * 0 + np.stack([np.where(a < .785, 2.4 - 2.4 * np.tan(np.minimum(a, .785)), 0), np.where(a < .785, 0, 2.4 - 2.4 * np.tan(np.pi / 2 - np.maximum(a, .785)))], 1), np.zeros(13)]]), 'asphalt'); return join(o + [face_up(sk)])
@asset('Road_Lane', GR, 'ซอยคอนกรีต ช่วง 8 เมตร')
def r_ln(st):
    """old town lane of poured concrete, 4 m wide, with a row of drain covers along one side"""
    H = holes(st, 61, 2, 1.2, 3.); z = lambda x, y: .02 * (1 - (np.asarray(x) / 2) ** 2) + sink(H, x, y); o = []; g = np.random.default_rng(62)
    for i in range(2):
        y0 = -4 + 4 * i; d = (.10 if H else .5, .7, 2.)[st.lod]; tl = st.pick(.004, .02, 0) * g.normal(size=2); s = field(-1.995, 1.42, y0 + .008, y0 + 3.992, d, lambda x, y: z(x, y) + tl[0] * x + tl[1] * (y - y0 - 2) * .5, 'concrete', lambda x, y: (np.clip(worn(st, 63 + i, x * 2, y * 2), .5, 1.3) * (1 - np.clip(-sink(H, x, y) * 8, 0, .6)))[:, None] * np.array((.92, .90, .86))); o.append(s)
    o.append(box(4, 8, .05, 0, 'soil', True).tint((.35, .32, .28)).mv(0, 0, -.075)); n = 16; k = np.arange(n) if st.k != 'H' else np.array([i for i in range(n) if i not in (4, 11)]); b = box(.52, .49, .05, .008 if st.lod == 0 else 0, 'concrete'); o.append(arr(b, np.stack([rotm('x', q) for q in g.normal(0, st.pick(.3, 2.2, 0), len(k))]), np.c_[np.full(len(k), 1.71), -3.75 + .5 * k, np.full(len(k), .012)], tint=st.tints(len(k), .12, .02) * .82)); return join(o + cracks(st, st.pick(3, 8, 0), z, 65, 1.3, 3.8) + weeds(st, 66, 16, (1.38, 1.46, -3.9, 3.9), lambda x, y: 0 * x, .16))
@asset('Road_Dirt', GR, 'ทางดินลูกรัง ช่วง 8 เมตร')
def r_dt(st):
    """red earth track to the villages: two ruts, grass in the middle and on the verge"""
    r = lambda x: -.085 * (np.exp(-((np.abs(x) - .72) / .27) ** 2)) + .035 * np.exp(-(x / .30) ** 2) + .10 * sstep(1.35, 2.0, np.abs(x)); z = lambda x, y: r(np.asarray(x) - .0) + .018 * per(x, y, 4, 8, 71, (1, 2, 3, 5, 8), .6) * np.clip((2 - np.abs(x)) * 3, 0, 1); d = (.09, .25, 1.)[st.lod]; o = [field(-2, 2, -4, 4, d, z, 'laterite', lambda x, y: (1.02 - .24 * np.exp(-((np.abs(x) - .72) / .22) ** 2) + .16 * vnoise(np.stack([x, y, 0 * x], 1), .9, 72, 3))[:, None] * np.ones(3))]
    if st.lod < 2:
        g = np.random.default_rng(73); n = (5200, 1200)[st.lod]; x = np.where(g.random(n) < .30, g.normal(0, .15, n), np.sign(g.random(n) - .5) * g.uniform(1.28, 1.98, n)); y = g.uniform(-3.98, 3.98, n); k = vnoise(np.stack([x, y, 0 * x], 1), 1.1, 74, 2) > -.15; p = np.stack([x, y, z(x, y) - .01], 1)[k]; o.append(grassblades(st, g, p, .20 * g.uniform(.4, 1.25, len(p)), .007 if st.lod == 0 else .014, .45, .5, 4 if st.lod == 0 else 3, .35))
    return join(o)
@asset('River_Water', GR, 'ผิวน้ำแม่ปิง 16 x 16 เมตร')
def rv_w(st):
    """a sheet of slow river, brown-green with silt as the Ping is; repeats every 16 m, the current runs along y"""
    z = lambda x, y: st.pick(.030, .016, 0) * per(x, y * .7 / .7, 16, 16, 81, (2, 4, 7, 11), .55); return field(-8, 8, -8, 8, (.16, .4, 2.)[st.lod], z, 'water', lambda x, y: (1 + .12 * per(x, y, 16, 16, 83, (1, 2)))[:, None] * np.array(st.pick((1.75, 1.48, 1.02), (.42, .45, .40), 1)))
@asset('River_Bank', GR, 'ตลิ่งแม่น้ำปิง ช่วง 8 เมตร')
def rv_b(st):
    """grass slope, two steps of pitched stone and a foot under water; water level is z -2.2, the river lies towards -y"""
    y = np.array([4.0, 2.6, 1.9, 1.3, .9, .3, -.3, -.9]); zz = np.array([0, .02, -.10, -.42, -.75, -.80, -1.35, -1.42]); f = lambda x, yy: np.interp(-yy, -y, zz) + .05 * per(x, yy, 8, 8, 91, (1, 2, 3)) * (np.asarray(yy) > .9) * np.clip(4 - np.asarray(yy), 0, 1); d = (.16, .4, 1.6)[st.lod]; o = [field(-4, 4, .9, 4, d, f, 'grass', lambda x, yy: (1 + .16 * per(x, yy, 8, 8, 92))[:, None] * np.array(st.pick((.88, .84, .98), (.72, .72, .66), 1)))]
    o.append(box(8, 1.9, 1.5, 0, 'concrete', True).tint((.30, .29, .26)).mv(0, .36, -2.95)); o.append(box(8, .74, .74, 0, 'concrete', True).tint((.30, .29, .26)).mv(0, .66, -1.50)); g = np.random.default_rng(93)
    for ti, (y0, zt, nc, dep) in enumerate(((.26, -.70, 2, .70), (-.62, -1.38, 4, .92))):      # two tiers of dressed blocks: face at y0, top at zt
        for c in range(nc):
            nb = 9 if c % 2 else 10; w_ = g.uniform(.8, 1.2, nb); w_ = w_ / w_.sum() * 8; x0 = np.r_[0, np.cumsum(w_)][:-1] - 4; h_ = .345; b = box(1, 1, h_ - .014, 0, 'stone') if st.lod == 2 else None
            for k in range(nb):
                q = box(w_[k] - .016, dep if c == 0 else .36, h_ - .014, .026 if st.lod == 0 else 0, 'stone'); j_ = st.pick(.006, .020, 0); cc = zt - h_ * (c + .5); wt = 1 - .42 * sstep(-1.75, -2.15, cc + h_ / 2); o.append(q.tint(np.array(st.pick((.98, .95, .88), (.80, .82, .74), 1)) * wt * g.uniform(.80, 1.12)).rot('z', g.normal() * st.pick(.2, 1.0, 0)).mv(x0[k] + w_[k] / 2, y0 + (dep if c == 0 else .36) / 2 + g.normal() * j_, cc + g.normal() * j_ * .4))
    if st.lod < 2:
        g = np.random.default_rng(94); n = (3400, 900)[st.lod]; x, yy = g.uniform(-3.98, 3.98, n), .95 + 3.03 * g.random(n) ** 1.3; p = np.stack([x, yy, f(x, yy) - .01], 1); o.append(grassblades(st, g, p, st.pick(.16, .30, .2) * g.uniform(.5, 1.3, n), .007 if st.lod == 0 else .015, .4, .45, 4 if st.lod == 0 else 3, .35))
    return join(o)
@asset('Ground_Grass', GR, 'สนามหญ้า 16 x 16 เมตร')
def g_g(st):
    """meadow, repeats every 16 m; blades only on the finest level"""
    z = lambda x, y: .10 * per(x, y, 16, 16, 101, (1, 2, 3)); o = [field(-8, 8, -8, 8, (.4, .8, 4)[st.lod], z, 'grass', lambda x, y: (1 + .22 * per(x, y, 16, 16, 102, (1, 2, 4)))[:, None] * np.array(st.pick((.90, .86, 1.), (.74, .70, .58), 1)))]
    if st.lod < 2: g = np.random.default_rng(103); n = (15000, 3200)[st.lod]; x, y = g.uniform(-7.98, 7.98, (2, n)); p = np.stack([x, y, z(x, y) - .01], 1); o.append(grassblades(st, g, p, st.pick(.12, .24, .2) * g.uniform(.5, 1.35, n), .009 if st.lod == 0 else .020, .42, .45, 3, .3))
    return join(o)
@asset('Ground_Forest', GR, 'พื้นป่า 16 x 16 เมตร')
def g_f(st):
    """forest floor of leaf litter, repeats every 16 m"""
    z = lambda x, y: .20 * per(x, y, 16, 16, 111, (1, 2, 3, 6), 1.1); o = [field(-8, 8, -8, 8, (.20, .5, 4)[st.lod], z, 'ground', lambda x, y: (1 + .24 * per(x, y, 16, 16, 112, (1, 3, 5)))[:, None] * np.array(st.pick((1, 1, 1), (.8, .8, .76), 1)))]
    if st.lod < 2: g = np.random.default_rng(113); n = (2400, 600)[st.lod]; x, y = g.uniform(-7.98, 7.98, (2, n)); k = per(x, y, 16, 16, 114, (2, 3, 5)) > .15; p = np.stack([x, y, z(x, y) - .01], 1)[k]; o.append(grassblades(st, g, p, .22 * g.uniform(.5, 1.4, len(p)), .008 if st.lod == 0 else .018, .5, .5, 4 if st.lod == 0 else 3, .3))
    return join(o)
def courtS(st, kind):
    """courts of the Lantern City, 4 m module. 0: quatrefoils of cream and saffron petals in a net of gold; 1: fish scales of baked clay with gilt lips"""
    from .s_ground import inlay, goldline, fans, ramp3
    from .neo import CREAM, IVORY, SAFF, BLUSH, TEAL, CELADON
    zf = lambda x, y: 0 * np.asarray(x, float); L = st.lod
    if kind == 0:
        o = [field(-2, 2, -2, 2, (.125, .5, 2)[L], zf, 'glaze', lambda x, y: ramp3((hexc('#8a4a5c'), hexc('#a8606a'), hexc('#c9806a')), .5 + .42 * np.cos(np.pi * 2 * x) * np.cos(np.pi * 2 * y)))]
        if L == 2: return join(o)
        q = np.array([(-.5, 0), (0, .5), (.5, 0), (0, -.5), (-.5, 0)]); fl = join([inlay((.055 * a, .055 * b), (.335 * a, .335 * b), .085, zf, c, nu=(12, 8)[L], nv=(5, 3)[L], rim=.007, wide=.56, h=.007) for a, b, c in ((1, 1, (CREAM, IVORY)), (-1, 1, (CREAM, IVORY)), (-1, -1, (CREAM, IVORY)), (1, -1, (CREAM, IVORY)))] + [inlay((.05 * a, .05 * b), (.24 * a, .24 * b), .030, zf, (SAFF, CREAM), nu=(10, 6)[L], nv=(5, 3)[L], rim=.005, h=.006) for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1))]); o += [fl.mv(x, y, 0) for x in np.arange(-1.5, 2) for y in np.arange(-1.5, 2)]
        for k in np.arange(-2, 2.01, 1.):                                       # net of gold on the diagonals
            for s in (-1, 1): a, b = max(-2, k * 2 - 2), min(2, k * 2 + 2); o.append(goldline(np.array([(a, s * (a - k * 2)), (b, s * (b - k * 2))]), zf, .009)) if b - a > .1 else None
        return join(o)
    C_ = ((hexc('#9a4f4c'), hexc('#c9806a')), (hexc('#b56a62'), hexc('#d99a7e')), (hexc('#8a4a5c'), hexc('#b56a62')), (hexc('#a8606a'), hexc('#e0a585'))); o = [field(-2, 2, -2, 2, (1, 1, 2)[L], lambda x, y: zf(x, y) - .004, 'glaze', lambda x, y: ramp3((hexc('#9a4f4c'), hexc('#c9806a')), .5 + 0 * x))]; return join(o + ([fans(-2, 2, -2, 2, .8, -.004, C_)] if L < 2 else []))
def court(st, m, kind):
    """paved temple court, 4 m module. 0 glazed tiles, 1 bricks; in the horror set the ground under it has sunk, pieces are lost, grass and dead leaves fill the joints"""
    H_ = st.k == 'H'; g = np.random.default_rng(141 + kind); wv = lambda x, y: st.pick((.0035, .0045)[kind], (.012, .020)[kind], 0) * per(x, y, 4, 4, 142 + kind, (1, 2, 3)); dips = [((-.8, .7, .62, .038), (1.05, -.95, .50, .030)), ((-.9, -.7, .70, .055), (.85, .95, .58, .045), (1.2, -1.1, .34, .030))][kind] if H_ else ()
    def z(x, y): s = wv(x, y); return s - sum(d * np.exp(-(((np.asarray(x) - a) ** 2 + (np.asarray(y) - b) ** 2) / r ** 2) ** 1.6) for a, b, r, d in dips) + (bump(x, y) if kind == 1 else 0) if dips else s
    def bump(x, y):
        """the bricks of a hollow have not sunk evenly: ragged shores and small islands"""
        x, y = np.asarray(x, float), np.asarray(y, float); w = np.zeros(np.broadcast(x, y).shape)
        for a, b, r, d in dips: w = np.maximum(w, np.exp(-(((x - a) ** 2 + (y - b) ** 2) / (r * 1.05) ** 2) ** 2))
        X, Y = np.broadcast_arrays(x, y); q = np.stack([X * 2.6, Y * 3.4, 0 * X], -1).reshape(-1, 3); return w * .034 * vnoise(q, 1., 149, 3).reshape(X.shape)
    def tint(x, y): t = 1 + st.pick(.055, .10, 0) * per(x, y, 4, 4, 144 + kind, (1, 2)); w = -z(x, y) * 14 if dips else 0 * x; return t[:, None] * (1 - np.clip(w, 0, .5)[:, None] * np.array((.9, .8, .9)))
    o = [field(-2, 2, -2, 2, (.10 if H_ else .4, .5, 4)[st.lod], z, m, tint)]
    if st.lod == 2: return join(o)
    if kind == 1 and dips and st.lod < 2:                                       # rain stands in the two deepest hollows; its shore is where the bricks rise through it
        for (a, b, r, d), q in zip(dips, (.66, .72)):
            m_ = 31 if st.lod == 0 else 15; u = np.linspace(-1.05, 1.05, m_) * r; X, Y = np.meshgrid(a + u, b + u, indexing='ij'); lv = -d * q; p = face_up(grid(np.stack([X, Y, 0 * X + lv], -1), 'courtpuddle', uv=np.stack([X, Y], -1))); e = z(p.v[:, 0], p.v[:, 1]) - lv; f = np.where(p.f < 0, p.f[:, [2]], p.f); k = e[f].min(1) < .001; o.append(p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k]))
    if kind == 1:                                                              # single bricks that stand a little proud or have tipped
        n = 34 if H_ else 14; r = g.integers(1, 39, n); c = g.integers(1, 19, n); x, y = -2 + (c + .5) * .2 - (r % 2) * .1, -2 + (r + .5) * .1; b = box(.186, .086, .05, .005 if st.lod == 0 else 0, m); o.append(arr(b, np.stack([rotm('x', a) @ rotm('y', e) @ rotm('z', c_) for a, e, c_ in zip(g.normal(0, st.pick(.9, 5., 0), n), g.normal(0, st.pick(.7, 3.5, 0), n), g.normal(0, st.pick(.6, 5., 0), n))]), np.c_[x, y, z(x, y) - .0225 + g.uniform(0, st.pick(.0035, .012, 0), n)], tint=st.tints(n, st.pick(.12, .16, 0), .04), uvo=np.c_[g.integers(0, 10, n) * .2 + .1, g.integers(0, 10, n) * .2 + .05]))
    if kind == 0 and H_:                                                       # cracked tiles that have come up
        for i in range(16): t = np.sort(g.uniform(0, 6.28, 4)); w = g.uniform(.04, .10); a, b, r, _ = dips[i % 2]; x, y = a + g.normal() * r * .5, b + g.normal() * r * .5; o.append(prism(np.c_[np.cos(t), np.sin(t)] * w, .012, .002, m).rot('x', 90 + g.normal() * 9).rot('z', g.uniform(0, 360)).mv(float(np.clip(x, -1.8, 1.8)), float(np.clip(y, -1.8, 1.8)), float(z(x, y)) + .008)) if len(np.unique(np.round(t, 1))) > 3 else None
    # grass in the joints
    n = st.pick((0, 5)[kind], (30, 46)[kind], 0)
    if n:
        k = g.integers(-5, 6, n); u = g.uniform(-1.85, 1.85, n)
        if kind == 0: q = 2 / 3.; s = g.choice([-1, 1], n); c = np.stack([u, s * u + q * k * 1.], 1); c = c[np.abs(c[:, 1]) < 1.9]
        else: c = np.stack([u, np.round((g.uniform(-1.85, 1.85, n) + 2) / .1) * .1 - 2], 1)
        m_ = (20, 8)[st.lod]; c = np.repeat(c, m_, 0) + np.stack([g.normal(0, .035, len(c) * m_), g.normal(0, .010 if kind else .025, len(c) * m_)], 1); o.append(grassblades(st, g, np.c_[c, z(c[:, 0], c[:, 1]) - .008], st.pick(.045, .13, 0) * g.uniform(.4, 1.3, len(c)), .005 if st.lod == 0 else .010, .45, .45, 3, .35))
    n = (st.pick(0, 90, 0), st.pick(0, 40, 0))[st.lod]
    if n: from .a_nature import cards; a = g.uniform(0, 6.28, n); q = np.array([(d[0], d[1]) for d in dips])[g.integers(0, len(dips), n)] + g.normal(0, .42, (n, 2)); q = np.clip(q, -1.92, 1.92); o.append(join([cards(st, c_, np.c_[q[i::3], z(q[i::3, 0], q[i::3, 1]) + .010], g.normal(0, 1, (len(q[i::3]), 3)) * [1, 1, .05], np.array([0, 0, 1.]) + g.normal(0, .16, (len(q[i::3]), 3)), .11 * g.uniform(.7, 1.3, len(q[i::3])), np.ones(3) * g.uniform(.45, .8, (len(q[i::3]), 1)), g, 0, .15, res=(2, 2)) for i, c_ in enumerate(('dead1', 'dead4', 'dead1'))]))
    return join(o)
@asset('Ground_TempleTile', GR, 'ลานกระเบื้องเคลือบ วัดพระธาตุดอยสุเทพ 4 x 4 เมตร')
def g_tt(st):
    """court of Doi Suthep (photo ds_base): brown-red glazed tiles laid on the diagonal, grey joints, a small pale flower on each; repeats every 4 m, top at z 0"""
    return courtS(st, 0) if st.k == 'S' else court(st, 'templetile', 0)
@asset('Ground_TempleBrick', GR, 'ลานอิฐรอบเจดีย์หลวง 4 x 4 เมตร')
def g_tb(st):
    """red-brown brick paving round Wat Chedi Luang (photo cl_se), worn and damp; repeats every 4 m, top at z 0"""
    return courtS(st, 1) if st.k == 'S' else court(st, 'templebrick', 1)
@asset('Plaza_Paver', GR, 'ลานปูอิฐ 8 x 8 เมตร')
def g_p(st):
    """square paving for the gates and temple yards: brick field with bands of stone"""
    o = [box(8, 8, .05, 0, 'soil', True).tint((.30, .27, .24)).mv(0, 0, -.09)]; a = .25
    if st.lod == 2: return join(o + [box(8, 8, .02, 0, 'paver', True).mv(0, 0, -.02)])
    band = lambda x, y: (np.abs(np.abs(x) - 3.875) < .13) | (np.abs(np.abs(y) - 3.875) < .13); sl = [p.tint((1.05, 1.03, .98)) for p in slabs(st, -4, 4, -4, 4, a, 122, band, 'stone', 0.)]; g = np.random.default_rng(121)      # brick field in basket weave: pairs of bricks, turned by a quarter from square to square
    X, Y = np.meshgrid(np.arange(-4 + a / 2, 4, a), np.arange(-4 + a / 2, 4, a), indexing='ij'); c = np.stack([X.ravel(), Y.ravel()], 1); turn = ((np.arange(X.shape[0])[:, None] + np.arange(X.shape[1])[None]) % 2).ravel(); k = ~band(c[:, 0], c[:, 1]); c, turn = np.repeat(c[k], 2, 0), np.repeat(turn[k], 2); hf = np.tile([-.25, .25], k.sum()) * a; c = c + np.stack([np.where(turn == 1, hf, 0), np.where(turn == 1, 0, hf)], 1); kp = g.random(len(c)) > st.pick(.002, .05, 0); c, turn = c[kp], turn[kp]; n = len(c); b = box(a - .010, a / 2 - .010, .06, .006 if st.lod == 0 else 0, 'brick'); w = 1 + st.pick(.16, .30, .03) * vnoise(np.c_[c * .7, 0 * c[:, 0]], 1., 124, 3)
    R = np.stack([rotm('x', q) @ rotm('y', r_) @ rotm('z', 90 * t + d) for q, r_, t, d in zip(g.normal(0, st.pick(.35, 2.2, 0), n), g.normal(0, st.pick(.35, 2.2, 0), n), turn, g.normal(0, st.pick(.5, 2., 0), n))]); br = [arr(b, R, np.c_[c, -.03 + g.normal(0, st.pick(.0018, .010, 0), n)], tint=st.tints(n, st.pick(.20, .24, .05), .05) * w[:, None] * np.array((1.04, .92, .86)), uvo=g.uniform(0, 4, (n, 2)))]; return join(o + br + sl + weeds(st, 123, 14, (-3.9, 3.9, -3.9, 3.9), lambda x, y: 0 * x - .01, .12))
