"""materials of the small props after photographs: folded banana leaf, woven bamboo of krathip baskets, Wualai silver, khoen lacquer, dull brass, burnished clay, market cloth, flowers.
Paintings, gold paper and price cards come from cm/data/make_props.py"""
import numpy as np, os, math, json
from .tex import *
from .tex import mk, C, pick, fbm, fft_noise, voro, uv, ramp, mix, flat, u01, blur, warp, grime, drips, cracks, RNG, kanok_tile
from .geo import hexc, sstep
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); _Z = {}
CARD = {k: tuple(v) for k, v in json.load(open(os.path.join(_D, 'props.json'))).items()}            # name -> u0, v0 from the top, width, height
def pic(f):
    """picture from cm/data as float array, scaled to the wanted size (square) or its own shape"""
    if f not in _Z:
        import OpenImageIO as oi
        _Z[f] = oi.ImageBuf(os.path.join(_D, f)).get_pixels(oi.FLOAT)
    return _Z[f]
def fit(a, R, S=None):
    S = S or R; h, w = a.shape[:2]
    if h % R == 0 and w % S == 0: return a.reshape(R, h // R, S, w // S, -1).mean((1, 3)).astype(np.float32)
    y, x = (np.arange(R) + .5) / R * h - .5, (np.arange(S) + .5) / S * w - .5; i, j = np.clip(np.floor(y).astype(int), 0, h - 2), np.clip(np.floor(x).astype(int), 0, w - 2); fy, fx = np.clip(y - i, 0, 1)[:, None, None], np.clip(x - j, 0, 1)[None, :, None]; b = a[i] * (1 - fy) + a[i + 1] * fy; return (b[:, j] * (1 - fx) + b[:, j + 1] * fx).astype(np.float32)
def lum(c, k): l = c.mean(-1, keepdims=True); return l + (c - l) * k
# ------------------------------------------------------------------ leaf and flowers
@mk('tongleaf', .12, .5)
def tongleaf():
    """banana leaf as it is folded for krathongs: matt, fine parallel veins along u, darker and lighter bands"""
    U, W = uv(); n = 64; w = fbm(5101, 1, 6) * .003; y = (W + w) * n; i = np.floor(y).astype(int) % n; f = y % 1; ve = np.exp(-((f - .5) / .16) ** 2); g = RNG(5102).random((n, 2)); big = (i % 8 == 0); f1, f2 = fft_noise(5103, 2, 60, 1.1, (4, .35)), fft_noise(5104, 60, 500, .6, (4, .25)); t = .5 + .20 * f1 + .10 * f2 + (g[i, 0] - .5) * .16 + ve * np.where(big, .20, .09)
    c = ramp(t, pick(N=[(0, '#27451f'), (.4, '#3f672e'), (.7, '#587f3c'), (1, '#86a561')], H=[(0, '#241c10'), (.45, '#4b3c22'), (.75, '#6b5a34'), (1, '#8d7c50')], S=[(0, '#2f7a4a'), (1, '#8fce7a')])); dry = u01(fbm(5105, 2, 40, 1.2), pick(N=.85, H=.1, S=9), pick(N=1.5, H=.9, S=10)); c = mix(c, pick(N='#8a7a42', H='#2a2015', S='#ffffff'), dry * .6)
    return ve * np.where(big, .00022, .00009) + f2 * .00002, c, pick(N=.36, H=.84, S=.5) + f2 * .06 - ve * .05, 0
@mk('banstem', .12, .25)
def banstem():
    """slice of banana trunk: fibres along v, pale green to cream, wet cells"""
    f, n = fft_noise(5111, 8, 300, .9, (.3, 3)), fbm(5112, 2, 30, 1.2); c = ramp(.5 + f * .22 + n * .2, pick(N=[(0, '#7f8a4e'), (.5, '#b3b980'), (1, '#dcdcb2')], H=[(0, '#2a2114'), (.5, '#57472c'), (1, '#7a6a48')], S=[(0, '#a8c878'), (1, '#e8f0c0')])); return f * .0004, c, .55 + f * .05, 0
def _ring(X, Y, k, n, w, g, tw=0., tip=.35, a0=None, curl=0.):
    """one whorl of n petals of length k, half width w (share of k). returns mask, relief, along 0..1, random per petal"""
    r = np.hypot(X, Y); t = r / k; a = np.arctan2(Y, X) + tw * t; q = (a / (2 * np.pi) + (g.random() if a0 is None else a0 / (2 * np.pi))) * n; i = np.floor(q).astype(int) % n; s = ((q % 1) - .5) * 2 * np.pi * t / n; s = s + curl * t * t; j = g.random((n, 2)); L = 1 - .10 * j[i, 0]; t2 = np.clip(t / L, 0, 1.2); hw = w * np.sqrt(np.clip(t2, 0, 1)) * np.clip(1 - t2, 0, 1) ** tip * 1.25 + 1e-5; m = (np.abs(s) < hw) & (t2 < 1); e = np.clip(1 - np.abs(s) / hw, 0, 1); return m, np.sqrt(e * (2 - e)), t2, j[i, 1]
@mk('propflower', 1., 1., mask=True)
def propflower():
    """4 x 4 flowers seen from above: marigold, chrysanthemum, daisy, rose | orchid, crown flower, lotus, carnation | gypsophila, statice, globe amaranth, jasmine buds | fern, round leaf, small mums, leaf rosette. Light ones take a tint"""
    R = C.R; k = R // 4; c = np.zeros((R, R, 3), np.float32); al = np.zeros((R, R), np.float32); hh = np.zeros((R, R), np.float32); v = (np.arange(k) + .5) / k * 2 - 1; X, Y = np.meshgrid(v, -v)
    def new(): return [np.zeros((k, k, 3), np.float32), np.zeros((k, k), np.float32), np.zeros((k, k), np.float32)]
    def lay(o, m, col, h): o[0][m] = np.broadcast_to(col, (k, k, 3))[m]; o[1][m] = 1; o[2][m] = np.broadcast_to(h, (k, k))[m]
    def whorls(o, seed, L, lo, hi, tip=.35, vein=0., x=0., y=0., s=1., deep=.45, zz=0., tipc=None):
        """L: (length, petals, half width) from outside to inside"""
        g = RNG(seed); x_, y_ = (X - x) / s, (Y - y) / s
        for q, (ln, n, w) in enumerate(L):
            m, e, t, j = _ring(x_, y_, ln, n, w, g, tip=tip, tw=g.normal() * .10, curl=g.normal() * .05); z = q / len(L); nx = L[q + 1][0] / ln if q + 1 < len(L) else 0.; sh = (deep + (1 - deep) * sstep(nx * .55, min(1., nx + .30), t)) * (.80 + .20 * e) * (.86 + .24 * j); col = mix(lo, hi, np.clip(t * .8 + .1 + z * .12, 0, 1)) * sh[..., None]
            if tipc is not None: col = mix(col, hexc(tipc) if isinstance(tipc, str) else tipc, sstep(.55, 1., t) * .8)
            if vein: col = col * (1 - vein * np.exp(-((1 - e) * 0 + (e - 1) / .16) ** 2) * .5)[..., None]
            lay(o, m, col, (z * .8 + e * .22 + .12 * t + zz) * s)
    def dot(o, x, y, r, col, h=1.):
        d = np.hypot(X - x, Y - y) / r; m = d < 1; b = np.sqrt(np.clip(1 - d * d, 0, 1)); lay(o, m, np.asarray(hexc(col) if isinstance(col, str) else col)[None, None] * (.55 + .45 * b)[..., None] * (1 + .12 * (Y - y) / r)[..., None], h + b * r)
    def spray(o, seed, n, r, col, eye=None, green='#6d8450', spread=.92, kind=5):
        g = RNG(seed); P = [(spread * math.sqrt(g.random()), g.random() * 6.28) for _ in range(n)]
        for q, a in P:
            x, y = q * math.cos(a), q * math.sin(a); t = np.clip(X * math.cos(a) + Y * math.sin(a), 0, q); d = np.hypot(X - t * math.cos(a), Y - t * math.sin(a)); lay(o, d < .009, hexc(green) * (.6 + .4 * g.random()), .05)
        for q, a in sorted(P, reverse=True):
            x, y = q * math.cos(a), q * math.sin(a); s = r * (.75 + .5 * g.random()); cl = np.asarray(hexc(col) if isinstance(col, str) else col) * (.85 + .2 * g.random()); whorls(o, int(g.integers(9e6)), [(1, kind, .42), (.55, kind, .40)], cl * .9, np.minimum(cl * 1.08, 1), x=x, y=y, s=s, zz=1.5, deep=.6)
            if eye: dot(o, x, y, s * .22, eye, .4)
    W1, W2 = hexc('#cfc9bc'), hexc('#fffdf6'); O = [new() for _ in range(16)]
    whorls(O[0], 1, [(.98, 24, .17), (.92, 24, .17), (.84, 22, .18), (.75, 21, .19), (.65, 19, .20), (.55, 17, .22), (.45, 14, .25), (.35, 11, .3), (.25, 8, .36), (.15, 5, .5)], W1, W2, tip=.10, deep=.30)
    whorls(O[1], 2, [(.98, 26, .085), (.93, 26, .09), (.85, 24, .10), (.75, 22, .11), (.64, 20, .12), (.52, 17, .14), (.40, 13, .17), (.28, 9, .22), (.16, 6, .3)], W1, W2, tip=.30, deep=.40)
    whorls(O[2], 3, [(.98, 17, .125), (.92, 17, .125)], W1, W2, tip=.22, vein=.25, deep=.70); g = RNG(31); [dot(O[2], q * math.cos(a), q * math.sin(a), .035, mix('#c98a1c', '#f0c23a', np.float32(g.random())), 1.) for q, a in sorted([(.24 * math.sqrt(g.random()), g.random() * 6.28) for _ in range(90)], reverse=True)]
    whorls(O[3], 4, [(.98, 5, .62), (.90, 5, .62), (.78, 5, .62), (.66, 5, .60), (.53, 4, .66), (.40, 4, .66), (.28, 3, .8), (.16, 3, .8)], W1, W2, tip=.10, deep=.28)
    o = O[4]; pur, wh = hexc('#8e3a86'), hexc('#f2e4ee')                       # dendrobium
    for a, ln, w in ((-52, .84, .30), (232, .84, .30), (90, .90, .30), (8, .98, .44), (172, .98, .44)):
        a = math.radians(a); u = (X * math.cos(a) + Y * math.sin(a)) / ln; s = (-X * math.sin(a) + Y * math.cos(a)) / ln; h = w * np.sin(np.pi * np.clip(u, 0, 1) ** .78) ** .75; m = (u > 0) & (u < 1) & (np.abs(s) < h); e = np.clip(1 - np.abs(s) / np.maximum(h, 1e-4), 0, 1); vn = .5 + .5 * np.cos(s / w * 26); col = mix(wh, pur, np.clip(sstep(.25, 1., u) * .85 + vn * .12 * u, 0, 1)) * (.62 + .30 * np.sqrt(e) + .10 * sstep(0, .5, u))[..., None]; lay(o, m, col, .5 + .3 * e + .2 * u)
    u, s = -Y / .52, X / .52; h = .52 * np.sin(np.pi * np.clip(u + .12, 0, 1) ** .9) ** .6; m = (u > -.12) & (u < .9) & (np.abs(s) < h); lay(o, m, mix('#5a1650', '#a8408e', np.clip(np.abs(s) * 2, 0, 1)) * (.7 + .3 * np.clip(1 - np.abs(s) / h, 0, 1))[..., None], 1.); dot(o, 0, .06, .10, '#efe0b0', 1.1)
    whorls(O[5], 6, [(.90, 5, .42)], hexc('#b9aec0'), hexc('#efeaf2'), tip=.30, deep=.72); g0 = [dot(O[5], .30 * math.cos(q * 1.2566 + .6), .30 * math.sin(q * 1.2566 + .6), .20, '#d6cbe0', 1.) for q in range(5)]; dot(O[5], 0, 0, .22, '#efe6c8', 1.3)
    whorls(O[6], 7, [(.98, 8, .42), (.90, 8, .42), (.76, 7, .42), (.60, 6, .44), (.44, 5, .46)], hexc('#d9e0c0'), W2, tip=.45, vein=.2, deep=.45); dot(O[6], 0, 0, .20, '#d6b84a', 1.4)
    whorls(O[7], 8, [(.98, 15, .26), (.93, 15, .26), (.84, 13, .28), (.72, 12, .3), (.58, 10, .32), (.42, 8, .36), (.26, 5, .4)], W1 * .95, W2, tip=.06, deep=.42)
    spray(O[8], 9, 46, .085, '#f4f2ea', '#c8cf9a'); spray(O[9], 10, 60, .080, '#7a56a8', '#e8e0f0', '#5a7048')
    for q in range(5): pass
    whorls(O[10], 11, [(.96, 34, .08), (.88, 32, .09), (.78, 30, .10), (.67, 26, .11), (.55, 22, .12), (.43, 17, .14), (.31, 12, .17), (.18, 7, .2)], hexc('#7a1c56'), hexc('#c04a90'), tip=.45, deep=.45)
    g = RNG(12); [dot(O[11], q * math.cos(a), q * math.sin(a), .13 + .05 * g.random(), mix('#dfe6c0', '#fbfaf0', np.float32(g.random())), .5 + .5 * (1 - q)) for q, a in sorted([(.82 * math.sqrt(g.random()), g.random() * 6.28) for _ in range(44)], reverse=True)]
    g = RNG(13)                                                                 # fern frond along y
    for q in range(26):
        yy = -.92 + q * .070; ln = .62 * math.sin(math.pi * min(1, (q + 3) / 30)) ** .7
        for s_ in (-1, 1): a = math.radians(38); u = ((X * s_) * math.cos(a) + (Y - yy) * math.sin(a)) / ln; w = (-(X * s_) * math.sin(a) + (Y - yy) * math.cos(a)) / ln; h = .085 * np.sin(np.pi * np.clip(u, 0, 1) ** .7) ** .8; m = (u > 0) & (u < 1) & (np.abs(w) < h); lay(O[12], m, mix('#2f5a26', '#6f9a4a', np.clip(u * .6 + .4 * np.abs(w) / np.maximum(h, 1e-4), 0, 1)), .3 + .02 * q)
    lay(O[12], (np.abs(X) < .012) & (np.abs(Y) < .93), hexc('#55702f'), .9)
    r = np.hypot(X, Y); a = np.arctan2(Y, X); m = r < .97; vn = np.exp(-((((a / (2 * np.pi) * 11) % 1) - .5) / (.05 / np.maximum(r, .1))) ** 2); lay(O[13], m, mix(ramp(r * .5 + .3 + fbm(5121, 2, 30)[:k, :k] * .15, [(0, '#2f5a2a'), (1, '#6c9448')]), '#a9bf78', vn * .5), .3 + .2 * r + .05 * vn)
    g = RNG(15)
    for q, a in sorted([(.72 * math.sqrt(g.random()), g.random() * 6.28) for _ in range(20)], reverse=True): x, y = q * math.cos(a), q * math.sin(a); s = .24 + .05 * g.random(); whorls(O[14], int(g.integers(9e6)), [(1, 20, .11), (.8, 17, .13), (.58, 13, .15), (.34, 8, .2)], W1, W2, tip=.28, x=x, y=y, s=s, deep=.45, zz=1.2 - q); 
    whorls(O[15], 16, [(.98, 9, .24), (.86, 8, .26), (.62, 6, .28), (.40, 4, .32)], hexc('#2c5626'), hexc('#6f9a48'), tip=.42, vein=.6, deep=.5)
    for q in range(16): S = np.s_[q // 4 * k:q // 4 * k + k, q % 4 * k:q % 4 * k + k]; c[S], al[S], hh[S] = O[q]
    f = fbm(5122, 30, 500, .8); c = c * (1 + .05 * f)[..., None]; b = blur(c * al[..., None], .004) / np.maximum(blur(al, .004), .02)[..., None]; c = np.where(al[..., None] > 0, c, b)
    if C.st == 'H': c = lum(c, .45) * hexc('#8a7458') * .9; sp = u01(fbm(5123, 6, 120, 1.1), .2, .9); c = c * (1 - .6 * sp)[..., None]; al = al * (fbm(5124, 6, 160, 1.2) < .95)
    return hh * .030, np.clip(c, 0, 1), pick(N=.62, H=.9, S=.55) + f * .05, 0, al.astype(np.float32)
# ------------------------------------------------------------------ bamboo weaving
def _weave(n, over, seed, warpc, weftc, gap=.10):
    """flat strips crossing: over(i, j) true where the upright strip lies on top. returns relief, colour"""
    U, W = uv(); x, y = U * n, W * n; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x % 1 - .5, y % 1 - .5; o = over(i % n, j % n); g = RNG(seed).random((2, n, 3)); ea, eb = sstep(.5, .5 - gap, np.abs(fx)), sstep(.5, .5 - gap, np.abs(fy))
    up_a = over(i % n, (j - 1) % n) == o; dn_a = over(i % n, (j + 1) % n) == o; lf, rt = over((i - 1) % n, j % n) == o, over((i + 1) % n, j % n) == o
    ends_v = np.where(fy < 0, np.where(up_a, 1, sstep(-.5, -.28, fy)), np.where(dn_a, 1, sstep(.5, .28, fy))); ends_h = np.where(fx < 0, np.where(lf, 1, sstep(-.5, -.28, fx)), np.where(rt, 1, sstep(.5, .28, fx))); a, b = ea * ends_v, eb * ends_h
    ga, gb = fft_noise(seed + 1, 20, 900, .7, (.5, 10)), fft_noise(seed + 2, 20, 900, .7, (10, .5)); ca = ramp(.5 + ga * .16 + (g[0, i % n, 0] - .5) * .5, warpc); cb = ramp(.5 + gb * .16 + (g[1, j % n, 0] - .5) * .5, weftc)
    h = np.where(o, a, b); c = np.where(o[..., None], ca, cb) * (.40 + .60 * h ** .7)[..., None]; return h, c, np.where(o, ga, gb)
STRAW = dict(N=[(0, '#a07f48'), (.5, '#c6a76c'), (1, '#e2cb96')], H=[(0, '#2b2418'), (.5, '#5a4c34'), (1, '#80704f')], S=[(0, '#d59a4a'), (1, '#ffdf9a')])
BLACK = dict(N=[(0, '#17130f'), (.5, '#2b241c'), (1, '#4a3c2c')], H=[(0, '#0f0d0a'), (.5, '#221d16'), (1, '#383024')], S=[(0, '#3A1A30'), (1, '#6B3048')])
def _twill(dark):
    n = 32; ov = lambda i, j: (((np.where((i // 8) % 2 == 0, i, 7 - i % 8)) + j) % 4) < 2; h, c, g = _weave(n, ov, 5201 + dark, pick(**(BLACK if dark else STRAW)), pick(**STRAW)); n_ = fbm(5205, 2, 40, 1.2); c = c * (1 + .06 * n_)[..., None]
    if C.st == 'H': c = mix(c, '#15140e', u01(fbm(5206, 6, 120, 1.1), .3, .9) * .7)
    return h * .0009 + g * .00004, c, np.clip(.62 + g * .06 + (1 - h) * .2, 0, 1), 0
@mk('twill', .10, .5)
def twill():
    """krathip side: strips of 3 mm in twill, folded into herringbone"""
    return _twill(0)
@mk('twillblack', .10, .5)
def twillblack():
    """the same with the upright strips dyed black"""
    return _twill(1)
@mk('splint', .15, .5)
def splint():
    """market basket: flat uprights, thin round weavers in pairs"""
    U, W = uv(); n, m = 12, 40; x, y = U * n, W * m; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x % 1 - .5, y % 1 - .5; o = (i + j // 2) % 2 == 0; g = RNG(5211).random((m, 2)); q = np.sqrt(np.clip(1 - (fy * 2.05) ** 2, 0, 1)); wv = np.where(o, 1 - .35 * (np.abs(fx) * 2) ** 2, .45 - .4 * sstep(.45, .20, np.abs(fx))); rib = (~o) * sstep(.36, .30, np.abs(fx)); gr = fft_noise(5212, 20, 800, .7, (9, .4)); gv = fft_noise(5213, 20, 800, .7, (.4, 9)); h = np.maximum(q * wv, rib * .72); t = .48 + gr * .15 + (g[j % m, 0] - .5) * .42; c = np.where((rib * .72 > q * wv)[..., None], ramp(.5 + gv * .2, pick(**STRAW)), ramp(t, pick(**STRAW))) * (.30 + .70 * h ** .6)[..., None]; c = c * hexc('#e6d4bc'); n_ = fbm(5214, 2, 30, 1.2); c = c * (1 + .08 * n_)[..., None]
    if C.st == 'H': c = mix(c, '#15140e', u01(fbm(5215, 6, 120, 1.1), .2, .9) * .7)
    return h * .0022 + gr * .00006, c, np.clip(.68 + gr * .05, 0, 1), 0
@mk('bamdeck', .96, .5)
def bamdeck():
    """deck mat of Su Tong Pae: flattened bamboo, strips of 12 cm full of long cracks, plaited two over two under, nodes across, bleached honey to grey"""
    U, W = uv(); n = 8; g = RNG(5221); w1, w2 = fbm(5222, 2, 9) * .05, fbm(5223, 2, 9) * .05; x, y = U * n + w1, W * n + w2; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x % 1, y % 1; over = ((i + j) % 4) < 2; J = g.random((2, n, 4)); H_ = []; T_ = []; K_ = []
    for q, (a, f, l, sd) in enumerate(((j % n, fy, U, 5224), (i % n, fx, W, 5225))):   # strips along u, strips along v
        m = 11; b = f * m; k = np.floor(b).astype(int); e = b % 1; st_ = np.where(q == 0, (4, .22), (.22, 4)); gr = fft_noise(sd, 30, 900, .7, tuple(float(v) for v in st_)); wob = fft_noise(sd + 4, 3, 40, 1.1, tuple(float(v) for v in st_)); R_ = g.random((n, m, 3)); ck = np.exp(-(np.minimum(e, 1 - e) / (.05 + .09 * R_[a, k, 1])) ** 2) * sstep(-.5, .9, wob + R_[a, k, 2] * 1.4 - .5); nd = (l * n / 3.2 + J[q, a, 0]) % 1; node = np.exp(-((nd - .5 + (R_[a, k, 0] - .5) * .010) / .014) ** 2); ed = np.clip(np.minimum(f, 1 - f) / .045, 0, 1); ar = (i + j) % 4 if q == 0 else (i + j + 2) % 4; al = (fx if q == 0 else fy); pos = np.where(ar == 0, al * .5, np.where(ar == 1, .5 + al * .5, 0.)); arch = np.sin(np.pi * np.clip(pos, 0, 1)) ** .45; H_.append((.45 + .55 * arch) * np.sqrt(ed) - ck * .35 + node * .10); T_.append(.50 + (J[q, a, 1] - .5) * .40 + (R_[a, k, 0] - .5) * .20 + gr * .13 + wob * .05 - node * .16); K_.append((ck, ed, arch))
    t = np.where(over, T_[0], T_[1]); h = np.where(over, H_[0], H_[1]); ck, ed, ar = (np.where(over, a, b) for a, b in zip(*K_)); c = ramp(t, pick(N=[(0, '#7d6545'), (.35, '#a68a60'), (.65, '#c3a97c'), (1, '#dcc9a2')], H=[(0, '#221e17'), (.4, '#4a4233'), (.75, '#6c634e'), (1, '#8a806a')], S=[(0, '#c9a45a'), (1, '#f0d68e')])); c = c * (1 - .78 * np.clip(ck, 0, 1) - .55 * (1 - np.sqrt(ed)))[..., None].clip(.10, 1) * (.62 + .38 * ar)[..., None]
    gy = u01(fbm(5226, 2, 14, 1.2), -.5, 1.2); c = mix(c, lum(c, .35) * 1.02, gy * pick(N=.55, H=.6, S=0)); d = u01(fbm(5227, 8, 160, 1.1), .5, 1.6); c = mix(c, pick(N='#5a4a36', H='#1a1914', S='#c9a45a'), d * .45); return h * .0052, c, np.clip(.74 + ck * .1 - node * 0, 0, 1), 0
# ------------------------------------------------------------------ metal, lacquer, clay, wood
@mk('oldbrass', .6, .5)
def oldbrass():
    """brass that is handled and never polished: brown film, worn spots, black dirt and a little verdigris in the hollows"""
    n, m, f = fbm(5301, 2, 20, 1.3), fbm(5302, 10, 140, 1.1), fbm(5303, 120, 900, .7); sc = fft_noise(5304, 60, 900, .6, (.4, 6)); t = np.clip(.5 + .22 * n + .16 * m + .05 * sc, 0, 1); c = ramp(t, pick(N=[(0, '#4a3820'), (.35, '#7a6036'), (.65, '#9f8048'), (1, '#c4a565')], H=[(0, '#1b1a14'), (.5, '#3d3a28'), (1, '#64603f')], S=[(0, '#c98a34'), (1, '#f0c060')])); d = u01(m + n * .5, .55, 1.3); c = mix(c, pick(N='#33291a', H='#15130e', S='#8a5a2a'), d * .7); vg = u01(fbm(5305, 5, 90, 1.1), pick(N=.7, H=.15, S=9), pick(N=1.4, H=.9, S=10)); c = mix(c, pick(N='#6f8468', H='#41584a', S='#ffffff'), vg * .55); return m * .0002 + f * .00004 - d * .0002, c, np.clip(pick(N=.40, H=.62, S=.35) + d * .25 + vg * .3 - t * .08 + sc * .03, .1, 1), np.clip(pick(N=.92, H=.75, S=.8) - d * .35 - vg * .6, 0, 1)
@mk('wualai', .30, 1.)
def wualai():
    """Wualai repousse: vines beaten up from behind, ground of fine punch marks, black only in the depth"""
    k = kanok_tile(5311, 2); U, W = uv(); n = 64; x, y = U * n, W * n; y2 = y; x2 = x + (np.floor(y) % 2) * .5; p = np.hypot(x2 % 1 - .5, y2 % 1 - .5); pun = sstep(.42, .20, p); gd = 1 - sstep(.04, .16, k); lines = .5 + .5 * np.cos(k * 34); h = np.clip(k, 0, 1.1) ** .8 * .0036 + gd * pun * .00028 - (1 - gd) * lines * .00012; b = blur(h, .006); lo = np.clip((b - h) / .0011, 0, 1); f, m = fbm(5312, 60, 800, .7), fbm(5313, 2, 30, 1.2); c = ramp(np.clip(.80 + .06 * m - .75 * lo - gd * (1 - pun) * .28, 0, 1), pick(N=[(0, '#2e2b28'), (.4, '#87837c'), (.75, '#d2cfc8'), (1, '#f4f2ee')], H=[(0, '#12110f'), (.5, '#4c4a45'), (1, '#8d8a82')], S=[(0, '#7d8fd0'), (1, '#f6fbff')])); return h, c, np.clip(pick(N=.30, H=.5, S=.3) + lo * .3 + f * .03 + gd * .08, .1, 1), pick(N=.92, H=.85, S=.7) - lo * .3
@mk('silverplain', .20, .5)
def silverplain():
    """planished silver: shallow hammer facets, soft shine; takes a tint"""
    f1, f2, i, ox, oy = voro(22, 22, 5321, .8); f, m = fbm(5322, 80, 900, .6), fbm(5323, 2, 30, 1.2); lo = u01(m, .3, 1.2); c = ramp(.72 + .08 * m - .25 * lo, pick(N=[(0, '#6f6a62'), (.6, '#c9c6bf'), (1, '#f2f0ec')], H=[(0, '#1f1e1b'), (.6, '#5f5c55'), (1, '#8d8a82')], S=[(0, '#a8b8e8'), (1, '#f6fbff')])); return -np.clip(.5 - f1, 0, .5) ** 2 * .0011 + f * .000012, c, np.clip(pick(N=.27, H=.5, S=.3) + f * .03 + lo * .16, .1, 1), pick(N=.95, H=.85, S=.7)
@mk('khoen', .26, 1.)
def khoen():
    """Chiang Mai lacquerware (khoen): deep red ground with thin gold lines, drawn and rubbed, never thick"""
    k = kanok_tile(5331, 3); ln = np.exp(-((k - .16) / .055) ** 2) + .75 * np.exp(-((k - .62) / .035) ** 2); w = fbm(5332, 2, 60, 1.2); f = fbm(5333, 60, 800, .7); wr = u01(w + f * .4, pick(N=.35, H=-.2, S=3), pick(N=1.2, H=.6, S=4)); g = np.clip(ln, 0, 1) * (1 - .8 * wr); red = ramp(.5 + .3 * fbm(5334, 1, 12, 1.3), pick(N=[(0, '#3e0f0c'), (1, '#6e1d15')], H=[(0, '#1f0d0a'), (1, '#40201a')], S=[(0, '#8d1f35'), (1, '#c02a3a')])); red = mix(red, pick(N='#1c110d', H='#120d0a', S='#6B3048'), u01(fbm(5335, 2, 30), .1, 1.1) * .55); gold = ramp(.5 + .4 * w, pick(N=[(0, '#94702f'), (1, '#cfa75a')], H=[(0, '#4d3f22'), (1, '#80693c')], S=[(0, '#ffb52e'), (1, '#ffdd6e')])); c = mix(red, gold, g); return g * .00006 + f * .00002, c, np.clip(pick(N=.26, H=.6, S=.3) + g * .14 + wr * .10 + f * .02, .05, 1), g * pick(N=.75, H=.5, S=.6)
@mk('raklac', .5, .5)
def raklac():
    """plain lacquer, near white: the tint makes it red or black. Satin shine, brush ripples, rubbed places"""
    n, f, s = fbm(5341, 2, 40, 1.2), fbm(5342, 60, 700, .8), fft_noise(5343, 8, 200, .9, (4, .5)); wr = u01(n + f * .3, pick(N=.7, H=.0, S=9), pick(N=1.6, H=.9, S=10)); c = ramp(.62 + .12 * n + .05 * s, pick(N=[(0, '#a8a29a'), (1, '#f4f1ec')], H=[(0, '#4a453e'), (1, '#8f887c')], S=[(0, '#efe4ee'), (1, '#ffffff')])); c = mix(c, c * .55, wr * .6); return s * .00008 + f * .00002, c, np.clip(pick(N=.27, H=.62, S=.3) + wr * .28 + n * .04, .05, 1), 0
@mk('fireclay', .8, .5)
def fireclay():
    """Muang Kung pottery: burnished low-fired clay, pink-buff to brown with grey fire clouds, turning marks along u"""
    n, m, f = fbm(5351, 1, 8, 1.5), fbm(5352, 6, 120, 1.1), fbm(5353, 120, 900, .6); s = fft_noise(5354, 10, 300, .9, (6, .15)); t = .5 + .24 * n + .07 * m + .06 * s; c = ramp(t, pick(N=[(0, '#7d4a33'), (.35, '#a5694a'), (.65, '#bd8462'), (1, '#d6a888')], H=[(0, '#241712'), (.5, '#4e3528'), (1, '#735646')], S=[(0, '#D9553F'), (1, '#F08A5D')])); cl = u01(fbm(5355, 1, 6, 1.5) + m * .16, .15, 1.25); c = mix(c, pick(N='#3f342d', H='#14100d', S='#6B3048'), cl * pick(N=.72, H=.8, S=.3)); mi = (RNG(5356).random((C.R, C.R)) > .9985); c = mix(c, '#e8dcc8', mi * .5); return s * .00025 + m * .00015 + f * .00004, c, np.clip(.62 + s * .05 + f * .04 - cl * .06, 0, 1), 0
@mk('palepine', 1.2, .6)
def palepine():
    """rough sawn pine of pallets and fruit crates, pale and gone grey outdoors: low contrast grain along u, saw marks, few cracks"""
    g, g2 = fft_noise(5371, 2, 60, 1.2, (1.6, .10)), fft_noise(5372, 30, 700, .7, (2, .06)); n, b = fbm(5373, 1, 12, 1.3), fbm(5374, 1, 5, 1.1); U, W = uv(); saw = np.sin(2 * np.pi * (U * 60 + .3 * n)) * u01(fbm(5375, 2, 14, 1.2), .1, 1.2); ck = u01(fft_noise(5376, 6, 200, .9, (1.8, .05)), 2.0, 2.9); t = .5 + .09 * g + .04 * g2 + .10 * n + .015 * saw; c = ramp(t, pick(N=[(0, '#8d8069'), (.5, '#b3a489'), (1, '#cdbf a4'.replace(' ', ''))], H=[(0, '#37322a'), (.5, '#575044'), (1, '#777062')], S=[(0, '#B87A4a'), (1, '#e0b080')])); c = mix(c, c * hexc('#a9aaa6') * 1.35, u01(b, -.3, 1.1) * pick(N=.55, H=.4, S=0)); c = mix(c, c * .42, ck * .8); return g2 * .00012 + saw * .00010 - ck * .0012, c, np.clip(.86 + g2 * .03, 0, 1), 0
@mk('rubteak', .6, .5)
def rubteak():
    """carved teak rubbed with oil: fine even grain along u, soft shine, dark in the pores"""
    g, g2, p = fft_noise(5361, 1, 40, 1.3, (1.6, .12)), fft_noise(5362, 30, 900, .7, (2, .06)), fft_noise(5363, 100, 1000, .4, (1.6, .05)); n = fbm(5364, 1, 14, 1.3); t = .5 + .14 * g + .08 * g2 + .10 * n; po = u01(p, .75, 1.5); c = ramp(t, pick(N=[(0, '#4a2c1a'), (.5, '#754a2d'), (1, '#a37147')], H=[(0, '#1c130d'), (.5, '#3b2a1e'), (1, '#5d4735')], S=[(0, '#4a2038'), (.5, '#6B3048'), (1, '#94485e')])); c = c * (1 - .35 * po)[..., None]; return g2 * .00005 - po * .0001, c, np.clip(pick(N=.38, H=.72, S=.45) + n * .07 + po * .1, .1, 1), 0
# ------------------------------------------------------------------ cloth, sheets, printed things
@mk('tentfab', 2., .5)
def tentfab():
    """top of a folding tent: coated polyester, white here (tint = colour), fold creases of the bag, rain lines and dust"""
    U, W = uv(); n = 4; cr = sum(np.exp(-((((q * n + .5) % 1) - .5) / .006) ** 2) for q in (U, W)); wr = fbm(5401, 2, 26, 1.5); f = fbm(5402, 200, 1000, .5); st = u01(fbm(5403, 1, 30, 1.2), .2, 1.1); e = np.abs(fbm(5404, 1, 14, 1.6)); ln = np.exp(-(e / .012) ** 2) * u01(fbm(5405, 1, 6), 0, .8); d = u01(fft_noise(5406, 14, 260, .9, (.12, 4)), .5, 2.0) * u01(fbm(5407, 1, 7), -.2, .8); c = ramp(.62 + .10 * wr - .05 * cr, pick(N=[(0, '#c2beb6'), (1, '#f6f4ef')], H=[(0, '#4d4a40'), (1, '#8f897a')], S=[(0, '#efe4ee'), (1, '#ffffff')])); c = mix(c, c * hexc('#9a8a70'), np.clip(st * pick(N=.05, H=.9, S=0) + ln * pick(N=.10, H=.7, S=0) + d * pick(N=.10, H=.6, S=0), 0, .9)); return wr * .004 - cr * .0012 + f * .00004, c, np.clip(pick(N=.52, H=.8, S=.6) + st * .15 + f * .02, 0, 1), 0
@mk('cottoncloth', .5, .5)
def cottoncloth():
    """plain cotton, near white, fine threads and soft creases; the tint gives the colour"""
    U, W = uv(); n = 150; a = np.sin(2 * np.pi * U * n) * np.sin(2 * np.pi * W * n); s1, s2 = fft_noise(5411, 40, 900, .4, (.1, 3)), fft_noise(5412, 40, 900, .4, (3, .1)); w = fbm(5413, 1, 12, 1.6); c = ramp(.62 + .05 * a + .06 * (s1 + s2) * .7 + .05 * w, pick(N=[(0, '#aaa59b'), (1, '#f8f6f1')], H=[(0, '#4b473d'), (1, '#9a9484')], S=[(0, '#efe4ee'), (1, '#ffffff')])); st = u01(fbm(5414, 1, 30, 1.2), .3, 1.1) * pick(N=.08, H=.75, S=0); c = mix(c, c * hexc('#5a4c38'), st); return a * .00008 + (s1 + s2) * .00004 + w * .0012, c, .92 + a * .02, 0
def _stitch(rows, W_, seed, base):
    """picture drawn stitch by stitch: rows of (height, function(x, y) -> colour index array, palette)"""
    H_ = sum(r[0] for r in rows); a = np.zeros((H_, W_, 3), np.float32); y0 = 0; x = np.arange(W_)[None]
    for h, fn, pal in rows: y = np.arange(h)[:, None]; k = np.broadcast_to(np.asarray(fn(x, y, h)), (h, W_)).astype(int); a[y0:y0 + h] = np.array([hexc(p) for p in pal])[k]; y0 += h
    U, W = uv(); u, w = U * W_, W * H_; i, j = np.clip(u.astype(int), 0, W_ - 1), np.clip(w.astype(int), 0, H_ - 1); c = a[j, i]; fx, fy = u % 1 - .5, w % 1 - .5; e = 1 - np.clip(np.abs(fx * fy) * 4, 0, 1) * .0 - .35 * sstep(.30, .5, np.maximum(np.abs(fx), np.abs(fy))); x_ = np.exp(-((np.abs(fx) - np.abs(fy)) / .14) ** 2); f = fbm(seed, 100, 1000, .5); g = RNG(seed).random((H_, W_))[j, i]; n = fbm(seed + 1, 1, 14, 1.4); c = c * (e * (.88 + .12 * x_) * (.90 + .20 * g) + .03 * f + .03 * n)[..., None]
    if C.st == 'H': c = lum(c, .5) * .50; c = mix(c, c * hexc('#6a5538'), u01(n, -.3, .7) * .8)
    if C.st == 'N': c = lum(c, .92) * .96
    return x_ * .00025 + e * .0002 + n * .0010, np.clip(c, 0, 1), .88 + .04 * f, 0
_tri = lambda x, p: np.abs((x % p) - p // 2)
@mk('hmongcloth', .42, .5)
def hmongcloth():
    """Hmong and Yao work: cross-stitch zigzags, crosses and stars between applied strips in pink, orange, green and black"""
    K, Rr, P, O_, Y, G_, B, W_ = '#1c1a22', '#b0242c', '#d4487c', '#d9702c', '#e0b03a', '#3f8a55', '#2f4f9a', '#ece6da'
    zig = lambda x, y, h: (_tri(x, 12) * 1 + y) // 2 % 4; star = lambda x, y, h: np.where(_tri(x, 16) + np.abs(y - h // 2) < 3, 3, np.where((_tri(x, 16) == np.abs(y - h // 2)) | (np.abs(y - h // 2) + _tri(x, 16) == h // 2), 1, np.where(_tri(x + 8, 16) + np.abs(y - h // 2) < 3, 2, 0))); dia = lambda x, y, h: np.clip((_tri(x, 14) + np.abs(y - h // 2)) // 2, 0, 4); line = lambda x, y, h: 0 * x + 0 * y; dash = lambda x, y, h: (x // 2 % 2) + 0 * y; tri = lambda x, y, h: (_tri(x, 10) < y).astype(int)
    return _stitch([(2, line, [Rr]), (9, zig, [K, P, Y, O_]), (2, line, [G_]), (2, dash, [W_, K]), (17, star, [K, Rr, Y, W_]), (2, dash, [W_, K]), (3, line, [O_]), (6, tri, [P, K]), (2, line, [Y]), (15, dia, [W_, Rr, K, P, K]), (2, line, [Y]), (6, lambda x, y, h: tri(x, h - 1 - y, h), [B, K]), (3, line, [Rr]), (2, dash, [W_, Rr]), (13, star, [Rr, Y, W_, K]), (2, dash, [W_, Rr]), (3, line, [G_]), (9, zig, [K, B, W_, P]), (4, line, [K]), (24, lambda x, y, h: ((x * 3 + y) % 31 == 0) * 1, [K, '#3a3846'])], 128, 5421, None)
@mk('tinjok', .60, .5)
def tinjok():
    """hand-woven sin: thin stripes above, tin jok border of hooked lozenges in gold, cream and green on dark red below"""
    M, Rr, Gd, Cr, Gn, K = '#4a1420', '#8e1f24', '#c9973a', '#e6d8b4', '#4a7050', '#1f1618'
    def jok(x, y, h):
        a = _tri(x, 40); b = np.abs(y - h // 2); d = a + b; k = np.zeros(np.broadcast(a, b).shape, int); k = np.where(d <= 19, 1, k); k = np.where(d <= 17, 0, k); k = np.where((d <= 14) & (d >= 12), 2, k); k = np.where((d <= 9) & (d >= 7), 1, k); k = np.where(d <= 4, 3, k); k = np.where(d <= 1, 2, k); hk = (np.abs(a - b) <= 1) & (d > 9) & (d < 17); k = np.where(hk, 1, k); c2 = _tri(x + 20, 40) + b; k = np.where((c2 < 8) & (c2 > 4), 2, k); return np.where(c2 <= 2, 1, k)
    thin = lambda x, y, h: np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 3, 0, 0])[y % 20] + 0 * x; st = lambda x, y, h: (_tri(x, 8) + y) // 2 % 3; line = lambda x, y, h: 0 * x + 0 * y
    return _stitch([(60, thin, [M, Rr, Gd, K]), (2, line, [Gd]), (6, st, [Rr, Gd, K]), (2, line, [Cr]), (41, jok, [M, Gd, Cr, Gn]), (2, line, [Cr]), (6, st, [K, Gd, Rr]), (2, line, [Gd]), (7, line, [Rr])], 120, 5431, None)
@mk('khaoma', .36, .5)
def khaoma():
    """loin cloth check (pha khao ma), used as table cover: dark red, white, blue"""
    U, W = uv(); n = 12; g = [hexc(q) for q in pick(N=['#8a2a2c', '#d8d0c0', '#2c4668'], H=['#3a2220', '#6a6456', '#232c38'], S=['#D9553F', '#F6E7CF', '#1F8A86'])]; pal = np.stack(g); q = np.array([0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 2]); th = 144; tx, ty = np.floor(U * th).astype(int), np.floor(W * th).astype(int); a, b = pal[q[(U * n).astype(int) % n]], pal[q[(W * n).astype(int) % n]]; o = ((tx + ty) % 2 == 0)[..., None]; fx, fy = U * th % 1 - .5, W * th % 1 - .5; h = np.where(o[..., 0], 1 - (2 * fx) ** 2, 1 - (2 * fy) ** 2); nn = fbm(5441, 1, 14, 1.4); c = np.where(o, a, b) * (.72 + .28 * h + .05 * nn)[..., None]; return h * .00015 + nn * .001, c, .9 + 0 * h, 0
@mk('roastskin', .12, .5)
def roastskin():
    """grilled skin and sausage: orange brown, oily, charred spots, green flecks of herbs; takes a tint"""
    n, m, f = fbm(5451, 2, 30, 1.2), fbm(5452, 12, 160, 1.), fbm(5453, 100, 900, .7); ch = u01(m + n * .5, .35, 1.2); hb = u01(fft_noise(5454, 20, 120, .6), .95, 1.35); c = ramp(.5 + .25 * n + .1 * f, pick(N=[(0, '#7a3a18'), (.5, '#b0622a'), (1, '#d89048')], H=[(0, '#1f140d'), (.5, '#40291a'), (1, '#5f4530')], S=[(0, '#c9562f'), (1, '#f0a548')])); c = mix(c, pick(N='#4a5a22', H='#26271a', S='#8fce7a'), hb * .5); c = mix(c, pick(N='#2a150c', H='#0f0b08', S='#6B3048'), ch * .75); return m * .0004 + f * .00005 - ch * .0002, c, np.clip(pick(N=.34, H=.8, S=.4) + ch * .3 + f * .05, .1, 1), 0
@mk('goldpaper', 1., .5, mask=True)
def goldpaper():
    """cut gold paper, 4 x 4 cells: prajam yam star, star in lozenge, rosette, lozenge | flame band | lozenge band | flag head, corner, flame, pierced square"""
    a = fit(pic('props_gold.png'), C.R)[..., 0]; n, f = fbm(5461, 3, 60, 1.2), fbm(5462, 60, 700, .8); wr = u01(n + f * .4, pick(N=.7, H=.0, S=9), pick(N=1.6, H=1., S=10)); c = ramp(.5 + .25 * n + .06 * f, pick(N=[(0, '#8f6a28'), (.5, '#b8903f'), (1, '#dcb868')], H=[(0, '#3a2f1a'), (1, '#6f5c34')], S=[(0, '#ffb52e'), (1, '#ffdd6e')])); c = mix(c, pick(N='#6a4a22', H='#1f1a12', S='#d8a23c'), wr * .6); return f * .0002, c, np.clip(pick(N=.40, H=.65, S=.3) + .05 * f + wr * .2, 0, 1), np.clip(pick(N=.80, H=.5, S=.6) - wr * .4, 0, 1), a * (1 - (wr > .92) * pick(N=0, H=1, S=0))
@mk('zodgold', 1., .5, mask=True)
def zodgold():
    """gold prints for one-colour tung, 4 x 4 cells: the twelve animals of the years, corner, crown, tail flame, band"""
    a = fit(pic('props_zod.png'), C.R)[..., 0]; n, f = fbm(5491, 3, 60, 1.2), fbm(5492, 60, 700, .8); wv = fft_noise(5493, 150, 900, .6, (1, 1)); sc = pick(N=1, H=0, S=0) * (fft_noise(5494, 40, 700, .7, (1, 9)) > 2.75); wr = u01(n + f * .5 + wv * .2, pick(N=1.5, H=.1, S=9), pick(N=2.8, H=1., S=10)); c = ramp(.5 + .22 * n + .06 * f, pick(N=[(0, '#c08c2a'), (.5, '#e6b547'), (1, '#fbdf86')], H=[(0, '#3a2f1a'), (1, '#6f5c34')], S=[(0, '#ffb52e'), (1, '#ffdd6e')])); return wv * .00005, c, np.clip(pick(N=.36, H=.7, S=.3) + .05 * f + wr * .2, 0, 1), np.clip(pick(N=.55, H=.4, S=.6) - wr * .4, 0, 1), a * (1 - np.clip(wr - .75, 0, 1) * pick(N=0, H=3.4, S=0)) * (1 - .9 * sc)
@mk('clearfilm', 1., .5, mask=True)
def clearfilm():
    """clear plastic as a cut-out: only its glints are there. left half: bag film, long folds along v, right half: flat pane with a few slanting reflections"""
    U, W = uv(); a, b = fbm(5501, 3, 22, 1.0), fbm(5502, 6, 60, 1.0); g_ = np.random.default_rng(5503); film = np.zeros_like(U); wob = fbm(5504, 2, 9, 1.3) * .006
    for _ in range(34): x0, y0, L, wd, sl = g_.uniform(.015, .485), g_.random(), g_.uniform(.06, .30), g_.uniform(.0020, .0062), g_.normal() * .10; dy = (W - y0 + .5) % 1 - .5; t = np.clip(1 - (dy / L) ** 2, 0, 1); film = np.maximum(film, (np.abs(U - x0 - sl * dy - wob) < wd * t) * 1.)
    q = (U * 2 - 1) * 2.2 - W * 1.1; s = sum(np.exp(-(((q - c) / w) ** 2) ** 2) * v for c, w, v in ((-.30, .010, .9), (-.24, .005, .8), (.62, .013, .9))); pane = s * u01(W, .30, .42) * (1 - u01(W, .86, .95)) * u01(fbm(5505, 1, 5, 1.), -1.2, .2); al = np.where(U < .5, film, pane); al = np.clip((al - .42) * 3 + .5, 0, 1); f = fbm(5506, 100, 900, .6); al = np.clip(al + f * .25 * (al > .05) * (al < .95), 0, 1); c = ramp(.6 + .2 * a, pick(N=[(0, '#8f9a9d'), (1, '#c3cccf')], H=[(0, '#3c3e38'), (1, '#6c6c60')], S=[(0, '#dfe8f2'), (1, '#ffffff')])); return a * .0010 + b * .0005, c, np.clip(pick(N=.16, H=.55, S=.2) + b * .03, .05, 1), 0, al
@mk('umbart', 1., 1., mask=True)
def umbart():
    """painted canopies of Bo Sang: red with peonies, yellow with birds, green with cranes, violet blue with orchids. Oiled paper, ribs shine through"""
    c = fit(pic('props_umb.png'), C.R); c = c ** 1.0; f = np.maximum(fft_noise(5471, 40, 500, .8, (1, 6)), fft_noise(5472, 40, 500, .8, (6, 1))); n = fbm(5473, 2, 60, 1.2); U, W = uv(); X, Y = (U * 2 % 1) * 2 - 1, (W * 2 % 1) * 2 - 1; r, a = np.hypot(X, Y), np.arctan2(-Y, X); q = np.abs(((a / (2 * np.pi) * 36) % 1) - .5); rib = np.exp(-(((.5 - q) * 2 * np.pi * r / 36) / .0050) ** 2) * sstep(.05, .12, r); c = c * (1 - .16 * rib - .03 + .05 * n + .03 * f)[..., None]; al = np.ones_like(r)
    if C.st == 'S': c = np.clip(lum(c, 1.15), 0, 1)
    if C.st == 'H': c = lum(c, .5) * .55; st = u01(fbm(5474, 2, 60, 1.2), -.1, .8); c = mix(c, c * hexc('#5a4a30'), st * .85); c = mix(c, '#15140f', u01(fbm(5475, 14, 200, 1.), .35, .7) * u01(n, -.2, .6) * .8); al = 1 - (fbm(5476, 9, 200, 1.25) > 1.05).astype(np.float32)
    return f * .0002 + rib * .0012, np.clip(c, 0, 1).astype(np.float32), np.clip(pick(N=.38, H=.8, S=.45) + .04 * n + .03 * f, 0, 1), 0, al
@mk('propcard', 1., 1.)
def propcard():
    """price cards, stall banners, menu board (cells in CARD, uv 0..1; the lower half of the square repeats the upper)"""
    a = fit(pic('props_cards.png'), C.R // 2, C.R); c = np.concatenate([a, a]); n, f = fbm(5481, 2, 60, 1.2), fbm(5482, 60, 700, .8); c = c * (.97 + .03 * n)[..., None]; c = mix(c, c * hexc('#a89470'), u01(fbm(5483, 2, 40, 1.2), .3, 1.2) * pick(N=.25, H=.9, S=0))
    if C.st == 'H': c = lum(c, .5) * .6; c = mix(c, '#1a1712', drips(5484) * .7)
    return f * .00005 + n * .0002, np.clip(c, 0, 1), pick(N=.5, H=.8, S=.45) + f * .03, 0
