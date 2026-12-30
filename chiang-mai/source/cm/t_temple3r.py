"""materials of the temples of module b_temple3: satin gold sheet, embossed gold, gilded carving, pierced gold"""
from .tex import *
from .tex import C, pick, kanok_tile, _wall
GOLD = dict(N=[(0, '#a8701c'), (.45, '#d29a34'), (1, '#f0c866')], H=[(0, '#4b3f22'), (.5, '#786538'), (1, '#a18a52')], S=[(0, '#eda22c'), (.5, '#ffbe3c'), (1, '#ffd766')])
def goldbase(t, seed):
    c = ramp(t, pick(**GOLD)); v = u01(fbm(seed, 3, 60, 1.1), .05, .7) * pick(N=0, H=.62, S=0); d = drips(seed + 1) * pick(N=.10, H=.75, S=0); c = mix(c, pick(N='#7a6a3a', H='#39463b', S='#4d9a8a'), v); c = mix(c, c * .30, d); return c, v, d
def sheets(seed, nx, ny, W_, H_, tone, slope, dent, seamc, seamw=.0011, base='#f3c468'):
    """gilded sheet copper nailed over masonry: hair-thin lapped seams, every sheet a touch out of plane, soft dents and small creases that rumple the reflections. Colour hardly changes from sheet to sheet"""
    U, W = uv(); y = W * ny; row = np.floor(y); x = U * nx + (row % 2) * .5; u, v_ = x % 1, y % 1; i = (np.floor(x) % nx + row * nx).astype(int); g = RNG(seed).random((nx * ny, 6)); e = np.minimum(np.minimum(u, 1 - u) * W_, np.minimum(v_, 1 - v_) * H_); seam = 1 - sstep(.0004, seamw * 2.2, e); lip = sstep(0, .010, e)
    n, m, f = fbm(seed + 1, 2, 9, 1.8), fbm(seed + 2, 6, 40, 1.9), fbm(seed + 3, 100, 900, .6); s1 = fft_noise(seed + 4, 30, 700, .7, (10, 1)); w = sstep(.12, .62, fbm(seed + 5, 2, 7, 1.4)); cr = 1 - np.clip(np.abs(fbm(seed + 6, 7, 26, 1.3)) * 3.2, 0, 1); cr2 = 1 - np.clip(np.abs(fbm(seed + 7, 12, 40, 1.2)) * 3.0, 0, 1)
    d15 = fft_noise(seed + 9, 14, 30, .4)                                       # dents 10 to 20 cm wide
    h = ((u - .5) * (g[i, 3] - .5) * W_ + (v_ - .5) * (g[i, 4] - .5) * H_) * slope * lip + (m * .0008 + d15 * .0011) * dent + (cr ** 2 * .0026 + cr2 ** 2 * .0014) * w * dent + f * .00003 - seam * .0005
    c, v, d = goldbase(.52 + (g[i, 0] - .5) * .15 + n * .05 + m * .02, seed + 8); c = pick(N=flat(base) * (1 + (g[i, 0] - .5) * 2 * tone + n * .015)[..., None], H=c, S=c); d = d * pick(N=0, H=1, S=1); c = mix(c, c * .42, seam * seamc * pick(N=1, H=1.3, S=.5)); ho = pick(N=0, H=1, S=0) * (g[i, 2] > .93); c = mix(c, '#241d15', ho * .85); r = np.clip(.31 + n * .10 + s1 * .012 + f * .008, .25, .37) + pick(N=0, H=1, S=1) * (v * .35 + d * .25) + seam * .08; return h - ho * .004, c, np.clip(r + pick(N=0, H=.14, S=0), .1, 1), np.clip(1 - v * pick(N=.3, H=1.1, S=1.1) - seam * .1 - ho, 0, 1) * pick(N=1., H=.85, S=.8)
@mk('goldsheet', 3., 1.)
def goldsheet():
    """thong changko of Doi Suthep (photo ds_gate): long flat sheets, one to a tier, pale lemon gold; only an upright lap every metre and a half, soft hollows two hands wide, a few long shallow creases. No level seams: the edges of the tiers are the seams"""
    U, W = uv(); ny = 3; y = W * ny + fbm(1309, 2, 6, 1.5) * .06; row = np.floor(y).astype(int) % ny; ed = np.sort(RNG(1302).random((ny, 2)) * .22 + np.array([.05, .55]), 1)[row]; d0, d1 = U - ed[..., 0], U - ed[..., 1]; e = np.minimum(np.abs(d0), np.abs(d1)) * 3.; i = row * 2 + ((d0 >= 0) & (d1 < 0)); g = RNG(1303).random((6, 4))[i]; joint = np.minimum(y % 1, 1 - y % 1); lap = sstep(.02, .10, joint); seam = (1 - sstep(.0005, .0030, e)) * lap; step = np.where((d0 >= 0) & (d1 < 0), 1., 0.) * sstep(0, .004, e) * lap
    n, m, f = fbm(1304, 2, 9, 1.8), fbm(1305, 5, 15, 1.2), fbm(1306, 100, 900, .6); p_ = fbm(1307, 14, 34, .9); w = sstep(.05, .75, fbm(1308, 2, 7, 1.4)); cr = 1 - np.clip(np.abs(fbm(1310, 3, 14, 1.4, (1, 2))) * 4.2, 0, 1); near = np.exp(-e / .10) * lap; s1 = fft_noise(1311, 30, 700, .7, (10, 1))
    h = m * .0011 + p_ * (.00016 + .0005 * w + .0006 * near) + cr ** 2 * .0011 * w + step * .0005 - seam * .0004 + f * .00002
    c, v, d = goldbase(.56 + (g[..., 0] - .5) * .10 + n * .05, 1312); c = pick(N=flat('#f3dc90') * (1 + (g[..., 0] - .5) * .04 + n * .012)[..., None], H=c * np.array([.80, .80, .78]), S=c); d = d * pick(N=0, H=1, S=1); c = mix(c, c * .55, seam * .6); ho = pick(N=0, H=1, S=0) * sstep(.985, 1., 1 - np.abs(fbm(1313, 1, 5, 1.2) - .9)) * 0
    r = np.clip(.275 + n * .05 + s1 * .010 + f * .006 + near * .03,   .215, .36) + pick(N=0, H=1, S=1) * (v * .35 + d * .25) + seam * .08; return h, c, np.clip(r + pick(N=0, H=.14, S=0), .1, 1), np.clip(1 - v * pick(N=.3, H=1.1, S=1.1) - seam * .1, 0, 1) * pick(N=1., H=.85, S=.8)
@mk('goldskin', 3., 1.)
def goldskin():
    """the smoother skin of the Suan Dok bell: sheets of 1.0 x 0.75 m, seams like hairs, clusters of small creases"""
    q = sheets(1340, 3, 4, 1.0, .75, .02, .014, 1.2, .26, .0008)
    if pick(N=0, H=1, S=0):                                                     # a hundred years without a new leaf: patches down to the red-brown lacquer, black runs from the rings
        h, c, ro, me = q; a = fbm(1391, 2, 40, 1.35); b = fbm(1392, 30, 500, .8); a = a / a.std() + b / b.std() * .35; k = sstep(.55, .75, a); rim = sstep(.15, .55, a) * (1 - k); dr = np.clip(drips(1393) * 1.3 + u01(fbm(1394, 4, 200, 1.1, (1, 12)), .35, 1.1) * .8, 0, 1); red = ramp(.5 + b / b.std() * .2, [(0, '#17100c'), (.5, '#30190f'), (1, '#4a2d1e')]); c = mix(c, c * .55, rim); c = mix(c, red, k); c = mix(c, hexc('#0f0e0c'), dr * .80); return h - k * .0012, c, np.clip(ro + k * .35 + dr * .3, 0, 1), np.clip(me * (1 - k) * (1 - dr * .8), 0, 1)
    return q
@mk('goldemboss', .5, 1.)
def goldemboss():
    """gold sheet beaten from behind: dense scrolls and leaves, darker gold in the ground"""
    k = kanok_tile(1311, 3); n, f = fbm(1312, 2, 40, 1.2), fbm(1313, 80, 800, .7); q = np.clip(k, 0, 1.2); h = q * .0085 + f * .00008; lo = 1 - sstep(.02, .30, q); c, v, d = goldbase(.56 + q * .30 + n * .10 - lo * .30, 1314); c = pick(N=flat('#ecc96c') * (.80 + .22 * q + n * .04)[..., None], H=c, S=c); d = d * pick(N=0, H=1, S=1); c = mix(c, c * np.array([.80, .64, .42]) * pick(N=1, H=.7, S=1), lo * .70); return h, c, np.clip(.30 + lo * .2 + f * .03 + v * .35 + d * .2 + pick(N=0, H=.14, S=0), .1, 1), np.clip(.95 - v - lo * .15, 0, 1)
_V = {}
def vine(seed, rows=4, waves=2, fill=0):
    """running vine of Lanna carving (khruea thao), tiling: a wavy stem in every row, in each hollow a branch that curls round an open lotus, long flame leaves on the outside, small ones in the gaps. 0..1 relief"""
    key = (seed, rows, waves, fill, C.R)
    if key in _V: return _V[key]
    R = C.R; H = np.zeros((R, R), np.float32); g = RNG(seed); rh = 1. / rows; pi = math.pi
    def put(bb, fn):
        x0, y0, x1, y1 = [int(math.floor(q * R)) for q in bb]; ix, iy = np.arange(x0, x1 + 2), np.arange(y0, y1 + 2); X, Y = np.meshgrid((ix + .5) / R, (iy + .5) / R); v = fn(X, Y).astype(np.float32); np.maximum.at(H, np.ix_(iy % R, ix % R), v)
    def lf(x, y, d, L, w, c, k=1.): put((x - L * 1.1, y - L * 1.1, x + L * 1.1, y + L * 1.1), lambda X, Y: leaf_sdf(X, Y, x, y, d, L, w, c) * k)
    def dot(x, y, r, k): put((x - r, y - r, x + r, y + r), lambda X, Y: np.sqrt(np.clip(1 - ((X - x) ** 2 + (Y - y) ** 2) / r ** 2, 0, 1)) * k)
    def stem(px, py, w, k):
        for a in range(len(px)): dot(px[a], py[a], w[a], k)
    for j in range(rows):
        ph = (j % 2) * .5 / waves + g.random() * .06; y0 = (j + .5) * rh; A = rh * .30; x = np.linspace(0, 1, 260, endpoint=False); y = y0 + A * np.sin(2 * pi * waves * (x + ph)); stem(x, y, np.full(260, rh * .040), .72); dy = A * 2 * pi * waves * np.cos(2 * pi * waves * (x + ph)); an = np.arctan2(dy, 1.)
        for i in range(0, 260, 13):                                             # leaves along the main stem, alternately left and right
            s = 1 if (i // 13) % 2 else -1; lf(x[i], y[i], an[i] + s * (.75 + .25 * g.random()), rh * (.34 + .10 * g.random()), .16, -s * .7, .92)
        for w_ in range(waves * 2):                                             # branch and flower in every hollow
            s = 1 if w_ % 2 == 0 else -1; cx = (w_ * .5 + .25) / waves - ph; cy = y0 - s * rh * .16; r0 = rh * .36; tt = np.linspace(0, 1, 60); th = s * pi / 2 + (-1 if g.random() < .5 else 1) * tt * 2 * pi * .92; hd = np.sign(th[-1] - th[0]); rr = r0 * (1 - .42 * tt); px, py = cx + rr * np.cos(th), cy + rr * np.sin(th); stem(px, py, rh * (.036 - .012 * tt), .78)
            for i in range(4, 58, 7): d = math.atan2(py[i + 1] - py[i], px[i + 1] - px[i]); lf(px[i], py[i], d - hd * .85, rh * (.30 - .12 * tt[i]), .20, hd * .85); lf(px[i], py[i], d + hd * 1.0, rh * .15, .24, -hd * .6, .85)
            q = g.random() * 6
            for k in range(10): lf(cx, cy, q + k * pi / 5, rh * .215, .26, 0, .88)
            for k in range(8): lf(cx, cy, q + .3 + k * pi / 4, rh * .125, .30, 0, 1.)
            dot(cx, cy, rh * .040, 1.1)
    for L in (.42, .34, .28, .24, .20, .17, .15, .13)[fill:]:                          # fill what is still empty, from large leaves to small ones
        E = blur((H > .05).astype(np.float32), .013)
        for _ in range(int(26 * rows * waves / 8)):
            p = g.integers(0, R, (60, 2)); i = E[p[:, 0], p[:, 1]].argmin()
            if E[p[i, 0], p[i, 1]] > .10: continue
            y, x = (p[i] + .5) / R; d = g.random() * 6.3; q = rh * L; lf(x - math.cos(d) * q * .5, y - math.sin(d) * q * .5, d, q, .27, g.choice([-1, 1]) * .8, .80); lf(x - math.cos(d) * q * .4, y - math.sin(d) * q * .4, d + 1.0, q * .6, .27, .6, .74); lo, hi = np.maximum(p[i] - int(q * R * .5), 0), p[i] + int(q * R * .5); E[lo[0]:hi[0], lo[1]:hi[1]] = 1
    _V[key] = H; return H
def chips(seed, n, cols, share):
    """mosaic of broken mirror glass: colour, joint, tone of every chip"""
    w = fbm(seed, 3, 20) * .012; f1, f2, i, *_ = voro(n, n, seed + 1, .85, (w, w[::-1])); g = RNG(seed + 2).random((n * n, 3)); k = np.searchsorted(np.cumsum(share), g[:, 0] * .9999); c = np.stack([hexc(q) for q in cols])[k]; return c[i] * (.72 + .5 * g[:, 1][i])[..., None], 1 - sstep(.05, .16, f2 - f1), g[:, 2][i]
@mk('goldcarve', 1.6, 1.)
def goldcarve():
    """gilded carved vines over a mosaic ground of small green glass (gable boards of Doi Suthep)"""
    k = vine(1321); n, f = fbm(1322, 2, 40, 1.2), fbm(1323, 60, 700, .8); g = sstep(.06, .16, k); q = np.clip(k, 0, 1.2); c, v, d = goldbase(.50 + q * .34 + n * .10, 1324); mc, jt, tn = chips(1325, 60, ('#1c5a34', '#2f7d4a', '#0f3a26', '#7fae8a'), (.40, .30, .22, .08)); ground = mc * (1 - .7 * jt)[..., None] * pick(N=.55, H=.35, S=1.) * (.35 + .65 * (1 - sstep(.0, .05, blur(k, .006))))[..., None]; c = mix(ground, c, g); return q * .026 + f * .0001, c, np.where(g > .5, .30 + v * .4 + d * .2, .16 + tn * .1) + pick(N=0, H=.15, S=0), np.where(g > .5, .96 - v * .8, .45)
def oldrelief(k, seed, n_=30, jw=.9):
    """carving that was gilded a lifetime ago: grey-brown wood, dull gold left on the raised edges, over broken mirror glass in silver white, sky blue, straw yellow and sea green"""
    n, f = fbm(seed, 2, 40, 1.2), fbm(seed + 1, 60, 700, .8); g = sstep(.05, .13, k); q = np.clip(k, 0, 1.2); hi = np.clip(k - blur(k, .012), 0, 1); au = sstep(.05, .22, hi) * sstep(-.35, .25, n) * pick(N=.75, H=.25, S=1.)
    c = ramp(.12 + q * .62 + n * .16 + f * .06, pick(N=[(0, '#4c4334'), (.4, '#857a60'), (.75, '#a89c7c'), (1, '#beb394')], H=[(0, '#23211a'), (.5, '#4d483a'), (1, '#77705c')], S=[(0, '#c98a3c'), (1, '#ffe08a')])); c = mix(c, pick(N='#b59a55', H='#6b5c36', S='#ffd766'), au * .8); c = c * (1 - .5 * np.clip(blur(k, .006) - k, 0, 1) * 2)[..., None]
    mc, jt, tn = chips(seed + 2, n_, ('#e6e8e0', '#b4cbe0', '#dccf8c', '#86b8ac', '#5f84b8', '#c9ccb8'), (.30, .20, .24, .12, .04, .10)); ck = 1 - sstep(.0, .05, np.abs(fbm(seed + 7, 20, 90, 1.0))); sh = 1 - .36 * sstep(.0, .16, blur(k, .010)); ground = mc * (1 - .50 * np.clip(jt * jw + ck * .35, 0, 1))[..., None] * pick(N=.98, H=.45, S=1.1) * sh[..., None]
    c = mix(ground, c, g); return q * .030 + (tn - .5) * .0010 * (1 - g) - jt * .001 * (1 - g) + f * .0001, c, np.where(g > .5, .74 - au * .20, .34 + tn * .22 + jt * .4) + pick(N=0, H=.15, S=0), np.where(g > .5, au * .7, .45 * (1 - jt)) * pick(N=1., H=.6, S=1.)
def panelvine(seed):
    """symmetric composition for a framed gable panel: a lotus in the middle, from its foot large scrolls that branch and curl to both sides, each with flame leaves and ending in a flower or a hooked leaf. Mirrored at the middle line; tiles"""
    key = ('panel', seed, C.R)
    if key in _V: return _V[key]
    R = C.R; H = np.zeros((R, R), np.float32); g = RNG(seed); pi = math.pi
    def put(bb, fn):
        x0, y0, x1, y1 = [int(math.floor(q * R)) for q in bb]; ix, iy = np.arange(x0, x1 + 2), np.arange(y0, y1 + 2); X, Y = np.meshgrid((ix + .5) / R, (iy + .5) / R); v = fn(X, Y).astype(np.float32); np.maximum.at(H, np.ix_(iy % R, ix % R), v)
    def lf(x, y, d, L, w, c, k=1.): put((x - L * 1.15, y - L * 1.15, x + L * 1.15, y + L * 1.15), lambda X, Y: leaf_sdf(X, Y, x, y, d, L, w, c) * k)
    def stem(px, py, w, k):
        for a in range(len(px)): r = w[a]; put((px[a] - r, py[a] - r, px[a] + r, py[a] + r), lambda X, Y: np.sqrt(np.clip(1 - ((X - px[a]) ** 2 + (Y - py[a]) ** 2) / r ** 2, 0, 1)) * k)
    def flower(x, y, r, up=pi / 2, n=9):
        for L, w, k, o in ((1., .24, .86, 0.), (.74, .28, .94, .5), (.46, .34, 1.02, 0.)):
            for i in range(n): a = up + (i - (n - 1) / 2 + o) * (1.28 * pi / n); lf(x, y, a, r * L, w, 0, k)
        lf(x, y, up + pi, r * .55, .30, 0, .9)
    def curl(x, y, r, a0, hand, turns, w, end):
        """spiral from the outside inwards, leaves on its outer side"""
        n = 90; s = np.linspace(0, 1, n); th = a0 + hand * s * 2 * pi * turns; rr = r * (1 - .80 * s ** .9); px, py = x + rr * np.cos(th), y + rr * np.sin(th); stem(px, py, w * (1 - .55 * s), .80)
        for j, i in enumerate(range(3, n - 8, 11)): d = math.atan2(py[i + 1] - py[i], px[i + 1] - px[i]); L = r * (.86 - .42 * s[i]); lf(px[i], py[i], d - hand * .62, L, .235, hand * .95, .96); lf(px[i], py[i], d - hand * .25, L * .62, .22, hand * .7, .86); lf(px[i], py[i], d + hand * .7, L * .34, .28, -hand * .6, .80)
        if end == 'f': flower(px[-1], py[-1], r * .50, math.atan2(py[-1] - y, px[-1] - x) + .4, 8)
        else: lf(px[-1], py[-1], math.atan2(py[-1] - py[-4], px[-1] - px[-4]), r * .62, .30, hand * 1.2, 1.)
    def arc(p0, p1, bow, w): t = np.linspace(0, 1, 60); d = np.array(p1) - p0; m = np.array([-d[1], d[0]]) * bow; P = np.array(p0)[None] + t[:, None] * d + (np.sin(pi * t))[:, None] * m; stem(P[:, 0], P[:, 1], np.full(60, w), .78)
    arc((.5, .10), (.315, .205), .25, .010); arc((.5, .10), (.40, .50), -.30, .010); arc((.36, .46), (.20, .62), .25, .009); arc((.22, .30), (.06, .44), -.3, .008)
    curl(.300, .270, .115, -1.2, -1, 1.15, .012, 'f'); curl(.110, .200, .105, .3, 1, 1.1, .011, 'l'); curl(.300, .610, .130, -2.2, 1, 1.15, .012, 'f'); curl(.095, .500, .112, -.4, -1, 1.1, .011, 'l'); curl(.120, .810, .118, -1.0, 1, 1.15, .011, 'f'); curl(.365, .860, .105, 3.4, -1, 1.1, .010, 'l'); curl(.470, .700, .055, -1.6, 1, .9, .008, 'l')
    H = np.maximum(H, H[:, ::-1])
    for L in (.085, .070, .055):
        E = blur((H > .05).astype(np.float32), .010)
        for _ in range(26):
            p = np.c_[g.integers(0, R, 80), g.integers(0, R // 2, 80)]; i = E[p[:, 0], p[:, 1]].argmin()
            if E[p[i, 0], p[i, 1]] > .04: continue
            y, x = (p[i] + .5) / R; d = g.random() * 6.3; s = g.choice([-1, 1]); lf(x - math.cos(d) * L * .5, y - math.sin(d) * L * .5, d, L, .24, s * .95, .84); lf(x - math.cos(d) * L * .4, y - math.sin(d) * L * .4, d + .9, L * .6, .25, -s * .6, .76); q = int(L * R * .8); lo, hi = np.maximum(p[i] - q, 0), p[i] + q; E[lo[0]:hi[0], lo[1]:hi[1]] = 1
    H = np.maximum(H, H[:, ::-1]); flower_y = .42
    for x, y, r in ((.5, .40, .125), (.5, .985, .085)): flower(x, y, r, pi / 2, 11)
    for s in (-1, 1):
        for a, L in ((.55, .15), (.95, .12), (.2, .13)): lf(.5, .33, -pi / 2 + s * (pi / 2 + a), L, .24, s * .9, .92)
    _V[key] = H; return H
@mk('gablepanel', 3., 1.)
def gablepanel():
    """gable panels of Wat Suan Dok: scrolls 40 to 70 cm wide, leaves 20 to 40 cm, symmetric about a lotus"""
    return oldrelief(panelvine(1401), 1402, 30)
@mk('vineglass', 2.6, 1.)
def vineglass():
    """the same work in long bands: hanging boards and friezes"""
    return oldrelief(vine(1351, fill=6), 1355, 28)
@mk('gableband', .56, 1.)
def gableband():
    """border between two panels: carved lozenges and small oval glasses in turn between lines of beads, all in one flat plane. v runs across the band"""
    U, W = uv(); x = (U * 2) % 1 - .5; q = (np.floor(U * 2) % 2); y = W - .5; loz = np.clip(1 - (np.abs(x) / .40 + np.abs(y) / .27), 0, 1); a = np.arctan2(y, x * .9); fl = np.clip(1 - np.hypot(x / .30, y / .23) / (1 + .20 * np.cos(8 * a)), 0, 1); h1 = np.maximum(sstep(0, .25, loz) * .55, sstep(0, .5, fl) * .95); ov = np.hypot(x / .36, y / .22); h2 = (1 - sstep(.10, .20, np.abs(ov - 1.05))) * .7; k = np.where(q > .5, h1, h2)
    bd = np.hypot(((U * 24) % 1 - .5) / .42, (np.abs(y) - .385) / .048); k = np.maximum(k, np.sqrt(np.clip(1 - bd ** 2, 0, 1)) * .8); k = np.maximum(k, (1 - sstep(.012, .026, np.abs(np.abs(y) - .465))) * .8); h, c, r, m = oldrelief(k * 1.05, 1421, 9, .5); return h * .5, c, r, m
@mk('paleflower', .64, 1.)
def paleflower():
    """pilasters of the gable: small four-leaved flowers in a net of lozenges, worn to the colour of the wall"""
    U, W = uv(); n = 4; a_, b_ = (U + W) * n, (U - W) * n; x, y = a_ % 1 - .5, b_ % 1 - .5; e = np.minimum(.5 - np.abs(x), .5 - np.abs(y)); net = 1 - sstep(.05, .10, e); r = np.hypot(x, y); an = np.arctan2(y, x); f = np.clip(1 - r / (.34 * (.72 + .28 * np.cos(4 * an))), 0, 1); k = np.maximum(net * .45, sstep(0, .5, f) * .9); k = np.maximum(k, (1 - sstep(.05, .09, r)) * 1.05); return oldrelief(k, 1431, 12, .5)
def silverbase(t, seed, lo=0., tone=0., deep=.17):
    """aluminium and silver plate under years of weather: light matt silver grey, dark only at the bottom of the recesses. t only counts for the abandoned version, where the patina is black"""
    v = u01(fbm(seed, 3, 60, 1.1), .05, .7); d = drips(seed + 1); n = fbm(seed + 2, 1, 5, 1.6); s = flat('#b7b8b7') * (1.03 + n * .03 + tone - deep * np.clip(lo, 0, 1))[..., None]; h = ramp(t, [(0, '#1b1d1e'), (.35, '#585c5e'), (.7, '#8f9496'), (1, '#c9cdce')]); l = ramp(t, [(0, '#7d78b8'), (.5, '#c6cbe6'), (1, '#f4f4ff')]); c = pick(N=s, H=h, S=l); return mix(c, c * .45, np.clip(d * pick(N=0, H=.8, S=0) + v * pick(N=0, H=.4, S=0), 0, 1)), v * pick(N=.15, H=1, S=1), d * pick(N=0, H=1, S=1)
@mk('silvervine', 1.2, 1.)
def silvervine():
    """silver plate of Wua Lai, beaten from behind into vines and lotus flowers; only the relief shows the pattern"""
    k = vine(1361); n, f = fbm(1362, 2, 40, 1.2), fbm(1363, 80, 800, .7); q = np.clip(k, 0, 1.2); lo = 1 - sstep(.03, .32, q); q2 = sstep(0, .5, q) * .55 + q * .45; hm = np.abs(fft_noise(1365, 60, 200, .3)); c, v, d = silverbase(.30 + q * .62 + n * .10 - lo * .16, 1364, np.clip(lo * .45 + np.clip((blur(q2, .010) - q2) * 1.8, 0, 1) * lo, 0, 1), 0., .55); return q2 * .024 + n * .0012 + hm * lo * .0010 + f * .00010, c, np.clip(.35 + lo * .13 + n * .05 + f * .03 + v * .1 + d * .1 + pick(N=0, H=.12, S=0) + pick(N=.14, H=0, S=0), .1, 1), pick(N=.50, H=.38, S=1.)
@mk('silverscale', .6, 1.)
def silverscale():
    """silver plate with rows of overlapping scales (waves on the base, chests of the swans)"""
    U, W = uv(); n_ = 6; h = np.zeros(U.shape, np.float32); e = h.copy()
    for r in range(-1, n_ + 1):
        x = (U * n_ + (r % 2) * .5) % 1 - .5; y = W * n_ - r; d = np.hypot(x, np.maximum(y - .35, 0) * 1.05); k = (d < .52) & (y > -.4) & (y < 1.); h = np.where(k, .35 + .65 * np.clip(y, 0, 1), h); e = np.where(k, 1 - sstep(.36, .50, d) + .55 * np.exp(-((d - .30) / .035) ** 2), e)
    n = fbm(1372, 2, 40, 1.2); lo = 1 - np.clip(e, 0, 1); c, v, d = silverbase(.22 + .62 * np.clip(e, 0, 1.2) + n * .12, 1374, lo, 0., .26); return h * .011 + np.clip(e, 0, 1.2) * .005 + n * .0006, c, np.clip(.36 + lo * .12 + n * .05 + v * .1, .1, 1) + pick(N=.14, H=.12, S=0), pick(N=.50, H=.38, S=1.)
@mk('tinplate', 1.5, 1.)
def tinplate():
    """plain aluminium sheets, hand-beaten: soft dents, narrow folded seams, every sheet a trace lighter or darker"""
    U, W = uv(); y = W * 2; r = np.floor(y); x = U * 2 + (r % 2) * .5; i = (np.floor(x) % 2 + r * 2).astype(int); g = RNG(1385).random((4, 4)); e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) * .75; seam = 1 - sstep(.001, .005, e); n, m, f = fbm(1381, 2, 14, 1.5), fbm(1382, 10, 60, 1.2), fft_noise(1383, 30, 800, .7, (1, 8)); hm = fft_noise(1386, 22, 60, .4); c, v, d = silverbase(.72 + n * .20 + m * .05 + f * .04, 1384, seam, (g[i, 0] - .5) * .07, .32); return ((x % 1 - .5) * (g[i, 1] - .5) + (y % 1 - .5) * (g[i, 2] - .5)) * .008 + n * .0016 + hm * .0009 + f * .00004 - seam * .0008, c, np.clip(.38 + (g[i, 3] - .5) * .08 + n * .05 + f * .03 + v * .12 + pick(N=0, H=.2, S=0) + pick(N=.14, H=0, S=0), .1, 1), pick(N=.50, H=.38, S=1.)
@mk('aquatile', 1., 1.)
def aquatile():
    """turquoise glazed floor tiles round the silver hall, 10 x 5 cm in running bond, pale joints"""
    U, W = uv(); y = W * 20; r = np.floor(y); x = U * 10 + (r % 2) * .5; i = ((np.floor(x) % 10) + r * 10).astype(int); g = RNG(1391).random((200, 3)); e = np.minimum(np.minimum(x % 1, 1 - x % 1) * .10, np.minimum(y % 1, 1 - y % 1) * .05); j = 1 - sstep(.0018, .0034, e); n = fbm(1392, 3, 60, 1.1); c = ramp(g[i, 0], pick(N=[(0, '#1f7f78'), (.5, '#33a296'), (1, '#62bcae')], H=[(0, '#1f3f3c'), (1, '#44635d')], S=[(0, '#17a398'), (1, '#7fe0d0')])) * (1 + n * .08)[..., None]; c = mix(c, pick(N='#a9aca2', H='#3a3b35', S='#fff0e0'), j); return -j * .0015 + (g[i, 1] - .5) * .0006 + sstep(0, .008, e) * .0010, c, np.clip(.16 + g[i, 2] * .10 + j * .6 + pick(N=0, H=.35, S=0), 0, 1), 0.
@mk('parasollace', 1., 1., mask=True)
def parasollace():
    """hem of a pierced gold parasol, one lobe wide and tiling sideways; v from the top rim (0) to the tip of the lobe (1)"""
    U, W = uv(); k = kanok_tile(1331, 3); x = np.abs(U - .5) * 2; hem = 1. - .30 * np.clip(x, 0, 1) ** 1.7 - .05 * np.clip(1 - np.abs(x - .55) / .3, 0, 1); d = hem - W; a = (k > .10) | (d < .035) | (W < .05) | (np.abs(W - .115) < .012); ed = (np.abs(d - .10) < .010); a = (a | ed) & (d > 0); body = np.clip(k, 0, 1) + (d < .035) * .7 + (W < .05) * .8; c, v, _ = goldbase(.44 + body * .32, 1332); return body * .004, c, np.clip(.32 + v * .4 + pick(N=0, H=.15, S=0), 0, 1), np.full_like(body, .92), a.astype(np.float32)
def _white(t, seed):
    c = ramp(t, pick(N=[(0, '#c9c5b8'), (.5, '#dfdcd2'), (1, '#eae7df')], H=[(0, '#6f6d60'), (.5, '#98958a'), (1, '#bdb9ab')], S=[(0, '#e8ddd0'), (1, '#fff8ee')])); d = drips(seed) * pick(N=.10, H=.8, S=0); v = u01(fbm(seed + 1, 2, 40, 1.2), .15, .9) * pick(N=.10, H=.65, S=0); return mix(mix(c, pick(N='#8c8b7c', H='#3e4438', S='#d0c4b4'), v), pick(N='#77776c', H='#262a24', S='#c0b4a8'), d), v, d
@mk('stuccoscroll', .7, 1.)
def stuccoscroll():
    """white lime stucco modelled in leaf scrolls, limewashed many times so that the edges are soft"""
    k = kanok_tile(1341, 3); k = blur(np.clip(k, 0, 1.1), .003); n, f = fbm(1342, 3, 60, 1.3), fbm(1343, 80, 700, .8); lo = 1 - sstep(.03, .30, k); c, v, d = _white(.55 + k * .25 + n * .1 - lo * .35, 1344); c = mix(c, c * pick(N=np.array([.76, .73, .67]), H=.6, S=.9), lo * .9); return k * .016 + f * .00015, c, np.clip(.72 + f * .04 + v * .1, 0, 1), np.zeros_like(k)
@mk('stuccoflower', .9, 1.)
def stuccoflower():
    """white stucco pillar faces: rows of single flowers and buds between lines of beads"""
    U, W = uv(); x, y = U * 3, W * 5; q = np.floor(x) % 2; fy = (y + q * .5) % 1 - .5; fx = (x % 1 - .5); a = np.arctan2(fy * .6, fx * 1.); r = np.hypot(fx * 1.05, fy * .62); m = .17 * (1 + .22 * np.cos(8 * a)); h = sstep(m + .015, m - .05, r) * .7 + sstep(.05, .02, r) * .6; b = np.abs(((x + .5) % 1) - .5); bead = sstep(.035, .02, np.hypot(b, ((y * 5) % 1 - .5) * .12)) * .5; k = blur(np.maximum(h, bead), .002); n, f = fbm(1352, 3, 60, 1.3), fbm(1353, 80, 700, .8); c, v, d = _white(.62 + k * .2 + n * .1, 1354); ed = np.clip(blur(k, .007) - k, 0, 1); c = mix(c, c * pick(N=np.array([.68, .65, .59]), H=.6, S=.8), np.clip(ed * 3.4, 0, 1)); return k * .012 + f * .00015, c, np.clip(.72 + f * .04 + v * .1, 0, 1), np.zeros_like(k)
@mk('limeold', 2.4, 1.)
def limeold():
    """old limewash of the open-air chedis: many cream coats, rounded and uneven, a few shallow flakes; grey rain film that thickens in soft vertical streaks, nowhere a hard edge"""
    n, m, f = fbm(1361, 1, 9, 1.4), fbm(1362, 5, 70, 1.25), fbm(1363, 100, 900, .7); rg = fbm(1364, 1, 6, 1.4); fl = sstep(.42, .60, n * .55 + m * .75) * pick(N=.55, H=1., S=.1); st1 = fbm(1367, 3, 120, 1.2, (1, 10)); st2 = fbm(1368, 8, 260, 1.0, (1, 16)); s = np.clip(u01(st1 * .8 + st2 * .35 + rg * .45, -.05, 1.15), 0, 1); s = s * s * (3 - 2 * s); sp = u01(fbm(1366, 14, 260, 1.1) * .6 + rg * .6, .15, 1.2)
    c = ramp(.55 + n * .22 + m * .10 + f * .05, pick(N=[(0, '#c9c2b3'), (.5, '#ddd8cb'), (1, '#e9e6dc')], H=[(0, '#6f6d60'), (1, '#b3afa1')], S=[(0, '#e8ddd0'), (1, '#fff8ee')])); c = mix(c, pick(N='#aaa396', H='#3a392f', S='#d8ccc0'), fl * .55); c = mix(c, pick(N='#77756d', H='#1f221c', S='#b0a498'), np.clip(s * pick(N=.44, H=.95, S=0) + sp * pick(N=.16, H=.5, S=0), 0, .9)); return -fl * .0022 + m * .0012 + f * .0002, c, np.clip(.84 + f * .05, 0, 1), np.zeros_like(n)
def coats(seed, fl0, wet):
    """lime wash on the small tombs of Suan Dok: a dozen coats, brushed on thick and uneven, matt and warm white. fl0: from which noise value the coats break away in flakes and show the old grey-black plaster with brown earth on it"""
    n, m, f = fbm(seed, 1, 8, 1.5), fbm(seed + 1, 6, 60, 1.35), fbm(seed + 2, 90, 900, .6); lay = fbm(seed + 3, 3, 26, 1.7); lay = lay / lay.std(); br = fft_noise(seed + 4, 14, 260, .9, (5, 1)); a = fbm(seed + 5, 3, 30, 1.25); b = fbm(seed + 6, 24, 420, .85); q = a / a.std() * .75 + b / b.std() * .42 + n / n.std() * .35; k = sstep(fl0, fl0 + .07, q); old = sstep(fl0 - .9, fl0 - .2, q) * (1 - k); rim = np.clip(sstep(fl0 - .10, fl0, q) - k, 0, 1); st_ = drips(seed + 7)
    c = ramp(.52 + n * .16 + m * .14 + np.floor(lay * 1.6) * .05 + br * .03, pick(N=[(0, '#cfc2b8'), (.5, '#e5dad1'), (1, '#f1e9e1')], H=[(0, '#5e594f'), (.5, '#7d776a'), (1, '#969081')], S=[(0, '#ffe6da'), (.5, '#fff6ea'), (1, '#fffdf6')])); c = mix(c, pick(N='#a89f95', H='#35362e', S='#e8dccf'), np.clip(old * pick(N=.22, H=.6, S=0) + st_ * pick(N=wet, H=.8, S=0) + rim * pick(N=.30, H=.5, S=0), 0, .9))
    g = fbm(seed + 8, 4, 60, 1.1); e = fbm(seed + 9, 2, 16, 1.3); d = ramp(.5 + g / g.std() * .24 + f * .1, pick(N=[(0, '#2b2927'), (.45, '#57524d'), (.8, '#7d766d'), (1, '#958c80')], H=[(0, '#171815'), (1, '#454539')], S=[(0, '#c8b8b0'), (1, '#e0d0c8')])); d = mix(d, pick(N='#8a6a4e', H='#4b3a2a', S='#d8b89a'), sstep(.6, 1.4, e / e.std()) * .6); c = mix(c, d, k)
    return (1 - k) * .0022 + lay * .0006 + m * .0010 + br * .0003 + f * .00012, c, np.clip(.88 + k * .05 + f * .03, 0, 1), 0.
@mk('kuwash', 2.4, 1.)
def kuwash(): return coats(2051, 2.55, .05)
@mk('kuflake', 2.4, 1.)
def kuflake(): return coats(2071, .42, .16)
def limebase(seed):
    """old lime of a chedi, nearly white, with a faint warm grey film, low in contrast. Returns colour, height, grain"""
    n, m, f, e = (x / x.std() for x in (fbm(seed, 2, 14, 1.5), fbm(seed + 1, 9, 100, 1.25), fbm(seed + 2, 150, 1000, .6), fbm(seed + 3, 14, 200, 1.15, (1, 6)))); film = np.clip(.42 + n * .20 + m * .12 + e * .10, 0, 1); pit = sstep(2.1, 2.7, m + f * .4)
    c = mix(ramp(.5 + n * .10 + m * .08 + f * .04, pick(N=[(0, '#dfdcd5'), (.5, '#e9e7e1'), (1, '#f1efeb')], H=[(0, '#7d796c'), (.5, '#8f8b7d'), (1, '#a19d8f')], S=[(0, '#e8ddd0'), (1, '#fff8ee')])), pick(N='#bbb8b1', H='#5f5d51', S='#e0d4c8'), film * pick(N=.32, H=.62, S=.1)); c = mix(c, pick(N='#8d8577', H='#3f3c33', S='#d8ccc0'), pit * pick(N=.45, H=.6, S=.1)); return c, m * .0008 + n * .0006 + f * .0002 - pit * .0008, f
def limerun(seed, lmax, cov, soft_=False):
    """wall below a ledge: this picture is hung on the ledge, not tiled over the wall. Its line W = .015 lies on the lip; there the dirt is a dark line, from it thin runs of 5 cm to lmax (m) go down and fade through many greys; the rest of the 4 m is clean lime. cov: how much of the lip runs. soft_: for the upper storeys, where the runs are a soft grey and only the lip itself is dark"""
    U, W = uv(); d_ = (W - .015) * 4.; c, h, f = limebase(seed); R = U.shape[0]; wob = fbm(seed + 11, 3, 40, 1.2) * .0035; ix = ((U + wob) * R).astype(int) % R
    def line(s, lo, hi, sl): a = fbm(s, lo, hi, sl)[0]; return ((a - a.mean()) / a.std())[ix]
    big, mid_, thin, hair = line(seed + 12, 2, 10, 1.1), line(seed + 13, 14, 110, .8), line(seed + 14, 70, 330, .5), line(seed + 15, 30, 200, .6); up = np.clip(d_, 0, 9)
    q1 = np.clip(cov + big * .30 + mid_ * .20, 0, 1); L1 = .05 + (lmax - .05) * q1 ** 1.7; a1 = np.clip(1 - up / L1, 0, 1) ** 1.15 * np.clip(.30 + q1 * .85, 0, 1); q2 = np.clip(cov - .24 + big * .24 + thin * .28, 0, 1); L2 = .06 + lmax * 1.15 * q2; a2 = np.clip(1 - up / L2, 0, 1) ** .8 * sstep(.02, .45, q2) * .72; a0 = np.exp(-up / (.030 + .012 * np.clip(big, -1.6, 2) + .008 * np.clip(hair, -1, 2)).clip(.008)) * np.clip(.74 + big * .16 + mid_ * .10, .25, 1); soft = np.exp(-up / (lmax * .65)) * np.clip(cov * .60 + big * .18, 0, .6)
    k = 1 - (1 - a0) * (1 - a1) * (1 - a2) * (1 - soft); g = fbm(seed + 16, 20, 260, .9, (1, 5)); k = np.clip(k * (.90 + g / g.std() * .10) + f * .012, 0, 1); k = np.where(d_ < 0, .97, k)
    dk = ramp(k, pick(N=[(0, '#dad7d0'), (.35, '#b3b0a9'), (.70, '#807e78'), (.92, '#55544f'), (1, '#3d3c39')] if soft_ else [(0, '#dad7d0'), (.25, '#b6b2a9'), (.50, '#837e75'), (.75, '#4a463f'), (1, '#24221e')], H=[(0, '#7f7b6e'), (.3, '#5d5a4f'), (.6, '#36362d'), (1, '#161712')], S=[(0, '#f4eadf'), (1, '#d8ccc0')])); c = mix(c, dk, sstep(.02, .22, k)); return h + k * .0007, c, np.clip(.87 + k * .06 + f * .02, 0, 1), 0.
def limesoft(seed, stops):
    """lime on ledges and undersides: soft clouds of grey that pass into each other over some centimetres"""
    n, m, f = (x / x.std() for x in (fbm(seed, 3, 26, 1.5), fbm(seed + 1, 20, 160, 1.4), fbm(seed + 2, 150, 1000, .6))); return m * .0010 + n * .0006 + f * .0002, ramp(.48 + n * .13 + m * .07 + f * .03, stops), np.clip(.90 + f * .02, 0, 1), 0.
@mk('lichenlime', 4., 1.)
def lichenlime(): return limerun(2101, pick(N=.40, H=.75, S=.2), pick(N=.40, H=.55, S=.2))
@mk('lichenthin', 4., 1.)
def lichenthin(): return limerun(2131, pick(N=.55, H=1.0, S=.2), pick(N=.46, H=.70, S=.2), True)
def dirtfilm(lo, hi, amt, off=0.):
    """soft grey-black film on lime. All its materials take the same field, only the share that is covered differs, so a light and a dirty face meet without an edge. Returns how thick it lies, 0 to 1"""
    n, m, s, f = (x / x.std() for x in (fbm(2161, 7, 34, 1.3, (1, 1.7)), fbm(2162, 24, 130, 1.2, (1, 1.5)), fbm(2163, 30, 260, 1.0, (1, 7)), fbm(2164, 150, 1000, .6))); F = n * .86 + m * .38 + s * .24; return np.clip(off + amt * sstep(lo, hi, F) * (1 + m * .06) + f * .012, 0, 1)
def filmed(c, h, k):
    dk = ramp(k, pick(N=[(0, '#d9d6cf'), (.35, '#b2afa8'), (.70, '#807e78'), (1, '#55544f')], H=[(0, '#7a766a'), (.30, '#56544a'), (.60, '#37372f'), (1, '#1c1d18')], S=[(0, '#f0e6da'), (1, '#d8ccc0')])); return h + k * .0008, mix(c, dk, sstep(0, .25, k)), np.clip(.87 + k * .06, 0, 1), 0.
@mk('limefilm', 4., 1.)
def limefilm(): c, h, f = limebase(2160); return filmed(c, h, dirtfilm(pick(N=-.9, H=-.2, S=-.2), pick(N=3.4, H=2.2, S=2.2), pick(N=.55, H=.95, S=.2)))
@mk('limegrime', 4., 1.)
def limegrime(): c, h, f = limebase(2160); return filmed(c, h, dirtfilm(pick(N=-1.7, H=-1.7, S=-1.7), pick(N=2.9, H=1.3, S=1.3), pick(N=.95, H=.86, S=.3), pick(N=.05, H=.22, S=.05)))
@mk('limewall', 4., 1.)
def limewall():
    """wall between the columns: the same runs below the cornice as lichenthin, and the film of the colonnade over the rest"""
    h, c, r_, _ = limerun(2131, pick(N=.55, H=1.0, S=.2), pick(N=.46, H=.70, S=.2), True); a, b, k, e = filmed(c, h, dirtfilm(pick(N=-1.0, H=-1.0, S=-1.0), pick(N=3.2, H=1.7, S=1.7), pick(N=.62, H=.95, S=.2))); return a, pick(N=np.minimum(b, c), H=b, S=b), k, e
@mk('limeroof', 4., 1.)
def limeroof(): return limesoft(2191, pick(N=[(0, '#2b2722'), (.42, '#4a443b'), (.75, '#6d6659'), (1, '#a29a8b')], H=[(0, '#171712'), (.5, '#2d2e25'), (1, '#515342')], S=[(0, '#d0c2b6'), (1, '#e6dace')]))
@mk('lichenhalf', 4., 1.)
def lichenhalf(): return limesoft(2171, pick(N=[(0, '#6b6963'), (.45, '#a19e96'), (1, '#d9d6cf')], H=[(0, '#23231d'), (.5, '#45443a'), (1, '#6d6a5d')], S=[(0, '#d8ccc0'), (1, '#f0e6da')]))
@mk('lichenblack', 4., 1.)
def lichenblack(): return limesoft(2181, pick(N=[(0, '#3b3a37'), (.40, '#55544f'), (.72, '#827f79'), (1, '#b4b0a8')], H=[(0, '#12130f'), (.5, '#26281f'), (1, '#4b4d3c')], S=[(0, '#c8bab0'), (1, '#e0d4c8')]))
@mk('plinthrun', 4.8, 1.)
def plinthrun():
    """white walls round the golden chedi of Doi Suthep. Hung on the wall, not tiled up it: each quarter of the picture is one wall 4.8 m long, from the ground to the lip. Rain comes over the lip and off two ledges and runs straight down; hair-thin to a hand wide, some a few centimetres long, some down to the ground, in uneven groups with clean lime between"""
    R = C.R; U, W = uv(); y = (1 - W) * 4; d = 1.2 * (1 - y % 1); n, m, f = fbm(1971, 2, 28, 1.5), fbm(1972, 12, 180, 1.3), fbm(1973, 180, 1000, .7); br = fft_noise(1974, 40, 900, .8, (8, 1)); g = RNG(1975); k = np.zeros((R, R), np.float32); x = (np.arange(R) + .5) / R * 4.8; gr = fbm(1976, 60, 900, .7, (1, 14)); gr = gr / gr.std()
    for hf in range(4):
        r0, r1 = R * (3 - hf) // 4, R * (4 - hf) // 4; dd = d[r0:r1, 0]; dens = fbm(1980 + hf, 1, 24, .9)[0]; dens = dens / dens.std(); j = 0
        while j < (150, 118, 170, 134)[hf]:
            cx = g.random(); 
            if g.random() > np.clip(.32 + .42 * dens[int(cx * R)], .03, 1): continue
            j += 1; q = g.random(); w = g.uniform(.0025, .007) if q < .52 else g.uniform(.008, .024) if q < .86 else g.uniform(.035, .085); z0 = (0., 0., 0., 0., .42, .95)[int(g.integers(6))]; L = min(1.25 - z0, .05 + 1.2 * g.beta(.9, 1.9 if w < .03 else 2.6)); I = g.uniform(.35, 1.) * (1 if w < .03 else .85)
            t = np.clip((dd - z0) / L, -1, 2); on = (t >= 0) & (t < 1); ww = w * np.clip(1 - .60 * np.clip(t, 0, 1) ** 1.6, .25, 1); wob = np.cumsum(g.normal(size=len(dd))) ; wob = (wob - np.linspace(wob[0], wob[-1], len(dd))) / 400. * min(w, .010); dx = np.abs((x[None] - cx * 4.8 - wob[:, None] + 2.4) % 4.8 - 2.4); a = np.clip((ww[:, None] * 1.25 - dx) / (ww[:, None] * (.7 if w < .03 else .95)), 0, 1) * (on * np.clip(1 - np.clip(t, 0, 1), 0, 1) ** .55 * I)[:, None]
            if w > .03: a = a * np.clip(.62 + .30 * gr[r0:r1], .1, 1)
            k[r0:r1] = 1 - (1 - k[r0:r1]) * (1 - a)
    lip = np.exp(-d / .022) * np.clip(.65 + .35 * m, .2, 1) + .45 * np.exp(-np.abs(d - .435) / .012) + .35 * np.exp(-np.abs(d - .955) / .012); k = np.clip(1 - (1 - k) * (1 - np.clip(lip, 0, .9)), 0, 1) * np.clip(.94 + .05 * gr, .6, 1); foot = np.exp(-(1.2 - d) / .09) * np.clip(.7 + .8 * m, 0, 1.2)
    c = ramp(n * .28 + m * .14 + .5, pick(N=[(0, '#dedacf'), (.5, '#ebe8de'), (1, '#f4f1ea')], H=[(0, '#605e55'), (.5, '#76736a'), (1, '#8c897d')], S=[(0, '#ffe6da'), (.5, '#fff6ea'), (1, '#fffdf6')])); c = mix(c, c * hexc(pick(N='#8f897b', H='#211f1b', S='#c8b4e0')), np.clip(k, 0, 1) * pick(N=.40, H=.94, S=.05)); c = mix(c, c * hexc(pick(N='#a89c82', H='#3a3c2a', S='#c8b4e0')), np.clip(foot, 0, 1) * pick(N=.45, H=.80, S=0)); return n * .0016 + m * .0007 + br * .00025 + f * .00012 + k * .0004, c, np.clip(.82 + f * .04 + .05 * k, 0, 1), 0.
@mk('limeclean', 2.4, 1.)
def limeclean():
    """fresh limewash on smooth plaster: warm white, brush marks, faint streaks of rain, no flakes"""
    n, m, f = fbm(1501, 1, 14, 1.5), fbm(1502, 6, 90, 1.3), fbm(1503, 90, 900, .7); br = fft_noise(1504, 20, 500, .8, (8, 1)); d = drips(1505) * pick(N=.13, H=.85, S=.04) + u01(fbm(1506, 2, 40, 1.2), .3, 1.2) * pick(N=.05, H=.5, S=0); c = ramp(n * .30 + m * .12 + .5, pick(N=[(0, '#d3cfc4'), (.5, '#e0ddd3'), (1, '#e9e6de')], H=[(0, '#55544c'), (.5, '#6d6b61'), (1, '#858275')], S=[(0, '#ffe6da'), (.5, '#fff6ea'), (1, '#fffdf6')])); c = mix(c, c * hexc(pick(N='#8d8a80', H='#23231f', S='#c8b4e0')), np.clip(d, 0, .92)); return n * .0016 + m * .0007 + br * .00025 + f * .00012, c, .80 + f * .04, 0.

@mk('serpentwood', .8, 1.)
def serpentwood():
    """carved ends of old bargeboards: rows of small scales cut into teak, silver-grey from sun and rain, cracks along the grain, a little yellow lichen"""
    U, W = uv(); n_ = 16; h = np.zeros(U.shape, np.float32); e = h.copy()
    for r in range(-1, n_ + 1):
        x = (U * n_ + (r % 2) * .5) % 1 - .5; y = W * n_ - r; d = np.hypot(x, np.maximum(y - .35, 0) * 1.05); k = (d < .52) & (y > -.4) & (y < 1.); h = np.where(k, .35 + .65 * np.clip(y, 0, 1), h); e = np.where(k, 1 - sstep(.36, .50, d) + .4 * np.exp(-((d - .30) / .05) ** 2), e)
    w = sstep(-.10, .22, fbm(1521, 1, 8, 1.3)); g_ = fbm(1522, 3, 420, 1.0, (12, 1)); n = fbm(1523, 2, 30, 1.2); f = fbm(1524, 40, 800, .7); ck = u01(fbm(1525, 4, 130, 1.05, (22, 1)), .64, .86); q = np.clip(e, 0, 1.2) * w + (1 - w) * .72
    c = ramp(.10 + .52 * q + g_ * .16 + n * .16 + f * .05, pick(N=[(0, '#3a3531'), (.35, '#6a635c'), (.70, '#979088'), (1, '#b9b3a8')], H=[(0, '#1b1a18'), (.4, '#36342f'), (.75, '#53504a'), (1, '#6a665d')], S=[(0, '#6b3048'), (1, '#a2566a')])); c = mix(c, '#8f8a3e', sstep(.42, .60, fbm(1526, 6, 60, 1.1)) * pick(N=.45, H=.6, S=0)); c = mix(c, c * .30, ck); return h * w * .0045 + np.clip(e, 0, 1.2) * w * .0020 + g_ * .0010 - ck * .004 + f * .0003, c, .82 + f * .05, 0.
# ------------------------------------------------------------------ glass mosaic of the two pagodas on Doi Inthanon
def smalltiles(seed, cols, grout, dark, per=96, var=.10, band=.02):
    """square mosaic of 2.5 cm pieces glued in sheets of 30 cm: each piece its own shade, the sheets a trace different, pale rain film along the rows"""
    U, W = uv(); x, y = U * per, W * per; i, j = np.floor(x).astype(int) % per, np.floor(y).astype(int) % per; g = RNG(seed).random((per, per, 3)); sh = RNG(seed + 1).random((per // 12, per // 12)); e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)); jn = 1 - sstep(.045, .10, e); n, f = fbm(seed + 2, 2, 24, 1.3), fbm(seed + 3, 60, 500, .8); d = drips(seed + 4); t = g[j, i, 0]; c = ramp(t, cols) * (1 + (g[j, i, 1] - .5) * var * 2 + (sh[j // 12, i // 12] - .5) * band * 2 + n * .015)[..., None]; c = mix(c, hexc(grout), jn * .85); c = mix(c, c * .6 + hexc(dark) * .25, np.clip(d * pick(N=.07, H=1, S=0) + np.clip(n, 0, 1) * pick(N=.03, H=.6, S=0), 0, 1)); miss = (g[j, i, 2] > pick(N=1.1, H=.975, S=1.1)); ar = fbm(seed + 6, 3, 16, 1.5); ar = ar / ar.std() + (g[j, i, 2] - .5) * .5; R_ = c.shape[0]; ar = ar[np.clip(((j + .5) / per * R_).astype(int), 0, R_ - 1), np.clip(((i + .5) / per * R_).astype(int), 0, R_ - 1)]; miss = miss | (ar > pick(N=99., H=2.05, S=99.)); cem = ramp(.5 + f * .15 + n * .2, [(0, '#3f3d37'), (1, '#67635a')]); c = mix(c, cem, miss * 1.); return -jn * .0010 + (g[j, i, 1] - .5) * .0007 - miss * .004 + f * .00005, c, np.clip(pick(N=.62, H=.45, S=.24) + g[j, i, 2] * .12 + jn * .25 + np.clip(n, 0, 1) * .1 + miss * .4 + pick(N=0, H=.25, S=0), 0, 1), 0.
@mk('mosaicbrown', 2.4, 1.)
def mosaicbrown(): return smalltiles(1501, pick(N=[(0, '#563e36'), (.35, '#674d44'), (.7, '#765a50'), (1, '#8a6d62')], H=[(0, '#30201b'), (1, '#6a4d43')], S=[(0, '#b8553c'), (1, '#e89a78')]), pick(N='#54413a', H='#2a2521', S='#8a4634'), '#2c1c17')
@mk('mosaiclilac', 2.4, 1.)
def mosaiclilac(): return smalltiles(1511, pick(N=[(0, '#83818f'), (.3, '#9b99a8'), (.7, '#adabba'), (1, '#c6c5d0')], H=[(0, '#3b3945'), (1, '#77748a')], S=[(0, '#9a86d8'), (1, '#dccdf8')]), pick(N='#a5a3b0', H='#4a4850', S='#ffffff'), '#3a3645')
@mk('mosaicslate', 2.4, 1.)
def mosaicslate(): return smalltiles(1521, pick(N=[(0, '#2b2c2c'), (.4, '#3c3d3d'), (.8, '#4c4d4d'), (1, '#646565')], H=[(0, '#1b1e1f'), (1, '#414848')], S=[(0, '#4c6a78'), (1, '#8fb6c0')]), pick(N='#58595a', H='#34383a', S='#c8e0e0'), '#191d1e')
@mk('clayrelief', 2.4, 1.)
def clayrelief():
    """terracotta relief plates 40 cm wide, carved with leaves, trees and flowers, burnt in uneven orange"""
    k = vine(1531); U, W = uv(); x, y = U * 6, W * 6; e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)); jn = 1 - sstep(.006, .016, e); i = (np.floor(x) % 6 + 6 * (np.floor(y) % 6)).astype(int); g = RNG(1532).random((36, 2)); n, f = fbm(1533, 2, 40, 1.3), fbm(1534, 80, 700, .8); q = np.clip(k, 0, 1.2); lo = 1 - sstep(.03, .35, q); v = u01(fbm(1535, 3, 60, 1.1), .05, .7); d = drips(1536); c = ramp(np.clip(.35 + g[i, 0] * .4 + q * .25 + n * .15, 0, 1), pick(N=[(0, '#8a3f22'), (.4, '#b55a32'), (.8, '#cf7a4a'), (1, '#dd9a6c')], H=[(0, '#4b2a1e'), (1, '#8a6550')], S=[(0, '#e0703a'), (1, '#ffc08a')])); c = c * (1 - lo * .42)[..., None]; c = mix(c, hexc('#3a2a22'), np.clip(jn * .8 + d * pick(N=.15, H=.9, S=0) + v * pick(N=.08, H=.4, S=0), 0, 1)); return q * .030 - jn * .004 + n * .002 + f * .0002, c, np.clip(.72 + f * .05 + v * .1, 0, 1), 0.
@mk('redrelief', 2.4, 1.)
def redrelief():
    """the same relief plates in dark red-brown stone, as on the king's pagoda; the carving hardly darker than its ground"""
    k = vine(1531); U, W = uv(); x, y = U * 6, W * 6; e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)); jn = 1 - sstep(.006, .016, e); i = (np.floor(x) % 6 + 6 * (np.floor(y) % 6)).astype(int); g = RNG(1532).random((36, 2)); n, f = fbm(1533, 2, 40, 1.3), fbm(1534, 80, 700, .8); q = np.clip(k, 0, 1.2); lo = 1 - sstep(.03, .35, q); v = u01(fbm(1535, 3, 60, 1.1), .05, .7); d = drips(1536); c = ramp(np.clip(.35 + g[i, 0] * .4 + q * .25 + n * .15, 0, 1), pick(N=[(0, '#5e2c22'), (.4, '#783b2d'), (.8, '#8c4a39'), (1, '#a0604c')], H=[(0, '#4b2a1e'), (1, '#8a6550')], S=[(0, '#e0703a'), (1, '#ffc08a')])); c = c * (1 - lo * .24)[..., None]; c = mix(c, hexc('#3a2a22'), np.clip(jn * .8 + d * pick(N=.15, H=.9, S=0) + v * pick(N=.08, H=.4, S=0), 0, 1)); return q * .030 - jn * .004 + n * .002 + f * .0002, c, np.clip(.72 + f * .05 + v * .1, 0, 1), 0.
# ------------------------------------------------------------------ glazed tiles of the naga stair of Doi Suthep
def _nagastripe_s():
    """belly of the nagas at the foot of the Doi Suthep stair: every 5 cm a thin ridge of old gold, between the ridges a row of small pieces of glass 3 cm high, amber, green, blue and white in turn, no piece quite like its neighbour"""
    U, W = uv(); y = W * 12; r = np.floor(y).astype(int) % 12; h = (y % 1) * .05; g = RNG(1621); wd = g.uniform(.6, 1.5, (12, 9)); ed = np.concatenate([np.zeros((12, 1)), np.cumsum(wd, 1) / wd.sum(1, keepdims=True)], 1); ds = np.stack([U - ed[r, k] for k in range(10)], 0); i = np.clip((ds >= 0).sum(0) - 1, 0, 8); ex = np.minimum(U - ed[r, i], ed[r, i + 1] - U) * .60; q = g.random((12, 9, 3)); rid = (h < .019).astype(np.float32); ey = np.where(h < .019, np.minimum(h, .019 - h), np.minimum(h - .019, .05 - h)); gap = np.maximum(1 - sstep(.0007, .0020, ey), (1 - rid) * .85 * (1 - sstep(.0005, .0013, ex)))
    A, Gr, Wh, Bl, Go = (hexc(pick(N=a, H=b, S=c)) for a, b, c in (('#cfae5c', '#6a5a34', '#ffc93c'), ('#467d35', '#28432b', '#3cd07c'), ('#ece7d6', '#8a8774', '#ffffff'), ('#35509a', '#28345a', '#5a8cff'), ('#c79a58', '#5f472a', '#ffb02e'))); G_ = np.stack([A, Wh, Gr, A, Wh, Bl, A, Wh, Gr, A, Bl, Wh]); C = G_[r] * (.74 + .42 * q[r, i, 1])[..., None]; am = np.isin(r, (0, 3, 6, 9)).astype(np.float32); odd = q[r, i, 2] > .90; C = np.where(odd[..., None], A * .9, C); f, v, m = fbm(1622, 60, 500, .8), u01(fbm(1623, 3, 50, 1.2), .1, .8), fbm(1625, 12, 120, 1.); C = np.where(rid[..., None] > .5, Go * (1 + m * .22)[..., None], C); c = mix(C, pick(N='#4a2a1e', H='#1d1814', S='#a8483a'), gap); c = mix(c, c * .6, v * pick(N=.16, H=.8, S=0))
    e = np.where(rid > .5, ey, np.minimum(ey, ex + .0008)); return sstep(0, .004, e) * .0018 + rid * .0030 - gap * .0006 + f * .00008, c, np.clip(np.where(rid > .5, .42 + m * .06, .13 + q[r, i, 0] * .10) + gap * .5 + v * pick(N=.10, H=.4, S=0), 0, 1), np.where(rid > .5, .25, am * .10) * (1 - gap)
@mk('nagastripe', .60, 1.)
def nagastripe():
    """belly of the nagas at the foot of the Doi Suthep stair: rows 2.5 cm high of small pieces of mirror glass, gold, green, white and blue, no piece quite like its neighbour, dark mortar between them, dirt in the joints, here and there a piece has fallen out"""
    if C.st == 'S': return _nagastripe_s()
    U, W = uv(); y = W * 24; r = np.floor(y).astype(int) % 24; h = (y % 1) * .025; g = RNG(1631); wd = g.uniform(.55, 1.6, (24, 7)); ed = np.concatenate([np.zeros((24, 1)), np.cumsum(wd, 1) / wd.sum(1, keepdims=True)], 1); i = np.clip(np.stack([U - ed[r, k] >= 0 for k in range(8)], 0).sum(0) - 1, 0, 6); ex = np.minimum(U - ed[r, i], ed[r, i + 1] - U) * .60; ey = np.minimum(h, .025 - h); q = g.random((24, 7, 4)); w = fbm(1632, 20, 260, 1.) * .0006; e = np.minimum(ey, ex) + w
    P_ = np.stack([hexc(pick(N=a_, H=b_, S='#ffffff')) for a_, b_ in (('#b8964c', '#5e5030'), ('#d3bd84', '#6d6342'), ('#e2dcc9', '#807c6c'), ('#3d6e35', '#26402a'), ('#5b8a4a', '#33502f'), ('#33498a', '#262f50'), ('#8a4a2c', '#40271c'))]); base = np.array([0, 2, 3, 1, 0, 2, 0, 4, 2, 0, 5, 1, 0, 3, 2, 0, 1, 4, 2, 0, 3, 0, 2, 5]); alt = g.integers(0, 7, (24, 7)); col = np.where(q[..., 0] < .22, alt, base[:, None]); c = P_[col[r, i]] * (.72 + .46 * q[r, i, 1])[..., None]
    f, m, v = fbm(1633, 60, 500, .8), fbm(1634, 12, 120, 1.), u01(fbm(1635, 3, 50, 1.2), .0, .9); j = 1 - sstep(.0009, .0022, e); out = (q[r, i, 2] > pick(N=.955, H=.80, S=2)) * (1 - j); c = c * (1 + m * .10 + f * .05)[..., None]; dirt = 1 - sstep(.0015, .0062, e + .0016 * m); c = mix(c, hexc(pick(N='#4b3a2a', H='#1f1b16', S='#ffffff')), np.clip(dirt * .55 + v * pick(N=.22, H=.5, S=0), 0, 1)); c = mix(c, hexc(pick(N='#3b261b', H='#181410', S='#a06040')) * (1 + f * .2)[..., None], np.clip(j + out, 0, 1)); mir = np.isin(col[r, i], (0, 1)).astype(np.float32)
    return sstep(.0006, .0032, e) * .0022 * (1 - out) + (q[r, i, 3] - .5) * .0007 * (1 - j) + f * .0001, c, np.clip(.16 + q[r, i, 3] * .16 + (j + out) * .65 + dirt * .22 + v * .15, 0, 1), mir * .25 * (1 - j) * (1 - out)
@mk('stepclay', 1., 1.)
def stepclay():
    """stair of square red clay tiles, 20 cm, walked smooth, wide gravelly joints, some black from the rain"""
    U, W = uv(); x, y = U * 5, W * 5; i = (np.floor(x) + 5 * np.floor(y)).astype(int) % 25; g = RNG(1611).random((25, 3)); w = fbm(1612, 6, 80, 1.) * .012; e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) / 5 + w * .25; j = 1 - sstep(.007, .012, e); n, f, m = fbm(1613, 2, 30, 1.3), fbm(1614, 60, 600, .8), fbm(1615, 90, 300, .4); c = ramp(np.clip(g[i, 0] * .75 + n * .12 + .12, 0, 1), pick(N=[(0, '#8a4431'), (.4, '#954c38'), (.8, '#a25640'), (1, '#ab6249')], H=[(0, '#3b241d'), (1, '#6b4a3c')], S=[(0, '#e0684a'), (1, '#ff9d78')])) * (1 + f * .10)[..., None]; c = mix(c, ramp(u01(m, .1, .9), pick(N=[(0, '#5d574e'), (1, '#a39a8a')], H=[(0, '#2b2a25'), (1, '#55534a')], S=[(0, '#ffe8d0'), (1, '#ffffff')])), j); d = u01(n, pick(N=.55, H=.05, S=.55), pick(N=.95, H=1.5, S=.95)) * pick(N=.20, H=.55, S=0); c = mix(c, hexc('#2c2620'), d); return -j * .003 + sstep(0, .012, e) * .0012 + f * .0003 + j * m * .0008 + (g[i, 1] - .5) * .0012, c, np.clip(.60 + f * .08 + j * .25 - sstep(.02, .06, e) * .10 + d * .1, 0, 1), 0.
@mk('stepmoss', 1., 1.)
def stepmoss():
    """the same tiles as stepclay, joint for joint, with moss that fills the joints and creeps over the tiles: for the damp ends of the steps in the horror set"""
    h, c, r, me = stepclay(); U, W = uv(); x, y = U * 5, W * 5; e = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) / 5 + fbm(1612, 6, 80, 1.) * .003; m, f, t = fbm(1651, 3, 50, 1.3), fbm(1652, 30, 300, .9), fbm(1653, 90, 900, .5); k = sstep(.46, .62, .72 * np.exp(-np.maximum(e, 0) / .016) + .30 * m + .16 * f + .12); g = ramp(.45 + .22 * f + .25 * t, pick(N=[(0, '#33401c'), (.5, '#56682c'), (1, '#8a9a4c')], H=[(0, '#242a1a'), (.5, '#434c2e'), (1, '#6c744a')], S=[(0, '#4d9a6a'), (1, '#8fd0a0')])); c = mix(c, c * .62, sstep(.20, .55, .72 * np.exp(-np.maximum(e, 0) / .03) + .3 * m + .15) * .7); return h + k * (.0032 + .0022 * f + .0012 * t), mix(c, g, k), np.clip(r * (1 - k) + .95 * k, 0, 1), me
@mk('darktile', 2., 1.)
def darktile():
    """wall under the naga: glazed tiles 10 x 20 cm upright, bottle green to black, pale joints; here and there a corner knocked off, no two alike. H: some tiles gone, cracks, soft runs of dirt"""
    U, W = uv(); y = W * 10; r = np.floor(y); x = U * 20; i = ((np.floor(x) % 20) + 20 * (r % 10)).astype(int); g = RNG(1621).random((200, 8)); fx, fy = x % 1, y % 1; e = np.minimum(np.minimum(fx, 1 - fx) * .10, np.minimum(fy, 1 - fy) * .20); j = 1 - sstep(.0018, .0036, e); n, f, m = fbm(1622, 3, 60, 1.4), fbm(1623, 120, 1000, .8), fbm(1624, 24, 260, 1.)
    c = ramp(g[i, 0], pick(N=[(0, '#1b2622'), (.4, '#26352f'), (.7, '#2f3f42'), (.9, '#3c4a4a'), (1, '#57605a')], H=[(0, '#141a17'), (.6, '#222a26'), (1, '#333a35')], S=[(0, '#1f7f70'), (1, '#5cc0ac')])) * (1 + n * .12)[..., None]; c = mix(c, pick(N='#8d887a', H='#35342d', S='#fff4e0'), j)
    cx, cy = (g[i, 3] > .5) * 1., (g[i, 4] > .5) * 1.; d = np.hypot((fx - cx) * .10, (fy - cy) * .20 * (.6 + g[i, 5])); ch = sstep(-.0006, .0012, .010 + .030 * g[i, 6] ** 2 - d + m * .0050) * (g[i, 7] > pick(N=.90, H=.76, S=2)) * (1 - j); c = mix(c, mix(hexc(pick(N='#a08d78', H='#5d5144', S='#fff4e0')), hexc(pick(N='#7c6654', H='#3c332a', S='#fff4e0')), u01(m, -.5, .8)), ch * .9)
    gone = (g[i, 1] > pick(N=2, H=.965, S=2)) * (1 - j) * 1.; c = mix(c, ramp(.5 + m * .3, [(0, '#25211b'), (1, '#4a4337')]), gone); cr = cracks(1626, 3, .0016) * pick(N=0, H=.8, S=0); c = mix(c, '#0a0b09', cr * .8); v = u01(fbm(1627, 2, 60, 1.4, (1, 6)) + n * .3, -.1, 1.2) * pick(N=.18, H=.75, S=0); c = mix(c, c * .45 + hexc('#2b2a22') * .25, v)
    return -j * .0012 + sstep(0, .008, e) * .0012 + (g[i, 1] - .5) * .001 - ch * .0025 - gone * .006 - cr * .001 + f * .00005 + gone * m * .001, c, np.clip(.18 + g[i, 2] * .12 + j * .6 + ch * .55 + gone * .65 + v * .5, 0, 1), 0.
@mk('tilestrip', 1.8, 1.)
def tilestrip():
    """rounded ceramic edging in pieces of 10 cm, white: the tint gives the colour. Every piece fired a little differently; H: dirt that has run down from the joints, a few broken ends, hairlines in the glaze"""
    U, W = uv(); x = U * 18; i = np.floor(x).astype(int) % 18; fx = x % 1; g = RNG(1631).random((18, 6)); e = np.minimum(fx, 1 - fx) * .1; j = 1 - sstep(.0014, .0032, e); n, f, m = fbm(1632, 4, 60, 1.5), fbm(1633, 180, 1000, .8), fbm(1634, 30, 400, 1.); c = np.ones(U.shape + (3,), np.float32) * (.70 + .16 * g[i, 0] + n * .04)[..., None]; c = c * (1 + (g[i, 1] - .5)[..., None] * np.array([.06, 0, -.07], np.float32))
    c = mix(c, hexc(pick(N='#4e4236', H='#1f1c18', S='#c8a890')), j * .9); s = np.clip(u01(fbm(1635, 3, 24, 1.9) + n * .2, -.7, 2.0) + .5 * np.exp(-e / .012) * u01(fbm(1636, 9, 90, 1.1, (1, 5)), -.2, .9), 0, 1) * pick(N=.22, H=.80, S=0); c = mix(c, c * hexc('#7d7362') * .72, s)
    ch = sstep(-.0008, .0015, .006 + .020 * g[i, 3] - np.abs(fx - (g[i, 4] > .5)) * .1 + m * .006) * (g[i, 2] > pick(N=.94, H=.80, S=2)) * (1 - j) * u01(fbm(1637, 6, 60, 1.2), -.1, .3); c = mix(c, c * hexc('#8b6f58'), ch * .9)
    return -j * .0015 + sstep(0, .008, e) * .0010 - ch * .0022 + f * .00006, c, np.clip(.22 + g[i, 5] * .1 + j * .5 + s * .45 + ch * .5, 0, 1), 0.
@mk('glazegem', .4, 1.)
def glazegem():
    """small pieces of mirror glass, white: the tint gives the colour; a little uneven, so that each one catches the sky differently"""
    n, f = fbm(1641, 4, 40, 1.2), fbm(1642, 60, 400, .8); v = u01(fbm(1643, 5, 60, 1.1), .3, .9); c = np.ones(n.shape + (3,), np.float32) * (.86 + n * .06)[..., None]; c = mix(c, c * .5, v * pick(N=.15, H=.8, S=0)); return n * .0010 + f * .00002, c, np.clip(.08 + v * pick(N=.14, H=.5, S=.04) + f * .02, .04, 1), np.full_like(n, pick(N=.55, H=.35, S=.5))
PALE = dict(N=[(0, '#85703c'), (.45, '#b9a262'), (1, '#dccb96')], H=[(0, '#4b3f22'), (.5, '#786538'), (1, '#a18a52')], S=[(0, '#eda22c'), (.5, '#ffbe3c'), (1, '#ffd766')])
def palebase(t, seed):
    """gold leaf after years in the mountain fog: pale, a little green, hardly any yellow left"""
    v = u01(fbm(seed, 3, 60, 1.1), .05, .8); c = mix(ramp(t, pick(**PALE)), pick(N='#8d8560', H='#39463b', S='#4d9a8a'), v * pick(N=.30, H=.62, S=0)); return c, v * pick(N=.4, H=1, S=0), drips(seed + 1) * pick(N=.15, H=.75, S=0)
@mk('palegold', 1.2, 1.)
def palegold():
    """smooth gilding of the same age, on turned and carved wood"""
    n, f = fbm(1821, 4, 60, 1.2), fbm(1822, 80, 700, .8); c, v, d = palebase(.62 + n * .16 + f * .05, 1823); return n * .0008 + f * .0001, c, np.clip(.42 + v * .2 + f * .03 + pick(N=0, H=.2, S=-.1), 0, 1), pick(N=.55, H=.5, S=.9) * (1 - v * .5)
def goldopen(k, seed, cols, tile=1.6):
    """gilded openwork carving over broken coloured glass, as on the gables of Doi Suthep: gold a little dulled by the mountain fog, deep shade between the stems"""
    n, f = fbm(seed, 2, 40, 1.2), fbm(seed + 1, 60, 700, .8); k = np.clip(k + 1.1 * blur(k, .006 / tile * 1.6), 0, 1.25); g = sstep(.10, .20, k); q = np.clip(k, 0, 1.2); hi = np.clip(k - blur(k, .008), -1, 1); c, v, d = palebase(.40 + q * .24 + hi * .55 + n * .10, seed + 2); mc, jt, tn = chips(seed + 3, int(38 * tile), cols, (.40, .30, .22, .08)); ground = mc * (1 - .6 * jt)[..., None] * pick(N=.95, H=.40, S=1.1) * (.40 + .60 * (1 - sstep(.0, .06, blur(k, .005))))[..., None]; c = mix(ground, c, g); return q * .030 + f * .0001, c, np.where(g > .5, .32 + v * .35 + d * .2, .14 + tn * .1) + pick(N=0, H=.15, S=0), np.where(g > .5, .55 - v * .3, .30)
@mk('goldgreen', 3., 1.)
def goldgreen(): return goldopen(panelvine(1701), 1702, ('#1c6a3c', '#2f8a52', '#0f4228', '#8fc49a'), 3.)
@mk('goldblue', 3., 1.)
def goldblue(): return goldopen(panelvine(1711), 1712, ('#1a62a0', '#2f86c0', '#123f70', '#7fb8d8'), 3.)
@mk('goldred', 3., 1.)
def goldred(): return goldopen(panelvine(1731), 1732, ('#8e1a16', '#b0302a', '#5c100e', '#d08a72'), 3.)
@mk('bluecarve', 1.6, 1.)
def bluecarve(): return goldopen(vine(1721), 1722, ('#1a62a0', '#2f86c0', '#123f70', '#7fb8d8'))
@mk('nagagold', .8, 1.)
def nagagold():
    """gold of the naga stair: gilded cement and ceramic, a tired tan gold with red-brown bole showing through at the hollows, soft sheen"""
    n, f, b = fbm(1801, 8, 90, 1.0), fbm(1802, 70, 700, .8), fbm(1803, 30, 260, .9); w = sstep(.10, .62, .5 + .5 * n + .35 * b); c = ramp(np.clip(.5 + .42 * n + .22 * f, 0, 1), pick(N=[(0, '#8c713f'), (.45, '#b19256'), (.8, '#cbb072'), (1, '#e2cf9c')], H=[(0, '#3f3323'), (.5, '#6d5836'), (1, '#94794a')], S=[(0, '#d69a3c'), (1, '#ffe08a')])); c = mix(c, pick(N='#74502f', H='#33241a', S='#c0702c'), (1 - w) * pick(N=.30, H=.8, S=.2)); return n * .0012 + f * .0004 + b * .0008, c, .42 + .2 * (1 - w) + f * .05 + pick(N=0, H=.25, S=0), np.clip(.55 * w, 0, 1) * pick(N=1, H=.5, S=1.2)
@mk('rednet', .42, .6)
def rednet():
    """red lacquer pillar of Doi Suthep with a raised golden net of upright lozenges, a small golden flower in each"""
    U, W = uv(); u, v = U * 3 + W * 2, U * 3 - W * 2; fu, fv = u % 1 - .5, v % 1 - .5; m = np.maximum(np.abs(fu), np.abs(fv)); line = sstep(.400, .425, m); x, y = (fu + fv) * .5, (fu - fv) * .5; r, a = np.hypot(x, y), np.arctan2(y, x); pet = .17 + .06 * np.cos(4 * a); fl = sstep(0, .03, pet - r) * (1 - .8 * (sstep(.035, .05, r) * (1 - sstep(.06, .075, r)))); g = np.maximum(line, fl); f, q = fbm(1811, 60, 500, .7), fbm(1812, 2, 40, 1.2)
    c, vv, d = palebase(.62 + q * .12, 1813); red = ramp(.5 + q * .3 + f * .08, pick(N=[(0, '#5e120d'), (1, '#8c2116')], H=[(0, '#29110e'), (1, '#4a1f19')], S=[(0, '#b8202f'), (1, '#d8333a')])); c = mix(red, c, g); return line * .005 + fl * .004 + f * .0001, c, np.where(g > .5, .34 + vv * .3, .42) + f * .04 + pick(N=0, H=.2, S=0), g * (.55 - vv * .4)
