"""smooth materials of the stylish set: clean surfaces, vertex colours paint them"""
import numpy as np
from .tex import *
from .tex import mk, fbm, u01, uv, pick, mix, ramp, flat, C, sstep, voro, blur, kanok_tile, CLEAN
CLEAN.update(('crackle', 'sapaper', 'brocadesilk', 'repousse', 'rawclay', 'barkclay'))       # drawn finely: never through the brush filter
def ice(seed, n1, n2, w1, w2, part=.35):
    """ice crackle of a thick glaze: long cracks, a finer net between them that is missing in places, a tone per shard. Widths in cells, never thinner than a pixel and a half"""
    px = lambda n: 3. * n / C.R; a, b = fbm(seed, 2, 24, 1.7), fbm(seed + 1, 2, 24, 1.7); gr = lambda q, n: q / np.clip(np.hypot(np.roll(q, -1, 1) - np.roll(q, 1, 1), np.roll(q, -1, 0) - np.roll(q, 1, 0)) / 2 * C.R / n, .5, 2.2) * 2; f1, f2, i, *_ = voro(n1, n1, seed + 2, 1., (a * .022, b * .022)); w1 = max(w1, px(n1)); big = 1 - sstep(w1 * .35, w1, gr(f2 - f1, n1)); g1, g2, j, *_ = voro(n2, n2, seed + 3, 1., (a * .010, b * .010)); w2 = max(w2, px(n2)); m = u01(fbm(seed + 4, 1, 6, 1.4), -part, part); return big, (1 - sstep(w2 * .35, w2, gr(g2 - g1, n2))) * m, RNG(seed + 5).random(n1 * n1)[i] - .5, f2 - f1
def strands(seed, k, w, lo=2, hi=7):
    """long curling fibres: the level lines of soft noise"""
    o = np.zeros((C.R, C.R), np.float32); px = 1. / C.R
    for q in range(k):
        n = fbm(seed + q * 3, lo, hi, 2.2); gx, gy = (np.roll(n, -1, 1) - np.roll(n, 1, 1)) / 2, (np.roll(n, -1, 0) - np.roll(n, 1, 0)) / 2; d = np.abs(n - .35 * np.sin(q * 1.9)) / np.maximum(np.hypot(gx, gy), 1e-6) * px; ww = max(w, .8 * px); o = np.maximum(o, (1 - sstep(ww * .5, ww * 1.3, d)) * u01(fbm(seed + q * 3 + 1, 3, 9, 1.4), -.1, .3))
    return o
def pressed(seed, n, r0, r1, tile_leaf=.5):
    """petals and leaves pressed into the paper: number mask of flowers, of leaves, and their fine veins; places on a loose grid, so that none touch"""
    U, W = uv(); g = RNG(seed); F, L, V = [np.zeros(U.shape, np.float32) for _ in range(3)]; m = int(np.ceil(n ** .5))
    for i in range(m * m):
        x0, y0 = ((i % m) + g.uniform(.2, .8)) / m, ((i // m) + g.uniform(.2, .8)) / m; r = g.uniform(r0, r1); a0 = g.uniform(0, 6.28); x, y = (U - x0 + .5) % 1 - .5, (W - y0 + .5) % 1 - .5; d = np.hypot(x, y)
        if g.random() > tile_leaf:                                              # five petals of plumeria, a little apart
            a = np.arctan2(y, x) + a0 + d / r * .5; s = np.abs(((a / (2 * np.pi / 5)) % 1) - .5) * 2; e = r * (.42 + .58 * np.clip(1 - s ** 2.6, 0, 1)); q = 1 - sstep(e * .93, e, d); F = np.maximum(F, q * (1 - .55 * sstep(.86, .98, s)) * (.62 + .38 * d / r))
        else:                                                                   # a sprig: stalk and five leaves
            c, s_ = np.cos(a0), np.sin(a0); u, v = x * c + y * s_, -x * s_ + y * c; v = v + .25 * u * u / r; st_ = (np.abs(v) < r * .022) & (u > -r) & (u < r); q = st_.astype(np.float32)
            for k, (t, sd) in enumerate(((-.55, 1), (-.25, -1), (.05, 1), (.35, -1), (.62, 0))): b = .75 * sd; lx, ly = (u - t * r) * np.cos(b) + v * np.sin(b), -(u - t * r) * np.sin(b) + v * np.cos(b); ll = r * (.72 - .10 * k); z = np.clip(lx / ll, 0, 1); e = ll * .20 * np.sin(np.pi * z ** .8); in_ = (lx > 0) & (lx < ll) & (np.abs(ly) < e); q = np.maximum(q, in_ * .85); V = np.maximum(V, in_ * (np.abs(ly) < r * .014))
            L = np.maximum(L, q)
    return F, L, V
@mk('glaze', 2., 1.)
def glaze():
    """ceramic glaze, nearly white; the clear coat gives the shine. Stylish: hand-dipped, with a faint net of crackle under the coat"""
    n = fbm(901, 1, 5, 1.8)
    if C.st != 'S': return n * .0004, flat('#f7f4ee') * (1 + .008 * n)[..., None], .38 + n * .008, 0
    q, m = fbm(906, 2, 14, 1.5), fbm(907, 8, 40, 1.8); big, fine, tone, _ = ice(980, 13, 40, .020, .034); c = flat('#f8f5ee') * (1 + .012 * n + .035 * q + .020 * tone)[..., None]; c = mix(c, c * hexc('#8a6a58'), np.clip(big * .46 + fine * .24, 0, 1)); return n * .0010 + m * .00016 - big * .00014 - fine * .00006, np.clip(c, 0, 1), np.clip(.32 + .07 * q + .12 * big, .1, 1), 0
@mk('celadon', 1.2, 1.)
def celadon():
    """celadon glaze with its fine crackle"""
    n, w = fbm(903, 1, 6, 1.7), fbm(904, 4, 30, 1.4); f1, f2, *_ = voro(26, 26, 905, .95, (w * .02, n * .02)); cr = 1 - sstep(.010, .035, f2 - f1); return n * .0004 - cr * .00008, flat('#f5f6f0') * (1 + .010 * n - .10 * cr)[..., None], .30 + .01 * n + .10 * cr, 0
@mk('silk', 1., 1.)
def silk():
    """silk or sa paper laid on fine cords"""
    U, W = uv(); r = np.sin(W * 2 * np.pi * 64) * .5 + .5; n, f = fbm(911, 2, 14, 1.6), fbm(912, 60, 500, .8)
    if C.st == 'S': t = strands(913, 3, .0011, 3, 9); sl = (np.sin(U * 2 * np.pi * 128 + 1.5 * n) * .5 + .5); return r * .0007 + n * .0006 + t * .0002 + sl * .0001, np.clip(flat('#f8f2e7') * (.945 + .055 * r + .030 * n + .012 * f + .012 * sl - .06 * t)[..., None], 0, 1), .74 + .05 * n + .04 * f, 0
    return r * .0005 + n * .0004, flat('#f7f1e6') * (.955 + .045 * r + .012 * n + .008 * f)[..., None], .65 + .02 * n, 0
@mk('lumen', 1., 1.)
def lumen():
    """sa paper lit from inside, with a few long fibres"""
    n, f = fbm(921, 2, 12, 1.6), fft_noise(922, 20, 260, .5, (6, 1)); g = fft_noise(923, 20, 260, .5, (1, 6)); fb = np.clip(np.maximum(f, g) - 1.35, 0, 1)
    if C.st == 'S': t = strands(925, 5, .0010); F, L, V = pressed(926, 9, .045, .075, .6); c = flat('#fff6e6') * (.965 + .035 * n - .10 * t - .05 * fb)[..., None]; c = mix(c, c * hexc('#e9b48c'), F * .75); c = mix(c, c * hexc('#b99c62'), L * .62); c = mix(c, c * hexc('#a08050'), V * .5); return n * .0004 + t * .0003 + (F + L) * .0002, np.clip(c, 0, 1), .84 + .03 * n, 0
    return n * .0004 + fb * .0004, np.clip(flat('#fff6e6') * (.955 + .025 * n - .13 * fb)[..., None], 0, 1), .8 + .02 * n, 0
@mk('aurum', 1., .5)
def aurum():
    """gold leaf on lacquer, touched by many hands: soft hammer marks, duller where nobody rubs it, a little red bole where the leaf is gone"""
    n, m, f = fbm(941, 2, 10, 1.7), fbm(943, 5, 60, 1.3), fbm(942, 40, 300, .9); f1, f2, *_ = voro(34, 34, 944, .9, (n * .01, m * .006)); d = np.clip(1 - f1 * 1.45, 0, 1) ** 2; c = ramp(n * .16 + m * .10 - d * .10 + .52, [(0, '#bd7f2c'), (.45, '#e3ab48'), (.75, '#f2c262'), (1, '#fbd682')]); wr = u01(m + .5 * f + .3 * n, 1.16, 1.52); c = mix(c, '#8e3f22', wr * .72); return -d * .00035 + n * .0002 - wr * .0001, c, np.clip(.30 + .08 * m + .05 * n + .03 * f + .06 * d + .22 * wr, .14, 1), np.clip(1 - .55 * wr, 0, 1)
@mk('crystal', 1., .25)
def crystal():
    """clear glass; the renderer and the engine make it transparent"""
    n = fbm(945, 1, 6, 1.6); return n * .0001, flat('#f2fbf8') * (1 + 0 * n)[..., None], .04 + 0 * n, 0
@mk('scalepave', 4., 1.)
def scalepave():
    """paving of overlapping petal scales, .8 m wide; soft joints, one scale in five edged with brass"""
    U, W = uv(); nx, ny = 5, 10; R = .5; x, y2 = U * nx, W * ny / 2; idx = np.zeros(U.shape, int); d_ = np.zeros(U.shape); fy = np.floor(y2 * 2); done = np.zeros(U.shape, bool)
    for k in (0, 1, 2):
        j = fy - k + 1; cy = j * .5; off = np.where(np.mod(j, 2) == 0, 0., .5); i = np.floor(x - off); cx = i + .5 + off; d = np.hypot(x - cx, (y2 - cy)); hit = (d < R) & ~done & (y2 <= cy + 1e-9 + R) & (y2 >= cy - R); d_ = np.where(hit, d, d_); idx = np.where(hit, (np.mod(i, nx) + nx * np.mod(j, ny)).astype(int), idx); done |= hit
    g = RNG(951).random((nx * ny * 4, 3)); joint = sstep(.480, .487, d_); br = joint * (g[:, 1][idx] < .22); n, m = fbm(952, 1, 8, 1.4), fbm(953, 6, 60, 1.3); t = g[:, 0][idx]; c = ramp(np.clip(t * .30 + .36 + n * .03, 0, 1), [(0, '#3f6e72'), (.5, '#5b8c8c'), (1, '#407673')]) * (1 + .012 * m + .10 * (.5 - d_))[..., None]; c = mix(c, '#24383c', joint); c = mix(c, '#b08a4a', br); h = -joint * .003 + (1 - d_ * 2) * .0015 + n * .0003
    return h, c, np.clip(.55 + .02 * n + .01 * m - .12 * br, .1, 1), br * .9
@mk('laikham', 1.6, 1.)
def laikham():
    """lacquer red with fine gold stencil flowers and flame sprigs, about a tenth of the surface; gold leaf slightly worn"""
    U, W = uv(); n, m = fbm(961, 2, 16, 1.4), fbm(962, 20, 200, 1.); N_ = 4; g = np.zeros(U.shape)
    for ox, oy, k in ((0, 0, 1.), (.5, .5, .62)):
        x, y = (U * N_ + ox) % 1 - .5, (W * N_ + oy) % 1 - .5; r, a = np.hypot(x, y) / k, np.arctan2(y, x); pet = .155 + .075 * np.abs(np.cos(a * 4)) ** .7; g = np.maximum(g, ((r < pet) & (r > pet - .026)) | (r < .042) | ((np.abs(r - .085) < .009))); q = np.clip(np.sin((r - .25) / .15 * np.pi), 0, 1) ** .7; g = np.maximum(g, (r > .25) & (r < .40) & (np.abs(((a + np.pi / 4) % (np.pi / 2)) - np.pi / 4) < .16 * q) & (((r - .25) * 34 % 1) > .28))
    e = g * (m > -1.7); c = mix(ramp(n * .10 + .5, [(0, '#7e1a26'), (.5, '#94212d'), (1, '#a82a33')]), '#f0be58', e); return e * .0004 + n * .0002, c, np.clip(.30 + .02 * n - .02 * e, .1, 1), e
@mk('silverwork', .8, 1.)
def silverwork():
    """hand-hammered silver of Wua Lai: small soft dimples, a little darker in the hollows"""
    n = fbm(971, 1, 8, 1.6); f1, f2, *_ = voro(22, 22, 972, .8, (n * .01, n * .01)); d = np.clip(1 - f1 * 1.5, 0, 1) ** 2; return -d * .0011 + n * .0002, flat('#e9edf2') * (1 - .10 * d + .015 * n)[..., None], np.clip(.24 + .05 * d + .012 * n, .1, 1), 1
@mk('crackle', 2., 1.)
def crackle():
    """deep crackle glaze of the great petals: thick, glassy, pooled darker in soft clouds, every shard of the ice a shade of its own, sepia in the cracks. No coat: the drawing of the surface moves the reflections"""
    n, q, m = fbm(991, 1, 5, 1.8), fbm(992, 2, 12, 1.5), fbm(993, 8, 40, 1.8); big, fine, tone, d = ice(994, 11, 37, .024, .040, .45); c = flat('#f7f2e8') * (1 + .015 * n + .035 * tone)[..., None]; c = mix(c, c * hexc('#cdb0a4'), u01(q, -.1, 1.) * .17); c = mix(c, hexc('#fffaf0'), sstep(.02, .10, d) * (1 - sstep(.10, .30, d)) * .22); c = mix(c, c * hexc('#5c3a30'), np.clip(big * .80 + fine * .46, 0, 1)); return n * .0014 + m * .00022 + sstep(0, .22, d) * .00035 - big * .0002 - fine * .0001, np.clip(c, 0, 1), np.clip(.17 + .05 * q + .22 * big + .10 * fine, .08, 1), 0
@mk('sapaper', 2., 1.)
def sapaper():
    """mulberry paper of Bo Sang: matte, cloudy, long bast fibres, plumeria petals and sprigs pressed into it"""
    n, m, f = fbm(1001, 2, 18, 1.4), fbm(1002, 12, 120, 1.1), fbm(1003, 80, 700, .7); a, b = strands(1004, 5, .0009, 2, 8), strands(1020, 4, .0006, 3, 12); F, L, V = pressed(1040, 25, .020, .036, .5); f1, f2, i, *_ = voro(60, 60, 1041, 1.); sp = (1 - sstep(.05, .16, f1)) * (RNG(1042).random(3600)[i] > .93); c = flat('#f8f1e2') * (.95 + .045 * n + .025 * m + .012 * f)[..., None]; c = mix(c, '#fffaf0', a * .75); c = mix(c, c * hexc('#b08a62'), b * .55); c = mix(c, c * hexc('#8a6440'), sp * .8); c = mix(c, c * hexc('#f0a68c'), F * .85); c = mix(c, c * hexc('#9fae7a'), L * .75); c = mix(c, c * hexc('#7c8a58'), V * .6); return n * .0009 + m * .0004 + a * .00035 + b * .0002 + (F + L) * .00035, np.clip(c, 0, 1), np.clip(.93 + .03 * m, 0, 1), 0
@mk('brocadesilk', .8, 1.)
def brocadesilk():
    """silk of the tin chok weavers: lozenges with hooks in raised satin on a dull ground, threads of gold in the hearts. The tint gives the colour"""
    U, W = uv(); N_ = 128; x, y = np.floor(U * N_).astype(int), np.floor(W * N_).astype(int); a, b = np.abs(x % 32 - 15.5), np.abs(y % 32 - 15.5); d = a + b; p = ((d > 13.5) & (d < 16.5)) | ((d > 8.5) & (d < 10.5)) | (d < 5); hook = (np.abs(a - b) < 1.1) & (d > 17) & (d < 24); eye = (a + b > 27.5); p = p | hook | eye; gold = (d < 3.2) | (a + b > 29.5); rows = (y % 64 > 61); p = p | rows; n, f = fbm(1051, 2, 14, 1.5), fbm(1052, 60, 500, .8); th = np.abs((W * N_ * 2) % 1 - .5) * 2; tw = np.abs((U * N_ * 2 + W * N_ * 2) % 1 - .5) * 2; pf = blur(p.astype(np.float32), .0012); s = np.where(p, th, tw)
    c = flat('#f6efe2') * (.74 + .26 * pf + .06 * s + .03 * n + .02 * f)[..., None]; c = mix(c, '#ffd888', gold * .8); return pf * .0007 + s * .00022 + n * .0008, np.clip(c, 0, 1), np.clip(.66 - .26 * pf + .04 * n + .06 * s, .1, 1), gold * .75
@mk('repousse', 1., 1.)
def repousse():
    """beaten gold sheet for broad gilt surfaces: scrolling leaves stand out of a ground that has gone brown"""
    k = kanok_tile(1061, 4); n, m, f = fbm(1062, 2, 12, 1.6), fbm(1063, 6, 70, 1.2), fbm(1064, 60, 500, .8); q = sstep(.10, .60, k); c = ramp(n * .14 + m * .08 + .30 + .34 * q, [(0, '#a8702a'), (.5, '#e2aa48'), (1, '#fbd682')]); lo = 1 - sstep(.06, .34, k); c = mix(c, '#7a3d1c', lo * .62); return q * .0030 + n * .0004 + f * .00008, c, np.clip(.27 + .24 * lo + .06 * m + .03 * f, .1, 1), 1 - .35 * lo
@mk('rawclay', 2., 1.)
def rawclay():
    """unglazed stoneware of the plinths: combed while wet, grog and iron specks, dry as a flowerpot; pale, the tint gives the colour"""
    U, W = uv(); n, m, f = fbm(1071, 1, 10, 1.6), fbm(1072, 6, 80, 1.2), fbm(1073, 90, 800, .6); w = fbm(1074, 1, 5, 2.) * .010; cb = np.abs(np.sin((W + w) * np.pi * 56)) ** .6; band = u01(fbm(1075, 2, 7, 1.4, (1, 2)), -.7, .4); f1, f2, i, *_ = voro(90, 90, 1076, 1.); g = RNG(1077).random(8100)[i]; dk, lt = (1 - sstep(.10, .24, f1)) * (g > .90), (1 - sstep(.10, .26, f1)) * (g < .08); c = ramp(n * .22 + m * .16 + .52, [(0, '#cdb9a4'), (.5, '#e9dccb'), (1, '#fbf3e6')]) * (1 + .05 * f - .10 * band * (1 - cb))[..., None]; c = mix(c, '#7c5240', dk * .75); c = mix(c, '#fff6e6', lt * .7); return cb * band * .0011 + n * .0014 + m * .0010 + f * .00025 - dk * .0004, np.clip(c, 0, 1), np.clip(.92 + .03 * f, 0, 1), 0
@mk('barkclay', 1.6, 1.)
def barkclay():
    """clay laid on in long slabs like bark: smooth proud plates, deep dry seams between them; the grain runs along u"""
    a, b, n = fbm(1081, 2, 14, 1.7), fbm(1082, 2, 14, 1.7), fbm(1083, 2, 16, 1.5); f1, f2, i, *_ = voro(4, 13, 1084, .95, (a * .05, b * .012)); g1, g2, j, *_ = voro(9, 34, 1085, .95, (a * .03, b * .008)); t = RNG(1086).random(52)[i]; e, e2 = sstep(.0, .20, f2 - f1), sstep(.0, .22, g2 - g1); f = fbm(1087, 20, 300, .9, (1, 8)); c = ramp(.22 + .30 * t + .34 * e + .10 * n + .05 * f, [(0, '#8c7468'), (.4, '#cbb6a6'), (.75, '#ece0d2'), (1, '#fff8ec')]); c = c * (.90 + .10 * e2)[..., None]; return e * .0060 + e2 * .0014 + n * .001 + f * .0004, np.clip(c, 0, 1), np.clip(.62 + .28 * (1 - e) + .06 * f, 0, 1), 0
