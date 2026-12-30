"""plastic sheets of the market stalls (pha bai): a woven PE sheet of 2 x 2 m is one picture, edge to edge, with hems, eyelets, the seam between two widths and the fold lines of the packet it was sold in. `tarpstripe` has the blue and white stripes seen at every Chiang Mai market, `tarpplain` is pale: the tint gives the colour"""
import numpy as np
from .tex import *
from .tex import mk, fbm, fft_noise, u01, uv, pick, mix, ramp, C, sstep, drips, hexc, RNG, voro
def _bil(g, a, b):
    """values g (n, m, periodic) at the crossings of the fold lines, straight in between: every fold line becomes a sharp ridge or valley"""
    n, m = g.shape; i, j = np.floor(a).astype(int), np.floor(b).astype(int); p, q = a - i, b - j; f = lambda i, j: g[i % n, j % m]; return (f(i, j) * (1 - p) + f(i + 1, j) * p) * (1 - q) + (f(i, j + 1) * (1 - p) + f(i + 1, j + 1) * p) * q
def _tarp(stripe):
    U, W = uv(); x, y = U * 2., W * 2.; R = C.R; g = RNG(8101); nx, ny = 8, 6; n, m, f = fbm(8102, 1, 8, 1.4), fbm(8103, 6, 90, 1.2), fbm(8104, 120, 900, .6)
    # woven flat strips, 4 mm wide, over one, under one
    k = 512; a, b = U * k, W * k; over = (np.floor(a) + np.floor(b)) % 2; wa = float(np.clip(R / k - 1.6, 0, 1)); s1 = 1 - (2 * np.abs(a % 1 - .5)) ** 6; s2 = 1 - (2 * np.abs(b % 1 - .5)) ** 6; we = np.where(over > 0, s1, s2 * .8); st = fft_noise(8105, 60, 900, .3, (1, 14)) * .5 + fft_noise(8106, 60, 900, .3, (14, 1)) * .5
    # fold lines every 25 cm and every 33 cm, worn pale, and the small crumples between them
    fx, fy = U * nx, W * ny; h = _bil(g.normal(0, 1, (nx, ny)), fx, fy) * .0095; dx, dy = np.abs((fx + .5) % 1 - .5) * 2. / nx, np.abs((fy + .5) % 1 - .5) * 2. / ny; ix, iy = np.rint(fx).astype(int) % nx, np.rint(fy).astype(int) % ny; ax, ay = g.uniform(.45, 1., nx)[ix], g.uniform(.45, 1., ny)[iy]; ln = np.maximum(ax * np.exp(-(dx / .0040) ** 2), ay * np.exp(-(dy / .0040) ** 2)); wd = np.maximum(ax * np.exp(-dx / .010), ay * np.exp(-dy / .010)); sx, sy = np.where((ix + (np.floor(fy) // 2)) % 2, 1, -1), np.where((iy + (np.floor(fx) // 3)) % 2, 1, -1); h = h - .0024 * (ax * np.exp(-dx / .010) * sx + ay * np.exp(-dy / .010) * sy); ex, ey = np.sign((fx + .5) % 1 - .5), np.sign((fy + .5) % 1 - .5); sh = ax * np.exp(-dx / .016) * sx * ex + ay * np.exp(-dy / .016) * sy * ey; fac = g.normal(0, 1, (nx, ny))[np.floor(fx).astype(int) % nx, np.floor(fy).astype(int) % ny]
    c1 = np.abs(fbm(8107, 3, 26, 1.35)); c2 = np.abs(fbm(8108, 8, 60, 1.2)); cr = np.exp(-c1 / .035) * u01(fbm(8109, 1, 6), -.5, .7) + .6 * np.exp(-c2 / .05) * u01(fbm(8110, 1, 7), -.3, .8); h = h + np.minimum(c1, .5) * .0040 + np.minimum(c2, .5) * .0016 + n * .0025
    # hems on four sides with a cord in the edge, a welded seam in the middle, eyelets every half metre
    e = np.minimum(np.minimum(x, 2 - x), np.minimum(y, 2 - y)); hem = 1 - sstep(.0385, .0405, e); hl = np.exp(-((e - .040) / .0022) ** 2); cord = np.exp(-((e - .007) / .006) ** 2); sm = 1 - sstep(.0195, .0210, np.abs(x - 1.0)); sl = np.exp(-((np.abs(x - 1.0) - .0202) / .0020) ** 2) + .55 * np.exp(-((np.abs(np.abs(x - 1.0) - .012)) / .0014) ** 2) * (np.floor(y / .006) % 2); h = h + hem * .0009 + cord * .0022 + sm * .0007
    px = np.array([.022, .5, 1., 1.5, 1.978]); d = np.full(U.shape, 9., np.float32)
    for u in px:
        for v in px: d = np.minimum(d, np.hypot(x - u, y - v)) if u in (px[0], px[-1]) or v in (px[0], px[-1]) else d
    ring = sstep(.0065, .0075, d) * (1 - sstep(.0125, .0135, d)); hole = 1 - sstep(.0055, .0068, d); pull = np.exp(-d / .05); h = h + ring * .0016 - hole * .003 + pull * .0045 * np.cos(np.arctan2((y - 1) , (x - 1)) * 3 + d * 160) * np.exp(-d / .06)
    # colour
    if stripe:
        q = (U * 20) % 1; w = sstep(.248, .256, np.abs(q - .5)); w = 1 - w if False else w; bl = ramp(.5 + .22 * n + .06 * m, pick(N=[(0, '#2c659a'), (.5, '#3b77a9'), (1, '#5f93b9')], H=[(0, '#33505f'), (.5, '#4c6875'), (1, '#6c828a')], S=[(0, '#2a6aa4'), (1, '#5c96c2')])); wh = ramp(.55 + .20 * n + .06 * m, pick(N=[(0, '#b9c1c2'), (.5, '#cdd1cf'), (1, '#dddeda')], H=[(0, '#777770'), (.5, '#8f8d82'), (1, '#a5a294')], S=[(0, '#c3cbcd'), (1, '#e9eae6')])); c = mix(bl, wh, w)
    else: c = ramp(.58 + .16 * n + .05 * m, pick(N=[(0, '#c4c2bc'), (.5, '#dcdad4'), (1, '#f0eee8')], H=[(0, '#5d594e'), (.5, '#7c776a'), (1, '#979183')], S=[(0, '#c4c2bc'), (1, '#f0eee8')]))
    c = c * (1 + (we - .8) * .20 * wa + st * .035 + sh * .08 + fac * .014)[..., None]; c = mix(c, c * .60 + .34, np.clip(ln * (.55 + .45 * u01(m + f * .4, -.4, .5)) * pick(N=.85, H=.6, S=.6) + wd * .16 + cr * pick(N=.16, H=.12, S=.1), 0, .8)); c = c * (1 - .14 * hem - .30 * hl - .10 * sm - .22 * np.clip(sl, 0, 1))[..., None].clip(.3, 1.2)
    # dirt: mud splashed on the lower edge, a few runs from the eyelets, dust in the crumples
    lo = 2 - y; f1, *_ = voro(150, 150, 8111, 1.); f3, *_ = voro(60, 60, 8112, 1.); sp = (1 - sstep(.10, .22, f1 + .10 * m)) * sstep(.0, .55, np.exp(-lo / .11) * 1.25 + .35 * n * np.exp(-lo / .2) - .12) + (1 - sstep(.08, .20, f3 + .08 * m)) * sstep(.1, .6, np.exp(-lo / .13) * 1.2 - .05); mud = u01(np.exp(-lo / pick(N=.050, H=.14, S=.045)) * 1.25 + n * .35 + m * .45 + f * .12, .70, 1.15) * pick(N=.50, H=.85, S=0); run = sum(np.exp(-((x - u - .010 * fbm(8113, 1, 12)) / .010) ** 2) * sstep(.02, .06, y) * np.exp(-(y - .03) / s) for u, s in ((.5, .30), (1.0, .14), (1.5, .42), (.022, .5), (1.978, .3))); rt = drips(8114, L=.5) * u01(n, -.1, .8)
    dt = np.clip(mud + np.clip(sp, 0, 1) * pick(N=.60, H=.8, S=0) + np.clip(run, 0, 1) * (.75 + .5 * f) * pick(N=.26, H=.6, S=0) + rt * pick(N=.10, H=.55, S=0) + u01(m + f * .3, .55, 1.3) * pick(N=.10, H=.5, S=0), 0, .92); c = mix(c, pick(N='#6f6350', H='#2f2a21', S='#6f6350'), dt * .85)
    if C.st == 'H': mo = u01(fbm(8115, 14, 400, .9) + n * .6 + m * .3, .55, .95) * (.4 + .6 * u01(fbm(8116, 120, 900, .4), -.5, .4)); c = mix(c, '#23251d', mo * .62)
    c = mix(c, '#a9adae' if C.st != 'H' else '#5b4634', ring); c = mix(c, '#15181b', hole); r = .43 + (1 - we) * .10 * wa + ln * .15 + dt * .35 + f * .03 + pick(N=0, H=.22, S=0); return h + we * .00006 * wa, np.clip(c, 0, 1), np.clip(np.where(ring > .5, .35, r), .2, .95), ring * pick(N=.8, H=.3, S=.5)
@mk('tarpstripe', 2., 1.)
def tarpstripe():
    """blue and white striped sheet, stripes 5 cm wide along the roll (v)"""
    return _tarp(True)
@mk('tarpplain', 2., 1.)
def tarpplain():
    """the same sheet in one pale tone; the tint gives the colour"""
    return _tarp(False)
