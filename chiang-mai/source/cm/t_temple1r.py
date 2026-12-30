"""materials of the great halls, read from photographs: mirror glass, bargeboard lace, stencilled soffit, lattice of the gold columns"""
import numpy as np
from .tex import *
from .tex import mk, fbm, u01, uv, pick, mix, ramp, flat, C, sstep, voro, blur, RNG, grime, moss, drips, fft_noise
def _aged(c, r, mt, seed, k=1.):
    """soot and lost leaf over a gilded surface"""
    w = u01(fbm(seed, 3, 90, 1.1), pick(N=.75, H=.0, S=2.), pick(N=1.3, H=.6, S=3.)) * k; c = mix(c, pick(N='#6b4426', H='#241c14', S='#c0504a'), w * pick(N=.55, H=.8, S=0.)); return c, np.clip(r + w * .35, .05, 1), np.clip(mt * (1 - w), 0, 1)
@mk('goldlace', .48, .5)
def goldlace():
    """bargeboards: cast rings and dots in pale gold with chips of mirror, laid like scales"""
    n = 12; U, W = uv(); y = W * n; row = np.floor(y); x = U * n + (row % 2) * .5; fx, fy = x % 1 - .5, y % 1 - .5; d = np.hypot(fx, fy); ring = sstep(.12, .06, np.abs(d - .36)); dot = sstep(.17, .10, d); rib = sstep(.44, .50, np.abs(fy)) * .5; g = np.clip(np.maximum(np.maximum(ring, dot), rib), 0, 1); a, f = fbm(1201, 2, 40, 1.2), fbm(1202, 60, 500, .7); i = (np.floor(x).astype(int) % n) + (row.astype(int) % n) * n; k = RNG(1203).random((n * n, 2))
    c = mix(pick(N='#6a4a22', H='#1e1811', S='#c98a2e'), ramp(a * .15 + .5 + (k[:, 0][i] - .5) * .3, pick(N=[(0, '#d6a748'), (.5, '#e8c26a'), (1, '#f6dd9c')], H=[(0, '#54462a'), (.5, '#7a683f'), (1, '#988557')], S=[(0, '#f0b040'), (1, '#ffe08a')])), g); c, r, mt = _aged(c, pick(N=.30, H=.6, S=.3) + (1 - g) * .25 + f * .04, .35 + .5 * g, 1204); return g * .0060 + f * .0001, c, r, mt * pick(N=.85, H=.6, S=.7)
@mk('mirrorblue', .5, .5)
def mirrorblue():
    """ground of the carved panels: chips of blue and sea-green mirror set in dark mastic"""
    f1, f2, i, ox, oy = voro(15, 15, 1211, .85); e = sstep(.03, .10, f2 - f1); g = RNG(1212).random((225, 3)); pal = np.array([hexc(q) for q in pick(N=['#16233a', '#1a2b47', '#101a2c', '#173840', '#24405c', '#35566e'], H=['#16202c', '#1b2a38', '#131a24', '#1d2f30', '#26363c', '#303c3e'], S=['#2b5fc4', '#17a398', '#3a48a0', '#3aa0d0', '#60c0e0', '#7ce0d3'])]); c = pal[(g[:, 0] * 6).astype(int)][i] * (.62 + .75 * g[:, 1][i])[..., None] * pick(N=.72, H=1., S=1.); c = mix(pick(N='#33291f', H='#14110d', S='#c98a2e'), c, e); return e * .0012 + (ox * (g[:, 1][i] - .5) + oy * (g[:, 2][i] - .5)) * .0022 * e, c, .16 + (1 - e) * .5 + pick(N=.05, H=.4, S=.05), np.where(e > .5, pick(N=.45, H=.3, S=.4), .1)
def _loz(x, y, a, b): return np.abs(x) / a + np.abs(y) / b
@mk('laithong', 1.2, 1.)
def laithong():
    """underside of the eaves: red lacquer with gold stencilled lozenges, large and small"""
    U, W = uv(); g = np.zeros(U.shape, np.float32); q = fbm(1221, 40, 500, .8)
    def put(cx, cy, a, b, big):
        nonlocal g
        x, y = (U - cx + .5) % 1 - .5, (W - cy + .5) % 1 - .5; d = _loz(x, y, a, b); k = ((d < 1) & (d > .88)) | (d < .16)
        if big: u, v = (x / a + y / b) * 3.5, (x / a - y / b) * 3.5; cell = np.maximum(np.abs(u % 1 - .5), np.abs(v % 1 - .5)); k = k | ((d < .80) & (cell < .33) & ~(cell < .13))
        else: k = k | ((d < .62) & (d > .40))
        g = np.maximum(g, k)
    put(.5, .5, .20, .27, True); [put(cx, cy, .085, .115, False) for cx, cy in ((.0, .5), (.5, .0), (.22, .16), (.78, .16), (.22, .84), (.78, .84))]; put(0, 0, .13, .17, True)
    e = g * (1 - u01(fbm(1222, 3, 60, 1.1) + q * .3, pick(N=.45, H=-.1, S=3.), pick(N=1.0, H=.5, S=4.)) * .8); c = mix(ramp(fbm(1223, 1, 20, 1.2) * .3 + .5, pick(N=[(0, '#62120f'), (1, '#8f1f18')], H=[(0, '#2b1210'), (1, '#4a1c18')], S=[(0, '#b8202f'), (1, '#d8333a')])), pick(N='#c8943c', H='#66522c', S='#ffc83d'), e); return e * .0004 + q * .0001, c, .52 - e * .12 + q * .05, e * .75
@mk('diaper', .4, .5)
def diaper():
    """gold columns: raised lozenge lattice, in every field a flower on blue mirror"""
    U, W = uv(); n = 2; u, v = (U + W) * n, (U - W) * n; fu, fv = u % 1 - .5, v % 1 - .5; m = np.maximum(np.abs(fu), np.abs(fv)); line = sstep(.345, .385, m); bead = sstep(.40, .44, m) * (1 - sstep(.47, .50, m)); x, y = (fu + fv) * .5, (fu - fv) * .5; r, a = np.hypot(x, y), np.arctan2(y, x); pet = .25 + .07 * np.cos(4 * a); fl = sstep(0, .05, pet - r); g = np.maximum(line, fl); f, q = fbm(1231, 60, 500, .7), fbm(1232, 2, 40, 1.2); f1, f2, i, *_ = voro(30, 30, 1233, .8); k = RNG(1234).random(900)[i]
    gl = pick(N='#18243c', H='#101722', S='#17a398'); c = mix(hexc(gl) * (.6 + .9 * k)[..., None], ramp(q * .15 + .55, pick(N=[(0, '#b27822'), (.5, '#d39a34'), (1, '#ecbd58')], H=[(0, '#4b3d20'), (.5, '#6f5b30'), (1, '#8d7643')], S=[(0, '#eda22c'), (1, '#ffd766')])), g); c, r, mt = _aged(c, .40 + f * .04, .35 + .65 * g, 1235); return line * .008 - bead * .003 + fl * .009 * (1 - sstep(0, .2, r) * .3) + f * .0001, c, r + pick(N=0, H=.25, S=0), mt * pick(N=.9, H=.7, S=.7)
def _lk(g, seed, red=None):
    """gold leaf stencilled on dark red lacquer; the leaf is rubbed thin in places"""
    q, w = fbm(seed, 40, 500, .8), fbm(seed + 1, 3, 60, 1.1); e = g * (1 - u01(w + q * .3, pick(N=.35, H=-.15, S=3.), pick(N=.95, H=.45, S=4.)) * pick(N=.75, H=.9, S=0)); c = mix(ramp(fbm(seed + 2, 1, 20, 1.2) * .3 + .5, pick(N=[(0, '#350c08'), (1, '#5c1c13')], H=[(0, '#1d0f0d'), (1, '#341714')], S=[(0, '#b8202f'), (1, '#d8333a')])), ramp(w * .25 + .55, pick(N=[(0, '#b07a2c'), (.5, '#d19c42'), (1, '#e8bf68')], H=[(0, '#4b3d20'), (1, '#7f6a3c')], S=[(0, '#eda22c'), (1, '#ffd766')])), e); return e * .0007 + q * .0001, c, .50 - e * .16 + q * .05 + pick(N=0, H=.2, S=0), e * pick(N=.85, H=.6, S=.7)
@mk('lannastencil', .4, 1.)
def lannastencil():
    """columns of Viharn Lai Kham: sprays of small leaves on both sides of a flame, gold on dark red, half a step off in every column so that no courses show"""
    U, W = uv(); n = 8; x = U * n; y = W * n + (np.floor(x) % 2) * .5; fx, fy = np.abs(x % 1 - .5), y % 1; g = np.zeros(U.shape, bool)
    def leaf(cx, cy, a, L, w):
        nonlocal g
        for dy in (-1, 0, 1):
            X, Y = fx - cx, fy - cy - dy; c, s = np.cos(a), np.sin(a); u, v = X * c + Y * s, -X * s + Y * c; t = np.clip(u / L, 0, 1); g |= (u > 0) & (u < L) & (np.abs(v - .10 * L * np.sin(t * 3)) < w * .74 * np.sin(np.pi * t ** .65))
    leaf(0, .06, np.pi / 2, .46, .085); [leaf(cx, cy, a, L, w) for cx, cy, a, L, w in ((.06, .10, .55, .20, .045), (.10, .24, 1.0, .20, .045), (.09, .40, .75, .19, .042), (.03, .55, 1.0, .17, .04), (.20, .06, .35, .20, .045), (.27, .20, .95, .20, .045), (.28, .40, .5, .20, .042), (.18, .56, .9, .20, .042), (.36, .10, .75, .17, .04), (.05, .74, .45, .20, .042), (.16, .80, 1.1, .19, .042), (.30, .66, .75, .20, .045), (.40, .52, 1.2, .18, .04), (.31, .86, .9, .19, .042), (.42, .74, 1.0, .18, .04))]; g &= ~((fx < .012) & (fy > .06) & (fy < .46)); return _lk(blur(g.astype(np.float32), .0010), 1241)
@mk('lannaband', .5, 1.)
def lannaband():
    """bands of the panelled gables: a rosette, then a hatched lozenge, between two lines of beads; two rows to a tile"""
    U, W = uv(); x = U * 2; y = W * 2; fx, fy = x % 1 - .5, y % 1 - .5; g = np.zeros(U.shape, bool); edge = np.abs(np.abs(fy) - .455) < .022; bead = (np.abs(fy) > .33) & (np.abs(fy) < .42) & (np.hypot((x * 14) % 1 - .5, (np.abs(fy) - .375) * 14) < .40); r, a = np.hypot(fx, fy), np.arctan2(fy, fx); ros = ((r < .27) & (r > .235)) | ((r < .20) & (r > .055 + .02 * np.cos(8 * a)) & (np.cos(8 * a) > -.55)) | (r < .035); d = np.abs(np.abs(fx) - .5) / .24 + np.abs(fy) / .29; loz = ((d < 1) & (d > .86)) | ((d < .70) & (np.abs(((np.abs(np.abs(fx) - .5) * 26 + np.abs(fy) * 26) % 1) - .5) < .28)); fill = (r > .29) & (d > 1.08) & (np.abs(fy) < .31) & (np.sin(fx * 75) * np.sin(fy * 75) > .15); g = edge | bead | ros | loz | fill; return _lk(blur(g.astype(np.float32), .0010), 1251)
@mk('whitelime', 2.4, 1.)
def whitelime():
    """clean whitewash of a temple that is painted every year: brush marks, a faint warm cloud, thin rain marks; in H the old streaked wall"""
    a, f, st_ = fbm(1261, 1, 12, 1.2), fbm(1262, 60, 600, .8), drips(1263) if False else fbm(1263, 2, 30, 1.1); U, W = uv(); s = sstep(.55, 2.6, fbm(1264, 3, 70, 1.1, (1, 9)) + .55 * fbm(1265, 1, 6, 1.))          # rain runs: soft, of every length, nowhere a drawn line
    c = mix(ramp(a * .22 + .55, pick(N=[(0, '#ebe6d8'), (.5, '#f3f0e6'), (1, '#f8f6ee')], H=[(0, '#4c4a40'), (.5, '#6a675a'), (1, '#858172')], S=[(0, '#fff2df'), (1, '#fffaf0')])), pick(N='#cfc6b2', H='#2a2a22', S='#ffe3c0'), s * pick(N=.38, H=.8, S=.0)); return f * .00035 + a * .0006, c, np.full_like(a, .80) + f * .04, np.zeros_like(a)
@mk('potstencil', 1., 1.)
def potstencil():
    """one niche panel, not a tile: u 0..1 = .92 m, v 0..1 = 2.10 m. Lanna stencil in gold leaf on red lacquer: the pot of plenty (mo dok), a round pot on a foot, a tall stalk with paired leaves, blossoms on four side stems, a thin double line round the arch; mirrored about the middle"""
    U, W = uv(); x = np.abs(U - .5) * .92; z = (1 - W) * 2.10; far = np.full(x.shape, 9., np.float32)
    def cur(P, w, n=22):                                                       # stem or leaf: discs along a bent line, w(t) half width
        P = np.array(P, float); s = np.linspace(0, 1, n); q = ((1 - s) ** 2)[:, None] * P[0] + (2 * s * (1 - s))[:, None] * P[1] + (s ** 2)[:, None] * P[2]; d = far.copy()
        for (a, b), (c_, e), r0, r1 in zip(q[:-1], q[1:], w(s[:-1]), w(s[1:])): vx, vz = c_ - a, e - b; h = np.clip(((x - a) * vx + (z - b) * vz) / (vx * vx + vz * vz + 1e-12), 0, 1); d = np.minimum(d, np.hypot(x - a - h * vx, z - b - h * vz) - (r0 + (r1 - r0) * h))
        return d
    def leaf_(P, w): return np.maximum(cur(P, lambda s: w * np.sin(np.pi * np.clip(s, .02, .995) ** .8) ** .8), -cur(P, lambda s: .0022 * (1 - s) + 0 * s))       # with a red midrib
    def bloom_(cx, cz, r, n=8): d = np.hypot(x - cx, z - cz); a = np.arctan2(z - cz, x - cx); p = d - r * (.74 + .26 * np.abs(np.cos(a * n / 2)) ** .7); return np.minimum(np.maximum(p, -(np.abs(d - r * .40) - .0040)), d - r * .22)
    stem = lambda P, w=.0052: cur(P, lambda s: w + 0 * s)
    # the pot: foot, belly with two bands and a row of petals, neck, lip
    foot = np.maximum(x - (.105 - (z - .235) * .75), np.abs(z - .265) - .030); belly = (np.hypot(x / .150, (z - .425) / .135) - 1) * .140; neck = np.maximum(x - (.056 + np.clip(z - .575, -1, 0) ** 2 * 6), np.abs(z - .580) - .034); lip = np.maximum(x - .086, np.abs(z - .626) - .013)
    band = np.minimum(np.abs(z - .485) - .0032, np.abs(z - .372) - .0032); pet = np.abs(np.abs((x + .027) % .054 - .027) * 1.15 + np.abs(z - .428) * .62 - .0245) - .0028; G = np.minimum(np.minimum(foot, np.maximum(belly, -np.minimum(band, np.where(np.abs(z - .428) < .050, pet, 1)))), np.minimum(neck, lip)); G = np.maximum(G, -(np.abs(z - .546) - .0030)); G = np.maximum(G, -(np.abs(z - .609) - .0026))
    L = [np.maximum(x - .0052, np.abs(z - 1.02) - .40)]
    for z0, w, l in ((.70, .0165, .120), (.83, .0165, .115), (.96, .0155, .105), (1.09, .0145, .095), (1.21, .0130, .080), (1.31, .0110, .062)): L.append(leaf_([(.004, z0), (l * .80, z0 + .015), (l, z0 + l * .95)], w))
    for P, c_, r in (([(.010, .650), (.150, .690), (.196, .860)], (.200, .890), .034), ([(.004, 1.02), (.130, 1.06), (.158, 1.210)], (.160, 1.238), .029)): L += [stem(P), bloom_(*c_, r), leaf_([(P[1][0] * .78, P[1][1] + .012), (P[1][0] * .98, P[1][1] - .030), (P[1][0] * 1.38, P[1][1] - .012)], .0105)]
    L += [leaf_([(.050, .636), (.150, .668), (.215, .560)], .0150), leaf_([(.150, .628), (.212, .640), (.246, .580)], .0085), bloom_(.215, .300, .026, 6), stem([(.110, .238), (.170, .236), (.205, .276)], .0040), leaf_([(.150, .240), (.200, .222), (.244, .246)], .0085)]
    dots = np.hypot((x + .0375) % .075 - .0375, (z + .0375 * (np.floor(x / .075 + .5) % 2)) % .075 - .0375) - .0042; near = np.minimum(G, np.min(L, axis=0)); dots = np.where((near > .020) & (x < .235) & (z > .24), dots, 1)
    e = np.where(z < 1.45, np.minimum(.300 - x, z - .16), (1 - np.sqrt((x / .300) ** 2 + (np.maximum(z - 1.45, 0) / .460) ** 2)) * .300); line = np.minimum(np.abs(e - .024) - .0042, np.abs(e - .037) - .0018); d = np.minimum(np.minimum(near, line), dots); g = sstep(.0016, -.0008, d)
    # leaf that has come off: pin holes and rubbed edges today, half of it in H, most of it low down
    n, m, q = fbm(1361, 3, 40, 1.1), fbm(1362, 30, 400, .8), fbm(1363, 1, 12, 1.3); lost = pick(N=sstep(.62, .95, n * .55 + m * .55), H=sstep(-.10, .12, n * .85 + m * .45 + (.95 - z) * .22), S=0 * n); g = g * (1 - lost); c = ramp(q * .22 + .5, pick(N=[(0, '#5d0f16'), (.5, '#74151c'), (1, '#861d22')], H=[(0, '#241211'), (.5, '#3a1b19'), (1, '#4c2823')], S=[(0, '#c2304e'), (1, '#e0506a')]))
    c = mix(c, c * .62, drips(1364) * pick(N=.25, H=.8, S=0)); gd = ramp(n * .3 + m * .12 + .5, pick(N=[(0, '#a8782a'), (.5, '#cf9f45'), (1, '#e6c274')], H=[(0, '#4f4127'), (.5, '#7d683a'), (1, '#9c8650')], S=[(0, '#f0b040'), (1, '#ffe08a')])); return g * .0004 + m * .0001, mix(c, gd, g), np.clip(pick(N=.52, H=.74, S=.4) + m * .04 - g * pick(N=.20, H=.16, S=.1), .1, 1), g * pick(N=.90, H=.62, S=.7)
@mk('redscale', .5, 1.)
def redscale():
    """dark red painted board carved with rows of scales: every scale a half round with a deep shadow line under it, half a step off in every row"""
    U, W = uv(); n = 5; h = np.zeros(U.shape, np.float32)
    for r in range(-1, n + 1):
        x = (W * n + (r % 2) * .5) % 1 - .5; y = U * n - r; d = np.sqrt((x / .54) ** 2 + ((y - .15) / .98) ** 2); m = (d < 1) & (y > .15 - .2); h = np.where(m, np.maximum(h * 0, (1 - d ** 5) * .7 + .3 * np.clip(y, 0, 1)), h)
    f, c0 = fbm(1271, 40, 500, .8), fbm(1272, 2, 24, 1.2); w = u01(fbm(1273, 4, 90, 1.0) + (h - .5) * .5, pick(N=.55, H=.05, S=3.), pick(N=1.2, H=.7, S=4.)); lo = 1 - sstep(.05, .45, h)
    c = ramp(c0 * .22 + .5, pick(N=[(0, '#6e211f'), (.5, '#7f2a28'), (1, '#913735')], H=[(0, '#33211c'), (1, '#4d322a')], S=[(0, '#c03038'), (1, '#dd4a4c')])); c = mix(c, c * .42, lo); c = mix(c, pick(N='#b58d82', H='#6b6455', S='#ffd0c0'), w * pick(N=.35, H=.7, S=0)); return h * .008 + f * .0001, c, .62 - h * .08 + f * .05 + w * .2, np.zeros_like(h)
@mk('glassmix', 1., 1.)
def glassmix():
    """ground of the gables of Wat Chedi Luang: small square chips of mirror in patches of silver, green, blue and gold"""
    U, W = uv(); n = 44; x, y = U * n, W * n; i = (np.floor(x) % n + np.floor(y) % n * n).astype(int); g = RNG(1281).random((n * n, 3)); t = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)); e = sstep(.02, .10, t); _, _, vi, _, _ = voro(11, 11, 1282, .9); s = np.searchsorted([.38, .67, .92], RNG(1283).random(121)[(vi[((np.floor(W * n) + .5) / n * vi.shape[0]).astype(int) % vi.shape[0], ((np.floor(U * n) + .5) / n * vi.shape[1]).astype(int) % vi.shape[1]]) % 121])
    pal = np.array([hexc(q) for q in pick(N=['#b9c4c4', '#0f7a35', '#1c3aa6', '#9c7a24'], H=['#5d6462', '#1c3a28', '#1f2b4e', '#4e431f'], S=['#eaf6f6', '#19c46a', '#3a63f0', '#f0c040'])]); c = pal[s] * (.62 + .60 * g[:, 0][i])[..., None]; c = mix(pick(N='#3a3327', H='#15130f', S='#c98a2e'), c, e)
    return e * .0008 + ((x % 1 - .5) * (g[:, 1][i] - .5) + (y % 1 - .5) * (g[:, 2][i] - .5)) * .0011 * e, c, .14 + (1 - e) * .5 + pick(N=.03, H=.4, S=.04), np.where(e > .5, pick(N=.45, H=.25, S=.4), .1)
@mk('goldbraid', .8, 1.)
def goldbraid():
    """gilded wooden band of two plaited strands over coloured glass chips; one band to half a tile in height, four crossings to a tile"""
    U, W = uv(); y = (W * 2) % 1 - .5; h = np.zeros(U.shape, np.float32)
    for k in (0, 1):
        for ph in (0, .5):
            c0 = .27 * np.sin(2 * np.pi * (U * 2 + ph * (1 + k * 0) + k * .25)); d = np.abs(y - c0) / np.sqrt(1 + (.27 * 2 * np.pi * 2 * .4 * np.cos(2 * np.pi * (U * 2 + ph + k * .25))) ** 2 * .35); over = np.where(np.cos(2 * np.pi * (U * 4 + k * .5)) > 0, 1., .72); h = np.where(d < .066, np.where(over > .9, 1., np.where(h > .05, 0, 1.)) * np.clip(1 - (d / .062) ** 2, 0, 1) ** .5 * over + np.where(over > .9, 0, h), h)
    h = np.maximum(h, np.clip(1 - ((np.abs(y) - .455) / .045) ** 2, 0, 1) ** .5 * .9); g = sstep(.10, .25, h); f = fbm(1291, 60, 700, .8); n = 32; i = (np.floor(U * n) + np.floor(W * n) * n).astype(int); r = RNG(1292).random((n * n, 2)); pal = np.array([hexc(q) for q in pick(N=['#b4c0c0', '#10783a', '#1c3aa6'], H=['#59605e', '#1c3a28', '#1f2b4e'], S=['#eaf6f6', '#19c46a', '#3a63f0'])]); blk = (np.floor(U * 8) + 2 * np.floor(W * 2)).astype(int) % 3
    c = mix(pal[blk] * (.55 + .7 * r[:, 0][i])[..., None], ramp(h * .5 + .35, pick(N=[(0, '#7a5418'), (.5, '#cf9a38'), (1, '#eac66c')], H=[(0, '#3a2e18'), (.5, '#6f5b30'), (1, '#8d7643')], S=[(0, '#d08a20'), (1, '#ffd766')])), g); return h * .010 + f * .0001, c, np.where(g > .5, .34, .18) + pick(N=0, H=.25, S=0), g * pick(N=.88, H=.65, S=.7) + (1 - g) * .4
@mk('goldbrick', 3.3, 1.)
def goldbrick():
    """brass sheet laid over the bricks of the Phra Singh chedi: plates of 55 x 41 cm, each seam a pair of thin beaten ridges that breaks off and starts again, soft dents and creases, faint rain streaks"""
    nx, ny, W_, H_ = 6, 8, .55, .4125; U, W = uv(); g = RNG(1330); sh = g.random(ny); y = W * ny; row = np.floor(y).astype(int); x = U * nx + sh[row]; col = np.floor(x).astype(int) % nx; u, v = x % 1, y % 1; i = col + row * nx; q = g.random((nx * ny, 7))
    f = lambda d: np.exp(-((np.abs(d) - .011) / .0042) ** 2) - .6 * np.exp(-(d / .006) ** 2)      # two ridges with a groove between them
    n1 = fft_noise(1331, 5, 30, .9, (1, 1)); wob = fbm(1332, 10, 60, 1.4) * .003; bx = np.minimum(u, 1 - u) * W_ + wob; by = np.minimum(v, 1 - v) * H_ + wob; jl = np.where(u < .5, (col - 1) % nx, col) + row * nx; jr = col + np.where(v < .5, (row - 1) % ny, row) * nx
    kx = sstep(.42, .62, q[jl, 0] + n1 * .22 - .1) * sstep(.03, .09, np.minimum(v, 1 - v)); ky = sstep(.10, .34, q[jr, 1] + n1 * .30 - .1); seam = np.maximum(f(bx) * kx, f(by) * ky); line = np.maximum(np.exp(-(bx / .004) ** 2) * kx, np.exp(-(by / .004) ** 2) * ky)
    m, s = fbm(1333, 5, 34, 1.8), fft_noise(1334, 40, 700, .7, (12, 1)); cr = 1 - np.clip(np.abs(fbm(1335, 9, 34, 1.3)) * 3.1, 0, 1); w = sstep(.1, .6, fbm(1336, 2, 8, 1.4)); d15 = fft_noise(1337, 12, 30, .4); st = drips(1338)
    h = ((u - .5) * (q[i, 3] - .5) * W_ + (v - .5) * (q[i, 4] - .5) * H_) * .010 + m * .0021 + d15 * .0009 + cr ** 2 * .0022 * w + seam * .0013
    c = pick(N=flat('#ecca84') * (1 + (q[i, 5] - .5) * .04 + m * .015)[..., None], H=ramp(.5 + (q[i, 5] - .5) * .3 + m * .1, [(0, '#4b3f22'), (.5, '#786538'), (1, '#a18a52')]), S=ramp(.5 + (q[i, 5] - .5) * .2, [(0, '#eda22c'), (1, '#ffd766')])); c = mix(c, c * .52, np.clip(line, 0, 1) * pick(N=.30, H=.7, S=.5)); c = mix(c, pick(N='#a8803a', H='#2f3228', S='#e09a30'), st * pick(N=.10, H=.6, S=0)); run = u01(fft_noise(1341, 3, 90, 1.1, (1, 16)), .02, .75) * u01(fbm(1342, 1, 7), -.5, .35) * pick(N=0, H=.88, S=0); c = mix(c, '#4f3520', run); ve = np.exp(-(np.minimum(bx, by) / .020) ** 2) * u01(fbm(1340, 3, 60, 1.1), -.05, .55) * pick(N=0, H=.75, S=0); c = mix(c, '#4a6654', ve)
    return h, c, np.clip(pick(N=.19, H=.27, S=.27) + m * .035 + s * pick(N=.004, H=.012, S=.012) + line * .06 + st * pick(N=.05, H=.3, S=0) + ve * pick(N=.18, H=.35, S=.35) + run * .20 + pick(N=0, H=.14, S=0), .13, 1), np.clip(1 - ve - run * .45 - st * pick(N=.05, H=.4, S=0), 0, 1) * pick(N=1., H=.85, S=.8)
def _stroke(H, K_, P, r, z, k=0., groove=.28):
    """round strip along P (n,2) in tile units, half width r (n), pressed into the height field H (tile wraps); K_ keeps which stroke is on top"""
    R = H.shape[0]; P = np.asarray(P, float) * R; r = np.broadcast_to(r, (len(P),)) * R
    for i in range(len(P) - 1):
        a, b, ra, rb = P[i], P[i + 1], r[i], r[i + 1]; m = max(ra, rb) + 1.5; x0, x1 = int(min(a[0], b[0]) - m), int(max(a[0], b[0]) + m) + 1; y0, y1 = int(min(a[1], b[1]) - m), int(max(a[1], b[1]) + m) + 1
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); d = b - a; L2 = d @ d + 1e-9; t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1); w = ra + (rb - ra) * t; s = ((X - a[0]) * -d[1] + (Y - a[1]) * d[0]) / np.sqrt(L2); e = np.hypot(X - a[0] - d[0] * t, Y - a[1] - d[1] * t); q = e / np.maximum(w, .4); h = np.sqrt(np.clip(1 - q * q, 0, 1)) * (1 - groove * np.exp(-((s / np.maximum(w, .4) - .30) / .16) ** 2)) * (w / R) * 1.15 + z; h = np.where(q < 1, h, 0)
        ix, iy = np.arange(x0, x1) % R, np.arange(y0, y1) % R; o = H[np.ix_(iy, ix)]; H[np.ix_(iy, ix)] = np.maximum(o, h)
def _curl(p, a, L, hand, n=11, turn=.95):
    """comma leaf: leaves p in direction a, swings round and rolls up"""
    t = np.linspace(0, 1, n); an = a + hand * (2 * np.pi * turn) * t ** 1.7; st_ = L * (1 - .72 * t); d = np.stack([np.cos(an), np.sin(an)], 1) * st_[:, None] / n * 1.6; return np.asarray(p) + np.r_[[(0, 0)], np.cumsum(d, 0)[:-1]]
@mk('goldvine', 1.6, 1.)
def goldvine():
    """gable of Viharn Luang, Wat Chedi Luang: gilded carving, wheels of vines thick with rolled comma leaves, almost closed; chips of white, green and blue mirror in the gaps"""
    g = RNG(1370); H = np.zeros((C.R, C.R), np.float32); Cc = []; dist = lambda p, q: np.hypot(*(np.abs((p - q + .5) % 1 - .5).T))
    for r, tr in ((.170, 60), (.135, 200), (.105, 500), (.080, 900), (.060, 1500), (.044, 2200)):
        for _ in range(tr):
            p = g.random(2)
            if not Cc or (dist(np.array([c[:2] for c in Cc]), p) > np.array([c[2] for c in Cc]) + r * .97).all(): Cc.append((*p, r))
    for i, (x, y, r) in enumerate(Cc):
        hd = 1 if i % 2 else -1; a0 = g.random() * 6.28; n = 30; t = np.linspace(0, 1, n); an = a0 + hd * 2 * np.pi * 1.25 * t; rad = r * (.92 * (1 - t) ** .8 + .10); P = np.c_[x + np.cos(an) * rad, y + np.sin(an) * rad]; T = np.gradient(P, axis=0); ta = np.arctan2(T[:, 1], T[:, 0]); _stroke(H, None, P, r * (.075 - .025 * t), .0075)
        for k, q in enumerate(np.linspace(.02, .90, 15 if r > .1 else 11)):
            j = int(q * (n - 1)); s = 1 if k % 2 else -1; L = r * (.95 - .50 * q) * (1.05 if s * hd < 0 else .85); u = _curl(P[j], ta[j] + s * .50, L, s, 11, .85 + .2 * g.random()); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 11), [0, .30, .70, 1], [.055, .125, .080, .095]), .0015 + .003 * g.random())
        _stroke(H, None, np.array([P[-1], P[-1] + 1e-4]), r * .13, .006, groove=0)
    for _ in range(6500):                                                          # fill what is still open
        p = g.random(2); j, i = (p * C.R).astype(int)
        if H[i, j] > 0: continue
        L = .045 + .045 * g.random(); s = 1 if g.random() < .5 else -1; u = _curl(p, g.random() * 6.28, L, s, 10, .75); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 10), [0, .30, .70, 1], [.05, .120, .080, .095]), -.0015 * g.random())
    U, W = uv(); h = blur(H, .0006); n = 110; ix = (np.floor(U * n) + np.floor(W * n) * n).astype(int); r = g.random((n * n, 2)); _, _, vi, _, _ = voro(9, 9, 1371, .9); s = np.searchsorted([.52, .84], RNG(1372).random(81)[vi]); pal = np.array([hexc(q) for q in pick(N=['#c3cbc6', '#2f7a3c', '#33469a'], H=['#5b615c', '#22402c', '#262f4e'], S=['#eaf6f6', '#19c46a', '#3a63f0'])])
    e = sstep(.0, .0022, H); f, m = fbm(1373, 60, 800, .8), fbm(1374, 2, 20, 1.3); occ = np.clip((blur(H, .008) - H) / .0045, 0, 1); hh = np.clip(H / .0185, 0, 1); deep = sstep(.0, .06, blur(e, .006) - e * .0) ; gr = pal[s] * (.70 + .70 * r[:, 0][ix])[..., None] * (.95 - .35 * occ)[..., None]
    au = ramp(hh * 1.0 + .04 - occ * .60 + m * .06 + f * .03, pick(N=[(0, '#4a3216'), (.22, '#86642c'), (.45, '#b99247'), (.75, '#cfab5e'), (1, '#dcbd74')], H=[(0, '#1f1a10'), (.4, '#51452a'), (.8, '#7d6b41'), (1, '#93804f')], S=[(0, '#b87018'), (.5, '#ffbe3c'), (1, '#ffdf80')])); wr = u01(m + f * .3, .75, 1.5) * pick(N=.35, H=.9, S=0); au = mix(au, pick(N='#7a6a4a', H='#2b2a20', S='#ffbe3c'), wr)
    return h * 1.35 + f * .0001, mix(gr, au, e), np.where(e > .5, .36 + occ * .25 + wr * .3, .16 + occ * .4) + pick(N=0, H=.18, S=0), np.where(e > .5, .88 - wr * .5 - occ * .35, .35) * pick(N=1, H=.75, S=.85)
@mk('goldscale', .6, .5)
def goldscale():
    """skin of the gilded nagas of Wat Chedi Luang: small overlapping scales, green-gold, each with a thin raised rim and a dark gap"""
    U, W = uv(); n = 12; h = np.zeros(U.shape, np.float32); idx = np.zeros(U.shape, int)
    for k in (2, 1, 0):                                                           # rows overlap downwards
        y = W * n * 1.0 + k; row = np.floor(y); x = U * n + (row % 2) * .5; fx, fy = (x % 1) - .5, (y % 1) + 0.; yy = fy + (k - 1) * 0
    y = W * n; best = np.full(U.shape, 9., np.float32)
    for k in (-1, 0, 1):
        row = np.floor(y) + k; x = U * n + (row % 2) * .5; fx = (x % 1) - .5; fy = y - row; d = np.hypot(fx / .56, np.maximum(fy - .55, -.55 * 0 + (fy - .55) * .35) / .82); in_ = (d < 1) & (fy > -.2); v = np.where(in_, 1 - (fy - .2) * .30 + k * -.30, -9); up = v > h; h = np.where(up, v, h); best = np.where(up, d, best); idx = np.where(up, (np.floor(x) % n + (row % n) * n).astype(int), idx)
    g = RNG(1381).random((n * n, 2))[idx]; rim = np.exp(-((best - .84) / .07) ** 2); gap = sstep(.90, .99, best); f, m = fbm(1382, 40, 500, .8), fbm(1383, 2, 12, 1.4); rib = np.exp(-(((U * n + (np.floor(y) % 2) * .5) % 1 - .5) / .06) ** 2) * (best < .75)
    c = ramp(.45 + (g[..., 0] - .5) * .35 + rim * .35 - gap * .6 + m * .10 + rib * .15, pick(N=[(0, '#3f3514'), (.35, '#8f7a34'), (.6, '#b99c4a'), (1, '#dcc478')], H=[(0, '#1c1a0f'), (.5, '#55502f'), (1, '#837a4c')], S=[(0, '#c88a20'), (1, '#ffe07a')])); return h * .004 + rim * .0016 - gap * .003 + rib * .0006 + f * .00008, c, .34 + gap * .3 + m * .04 + pick(N=0, H=.2, S=0), np.clip(.9 - gap * .6, 0, 1) * pick(N=1, H=.75, S=.85)
from .tex import rooftile as _roof, gilt as _gilt
@mk('greytile', 1., 1.)
def greytile():
    """clay or wooden tiles of an old Lanna roof, weathered to grey-brown"""
    h, c, r, m = _roof(); l = (c * np.array([.2126, .7152, .0722])).sum(-1)[..., None]; l = l / l.mean(); return h, np.clip(mix(c * np.array([.80, .95, 1.20]), l * np.array(pick(N=[.44, .412, .390], H=[.285, .272, .25], S=[.8, .6, .55])), pick(N=.86, H=.9, S=.5)), 0, 1), r, m
@mk('palegilt', 1., 1.)
def palegilt():
    """gold leaf of the finials of Wat Phan Tao: old, rubbed, pale and silvery"""
    h, c, r, m = _gilt(); l = (c * np.array([.2126, .7152, .0722])).sum(-1)[..., None]; w = u01(fbm(1391, 3, 60, 1.2), -.2, .9)[..., None]; c = mix(c, l * np.array([1.14, 1.06, .82]), .72); c = mix(c, l * .50 * np.array([1.12, 1., .86]), w * pick(N=.72, H=.9, S=0)); return h, np.clip(c * 1.06, 0, 1), np.clip(r + .16 + w[..., 0] * .22, 0, 1), m * pick(N=.72, H=.7, S=.8) * (1 - .45 * w[..., 0])
@mk('blacklattice', .5, 1.)
def blacklattice():
    """stencilled strip of the corner pilasters of the city pillar hall: black ground, white net of rounded diamonds with a cross-shaped flower in each; two to a tile"""
    U, W = uv(); n = 3; x, y = U * n, W * n; f = fbm(1395, 40, 500, .8); fx, fy = x % 1 - .5, y % 1 - .5; a, b = np.abs(fx), np.abs(fy); net = np.abs(a + b - .5 + .045 * np.cos(4 * np.pi * (fx - fy)) * np.cos(4 * np.pi * (fx + fy))); r, t = np.hypot(fx, fy), np.arctan2(fy, fx); fl = r - (.17 + .075 * np.cos(4 * t)); k2 = np.hypot(.5 - a, .5 - b); knot = np.minimum(k2 - .085, 9)
    d = np.minimum(np.minimum(net - .040, fl), knot); d = np.maximum(d, .035 - r); w = sstep(.012, -.006, d + f * .010); wr = u01(f, .8, 1.6) * pick(N=.4, H=1., S=0); c = mix(flat(pick(N='#24211f', H='#2c2a26', S='#2a2530')), flat(pick(N='#e3e0d8', H='#8f8b7e', S='#ffffff')), w * (1 - wr)); return w * .0012 + f * .0001, c, .62 + f * .05, 0
@mk('laigold', .6, 1.)
def laigold():
    """gold gables of the city pillar hall: flat gold stencil, fine dark scrolls and leaves, almost closed"""
    k = kanok_tile(1401, 3); k2 = kanok_tile(1402, 5); f, m = fbm(1403, 60, 700, .8), fbm(1404, 2, 20, 1.3); g = np.clip(sstep(.05, .16, k) + sstep(.10, .26, k2) * .85, 0, 1); hh = np.clip(np.maximum(k, k2 * .7), 0, 1); wr = u01(m + f * .4, .8, 1.7) * pick(N=.35, H=1., S=0); au = ramp(.35 + hh * .55 + m * .08 + f * .03, pick(N=[(0, '#9a7c34'), (.5, '#cdb062'), (1, '#e6cd86')], H=[(0, '#3a321a'), (.5, '#6d5f36'), (1, '#8a7a4a')], S=[(0, '#eda22c'), (1, '#ffd766')]))
    c = mix(flat(pick(N='#3a2c16', H='#17140d', S='#7a3a20')), au, g * (1 - wr * .6)); return g * .0016 + hh * .0012 + f * .0001, c, .42 + (1 - g) * .25 + wr * .2, g * pick(N=.75, H=.5, S=.7) * (1 - wr * .6)
