"""extra materials of the city: window interiors, shop signs, creepers, glazed tiles, terrazzo"""
import os
from . import tex as X
from .tex import *
from .tex import fft_noise, fbm, u01, uv, voro, blur, warp, mix, ramp, flat, cracks, drips, pick, grime, moss, mk, C, RNG
from .geo import hexc, sstep
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
C.raw = False; _brush = X.painterly                                             # the stylish brush filter would smear writing and curtains: sheets marked by solid() skip it
def _painterly(c, h, r): raw, C.raw = C.raw, False; return (c, h, r) if raw else _brush(c, h, r)
X.painterly = _painterly
def solid(*r): C.raw = C.st == 'S'; return r
# ------------------------------------------------------------------ sheets: where the pictures lie (u0, v0, u1, v1), v upwards
def cell(i, n=4): return np.array([i % n / n, 1 - (i // n + 1) / n, (i % n + 1) / n, 1 - i // n / n])
def wide(i): return np.array([i % 4 / 4, 1 - (i // 4 + 1) / 16, (i % 4 + 1) / 4, 1 - i // 4 / 16])
def tall(i): return np.array([i / 16, 0, (i + 1) / 16, .25])
ROOM = dict(curtain=(0, 1, 2), blind=(3, 4), office=(5,), dark=(6, 7), shop=(8, 9, 10, 11), poster=(12, 13), lit=(14, 15))
@mk('cityroom', 1., 1.)
def cityroom():
    """sixteen views through a window or into a shop, as seen on the glass"""
    R, st = C.R, C.st; U, W = uv(); q = R // 4; H = np.zeros((R, R), np.float32); Cc = np.zeros((R, R, 3), np.float32); Ro = np.zeros((R, R), np.float32); y, x = np.mgrid[0:q, 0:q].astype(np.float32) / q; n1, n2, f = (fbm(s, *a) for s, a in ((1201, (2, 40, 1.3)), (1202, (8, 200, 1.1)), (1203, (60, 900, .7))))
    fab = [hexc(h) for h in pick(N=['#b7ab95', '#7d8f86', '#a7624f'], H=['#5d574a', '#4a4f49', '#4b322b'], S=['#f6e7cf', '#f08a5d', '#e3b661'])]
    for i in range(16):
        g = RNG(1210 + i); sl = (slice(i // 4 * q, (i // 4 + 1) * q), slice(i % 4 * q, (i % 4 + 1) * q)); a, b, e = n1[sl], n2[sl], f[sl]
        c = mix(pick(N='#101619', H='#050606', S='#3a1a30'), pick(N='#232d30', H='#0f1110', S='#7a4258'), np.clip(1 - y * 1.5, 0, 1) * .8 + a * .12); r = np.full_like(y, pick(N=.07, H=.30, S=.10))
        def put(m, col, c=None): return None
        if i in ROOM['dark'] and i == 7 or i in ROOM['office']:                 # furniture against the light
            for k in range(7): x0, w, h = g.random() * .9, .06 + g.random() * .16, .08 + g.random() * .34; m = (x > x0) & (x < x0 + w) & (y > 1 - h); c = np.where(m[..., None], c * (.45 + .3 * g.random()), c)
        if i in ROOM['office']:
            for k in range(3): m = sstep(.0, .012, .035 - np.abs(y - .10 - .09 * k)) * sstep(0, .02, .30 - .06 * k - np.abs(x - .5)); c = mix(c, pick(N='#c8d2c4', H='#1a1f1c', S='#ffeec0'), m * (.75 - .2 * k))
        if i in ROOM['curtain'] or i == 15 or i in (0,):
            col = fab[i % 3]; k = 30 + 10 * (i % 3); fo = .5 + .5 * np.sin((x + a * .012) * k + 1.3 * np.sin(x * 9 + i)); L, Rr = ((.30, .24), (.52, .46), (.12, .42), (.30, .26))[min(i, 3)]; w = a * .02 + pick(N=.0, H=.07, S=0) * b + .05 * np.sin(y * 3.1) * (i == 0); m = np.maximum(sstep(.0, .012, L + w - x), sstep(0, .012, x - (1 - Rr) + w)) * sstep(0, .02, .97 + pick(N=0, H=.12, S=0) * b - y)
            sh = (.30 + .42 * fo ** pick(N=1.3, H=1.6, S=.8))[..., None]; c = mix(c, col * sh * pick(N=.85, H=.55, S=1.25), m); r = np.where(m > .5, r + .03, r)
        if i in ROOM['blind']:
            n = pick(N=30, H=26, S=14); fy = y * n % 1; h = (.62, .97)[i - 3]; t = pick(N=0, H=.10, S=0) * (x - .3) * (i == 3); m = (y + t < h) * sstep(.02, .10, x) * sstep(.02, .10, 1 - x); lost = (g.random(n + 9) < pick(N=.0, H=.22, S=0))[np.clip((y * n).astype(int), 0, n)]; m = m * (1 - lost); c = mix(c, hexc(pick(N='#a9aaa2', H='#4b4a42', S='#ffe7cf')) * (.34 + .50 * sstep(.0, .9, fy))[..., None] * (1 - .5 * sstep(.88, .98, fy))[..., None], m)
        if i in ROOM['shop']:                                                  # shelves full of goods; the horror version is nearly empty
            c = mix(pick(N='#3b3a36', H='#11110f', S='#7b3d63'), pick(N='#5f5b52', H='#1e1d1a', S='#a75a78'), 1 - y); rows = pick(N=5, H=5, S=4) - (i % 2); top = .07; hh = (1 - top) / rows; pal = pick(N=['#b8472f', '#d9a441', '#3f6d4a', '#c9c3b2', '#35506e', '#8c5a34', '#d9d2c2', '#7a2e3a'], H=['#3a2019', '#40351c', '#20281f', '#45423a', '#1e2428', '#2e231a', '#4d493f', '#2a1719'], S=['#e8694a', '#d8a23c', '#1f8a86', '#f6e7cf', '#6b3048', '#f08a5d', '#ffe6b8', '#b8405a'])
            for k in range(rows):
                y1 = top + (k + 1) * hh; xx = .03
                while xx < .95:
                    w = (.025 + g.random() * .07) * pick(N=1, H=1.2, S=1.5); h = hh * (.35 + .5 * g.random())
                    if g.random() < pick(N=.93, H=.28, S=.95):
                        col = hexc(pal[g.integers(8)]) * (.45 + .4 * g.random()) * (.65 + .35 * (1 - k / rows)); m = (x > xx) & (x < xx + w * .93) & (y < y1 - .012) & (y > y1 - h); rd = np.clip((x - xx) / w, 0, 1); c = np.where(m[..., None], col * (.72 + .5 * np.sin(rd * np.pi) * (g.random() > .4) + .1 * (g.random() < .5))[..., None], c)
                        if g.random() < .6: m2 = m & (np.abs(y - (y1 - h * .5)) < h * .14); c = np.where(m2[..., None], mix(c, '#efe6d2', .45 if C.st != 'H' else .12), c)
                    xx += w
                m = np.abs(y - y1 + .004) < .009; c = np.where(m[..., None], hexc(pick(N='#8d8573', H='#2b2822', S='#ffd9a0')) * .8, c); sh = sstep(.10, .0, y - (y1 - hh)) * (y > y1 - hh); c = c * (1 - .45 * sh)[..., None]
            for xx in (.015, .5, .985): c = np.where((np.abs(x - xx) < .010)[..., None], hexc(pick(N='#6d6658', H='#24211c', S='#ffd9a0')) * .7, c)
            r = np.full_like(y, .62)
        if i in ROOM['poster']:                                               # painted film boards: sky, hills, two figures
            sky = ramp(y, pick(N=[(0, '#27446b'), (.45, '#c98a5a'), (.7, '#7d3b2f'), (1, '#2a1a1c')], H=[(0, '#1a2126'), (.45, '#54473a'), (.7, '#33211d'), (1, '#120d0d')], S=[(0, '#6b3048'), (.45, '#e8694a'), (.7, '#ffc55a'), (1, '#6b3048')])); hill = .55 + .10 * np.sin(x * 5 + i * 2) + a * .03; c = mix(sky, sky * .35, y > hill)
            for hx, hs, s in ((.32, 1., 1), (.64, .86, -1)):
                hx += .06 * (i == 13); d = np.hypot((x - hx) * 1.15, y - (.53 - .12 * hs)) / (.105 * hs); body = np.hypot((x - hx) * .9, np.maximum(y - .62, 0) * 0 + (y - .92) * .55) / (.23 * hs); m = np.maximum(sstep(1.03, .97, d), sstep(1.03, .97, body)); lit = sstep(-.10, .12, (x - hx) * s); c = mix(c, mix(pick(N='#4a2b20', H='#1c1512', S='#6b3048'), pick(N='#d7a174', H='#5b4c3c', S='#ffd3a0'), lit * np.where(d < 1.02, 1, .6)), m)
            m = (y > .80) & (y < .93) & (np.abs(x - .5) < .40); c = np.where(m[..., None], mix(c, pick(N='#e8c65a', H='#6a5a30', S='#f6e7cf'), (sstep(-.2, .1, np.sin(x * 60 + np.sin(x * 23) * 2)) * .85)), c); r = np.full_like(y, .7)
        if i in ROOM['lit']:
            lit = ramp(y, pick(N=[(0, '#e9c98e'), (.5, '#c99a5e'), (1, '#6d4c30')], H=[(0, '#5b6a4a'), (.5, '#3a4a38'), (1, '#161c17')], S=[(0, '#ffe9a8'), (.5, '#ffbe6b'), (1, '#e07a5a')])); m = np.ones_like(y) if i == 14 else 1 - np.maximum(sstep(.0, .012, .30 + a * .02 - x), sstep(0, .012, x - .74 + a * .02)); c = mix(c * (1 if i == 15 else 1) + (.12 if i == 15 and C.st != 'H' else 0), lit, m * .92)
            for k in range(5): x0, w, h = .1 + g.random() * .7, .05 + g.random() * .12, .1 + g.random() * .3; mm = (x > x0) & (x < x0 + w) & (y > 1 - h); c = np.where((mm & (m > .5))[..., None], c * .4, c)
        if C.st == 'S' and i not in ROOM['shop'] + ROOM['poster']: d = (x * .8 + y) % 1.0; c = mix(c, '#f3c9a0', (sstep(.42, .43, d) * sstep(.60, .59, d) + sstep(.66, .67, d) * sstep(.70, .69, d)) * .20)
        gr = np.clip(u01(a * .8 + b * .35 + (y - .5) * .5, .1, 1.1), 0, 1) * pick(N=.16, H=.55, S=.0) + sstep(.06, 0, np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))) * pick(N=.18, H=.4, S=0); c = mix(c, pick(N='#8d8674', H='#33322b', S='#ffffff'), gr); r = np.clip(r + gr * .6 + e * .01, .03, 1); Cc[sl], Ro[sl] = c, r
    return solid(H, np.clip(Cc, 0, 1), Ro, np.zeros_like(H))
@mk('citysign', 1., 1.)
def citysign():
    """faces of shop signs: writing and border come from data/city_signs.npz, the colours from the style"""
    d = np.load(os.path.join(DATA, 'city_signs.npz')); R = C.R; k = 2048 // R if R < 2048 else 1; A, E = (d[n].astype(np.float32) / 255 for n in 'ae'); A, E = (a.reshape(2048 // k, k, 2048 // k, k).mean((1, 3)) for a in (A, E)); A, E = (np.repeat(np.repeat(a, R // len(a), 0), R // len(a), 1) for a in (A, E))
    pal = pick(N=[('#b3241c', '#f6e27a', '#f2f0e6'), ('#f1efe6', '#1c3f86', '#c0281f'), ('#17498c', '#f4f3ea', '#e9c63c'), ('#e8c034', '#b01f1a', '#1b4a32'), ('#1f6a45', '#f3f1e4', '#e6c84a'), ('#f4f2ea', '#a81f1f', '#2c6a45'), ('#5a2b1c', '#e9c98a', '#c69a4e'), ('#26262a', '#f0eee6', '#c9a552')], H=[('#4a1b16', '#8f8455', '#77746a'), ('#7c796c', '#2a3340', '#4d2a24'), ('#27323c', '#86847a', '#6e6438'), ('#6c6034', '#3f1a16', '#28332a'), ('#2a3a2f', '#7f7d70', '#6b6238'), ('#85826f', '#4a1f1b', '#33402f')], S=[('#e8694a', '#f6e7cf', '#d8a23c'), ('#f6e7cf', '#6b3048', '#e8694a'), ('#1f8a86', '#f6e7cf', '#d8a23c'), ('#d8a23c', '#6b3048', '#f6e7cf'), ('#6b3048', '#ffd98a', '#e8694a'), ('#f6e7cf', '#b8405a', '#d8a23c')]); g = RNG(1301); c = np.zeros((R, R, 3), np.float32)
    def fill(s, i): p = pal[(i * 5 + i // 3) % len(pal)]; c[s] = mix(mix(flat_(p[0], c[s].shape), hexc(p[2]), E[s]), hexc(p[1]), A[s])
    def flat_(h, sh): return np.broadcast_to(hexc(h), sh).astype(np.float32)
    for i in range(48): fill((slice(i // 4 * R // 16, (i // 4 + 1) * R // 16), slice(i % 4 * R // 4, (i % 4 + 1) * R // 4)), i)
    for i in range(16): fill((slice(3 * R // 4, R), slice(i * R // 16, (i + 1) * R // 16)), i + 3)
    n, f = fbm(1302, 3, 90, 1.2), fbm(1303, 60, 900, .7); di = np.clip(u01(n, .1, 1.) * .5 + drips(1304) * .8, 0, 1) * pick(N=.45, H=1.1, S=.0); c = mix(c, c * hexc('#6d6557'), np.clip(di, 0, .9)); pe = u01(n + f * .3, pick(N=.95, H=.42, S=9), pick(N=1.1, H=.55, S=10)); c = mix(c, mix('#6d6a64', '#5d3a25', u01(f)) * pick(N=1, H=.6, S=1), pe); return solid(A * .0012 - pe * .0006, c, pick(N=.42, H=.7, S=.45) + di * .2 + f * .03 + pe * .2, np.zeros_like(n))
@mk('cityleaf', 1., 1., mask=True)
def cityleaf():
    """four sprays: 0 creeper, 1 creeper with gaps, 2 bougainvillea, 3 grass and fern; stems grow from the bottom"""
    R = C.R; q = R // 2; H = np.zeros((R, R), np.float32); A = np.zeros((R, R), np.float32); c = np.zeros((R, R, 3), np.float32) + hexc(pick(N='#4c6a2c', H='#2b301f', S='#2f9a72')).astype(np.float32); lf = [[hexc(x) for x in L] for L in (pick(N=['#3f5f22', '#5d7d2f', '#7b9440', '#8d9a4a'], H=['#1f2616', '#30341f', '#4a4528', '#54432a'], S=['#1d7d6a', '#2fa57c', '#6cc98a', '#b5e08a']), pick(N=['#c22a78', '#d9438d', '#a81f66', '#5d7d2f'], H=['#4b1f33', '#5a2a3d', '#33291f', '#30341f'], S=['#b8405a', '#f08a5d', '#d8a23c', '#2fa57c']))]
    def leaf(ox, oy, cx, cy, L, w, ang, col, z, shape=.8):
        x0, x1, y0, y1 = (int(np.clip(v, 0, q)) for v in ((cx - L) * q, (cx + L) * q + 1, (cy - L) * q, (cy + L) * q + 1))
        if x1 - x0 < 2 or y1 - y0 < 2: return
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32); X, Y = (X + .5) / q - cx, (Y + .5) / q - cy; s, k = math.sin(ang), math.cos(ang); u, v = (X * s - Y * k) / L, (X * k + Y * s) / L; hw = w * np.sqrt(np.clip(u, 0, 1)) * np.clip(1 - u, 0, 1) ** shape * 1.9; d = hw - np.abs(v); m = (d > 0) & (u > 0) & (u < 1); sl = (slice(oy + y0, oy + y1), slice(ox + x0, ox + x1)); vein = sstep(.0, .035, np.abs(v)); sh = .72 + .28 * vein - .22 * sstep(.0, .2, -v * np.sign(k + .01)) + .18 * u; c[sl] = np.where(m[..., None], col * sh[..., None], c[sl]); A[sl] = np.maximum(A[sl], m); H[sl] = np.where(m, z + .004 * np.sqrt(np.clip(d / np.maximum(hw, 1e-3), 0, 1)) - .001 * (1 - vein), H[sl])
    big = pick(N=1., H=.95, S=1.5)
    for k in range(4):
        g = RNG(1400 + k); ox, oy = k % 2 * q, k // 2 * q
        if k < 3:
            n = int((150, 80, 170)[k] * pick(N=1, H=.62, S=.5)); st_ = [(.5 + g.normal() * .05, 1.0, g.normal() * .5) for _ in range(5)]
            for a in range(5):                                                 # stems first
                x, y, t = .5 + (a - 2) * .09, 1., (a - 2) * .28
                for i in range(26): leaf(ox, oy, x, y, .05, .10, t, hexc(pick(N='#5b4a33', H='#2a241b', S='#6b3048')), .001, .1); x += math.sin(t) * .036; y -= math.cos(t) * .036; t += g.normal() * .22
            for i in range(n):
                rr = np.sqrt(g.random()) * .44; an = g.random() * 2 * np.pi; x, y = .5 + rr * math.cos(an), .5 + rr * math.sin(an) * 1.02; L = (.10 + .05 * g.random()) * big; p = lf[1] if k == 2 and g.random() < .8 else lf[0]; leaf(ox, oy, x, y, L if k < 2 else L * .75, (.42, .36, .50)[k], math.atan2(x - .5, -(y - .62)) + g.normal() * .7, p[g.integers(4)] * (.55 + .6 * i / n), .002 + .010 * i / n)
        else:
            for i in range(int(95 * pick(N=1, H=.9, S=.6))): b = (g.random() - .5) * .34; leaf(ox, oy, .5 + b, .995, .45 + .5 * g.random(), .030 * big + .012 * g.random(), b * 2.0 + g.normal() * .20, lf[0][g.integers(4)] * (.6 + .5 * g.random()) * (hexc('#e8d6a0') * 1.2 if g.random() < pick(N=.2, H=.7, S=.1) else 1), .002 + .006 * i / 90, .5)
    n = fbm(1410, 30, 500, .8); return H, np.clip(c * (1 + n[..., None] * pick(N=.08, H=.14, S=.02)), 0, 1), np.full((R, R), pick(N=.55, H=.75, S=.5), np.float32), np.zeros((R, R), np.float32), A
def _tiles(n, joint, seed, wob=.0006): U, W = uv(); x, y = U * n, W * n; i = ((np.floor(x) + np.floor(y) * n).astype(int)) % (n * n); d = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) / n + fbm(seed, 8, 160) * wob; return sstep(joint * .6, joint * 1.5, d), i, x % 1 - .5, y % 1 - .5, RNG(seed + 1).random((n * n, 4))
@mk('citytile', 2., 1.)
def citytile():
    """white glazed wall tiles, 10 cm; the tint gives the colour"""
    n = pick(N=20, H=20, S=12); e, i, fx, fy, g = _tiles(n, pick(N=.0011, H=.0013, S=.0035), 1501); m, f = fbm(1503, 2, 40, 1.3), fbm(1504, 60, 900, .7); lost = (g[:, 3] < pick(N=0, H=.028, S=0))[i]; c = mix(pick(N='#e6e4dc', H='#85826f', S='#fff6ea'), pick(N='#f7f6f1', H='#a8a592', S='#ffffff'), g[:, 0][i]); cr = cracks(1505, 6, .004) * pick(N=.15, H=1, S=0); c = mix(c, c * .45, cr); st_ = np.clip(u01(m, .1, 1) * .5 + drips(1506) * .8, 0, 1) * pick(N=.22, H=1, S=0); c = mix(c, c * hexc('#5d4a30') * 1.2, np.clip(st_, 0, .85)); e = e * (1 - lost); c = mix(pick(N='#a9a496', H='#4b473b', S='#e9c7b0'), c, e); h = e * .0016 + e * (fx * (g[:, 1][i] - .5) + fy * (g[:, 2][i] - .5)) * .0012 + f * .00002; return h, c, np.clip(np.where(e > .5, pick(N=.14, H=.42, S=.18), .85) + st_ * .3 + f * .01, 0, 1), np.zeros_like(f)
@mk('cityterrazzo', 2.4, 1.)
def cityterrazzo():
    """polished terrazzo in 60 cm fields, for corridors and halls"""
    n = pick(N=4, H=4, S=3); e, i, fx, fy, g = _tiles(n, .0012, 1511, .0002); f1, f2, j, *_ = voro(150, 150, 1513, .95); k = RNG(1514).random((22500, 2)); m, f = fbm(1515, 1, 18, 1.3), fbm(1516, 60, 900, .7); base = mix(pick(N='#a8a698', H='#4c4b42', S='#ffe4cf'), pick(N='#bebcae', H='#646256', S='#fff3e0'), g[:, 0][i]); chip = ramp(k[:, 0][j], pick(N=[(0, '#5d5a52'), (.4, '#8b8576'), (.7, '#d9d5c8'), (1, '#8a5f4a')], H=[(0, '#211f1b'), (.5, '#403d35'), (1, '#6b685b')], S=[(0, '#ff8f7a'), (.4, '#d8a23c'), (.7, '#b8405a'), (1, '#6b3048')])); c = mix(base, chip, sstep(.42, .30, f1) * (k[:, 1][j] > pick(N=.35, H=.35, S=.72)) * pick(N=.75, H=.7, S=.9)); c = mix(pick(N='#8f7d4e', H='#2f2a1c', S='#d8a23c'), c, e); d = np.clip(u01(m, 0, 1) * .6 + u01(fbm(1517, 4, 90, 1.1), .3, 1) * .6, 0, 1) * pick(N=.25, H=1, S=0); c = mix(c, c * hexc(pick(N='#7d715c', H='#2a261e', S='#ffffff')), np.clip(d, 0, .85)); wet = u01(m, pick(N=9, H=.15, S=9), pick(N=10, H=.45, S=10)); r = np.clip(pick(N=.22, H=.55, S=.25) + d * .4 + f * .01, 0, 1) * (1 - wet) + .07 * wet; return e * .0004 + f * .00002 + (1 - wet) * .0002, c, r, np.zeros_like(f)

@mk('cityrender', 6., 1.)
def cityrender():
    """painted render for large walls, white: the tint gives the colour. Calm on purpose, stains are modelled where water runs"""
    n, m, f = fbm(1601, 1, 7, 1.5), fbm(1602, 6, 60, 1.3), fbm(1603, 120, 900, .6); c = ramp(n * .28 + m * .10 + .5, pick(N=[(0, '#d6d2c6'), (.5, '#e4e1d7'), (1, '#efece4')], H=[(0, '#6f6d63'), (.5, '#837f74'), (1, '#969285')], S=[(0, '#fbf1ea'), (.5, '#fff9f2'), (1, '#ffffff')])); cr = cracks(1604, 5, .0014, .02) * pick(N=.35, H=.9, S=0); w = u01(fbm(1605, 2, 30, 1.2, (1, 12)), .0, 1.7) * pick(N=.15, H=.42, S=0); c = mix(c, c * hexc(pick(N='#8d877a', H='#35352e', S='#ffffff')), np.clip(w, 0, .8)); c = mix(c, c * .45, cr); tr = fbm(1606, 20, 200, .9, (1, 1)); return n * .0010 + m * .0007 + tr * .00025 + f * .00016 - cr * .0012, c, np.clip(pick(N=.80, H=.86, S=.78) + f * .03, 0, 1), np.zeros_like(f)
@mk('citybrick', 3., 1.)
def citybrick():
    """even brown-red facing brick of the 1980s; tone drifts slowly, no odd single bricks"""
    nx, ny = pick(N=(12, 42), H=(12, 42), S=(8, 22)); from .tex import _wall; e, i = _wall(nx, ny, 1611, pick(N=.0022, H=.0026, S=.0040), pick(N=.0006, H=.0012, S=.0016)); g = RNG(1612).random((nx * ny, 4)); n, m, f = fbm(1613, 1, 6, 1.5), fbm(1614, 8, 120, 1.2), fbm(1615, 120, 900, .6); k = g[:, 0][i]; c = ramp(.5 + (k - .5) * pick(N=.30, H=.34, S=.5) + n * .22 + m * .07, pick(N=[(0, '#7d4434'), (.5, '#96543f'), (1, '#ab674e')], H=[(0, '#43291f'), (.5, '#563629'), (1, '#694637')], S=[(0, '#cf5a44'), (.5, '#e06b4e'), (1, '#ec835f')])); c = c * (1 + f[..., None] * pick(N=.06, H=.09, S=0)); d = u01(fbm(1616, 2, 34, 1.2, (1, 12)), .0, 1.8) * pick(N=.20, H=.55, S=0); c = mix(c, c * hexc(pick(N='#6f665c', H='#24221d', S='#ffffff')), np.clip(d, 0, .85)); lost = (g[:, 3] < pick(N=0, H=.018, S=0))[i]; mo = mix(pick(N='#8d7565', H='#3d352c', S='#f3cfa6'), pick(N='#a18a78', H='#4d443a', S='#f7dcb8'), u01(m)); e2 = e * (1 - lost); c = mix(mo * (1 - .35 * lost[..., None]), c, e2); return e2 * (.0055 + g[:, 2][i] * .0012) + m * .0005 * e + f * .0004, c, np.clip(np.where(e2 > .5, .82, .92) + f * .03, 0, 1), np.zeros_like(f)
@mk('citycrete', 4., 1.)
def citycrete():
    """cast concrete in 1 m boards with tie holes, grey: the tint gives the colour"""
    U, W = uv(); n, m, f = fbm(1621, 1, 8, 1.5), fbm(1622, 8, 120, 1.2), fbm(1623, 120, 900, .6); y = W * 4 % 1; x = (U * 2 + (np.floor(W * 4) % 2) * .5) % 1; jt = np.maximum(sstep(.010, .002, np.minimum(y, 1 - y)), sstep(.005, .001, np.minimum(x, 1 - x))) * pick(N=1, H=1, S=0); hx, hy = (U * 4 % 1 - .5) / 1., (y - .5); tie = sstep(.028, .020, np.hypot(hx, hy)) * pick(N=1, H=1, S=0); c = ramp(n * .28 + m * .12 + .5, pick(N=[(0, '#9b978c'), (.5, '#b1ada2'), (1, '#c4c0b5')], H=[(0, '#4d4b44'), (.5, '#5f5d54'), (1, '#716e64')], S=[(0, '#f2dfd2'), (.5, '#f9ebdf'), (1, '#fff5ea')])); d = u01(fbm(1624, 2, 34, 1.2, (1, 12)), .0, 1.7) * pick(N=.22, H=.48, S=0); c = mix(c, c * hexc(pick(N='#77736a', H='#2a2a25', S='#ffffff')), np.clip(d, 0, .85)); cr = cracks(1625, 4, .0016, .02) * pick(N=.4, H=1, S=0); c = mix(c, c * .55, np.maximum(cr, np.maximum(jt * .45, tie * .6))); return n * .0012 + m * .0008 + f * .0003 - jt * .0016 - tie * .004 - cr * .0014, c, np.clip(.86 + f * .03, 0, 1), np.zeros_like(f)
@mk('mouldwall', 4., 1.)
def mouldwall():
    """white rendered parapets that have stood in fifty rainy seasons, four bands of 1 m, one over the other, 4 m long; the upper edge of every band is the edge of the wall. Band 0 nearly clean, 1 black crust and short runs, 2 runs down to the foot, 3 paint that flakes off older yellow and green coats. Colonies of black mould, dots at their rim; the tint gives the colour"""
    U, W = uv(); R = C.R; v = (1 - W) * 4; b = np.minimum(v.astype(int), 3); d = 1 - v % 1; A = np.array([.38, .88, 1.10, .95])[b]; n, m, f = fbm(4101, 1, 8, 1.5), fbm(4102, 6, 60, 1.3), fbm(4103, 120, 900, .6); s1, s2 = fbm(4104, 5, 130, 1.0, (1, 15)), fbm(4105, 30, 500, .8, (1, 7)); cl, sp = fbm(4106, 3, 24, 1.1), fbm(4107, 40, 420, .75)
    row = (np.array([14, 10, 6, 2]) * R // 16)[b]; ln = fbm(4108, 2, 70, 1.05)[row, np.arange(R)[None]]; c = ramp(n * .22 + m * .12 + .5, pick(N=[(0, '#cdc8bb'), (.5, '#dedacf'), (1, '#ebe7dd')], H=[(0, '#67655b'), (.5, '#7d7a6f'), (1, '#908c80')], S=[(0, '#fff9f2'), (1, '#ffffff')]))
    c = mix(c, c * hexc(pick(N='#a39c8a', H='#4a483e', S='#ffffff')), np.clip(u01(s1 + .5 * cl, -.2, 1.6) * .75, 0, 1) * (1 - .5 * d))      # grey film of dust and algae
    pt = fbm(4112, 4, 260, 1.02, (1.25, .8)); big = fbm(4113, 1, 7, 1.4); fl = u01(pt * .9 + big * .7 + np.array([-.62, -.85, -.62, .20])[b], .60, .66); fl2 = u01(pt * .9 + big * .7 + np.array([-.95, -1.1, -.95, -.14])[b], .60, .66); old = mix(pick(N='#cbc190', H='#5f5a3c', S='#ffffff'), pick(N='#b9c09c', H='#4f5a45', S='#ffffff'), u01(fbm(4109, 2, 9, 1.4), -.1, .1)); c = mix(c, old * (1 + f * .08)[..., None], fl * .85); c = mix(c, hexc(pick(N='#b4ac9c', H='#4c483d', S='#ffffff')) * (1 + f * .16)[..., None], fl2); rim = np.clip(fl - blur(fl, 5) if fl.any() else fl, 0, 1); c = c * (1 - .30 * rim)[..., None]
    k = 1 - sstep(.02, .20, d - .10 * ln - .05 * s2); run = (1 - sstep(-.16, .10, d - np.array([.22, .36, .56, .42])[b] - .58 * ln)) * u01(s1 + .35 * s2, -.05, .95); col = u01(np.minimum(cl, .62 + .25 * m) * .85 + sp * .66 - d * .50 - .24, .10, .55); dots = u01(sp + cl * .5 - d * .35, 1.05, 1.35) * .8; K = np.clip(np.maximum(np.maximum(k * (.75 + .35 * s2), run * .92), np.maximum(col * .95, dots)) * A * pick(N=1., H=1.12, S=0), 0, .96); gr = u01(fbm(4110, 4, 60, 1.2), .1, 1.2); mc = mix(pick(N='#2b2a25', H='#141411', S='#ffffff'), pick(N='#45483a', H='#20231a', S='#ffffff'), gr); c = mix(c, mc * (1 + f * .12)[..., None], K)
    cr = cracks(4111, 4, .0012, .03) * pick(N=.55, H=1, S=0); c = c * (1 - .5 * cr)[..., None]; return n * .0012 + m * .0008 + f * .0002 - fl * .0016 - fl2 * .0030 + K * sp * .0004 - cr * .0014, c, np.clip(.86 + f * .03 + K * .06, 0, 1), np.zeros_like(f)
@mk('cityenamel', 2., .5)
def cityenamel():
    """painted steel and aluminium, white: the tint gives the colour; rust comes in runs from the seams, not in dots"""
    n, f = fbm(1631, 1, 10, 1.4), fbm(1632, 80, 700, .7); U, W = uv(); rs = u01(fbm(1633, 3, 40, 1.1, (1, 14)) + f * .10, pick(N=1.15, H=.30, S=9), pick(N=1.5, H=1.5, S=10)); du = u01(fbm(1634, 2, 40, 1.2, (1, 8)), .1, 1.1) * pick(N=.12, H=.42, S=0); c = ramp(n * .2 + .6, pick(N=[(0, '#dddcd8'), (1, '#f1f0ec')], H=[(0, '#7f7d76'), (1, '#a3a098')], S=[(0, '#fbf3ec'), (1, '#ffffff')])); c = mix(c, c * hexc('#6d675b'), np.clip(du, 0, .8)); c = mix(c, ramp(f * .3 + n * .3 + .5, [(0, '#2f1a10'), (.5, '#58321d'), (1, '#754627')]), rs * .85); return rs * .0004 + n * .0002 + f * .00004, c, np.clip(pick(N=.40, H=.62, S=.36) + n * .05 + rs * .35, 0, 1), np.zeros_like(f)
