"""white water of streams, painted on the water itself: no cut-out strips"""
import numpy as np
from .tex import *
from .geo import sstep, hexc
from .tex import mk, C, pick, fbm, fft_noise, voro, uv, ramp, mix, u01, blur, RNG
def rank(q): n = np.empty(q.size, np.float32); n[np.argsort(q, axis=None)] = np.linspace(0, 1, q.size, dtype=np.float32); return n.reshape(q.shape)
@mk('brookfoam', 1., 1.)
def brookfoam():
    """foam on a brown stream, opaque. u = along the flow (repeats every metre), v = how much foam: 0 closed white, .5 torn lace, 1 bare water in the colour of `brookwater`. Soft edges, single bubbles, small holes"""
    U, W = uv(); y = 1 - W; big = fft_noise(2701, 3, 26, 1.3, (2.6, 1)); mid_ = fft_noise(2702, 18, 130, 1.0, (1.7, 1)); fine = fbm(2703, 90, 480, .5)
    f1, f2, i, *_ = voro(34, 48, 2704, .95); lace = 1 - sstep(.02, .30, f2 - f1); g1, g2, j, *_ = voro(120, 120, 2705, .9); small = 1 - sstep(.05, .34, g2 - g1)
    n = rank(big * .60 + mid_ * .55 + fine * .22 - lace * .22 - small * .14); d = 1.10 * np.clip(1 - y / .96, 0, 1) ** 1.05; a = sstep(-.16, .26, d - n); a = np.where(d <= .002, 0, a)
    body = u01(mid_ * .7 + big * .5 + fine * .25, -1.2, 1.2); wa = mix(pick(N='#3f3a2e', H='#15191a', S='#2f8f92'), pick(N='#665f4e', H='#2c3433', S='#58b9b4'), u01(big + mid_ * .4, -1, 1)); fo = mix(pick(N='#c3c9c7', H='#5b6664', S='#a6e6ea'), pick(N='#fbfaf6', H='#a3aca8', S='#ffffff'), body); thin = mix(wa, pick(N='#9a927f', H='#434b49', S='#8fdcd8'), .75)
    c = mix(wa, thin, sstep(0, .45, a)); c = mix(c, fo, sstep(.30, .95, a)); h = a * (.006 + .010 * body) + small * a * .0012 + mid_ * .0015; return h, c, .06 + .50 * sstep(.2, .8, a), 0
@mk('mistveil', 1., 1., mask=True)
def mistveil():
    """falling and flying white water with SOFT see-through edges (blended, not cut). Four strips over u, v = 1 at the top: 0-.25 dense veil, .25-.5 loose veil, .5-.75 rising jet (narrow above, wide below),
    .75-1 upper half: puff of spray, lower half: foam that drifts away on the water"""
    U, W = uv(); q = np.floor(U * 4).astype(int); s = U * 4 - q; e = np.abs(s * 2 - 1); big = fft_noise(2801, 6, 40, 1.1, (1, 5)); str_ = fft_noise(2802, 40, 420, .75, (1, 11)); fine = fft_noise(2803, 120, 480, .4, (1, 2.6)); cl = fft_noise(2804, 5, 60, 1.35); f1, f2, i, *_ = voro(230, 120, 2805, .95); r = RNG(2806).random(230 * 120)[i]; g1, _, j, *_ = voro(120, 60, 2807, .95); r2 = RNG(2808).random(7200)[j]
    drop = lambda k: np.maximum(sstep(.30, .10, f1) * (r < k), sstep(.24, .08, g1) * (r2 < k * .7))
    sk = fft_noise(2810, 16, 260, .55, (1, 16)); a0 = np.clip(.50 + .20 * big + .30 * str_ + .40 * sk, 0, 1) ** 1.25 * sstep(1.02, .40, e + .20 * big + .10 * sk) * sstep(0, .035, W) * sstep(1., .86, W + .05 * str_); a0 = np.maximum(a0, .8 * drop(.10 + .30 * W) * sstep(1., .75, e) * sstep(.05, .3, W) * sstep(1, .97, W))
    a1 = np.clip(.10 + .34 * big + .46 * str_ - .10 * W, 0, 1) * sstep(1.02, .45, e + .22 * big) * sstep(0, .05, W) * sstep(1., .72, W + .10 * str_); a1 = np.maximum(a1, .85 * drop(.16 + .30 * W) * sstep(1., .6, e) * sstep(1, .96, W))
    wd = .16 + .52 * W ** .8; a2 = np.clip(.18 + .72 * W + .30 * big + .34 * str_, 0, 1) * sstep(1.05, .35, e / wd + .28 * cl) * sstep(0, .14, W + .06 * str_) * sstep(1, .985, W); a2 = np.maximum(a2, .75 * drop(.10 + .22 * (1 - W)) * sstep(1., .3, e / (wd + .30)) * sstep(0, .06, W))
    x, y = s * 2 - 1, np.where(W < .5, W * 4 - 1, W * 4 - 3); rr = np.hypot(x, y); up = (1 - W * 2); p = sstep(1.0, .15, np.hypot(x * 1.05, (y - .55) * .62) + .30 * cl); puff = np.clip(p * (.50 + .35 * cl + .25 * fine), 0, 1); puff = np.maximum(puff, .85 * drop(.22) * sstep(1.0, .55, rr + .15 * cl)) * sstep(1., .90, np.abs(x)) * sstep(1., .93, np.abs(y))
    h1, h2, *_ = voro(150, 75, 2809, .95, (cl * .004, big * .004)); lace = 1 - sstep(.03, .34, h2 - h1); drift = np.clip((.95 - rr) * 1.15 + .42 * cl + .10 * fine, 0, 1); drift = np.clip(drift * .92 - .62 * (1 - lace) * sstep(1.0, .20, drift) - .10 * (1 - lace), 0, .88) * sstep(1., .86, rr + .05 * cl)
    a = np.choose(np.clip(q, 0, 3), [a0, a1, a2, np.where(W < .5, puff, drift)]); t = np.clip(a * 1.1 + .10 * big, 0, 1); t = np.where(q == 0, np.clip(.42 + .34 * sk + .26 * str_ + .14 * big, 0, 1), t); c = mix(pick(N='#a9bbc1', H='#6d7a77', S='#a9ecec'), pick(N='#fbfcfb', H='#aeb9b4', S='#ffffff'), t)
    return big * .0012 + str_ * .0006, c, np.full_like(a, .62), 0, a.astype(np.float32)
