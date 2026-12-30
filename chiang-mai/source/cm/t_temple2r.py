"""materials of the old stupas and of the halls of Chiang Man and Lok Moli, colours read from photographs"""
import numpy as np, math
from .tex import *
from .tex import mk, fbm, fft_noise, u01, uv, pick, mix, ramp, flat, C, sstep, blur, voro, warp, grime, moss, drips, cracks, hexc, _wall, kanok_tile, RNG
def bond(nx, ny, seed, gap=.0016, jit=.0016):
    """courses of thin hand-made bricks. returns edge mask, id, and the place inside the brick (0..1, 0..1)"""
    U, W = uv(); wx, wy = fbm(seed, 4, 60, 1.4) * jit, fbm(seed + 1, 3, 40, 1.5) * jit; g = RNG(seed + 2); y = (W + wy) * ny; row = np.floor(y).astype(int) % ny; sh = g.random(ny); x = (U + wx) * nx + sh[row]; ix = np.floor(x).astype(int) % nx; idm = row * nx + ix; fx, fy = x - np.floor(x), y - np.floor(y); wob = 1 + .5 * fbm(seed + 3, 20, 300, .8); dx, dy = np.minimum(fx, 1 - fx) / nx, np.minimum(fy, 1 - fy) / ny; e = sstep(gap * .4, gap * 1.5, np.minimum(dx, dy) / np.clip(wob, .4, 2)); return e, idm, fx, fy
def _oldbrick(seed=0, dirt=1.):
    nx, ny = 8, 40; e, i, fx, fy = bond(nx, ny, 700 + seed); g = RNG(710 + seed).random((nx * ny, 5)); n, m, f = fbm(711 + seed, 2, 30, 1.3), fbm(712 + seed, 12, 220, 1.), fbm(713 + seed, 120, 900, .5)
    pal = np.array([hexc(q) for q in pick(N=['#b27c57', '#c08c64', '#ad7a5a', '#b98e70', '#c79c72', '#a58266', '#b98a67', '#b0957a'], H=['#5d4234', '#6b4e3d', '#523a31', '#5f4d43', '#735844', '#4a3f39', '#5e463b', '#574b43'], S=['#d97d63', '#e48d6e', '#d0705c', '#e0a080', '#f0b48a', '#c98070', '#dd8f78', '#d8a48e'])])
    c = pal[(g[:, 0] * 8).astype(int)][i] * (.86 + .24 * g[:, 1][i])[..., None]; dark = g[:, 2][i] > .965; c = np.where(dark[..., None], c * .66, c); c = c * (1 + .10 * f + .12 * m)[..., None]
    worn = (g[:, 3] > pick(N=.90, H=.78, S=2))[i]; dep = g[:, 4][i] * .010 + worn * .016 * (.5 + .5 * np.abs(m)); joint = mix(pick(N='#7d6552', H='#2f2923', S='#e0a884'), pick(N='#a8937b', H='#484139', S='#f3c79a'), u01(fbm(714 + seed, 3, 120, 1.), -.2, .8)); c = mix(joint, c, e)
    li = u01(fbm(715 + seed, 3, 90, 1.1) + f * .25, .35, .95); c = mix(c, pick(N='#d3c0a4', H='#756d5f', S='#ffe0c0'), li * pick(N=.42, H=.30, S=.2)); h = e * (.010 - dep) + m * .0014 + f * .0007 + n * .002
    k = u01(fbm(716 + seed, 2, 50, 1.2), .25, 1.1) * dirt * pick(N=.50, H=.85, S=0); c = mix(c, c * hexc(pick(N='#6a625c', H='#2a2826', S='#c090a0')), k); return h, c, .90 + .04 * f, e
@mk('oldbrick', 2.4, 1.)
def oldbrick():
    """bare masonry of the great ruins: thin bricks 30 x 6 cm in raked joints, orange, pink and grey-brown, film of old lime"""
    h, c, r, e = _oldbrick(); c, h, r = moss(c, h, r, 717, pick(N=-.05, H=.34, S=0)); return h, c, r, 0
def _render(seed, stops, fall, bite=.5):
    """lime render with places where it has come off and the brick shows"""
    hb, cb, rb, e = _oldbrick(20); n, m, f = fbm(seed, 1, 18, 1.4), fbm(seed + 1, 8, 160, 1.2), fbm(seed + 2, 100, 900, .7); c = ramp(n * .32 + m * .26 + .5, stops) * (1 + .05 * f)[..., None]; q = fbm(seed + 3, 2, 60, 1.35) + f * .05 + (1 - e) * .10 * bite; off = sstep(fall, fall + .05, q); rim = sstep(fall - .10, fall, q) * (1 - off); cr = cracks(seed + 5, 5, .004) * pick(N=.7, H=1, S=0); c = mix(c, c * .62, rim * .5); c = mix(c, c * .35, cr * .8); c = mix(c, cb, off); h = n * .003 + m * .0012 + f * .0003 + .012 * (1 - off) + off * (hb - .004) - cr * .003; d = drips(seed + 8) * pick(N=.45, H=.95, S=0); c = mix(c, c * hexc(pick(N='#6f675c', H='#24221f', S='#ffffff')), np.clip(d, 0, .9)); return h, c, .90 + .03 * f, 0
@mk('oldrender', 3.6, 1.)
def oldrender():
    """ochre-white lime render of the shaft and the plain wall bands, half of it still on"""
    h, c, r, _ = _render(730, pick(N=[(0, '#a8916f'), (.45, '#c9b390'), (1, '#e0d0b2')], H=[(0, '#4d463a'), (.5, '#6f6655'), (1, '#8c8270')], S=[(0, '#f3d9c4'), (1, '#fff8ea')]), pick(N=.30, H=.12, S=9)); c, h, r = moss(c, h, r, 739, pick(N=-.1, H=.34, S=0)); return h, c, r, 0
@mk('blackstucco', 3., 1.)
def blackstucco():
    """cement and stucco of stairs, banisters and cornices after years of rain: a black skin of lichen that flakes off pale"""
    n, m, f = fbm(750, 2, 30, 1.3), fbm(751, 10, 220, 1.1), fbm(752, 100, 900, .7); sk = u01(fbm(753, 7, 260, .95) + fbm(757, 1, 8, 1.2) * .5 + f * .14 + drips(754) * .3, pick(N=.40, H=.60, S=9), pick(N=.70, H=.85, S=10)); base = ramp(n * .3 + m * .3 + .5, pick(N=[(0, '#26241f'), (.5, '#3f3c35'), (1, '#5e594e')], H=[(0, '#131210'), (.5, '#23221e'), (1, '#3a3831')], S=[(0, '#8e7f9e'), (1, '#e2cfc8')])); pale = ramp(m * .3 + f * .15 + .5, pick(N=[(0, '#7d7768'), (.5, '#9d9684'), (1, '#beb7a3')], H=[(0, '#47443c'), (.5, '#5d594e'), (1, '#777264')], S=[(0, '#e2cfc8'), (1, '#fbead8')])); c = mix(base, pale, sk * .85); h = n * .003 + m * .002 + f * .0005 - sk * .0015; c, h, r = moss(c, h, np.full_like(n, .93), 756, pick(N=-.05, H=.40, S=0)); return h, c, r, 0
def _white(g, seed):
    """white lead stencilled on black-brown lacquered wood, rubbed thin here and there"""
    q, w = fbm(seed, 40, 500, .8), fbm(seed + 1, 3, 60, 1.2); e = g * (1 - u01(w + q * .35, pick(N=.62, H=-.05, S=3.), pick(N=1.3, H=.6, S=4.)) * .85); gr = fbm(seed + 2, 6, 200, 1.)
    c = mix(ramp(gr * .3 + .5, pick(N=[(0, '#1d1512'), (1, '#33251f')], H=[(0, '#14110f'), (1, '#262019')], S=[(0, '#45336b'), (1, '#5a4585')])), ramp(w * .3 + .5, pick(N=[(0, '#c9c3b6'), (1, '#ebe7dc')], H=[(0, '#6e6b60'), (1, '#8f8c80')], S=[(0, '#fff0dc'), (1, '#ffffff')])), e); return e * .0006 + gr * .0002, c, .60 - e * .08 + q * .05, 0
@mk('whitestencil', .5, 1.)
def whitestencil():
    """columns of Lok Moli: rows of white flowers between arcs, close together"""
    U, W = uv(); n = 5; y = W * 8; row = np.floor(y).astype(int); x = U * n + (row % 2) * .5; fx, fy = x % 1 - .5, y % 1 - .5; r, a = np.hypot(fx, fy + .06), np.arctan2(fy + .06, fx); fl = sstep(.03, -.01, r - (.20 + .085 * np.cos(5 * (a - np.pi / 2)))) * sstep(.035, .065, r); arc = sstep(.060, .035, np.abs(np.hypot(fx, (fy + .52) * .92) - .47)) * (np.abs(fx) < .47); arc2 = sstep(.045, .025, np.abs(np.hypot(fx, (fy + .52) * .92) - .36)) * (np.abs(fx) < .36); dot = sum(sstep(.080, .055, np.hypot(fx - p, fy - q)) for p, q in ((.40, .34), (-.40, .34), (.30, .02), (-.30, .02), (0, .41))); return _white(np.clip(fl + arc + arc2 * .8 + dot, 0, 1), 761)
@mk('whiteband', .5, 1.)
def whiteband():
    """beams of Lok Moli: friezes with rosettes, half suns and lines of dots"""
    U, W = uv(); y = W * 2 % 1; k = (np.floor(W * 2).astype(int) % 2); g = np.zeros(U.shape, np.float32)
    for q, w in ((.03, .016), (.97, .016), (.15, .010), (.85, .010)): g = np.maximum(g, sstep(w + .008, w, np.abs(y - q)))
    x = (U * 16) % 1 - .5
    for q in (.09, .91): g = np.maximum(g, sstep(.36, .22, np.hypot(x, (y - q) * 8)))
    x = (U * 4) % 1 - .5; r, a = np.hypot(x, (y - .5) * 2), np.arctan2((y - .5) * 2, x); ros = np.maximum(sstep(.04, .02, np.abs(r - .52)), sstep(.03, 0, r - (.30 + .12 * np.cos(8 * a))) * sstep(.08, .11, r)); r2, a2 = np.hypot(x, (y - .17) * .80), np.arctan2((y - .17) * .80, x); sun = np.maximum(sstep(.03, .015, np.abs(r2 - .46)), (np.cos(a2 * 14) > .1) * (r2 < .40) * (r2 > .16)) * (r2 < .5); return _white(np.clip(np.maximum(g, np.where(k == 0, ros, sun) * (y > .165) * (y < .835)), 0, 1), 771)
@mk('nagascale', .96, 1.)
def nagascale():
    """nagas of Wat Lok Moli: rows of overlapping lime scales, every one domed with a raised rim, grey dirt packed in the gaps and under the tips; tips towards the tail (small u)"""
    U, W = uv(); n_ = 8; h = np.zeros(U.shape, np.float32); e = h.copy(); g = RNG(790).random((n_, n_)); t = np.ones(U.shape, np.float32); sh = h.copy()
    for r in range(-2, n_ + 1):
        y = U * n_ - r; x = W * n_ + (r % 2) * .5; i = np.floor(x).astype(int) % n_; x = x % 1 - .5; d = np.hypot(x * 1.04, np.maximum(.56 - y, 0) * .92); k = (d < .50) & (y < 1.75); o = np.clip(d / .50, 0, 1); h = np.where(k, 1 - .55 * np.clip(y, 0, 1.75) + .16 * np.exp(-((o - .80) / .09) ** 2) * (y < .75) - .10 * o ** 4, h); e = np.where(k, sstep(1.0, .78, o), e); t = np.where(k, g[r % n_][i], t); sh = np.where(k, sstep(1.02, 1.50, y), sh)
    q, m, f = fbm(791, 2, 40, 1.2), fbm(792, 14, 260, 1.1), fbm(793, 120, 900, .6); c = ramp(.52 + .22 * q + .16 * m + (t - .5) * .30, pick(N=[(0, '#bdb6a6'), (.5, '#d9d3c5'), (1, '#ece8dd')], H=[(0, '#514e45'), (.5, '#6d6a5f'), (1, '#8a8678')], S=[(0, '#f2dfe6'), (1, '#fffaf0')])) * (1 + .04 * f)[..., None]
    gap = np.clip(1 - e + .85 * sh + .10 * m * (1 - e), 0, 1); c = mix(c, pick(N='#47433b', H='#1b1a17', S='#c8a8c0'), gap * pick(N=.86, H=.95, S=.8)); st_ = sstep(.75, 1.25, q + .55 * m) * pick(N=.22, H=.60, S=0); c = mix(c, c * hexc(pick(N='#a49d8d', H='#6a675c', S='#e0c8d8')), st_)
    return h * .020 + m * .0006 + f * .0002, c, np.clip(.84 + .06 * f + .08 * gap, 0, 1), 0
@mk('scrollfield', .8, 1.)
def scrollfield():
    """ground of the gable panels of Wat Lok Moli: dense leaf scrolls carved in relief, old silver-white on black lacquer, rubbed and a little worn"""
    g = RNG(1890); H = np.zeros((C.R, C.R), np.float32); Cc = []; dist = lambda p, q: np.hypot(*(np.abs((p - q + .5) % 1 - .5).T))
    for r, tr in ((.120, 160), (.088, 500), (.062, 900)):
        for _ in range(tr):
            p = g.random(2)
            if not Cc or (dist(np.array([c[:2] for c in Cc]), p) > np.array([c[2] for c in Cc]) + r * .95).all(): Cc.append((*p, r))
    for i, (x, y, r) in enumerate(Cc):
        hd = 1 if i % 2 else -1; a0 = g.random() * 6.28; n = 24; t = np.linspace(0, 1, n); an = a0 + hd * 2 * np.pi * 1.15 * t; rad = r * (.94 * (1 - t) ** .8 + .10); P = np.c_[x + np.cos(an) * rad, y + np.sin(an) * rad]; T = np.gradient(P, axis=0); ta = np.arctan2(T[:, 1], T[:, 0]); _stroke(H, None, P, r * (.115 - .040 * t), .0060)
        for k, q in enumerate(np.linspace(.02, .86, 8 if r > .08 else 6)): j = int(q * (n - 1)); s = 1 if k % 2 else -1; L = r * (.85 - .45 * q); u = _curl(P[j], ta[j] + s * .55, L, s, 9, .70 + .2 * g.random()); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 9), [0, .30, .70, 1], [.06, .16, .105, .10]), .0010 + .002 * g.random())
        _stroke(H, None, np.array([P[-1], P[-1] + 1e-4]), r * .17, .005, groove=0)
    for _ in range(1500):
        p = g.random(2); j, i = (p * C.R).astype(int)
        if H[i, j] > 0: continue
        L = .042 + .040 * g.random(); s = 1 if g.random() < .5 else -1; u = _curl(p, g.random() * 6.28, L, s, 8, .70); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 8), [0, .30, .70, 1], [.05, .14, .095, .09]), -.001 * g.random())
    h = blur(H, .0010); f, m = fbm(1893, 60, 800, .8), fbm(1894, 2, 30, 1.25); occ = np.clip((blur(H, .010) - H) / .0045, 0, 1); hh = np.clip(H / .0170, 0, 1); e = sstep(.0, .0030, H); gr = flat(pick(N='#1b1713', H='#0f0e0c', S='#3a48a0')) * (1 + .25 * f)[..., None]
    si = ramp(.12 + hh * .95 - occ * .45 + m * .10 + f * .04, pick(N=[(0, '#4b463d'), (.35, '#8b8579'), (.7, '#bdb8ab'), (1, '#dedacf')], H=[(0, '#23211c'), (.4, '#45423a'), (.8, '#67645a'), (1, '#7e7b6f')], S=[(0, '#c8d8e8'), (1, '#ffffff')])); wr = sstep(.75, 1.15, m + .45 * f + .25 * fbm(1895, 20, 300, 1.)) * pick(N=.65, H=.92, S=0); si = mix(si, pick(N='#3c352b', H='#191712', S='#ffffff'), wr)
    return h * .8 + f * .0001, mix(gr, si, e), np.clip(.55 + .15 * occ + .15 * wr, 0, 1), 0
@mk('limescale', .96, 1.)
def limescale():
    """lime stucco scales of the great nagas, 12 cm, tips towards the tail (small u), dust and lichen in the joints"""
    U, W = uv(); n_ = 8; h = np.zeros(U.shape, np.float32); e = h.copy(); g = RNG(770).random((n_, n_)); t = np.ones(U.shape, np.float32)
    for r in range(-2, n_ + 1):
        y = U * n_ - r; x = W * n_ + (r % 2) * .5; i = np.floor(x).astype(int) % n_; x = x % 1 - .5; d = np.hypot(x, np.maximum(.52 - y, 0) * .98); k = (d < .505) & (y < 1.7); h = np.where(k, 1 - .52 * np.clip(y, 0, 1.6) + .10 * sstep(.50, .40, d), h); e = np.where(k, sstep(.505, .445, d), e); t = np.where(k, g[r % n_][i], t)
    q, m, f = fbm(771, 2, 40, 1.2), fbm(772, 14, 260, 1.1), fbm(773, 120, 900, .6); c = ramp(q * .25 + m * .25 + (t - .5) * .3 + .5, pick(N=[(0, '#c4baa3'), (.5, '#dcd4c0'), (1, '#eee8d9')], H=[(0, '#5c584d'), (.5, '#7a7567'), (1, '#97917f')], S=[(0, '#f2dfe6'), (1, '#fffaf0')])) * (1 + .04 * f)[..., None]
    c = mix(pick(N='#7d7361', H='#2b2924', S='#c8a8c0'), c, np.clip(.12 + .88 * e, 0, 1)); s = u01(q + m * .7 + f * .1, pick(N=.62, H=.10, S=9), pick(N=.95, H=.7, S=10)); c = mix(c, pick(N='#5a554a', H='#1d1c19', S='#c8a8c0'), s * .75); c, h2, r_ = moss(c, h * .011 + m * .0008 + f * .0002, .86 + .05 * f, 779, pick(N=-.2, H=.30, S=0)); return h2, c, r_, 0
@mk('elestucco', 3., 1.)
def elestucco():
    """pale lime stucco that stood in the rain for years: black lichen in ragged patches and long runs, hairline cracks (elephants, walls of Chiang Man)"""
    q, m, f = fbm(780, 1, 14, 1.3), fbm(781, 9, 240, 1.05), fbm(782, 110, 900, .7); dr = drips(783); base = ramp(q * .28 + m * .24 + .5, pick(N=[(0, '#9d9789'), (.5, '#bdb7a8'), (1, '#d8d3c6')], H=[(0, '#4a4840'), (.5, '#66635a'), (1, '#827e71')], S=[(0, '#e8d4e0'), (1, '#fff6ee')])) * (1 + .05 * f)[..., None]
    k = u01(q * .55 + m * .62 + dr * .55 + f * .12, pick(N=.12, H=-.25, S=9), pick(N=.48, H=.25, S=10)); cr = cracks(785, 5, .003) * pick(N=.6, H=1, S=0); blk = ramp(m * .3 + f * .15 + .5, pick(N=[(0, '#191815'), (.6, '#302d28'), (1, '#4c4840')], H=[(0, '#0f0e0d'), (1, '#2c2a26')], S=[(0, '#a08fb0'), (1, '#c8b8d0')])); c = mix(base, blk, k * pick(N=.94, H=.96, S=0)); c = mix(c, c * .5, cr); h = m * .0016 + q * .002 - k * .0012 + f * .0008 * (1 + k) - cr * .002; c, h, r = moss(c, h, .90 + .04 * f, 789, pick(N=-.12, H=.32, S=0)); return h, c, r, 0
@mk('rainskin', 3., 1.)
def rainskin():
    """charcoal skin of lichen on stucco that takes the rain: soft vertical runs, fine pale specks, no blotches"""
    v, v2, m, f = fbm(800, 3, 170, 1.15, (1, 12)), fbm(801, 8, 260, 1.0, (1, 5)), fbm(802, 5, 160, 1.1), fbm(803, 130, 900, .5); lng = fbm(804, 1, 6, 1.3)
    c = ramp(v * .30 + v2 * .16 + m * .12 + .42, pick(N=[(0, '#1f1d1a'), (.35, '#302d29'), (.7, '#454139'), (1, '#666157')], H=[(0, '#0d0c0b'), (.5, '#1d1c19'), (1, '#38362f')], S=[(0, '#9a8aa8'), (1, '#c8b8d0')])) * (1 + .10 * f)[..., None]
    run = sstep(.72, 1.25, fbm(807, 9, 200, 1.05, (1, 9)) + lng * .30 + f * .10); c = mix(c, pick(N='#8d887b', H='#4b483f', S='#e0d0dc'), run * .62); sp = sstep(.80, 1.15, fbm(805, 60, 420, .5) + lng * .25); c = mix(c, pick(N='#9b9c8c', H='#5a5a4e', S='#e8d8e0'), sp * .55)
    h = m * .0022 + f * .0007 + v * .0010 + sp * .0008; c, h, r = moss(c, h, .93 + .03 * f, 806, pick(N=-.10, H=.36, S=0)); return h, c, r, 0
@mk('rainlime', 3., 1.)
def rainlime():
    """old lime stucco under ledges: warm pale grey, washed by long dark runs with soft edges, hairline cracks"""
    v, v2, m, f = fbm(810, 3, 150, 1.15, (1, 16)), fbm(811, 10, 260, 1.0, (1, 8)), fbm(812, 4, 160, 1.15), fbm(813, 120, 900, .6); q = fbm(814, 1, 9, 1.3); c = ramp(q * .24 + m * .24 + .5, pick(N=[(0, '#918b7d'), (.5, '#afa99b'), (1, '#cbc6b8')], H=[(0, '#4a4840'), (.5, '#625f55'), (1, '#7a766a')], S=[(0, '#e8d4e0'), (1, '#fff6ee')])) * (1 + .05 * f)[..., None]
    k = np.clip(sstep(.10, .95, v + q * .45 + v2 * .25) * .80 + sstep(.55, 1.1, v2 + m * .3) * .30, 0, 1); c = mix(c, ramp(m * .3 + .5, pick(N=[(0, '#24221e'), (1, '#4a463e')], H=[(0, '#121110'), (1, '#2c2a26')], S=[(0, '#a08fb0'), (1, '#c8b8d0')])), k * pick(N=.86, H=.95, S=.3)); cr = cracks(816, 5, .0028) * pick(N=.45, H=.9, S=0); c = mix(c, c * .5, cr)
    h = m * .0016 + q * .002 + f * .0005 - cr * .0015 + k * .0004; c, h, r = moss(c, h, .90 + .04 * f, 817, pick(N=-.15, H=.30, S=0)); return h, c, r, 0
@mk('wornbrick', 2.4, 1.)
def wornbrick():
    """walls of Chet Yot: golden-brown bricks with rounded, washed-out edges in deep joints, single bricks gone, rests of ochre plaster"""
    nx, ny = 8, 36; e, i, fx, fy = bond(nx, ny, 820, .0030, .0026); g = RNG(821).random((nx * ny, 5)); n, m, f = fbm(822, 2, 30, 1.3), fbm(823, 12, 220, 1.), fbm(824, 120, 900, .5); dome = np.clip(np.minimum(np.minimum(fx, 1 - fx) * 4.2, np.minimum(fy, 1 - fy) * 1.7) * 1.35, 0, 1) ** .55
    pal = np.array([hexc(q) for q in pick(N=['#a87443', '#b8834c', '#9b683e', '#b57c4e', '#c39259', '#94673f', '#ae7f50', '#a0734d'], H=['#4f3a2b', '#5e4633', '#47342a', '#54432f', '#66503a', '#403229', '#54412f', '#4d3f33'], S=['#d97d63', '#e48d6e', '#d0705c', '#e0a080', '#f0b48a', '#c98070', '#dd8f78', '#d8a48e'])])
    c = pal[(g[:, 0] * 8).astype(int)][i] * (.76 + .36 * g[:, 1][i])[..., None] * (1 + .12 * f + .14 * m)[..., None]; dk = sstep(.94, .97, g[:, 4])[i] * .45; c = c * (1 - dk)[..., None]; gone = (g[:, 2] > pick(N=.955, H=.90, S=2))[i] * sstep(.0, .5, e + m * .3); jt = pick(N='#4b3422', H='#1b1511', S='#e0a884'); c = mix(jt, c, e * (.45 + .55 * dome)); c = mix(c, pick(N='#33241a', H='#100d0b', S='#c98a70'), gone * .85)
    h = (.012 * dome * e - g[:, 3][i] * .007) * (1 - gone) - gone * .018 + m * .0016 + f * .0008; q = fbm(825, 2, 46, 1.35) + f * .06 + (1 - e) * .10; pl = sstep(.98, 1.03, q); rim = sstep(.90, .98, q) * (1 - pl); c = mix(c, c * .72, rim * .6); c = mix(c, ramp(n * .3 + m * .35 + .5, pick(N=[(0, '#a98556'), (.5, '#c6a272'), (1, '#dcc094')], H=[(0, '#4c4232'), (1, '#74664c')], S=[(0, '#f3d9c4'), (1, '#fff8ea')])), pl * .92); h = h * (1 - pl) + pl * (.010 + m * .0014)
    k = u01(fbm(826, 3, 120, 1.1, (1, 7)) + n * .4, .30, 1.3) * pick(N=.55, H=.9, S=0); c = mix(c, c * hexc(pick(N='#5d5146', H='#23201d', S='#c090a0')), k); c, h, r = moss(c, h, .92 + .03 * f, 827, pick(N=-.12, H=.34, S=0)); return h, c, r, 0
@mk('ruinbrick', 4., 1.)
def ruinbrick():
    """masonry of the great Chedi Luang: thin rose-beige bricks of 28 x 6 cm in level courses with pale joints and a film of old lime, colours close together. No stains here: they would come back every 4 m; the model paints them over the whole wall"""
    nx, ny = 14, 64; e, i, fx, fy = bond(nx, ny, 840, .0011, .0011); g = RNG(841).random((nx * ny, 6)); gr = RNG(842).random(ny); n, m, f = fbm(843, 6, 50, 1.2), fbm(844, 20, 360, 1.), fbm(845, 200, 1000, .5)
    pal = np.array([hexc(q) for q in pick(N=['#c49a76', '#cda67f', '#bd8f6c', '#c7a07a', '#d4b18b', '#b58c6c', '#c49872', '#bf9f80'], H=['#544038', '#5f4b41', '#4b3b37', '#574a44', '#645146', '#443c3b', '#55443d', '#4f4745'], S=['#d97d63', '#e48d6e', '#d0705c', '#e0a080', '#f0b48a', '#c98070', '#dd8f78', '#d8a48e'])])
    c = pal[(g[:, 0] * 8).astype(int)][i] * (.88 + .17 * g[:, 1][i] + .10 * (gr[i // nx] - .5))[..., None]; c = c * (1 - .20 * sstep(.955, .985, g[:, 2])[i])[..., None] * (1 + .08 * f + .10 * m + .05 * n)[..., None]; worn = (g[:, 3] > pick(N=.94, H=.86, S=2))[i]; dep = g[:, 4][i] * .009 + worn * .012 * (.5 + .5 * np.abs(m))
    c = mix(mix(pick(N='#6d5648', H='#2b2623', S='#e0a884'), pick(N='#a48c76', H='#443e38', S='#f3c79a'), u01(fbm(846, 8, 200, 1.), -.3, .7)), c, .10 + .90 * e); li = u01(fbm(847, 10, 160, 1.) + f * .25, .25, 1.05) * (.55 + .45 * g[:, 5][i]); c = mix(c, pick(N='#d8c5ad', H='#6c655a', S='#ffe0c0'), li * pick(N=.42, H=.28, S=.2)); h = e * (.010 - dep) + m * .0014 + f * .0007 + n * .001
    k = u01(fbm(848, 9, 180, 1.1) + (1 - e) * .25, .15, 1.2) * pick(N=.30, H=.42, S=0); c = mix(c, c * hexc(pick(N='#716962', H='#37342f', S='#c090a0')), k); c, h, r = moss(c, h, .91 + .03 * f, 849, pick(N=-.35, H=.02, S=0)); return h, c, r, 0
@mk('luangcrest', .8, 1.)
def luangcrest():
    """crests of the great nagas of Chedi Luang, stucco carved in relief, pale on the ridges and black in the hollows.
    lower half of the tile: tall panel in front, rolled scrolls between two raised edges (u runs up the panel); upper half: one tier of the wall behind it: plain ledge, row of beads, smaller scrolls and standing leaves"""
    H = np.zeros((C.R, C.R), np.float32); g = RNG(1950); U, W = uv(); v = 1 - W
    def st(P, r, z=.0, gv=.28): P = np.asarray(P, float); _stroke(H, None, np.c_[P[:, 0], 1 - P[:, 1]], r, z, groove=gv)      # height in the tile -> picture row
    def field(y0, y1, sizes, nleaf, lmin, lmax, up=0.):
        Cc = []; dd = lambda p, q: np.hypot(np.abs((p[:, 0] - q[0] + .5) % 1 - .5), p[:, 1] - q[1])
        for r, tr in sizes:
            for _ in range(tr):
                q = np.array([g.random(), g.uniform(y0 + r * .98, y1 - r * .98)])
                if not Cc or (dd(np.array(Cc), q) > np.array(Cc)[:, 2] + r * .97).all(): Cc.append((*q, r))
        lane = lambda P, w=.004: np.c_[P[:, 0], np.clip(P[:, 1], y0 + w, y1 - w)]
        for i, (x, y, r) in enumerate(Cc):
            hd = 1 if i % 2 else -1; a0 = g.random() * 6.28; n = 26 if r < .1 else 60; t = np.linspace(0, 1, n); an = a0 + hd * 2 * np.pi * 1.2 * t; rad = r * (.90 * (1 - t) ** .8 + .10); P = np.c_[x + np.cos(an) * rad, y + np.sin(an) * rad]; T = np.gradient(P, axis=0); ta = np.arctan2(T[:, 1], T[:, 0]); st(lane(P), r * (.125 - .040 * t), .0060)
            for k, q in enumerate(np.linspace(.02, .84, 9 if r > .06 else 6)): j = int(q * (n - 1)); s = 1 if k % 2 else -1; L = r * (.88 - .48 * q); u = _curl(P[j], ta[j] + s * .55, L, s, 9, .60 + .2 * g.random()); st(lane(u), L * np.interp(np.linspace(0, 1, 9), [0, .30, .70, 1], [.07, .19, .12, .07]), .0014 + .002 * g.random())
            st([P[-1], P[-1] + 1e-4], r * .18, .0055, 0)
        for _ in range(nleaf):
            q = np.array([g.random(), g.uniform(y0 + .012, y1 - .012)]); j, i = int(q[0] * C.R) % C.R, int((1 - q[1]) * C.R) % C.R
            if H[i, j] > 0: continue
            L = g.uniform(lmin, lmax); s = 1 if g.random() < .5 else -1; a = g.random() * 6.28 if g.random() > up else np.pi / 2 + g.normal() * .4; u = _curl(q, a, L, s, 8, .62); st(lane(u), L * np.interp(np.linspace(0, 1, 8), [0, .30, .70, 1], [.06, .18, .11, .06]), -.0008 * g.random())
    field(.045, .455, ((.176, 200), (.110, 400), (.070, 600), (.045, 700)), 700, .06, .12); field(.632, .945, ((.128, 200), (.080, 400), (.050, 700)), 700, .05, .10, .6)
    for k in range(24): st([((k + .5) / 24, .600), ((k + .5) / 24 + 1e-4, .600)], .0165, .003, 0)
    edge = lambda a, b, w=.006: sstep(a - w, a + w * .4, v) * sstep(b + w, b - w * .4, v); rim = np.maximum.reduce([edge(.006, .034), edge(.466, .494), edge(.510, .570), edge(.955, .990)]); H = np.maximum(H, rim * .016)
    h = blur(H, .0010); f, m, n_ = fbm(1951, 60, 800, .8), fbm(1952, 6, 90, 1.15), fbm(1953, 2, 16, 1.2); occ = np.clip((blur(H, .012) - H) / .0045, 0, 1); hh = np.clip(H / .0165, 0, 1); e = sstep(.0004, .0040, H)
    gr = ramp(.5 + .30 * m + .28 * n_ + .06 * f - .30 * occ, pick(N=[(0, '#26221d'), (.45, '#4a443a'), (.75, '#857c6b'), (1, '#aba290')], H=[(0, '#100f0d'), (.6, '#24221d'), (1, '#454138')], S=[(0, '#c8a8c0'), (1, '#e2cfc8')]))
    gr = np.where((v < .5)[..., None], mix(gr, ramp(.5 + .3 * m + .1 * n_ - .45 * occ, pick(N=[(0, '#5d564a'), (.5, '#a39b8a'), (1, '#c9c1b0')], H=[(0, '#1d1b17'), (1, '#57544a')], S=[(0, '#c8a8c0'), (1, '#e2cfc8')])), pick(N=.72, H=.45, S=0)), gr)      # the panel stands in the sun and is washed clean
    si = ramp(.24 + hh * .70 - occ * .42 + m * .12 + f * .05, pick(N=[(0, '#4e483d'), (.35, '#968d7b'), (.7, '#c6bdaa'), (1, '#e2dac9')], H=[(0, '#23211c'), (.4, '#4b483f'), (.8, '#6f6c61'), (1, '#86827a')], S=[(0, '#f2dfe6'), (1, '#fffaf0')])); li = np.clip(sstep(.30, .90, n_ * .7 + m * .75 + .35 * f) * pick(N=.86, H=.94, S=0), 0, 1) * np.where(v < .5, pick(N=.35, H=.7, S=1), 1); si = mix(si, pick(N='#2f2b25', H='#161411', S='#ffffff'), li)
    return h * .8 + f * .0002 + m * .0006, mix(gr, si, e), np.clip(.84 + .08 * occ + .05 * f, 0, 1), 0
@mk('silverlace', .48, .5)
def silverlace():
    """bargeboards, nagas and finials of Viharn Wat Chiang Man: thin gold over silver-white mirror paste, cast in rings, rubbed pale by sun and rain"""
    n = 12; U, W = uv(); y = W * n; row = np.floor(y); x = U * n + (row % 2) * .5; fx, fy = x % 1 - .5, y % 1 - .5; d = np.hypot(fx, fy); g = np.clip(np.maximum(sstep(.13, .06, np.abs(d - .35)), sstep(.18, .10, d)), 0, 1); a, f = fbm(861, 2, 40, 1.2), fbm(862, 60, 500, .7); i = (np.floor(x).astype(int) % n) + (row.astype(int) % n) * n; k = RNG(863).random(n * n)
    c = mix(pick(N='#8d7f61', H='#1f1b14', S='#c98a2e'), ramp(a * .22 + .5 + (k[i] - .5) * .35, pick(N=[(0, '#b7a67c'), (.5, '#d2c49b'), (1, '#ece3c6')], H=[(0, '#4b4430'), (.5, '#6b6248'), (1, '#8d8464')], S=[(0, '#f0b040'), (1, '#ffe08a')])), .25 + .75 * g); s = u01(fbm(864, 2, 60, 1.2) + f * .15, .35, 1.0); c = mix(c, pick(N='#5f5744', H='#191712', S='#c98a2e'), s * pick(N=.45, H=.8, S=0)); return g * .0045 + f * .0001, c, .36 + (1 - g) * .22 + s * .2, .75 - .35 * s
@mk('mirrorsilver', .42, .5)
def mirrorsilver():
    """ground of the gable of Wat Chiang Man: small chips of silver and pale blue mirror in dark paste, some blind with age"""
    f1, f2, i, ox, oy = voro(17, 17, 871, .85); e = sstep(.03, .11, f2 - f1); g = RNG(872).random((289, 3)); pal = np.array([hexc(q) for q in pick(N=['#7f8fa6', '#a9b3bd', '#5f6f8c', '#c3c8c8', '#46566f', '#8a96a0', '#6e7f86', '#b3b7b0'], H=['#262d36', '#343a40', '#1d232c', '#40454a', '#181d25', '#2d3338', '#262c2e', '#3a3d3b'], S=['#2b5fc4', '#17a398', '#3a48a0', '#3aa0d0', '#60c0e0', '#7ce0d3', '#60c0e0', '#3aa0d0'])]); c = pal[(g[:, 0] * 8).astype(int)][i] * (.70 + .45 * g[:, 1][i])[..., None]; c = mix(pick(N='#2b251d', H='#14110d', S='#c98a2e'), c, e); return e * .0012 + (ox * (g[:, 1][i] - .5) + oy * (g[:, 2][i] - .5)) * .0024 * e, c, .20 + (1 - e) * .5 + (g[:, 2][i] > .7) * .25, np.where(e > .5, pick(N=.45, H=.3, S=.4), .1)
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
@mk('glassvine', 1.4, 1.)
def glassvine():
    """gable of Wat Chiang Man: thin rolled leaves in old pale gold, open, over chips of silver and pale blue mirror"""
    g = RNG(1870); H = np.zeros((C.R, C.R), np.float32); Cc = []; dist = lambda p, q: np.hypot(*(np.abs((p - q + .5) % 1 - .5).T))
    for r, tr in ((.115, 120), (.090, 500), (.068, 1100), (.050, 1800)):
        for _ in range(tr):
            p = g.random(2)
            if not Cc or (dist(np.array([c[:2] for c in Cc]), p) > np.array([c[2] for c in Cc]) + r * .97).all(): Cc.append((*p, r))
    for i, (x, y, r) in enumerate(Cc):
        hd = 1 if i % 2 else -1; a0 = g.random() * 6.28; n = 26; t = np.linspace(0, 1, n); an = a0 + hd * 2 * np.pi * 1.2 * t; rad = r * (.94 * (1 - t) ** .8 + .10); P = np.c_[x + np.cos(an) * rad, y + np.sin(an) * rad]; T = np.gradient(P, axis=0); ta = np.arctan2(T[:, 1], T[:, 0]); _stroke(H, None, P, r * (.085 - .030 * t), .0060)
        for k, q in enumerate(np.linspace(.02, .86, 9 if r > .08 else 7)):
            j = int(q * (n - 1)); s = 1 if k % 2 else -1; L = r * (.82 - .45 * q); u = _curl(P[j], ta[j] + s * .55, L, s, 10, .70 + .2 * g.random()); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 10), [0, .30, .70, 1], [.05, .13, .085, .09]), .0010 + .002 * g.random())
        _stroke(H, None, np.array([P[-1], P[-1] + 1e-4]), r * .15, .005, groove=0)
    for _ in range(700):
        p = g.random(2); j, i = (p * C.R).astype(int)
        if H[i, j] > 0: continue
        L = .050 + .035 * g.random(); s = 1 if g.random() < .5 else -1; u = _curl(p, g.random() * 6.28, L, s, 9, .70); _stroke(H, None, u, L * np.interp(np.linspace(0, 1, 9), [0, .30, .70, 1], [.05, .12, .080, .09]), -.001 * g.random())
    h = blur(H, .0006); f1, f2, i, ox, oy = voro(46, 46, 1871, .85); e2 = sstep(.02, .12, f2 - f1); q = g.random((46 * 46, 3)); pal = np.array([hexc(z) for z in pick(N=['#8d9cb0', '#b7c0c6', '#6b7c98', '#cdd1cf', '#56688a', '#98a4ac', '#7d9094', '#c0c3ba'], H=['#262d36', '#343a40', '#1d232c', '#40454a', '#181d25', '#2d3338', '#262c2e', '#3a3d3b'], S=['#2b5fc4', '#17a398', '#3a48a0', '#3aa0d0', '#60c0e0', '#7ce0d3', '#60c0e0', '#3aa0d0'])])
    gr = mix(pick(N='#2b251d', H='#14110d', S='#c98a2e'), pal[(q[:, 0] * 8).astype(int)][i] * (.72 + .45 * q[:, 1][i])[..., None], e2); e = sstep(.0, .0020, H); f, m = fbm(1873, 60, 800, .8), fbm(1874, 2, 20, 1.3); occ = np.clip((blur(H, .008) - H) / .0045, 0, 1); hh = np.clip(H / .0150, 0, 1); gr = gr * (1 - .55 * occ)[..., None]
    au = ramp(hh + .06 - occ * .60 + m * .10 + f * .03, pick(N=[(0, '#41321c'), (.22, '#7c6434'), (.45, '#ad9355'), (.75, '#c6ae72'), (1, '#d8c48e')], H=[(0, '#1f1a10'), (.4, '#474029'), (.8, '#6b6243'), (1, '#807550')], S=[(0, '#b87018'), (.5, '#ffbe3c'), (1, '#ffdf80')])); wr = u01(m + f * .3, .55, 1.4) * pick(N=.45, H=.9, S=0); au = mix(au, pick(N='#6f644c', H='#26251d', S='#ffbe3c'), wr)
    return h * 1.35 + (1 - np.minimum(e, 1)) * (q[:, 2][i] - .5) * .0008 + f * .0001, mix(gr, au, e), np.where(e > .5, .40 + occ * .25 + wr * .3, .20 + occ * .4) + pick(N=0, H=.18, S=0), np.where(e > .5, .80 - wr * .5 - occ * .35, .35) * pick(N=1, H=.75, S=.85)
@mk('sootrender', 3., 1.)
def sootrender():
    """charcoal patina on old render: cloudy, pitted, hairline cracks, a few places rubbed to dull grey; low contrast, no speckles"""
    a, b, m, f = fbm(900, 2, 24, 1.5), fbm(901, 10, 160, 1.15), fbm(902, 40, 420, .9), fbm(903, 160, 900, .5); r = fbm(904, 4, 120, 1.1, (1, 5)); v = .44 + a * .13 + b * .10 + r * .10 + m * .05
    c = ramp(v, pick(N=[(0, '#23211d'), (.35, '#37342e'), (.65, '#4d4940'), (1, '#6b665a')], H=[(0, '#0d0c0b'), (.5, '#1e1d19'), (1, '#39372f')], S=[(0, '#9a8aa8'), (1, '#c8b8d0')])) * (1 + .11 * f + .06 * m)[..., None]
    w = sstep(.75, 1.45, a * .75 + b * .55 + m * .30); c = mix(c, pick(N='#8a8474', H='#4a473d', S='#e0d0dc'), w * .62); pit = sstep(1.05, 1.6, fbm(905, 30, 300, .7)); c = c * (1 - .45 * pit)[..., None]; k = 1 - sstep(.0, .035, np.abs(fbm(906, 3, 90, 1.3))); k = k * sstep(.2, .9, fbm(907, 2, 12, 1.4)); c = c * (1 - .50 * k)[..., None]; h = b * .0016 + m * .0011 + f * .0005 - pit * .0025 - k * .0018 - w * .0006
    c, h, rr = moss(c, h, np.clip(.90 + .04 * f, 0, 1), 908, pick(N=-.22, H=.20, S=0)); return h, c, rr, 0
@mk('tornsoot', 4.6, 1.)
def tornsoot():
    """old lime render under a black-brown crust that has torn off in wide ragged flakes, mostly lying across; soft grey bloom between"""
    a, b, m, f = fbm(920, 1, 12, 1.5), fbm(921, 8, 160, 1.1), fbm(922, 40, 420, .9), fbm(923, 160, 900, .5); r = fbm(924, 4, 120, 1.1, (1, 6)); v = .44 + a * .15 + b * .10 + r * .08 + m * .05
    c = ramp(v, pick(N=[(0, '#201e1b'), (.35, '#34312b'), (.65, '#4d483e'), (1, '#6e675a')], H=[(0, '#0d0c0b'), (.5, '#1f1d18'), (1, '#39362d')], S=[(0, '#9a8aa8'), (1, '#c8b8d0')])) * (1 + .11 * f + .06 * m)[..., None]
    t_ = fbm(925, 2, 40, 1.5, (2.2, 1)) * .85 + fbm(926, 20, 500, .95, (1.7, 1)) * .36 + fbm(927, 1, 4, 1.2) * .45; e = np.maximum(sstep(.36, .43, t_), .85 * sstep(.62, .80, fbm(929, 9, 300, 1.15, (1.3, 1)) + .40 * t_)); rim = sstep(.18, .36, t_) * (1 - e); c = c * (1 - .28 * rim)[..., None]
    pale = ramp(.5 + b * .22 + m * .12 + r * .10, pick(N=[(0, '#8c8470'), (.5, '#aea68f'), (1, '#c9c2ac')], H=[(0, '#3a3830'), (.5, '#4d4a3f'), (1, '#625f51')], S=[(0, '#e8d8c0'), (1, '#fff4dc')])); c = mix(c, pale, e * (.80 + .20 * sstep(-.5, .5, b))); g = sstep(.7, 1.5, a * .5 + b * .8) * (1 - e); c = mix(c, pick(N='#7d7562', H='#3d3a31', S='#e0d0dc'), g * .45)
    h = b * .0015 + m * .0010 + f * .0005 - e * .0030; c, h, rr = moss(c, h, np.clip(.90 + .04 * f, 0, 1), 928, pick(N=-.20, H=.20, S=0)); return h, c, rr, 0
@mk('ruincourse', 2.4, 1.)
def ruincourse():
    """broken brickwork of the crown of Chedi Luang (cl_se2, cl_nz): red-brown brick ends in thin level courses whose dark bed joints run through; courses weathered back by different amounts, few bricks gone, grey lichen in long level streaks"""
    nx, ny = 9, 36; e, i, fx, fy = bond(nx, ny, 940, .0016, .0012); g = RNG(941).random((nx * ny, 6)); gr = RNG(948).random(ny)[i // nx]; bed = sstep(.0, .16, np.minimum(fy, 1 - fy)); n, m, f = fbm(942, 2, 24, 1.3), fbm(943, 12, 220, 1.), fbm(944, 120, 900, .5); dep = g[:, 4][i]
    pal = np.array([hexc(q) for q in pick(N=['#ab8064', '#a4775c', '#b58d6c', '#9a6d54', '#ae8268', '#ae8a6e', '#96694f', '#ba9679'], H=['#4f3d31', '#4a392e', '#54453a', '#44352b', '#4a3a2f', '#50453a', '#41332a', '#4d4037'], S=['#d97d63', '#e48d6e', '#d0705c', '#e0a080', '#f0b48a', '#c98070', '#dd8f78', '#d8a48e'])])
    c = pal[(g[:, 0] * 8).astype(int)][i] * (.86 + .20 * g[:, 1][i] + .22 * (gr - .5))[..., None] * (1 + .10 * f + .12 * m)[..., None]; up = fy; sh = sstep(.50, 1., up) * (.16 + .20 * dep + .22 * gr); c = c * (1 - sh * pick(N=1, H=.8, S=.3))[..., None]; c = c * (1 + .14 * sstep(.40, .05, up) * (1 - dep))[..., None]
    hol = ((g[:, 3] > pick(N=.925, H=.90, S=2))[i] * sstep(-1.1, -.2, n + m * .5)); c = mix(c, pick(N='#241c17', H='#110e0c', S='#a06050'), np.clip(hol, 0, 1) * .88); c = mix(pick(N='#4d3d31', H='#191512', S='#c89070'), c, e); c = c * (.52 + .48 * bed)[..., None]
    li = u01(fbm(945, 4, 120, 1.1) + f * .3, .35, 1.) * (1 - np.clip(hol, 0, 1)); c = mix(c, pick(N='#dccab0', H='#6a6153', S='#ffe0c0'), li * pick(N=.20, H=.18, S=.2)); k = u01(fbm(946, 2, 90, 1.25, (6, 1)) + .25 * f, .30, 1.30); c = mix(c, c * hexc(pick(N='#5d5751', H='#33302d', S='#c090a0')), k * pick(N=.80, H=.9, S=0))
    h = e * bed ** .5 * (.018 - dep * .005 - gr * .009) - np.clip(hol, 0, 1) * .014 + m * .0016 + f * .0008; c, h, r = moss(c, h, np.clip(.92 + .04 * f, 0, 1), 947, pick(N=-.25, H=.24, S=0)); return h, c, r, 0

@mk('terradiaper', .4, .5)
def terradiaper():
    """front pillars of the hall of Chiang Man: pinkish terracotta stucco with a thin stencilled lattice and small flowers in rubbed gold"""
    U, W = uv(); n = 2; u, v = (U + W) * n, (U - W) * n; fu, fv = u % 1 - .5, v % 1 - .5; m = np.maximum(np.abs(fu), np.abs(fv)); line = sstep(.448, .472, m); in_ = sstep(.345, .360, m) * (1 - sstep(.375, .390, m)); x, y = (fu + fv) * .5, (fu - fv) * .5; r, a = np.hypot(x, y), np.arctan2(y, x); fl = sstep(0, .03, .125 + .055 * np.cos(4 * a) - r) * sstep(.028, .045, r); f, q, w = fbm(951, 60, 500, .7), fbm(952, 2, 40, 1.2), fbm(953, 5, 160, 1.1)
    g = np.maximum(np.maximum(line, in_ * .75), fl) * (1 - .55 * u01(w + .3 * f, .2, .9)); c = ramp(q * .22 + f * .08 + .5, pick(N=[(0, '#8f4e39'), (.5, '#ab6650'), (1, '#c08069')], H=[(0, '#33211b'), (.5, '#47302a'), (1, '#5a4038')], S=[(0, '#d8785f'), (1, '#ef9d84')])); c = c * (1 - .22 * sstep(.30, .42, m) * (1 - line))[..., None]
    gl = ramp(q * .15 + f * .08 + .55, pick(N=[(0, '#ab7629'), (.5, '#cc9640'), (1, '#e6bd6a')], H=[(0, '#4b3d20'), (.5, '#6f5b30'), (1, '#8d7643')], S=[(0, '#eda22c'), (1, '#ffd766')])); c = mix(c, gl, g); return line * .003 + in_ * .0015 + fl * .003 + f * .0002, c, np.clip(.78 - .36 * g + f * .04 + pick(N=0, H=.12, S=0), .05, 1), g * pick(N=.75, H=.5, S=.6)
@mk('sashcloth', 1.6, .5)
def sashcloth():
    """thin robe cloth tied round a stupa: fine weave, soft creases that lie across, a slight sheen; white, the tint gives the colour"""
    U, W = uv(); n = 240; a = np.sin(2 * np.pi * U * n) * np.sin(2 * np.pi * W * n); cr = fbm(961, 3, 60, 1.35, (4, 1)); f, w = fbm(962, 60, 600, .8), fbm(963, 1, 10, 1.4); k = np.abs(cr); cre = 0 * k; c = ramp(.62 + .10 * cr + .05 * f + .05 * a, pick(N=[(0, '#bdb7aa'), (.6, '#eae6dc'), (1, '#fbf9f3')], H=[(0, '#4a463c'), (.6, '#7d7768'), (1, '#a09a88')], S=[(0, '#efe4ee'), (1, '#ffffff')])); c = c * (1 - .10 * cre)[..., None]; st_ = u01(fbm(964, 2, 40), .3, 1.) * pick(N=.10, H=.75, S=0); c = mix(c, c * hexc('#5a4c38'), st_)
    return cr * .0040 - cre * .0010 + a * .0002 + w * .002, c, np.clip(.66 + .06 * f + .05 * cr + pick(N=0, H=.2, S=0), .4, 1), 0
def _eleskin(sd, thr, pale, dark, fleck, rim, nf=.06, flake=0.):
    """skin of a temple elephant, 3.2 m = one elephant high (foot at the lower edge): black lichen soaked in from the crown with sharp torn edges, runs downwards, colonies of many sizes. The outline of the stains is here, not in the mesh"""
    U, W = uv(); z = 1 - W; n = lambda x: x / x.std(); q, d, s, e, f = n(fbm(sd, 1, 9, 1.3)), n(fbm(sd + 1, 5, 260, 1.05, (1, 8))), n(fbm(sd + 2, 10, 420, 1.0)), n(fbm(sd + 3, 40, 700, .8)), fbm(sd + 4, 120, 900, .6)
    m = np.interp(z, *zip(*thr)).astype(np.float32) + .085 * q + .105 * d + .090 * s + .035 * e; k = sstep(.480, .530, m); soft = sstep(.10, .50, m)
    a = ramp(.52 + .16 * q + .10 * s + .05 * f, pale) * (1 + .05 * f)[..., None]; b = ramp(.45 + .16 * s + .12 * e + .06 * q, dark) * (1 + .10 * f)[..., None]; a = mix(a, a * hexc(rim), soft * .55); fl = sstep(1.9 - nf * 4, 2.8, e + .5 * s) * .42; b = mix(b, fleck, fl); c = mix(a, b, k)
    if flake: w = cracks(sd + 6, 7, .0035); w = w * sstep(-.3, .9, n(fbm(sd + 7, 3, 60, 1.2))); pp = sstep(1.15, 1.45, n(fbm(sd + 8, 5, 300, 1.35))); q_ = np.maximum(w * .75, pp) * k * flake; c = mix(c, a * .90, q_); k = k * (1 - pp * .8)          # lime coat that breaks into flakes, pale cement in the gaps
    cr = cracks(sd + 5, 4, .002) * .5; c = mix(c, c * .6, cr); return q * .0004 + s * .0007 + e * .0006 + f * .0004 + k * .0009 - cr * .0014, c, np.clip(.88 + .06 * k + .03 * f, 0, 1), 0
@mk('elelime', 3.2, 1.)
def elelime():
    """elephants of Chiang Man: blue-white lime, black-grey lichen from above, pale green specks"""
    return _eleskin(971, [(0, .74), (.03, .56), (.08, .34), (.20, .24), (.34, .35), (.44, .52), (.54, .68), (.68, .80), (1, .92)], pick(N=[(0, '#a9b0b1'), (.5, '#c6cecf'), (1, '#dde3e2')], H=[(0, '#55564f'), (.5, '#6c6d65'), (1, '#83847b')], S=[(0, '#e8d4e0'), (1, '#fff6ee')]), pick(N=[(0, '#23221e'), (.5, '#3d3b35'), (1, '#5b5a50')], H=[(0, '#141511'), (.5, '#20221c'), (1, '#30332a')], S=[(0, '#c8a8c0'), (1, '#e0c8d8')]), pick(N='#81937a', H='#454b3d', S='#ffffff'), pick(N='#9aa09a', H='#8a8c80', S='#e8d8e8'))
@mk('elecement', 3.2, 1.)
def elecement():
    """elephants of Chedi Luang: warm grey cement, dark crown whose edge is torn on the brow, few runs"""
    return _eleskin(961, [(0, .42), (.03, .30), (.08, .15), (.30, .16), (.44, .27), (.58, .31), (.68, .20), (.78, .28), (.86, .44), (.92, .62), (1, .86)], pick(N=[(0, '#8f877a'), (.5, '#a79f90'), (1, '#bcb4a5')], H=[(0, '#47443b'), (.5, '#5a564b'), (1, '#6f6b5e')], S=[(0, '#e8d4e0'), (1, '#fff6ee')]), pick(N=[(0, '#2b2620'), (.5, '#463e35'), (1, '#6a6053')], H=[(0, '#151410'), (.5, '#23221c'), (1, '#36352b')], S=[(0, '#c8a8c0'), (1, '#e0c8d8')]), pick(N='#928673', H='#4a473c', S='#ffffff'), pick(N='#a39480', H='#8a8474', S='#e8d8e8'), 0.)
@mk('eleold', 3.2, 1.)
def eleold():
    """the old elephants of Chedi Luang (cl_elez): lichen dark from the crown down to the shoulder, its coat cracked and flaked to pale cement, long soft runs on the legs"""
    return _eleskin(991, [(0, .56), (.04, .38), (.12, .22), (.30, .27), (.42, .40), (.52, .52), (.64, .55), (.74, .52), (.84, .60), (.92, .72), (1, .92)], pick(N=[(0, '#968a78'), (.5, '#b0a48f'), (1, '#c6bba6')], H=[(0, '#47443b'), (.5, '#5a564b'), (1, '#6f6b5e')], S=[(0, '#e8d4e0'), (1, '#fff6ee')]), pick(N=[(0, '#35302a'), (.5, '#524b41'), (1, '#776d5e')], H=[(0, '#151410'), (.5, '#23221c'), (1, '#36352b')], S=[(0, '#c8a8c0'), (1, '#e0c8d8')]), pick(N='#8f8674', H='#4a473c', S='#ffffff'), pick(N='#968873', H='#8a8474', S='#e8d8e8'), .02, pick(N=.9, H=.6, S=0))
@mk('fallenlime', 3.2, 1.)
def fallenlime():
    """wall behind the elephants of Chiang Man: pale lime plaster that has come off in large patches, thin grey-brown bricks in the holes, black edges and lichen soaked down from above"""
    e, i, fx, fy = bond(11, 52, 980, .0018, .0022); g = RNG(981).random((11 * 52, 3)); q, m, f = fbm(982, 1, 10, 1.45), fbm(983, 8, 200, 1.1), fbm(984, 110, 900, .6); r = fbm(985, 2, 120, 1.55, (1.4, 1)); t = r * .85 + q * .40 + m * .07; h_ = sstep(.62, .67, t); rim = sstep(.38, .62, t) * (1 - h_)
    pl = ramp(q * .2 + m * .14 + .56, pick(N=[(0, '#a5a49c'), (.5, '#c6c6c0'), (1, '#dcdcd6')], H=[(0, '#45443d'), (.5, '#5f5d54'), (1, '#757267')], S=[(0, '#e8d4e0'), (1, '#fff6ee')])); st_ = sstep(.25, .95, fbm(986, 2, 160, 1.2, (1, 5)) * .7 + q * .5); pl = mix(pl, pick(N='#4a4842', H='#1c1b18', S='#c8b8d0'), st_ * pick(N=.62, H=.8, S=.1)); pl = mix(pl, pick(N='#3a3833', H='#151412', S='#c8b8d0'), rim * pick(N=.50, H=.6, S=.1))
    br = ramp(g[:, 0][i] * .7 + .15 + .10 * m, pick(N=[(0, '#5f4e43'), (.5, '#7a6556'), (1, '#93806f')], H=[(0, '#2d2520'), (1, '#4e4138')], S=[(0, '#d97d63'), (1, '#f0b48a')])) * (1 + .1 * f)[..., None]; br = mix(pick(N='#4a4036', H='#1b1815', S='#c89070'), br, e) * (1 - .25 * sstep(.46, .40, t))[..., None]
    c = mix(pl, br, h_); c = c * (1 + .04 * f)[..., None]; hh = (1 - h_) * .014 + h_ * (e * .005 - g[:, 1][i] * .004) + m * .0012 + f * .0005; return hh, c, np.clip(.90 + .04 * f, 0, 1), 0
