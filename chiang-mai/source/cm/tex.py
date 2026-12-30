"""Tiling PBR materials, made from noise and drawn shapes only. Each maker returns height (m), colour (sRGB 0..1), roughness, metal.
usage: python tex.py N|H|S [names] [size=2048] [out=dir]"""
import numpy as np, sys, os, math, time
from .geo import hexc, sstep
RNG = np.random.default_rng
class Ctx: R = 1024; st = 'N'
C = Ctx()
def fft_noise(seed, lo, hi, slope=1.6, ax=(1, 1)):
    """tileable noise with wavelengths between 1/hi and 1/lo of the tile, normalised to about -1..1"""
    R = C.R; s = 1024; g = RNG(seed); fy = np.fft.fftfreq(R, 1 / R)[:, None] * ax[1]; fx = np.fft.rfftfreq(R, 1 / R)[None] * ax[0]; f = np.sqrt(fx * fx + fy * fy); hi = min(hi, R / 2.2)
    # the spectrum is drawn per frequency from a fixed grid, so that any size gives the same picture
    N = 2048; h = g.normal(size=(2, N, N // 2 + 1)).astype(np.float32); iy = (np.fft.fftfreq(R, 1 / R).astype(int)) % N; ix = np.minimum(np.arange(R // 2 + 1), N // 2); H = h[0][np.ix_(iy, ix)] + 1j * h[1][np.ix_(iy, ix)]
    a = np.where(f > 0, np.maximum(f, 1e-6) ** -slope, 0) * np.exp(-(f / hi) ** 4) * (1 - np.exp(-(f / lo) ** 4)); n = np.fft.irfft2(H * a, s=(R, R)); n = n - n.mean(); return (n / (n.std() * 2.2 + 1e-12)).astype(np.float32)
def fbm(seed, lo=2, hi=400, slope=1.6, ax=(1, 1)): return fft_noise(seed, lo, hi, slope, ax)
def u01(n, a=-.5, b=.5): return sstep(a, b, n)
def uv(): x = (np.arange(C.R, dtype=np.float32) + .5) / C.R; return np.meshgrid(x, x)                          # u to the right, v down
def voro(nx, ny, seed, jit=.9, warp=None):
    """tileable cells: distance to nearest, second nearest, id, and offset from the cell point"""
    U, W = uv(); 
    if warp is not None: U = U + warp[0]; W = W + warp[1]
    g = RNG(seed); px, py = (g.random((ny, nx)) - .5) * jit + .5, (g.random((ny, nx)) - .5) * jit + .5; x, y = U * nx, W * ny; ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32); f1 = np.full(U.shape, 9., np.float32); f2 = f1.copy(); idm = np.zeros(U.shape, np.int32); ox = np.zeros_like(f1); oy = np.zeros_like(f1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx, cy = (ix + dx) % nx, (iy + dy) % ny; qx = x - (ix + dx + px[cy, cx]); qy = y - (iy + dy + py[cy, cx]); d = np.sqrt(qx * qx + qy * qy).astype(np.float32); k = d < f1; f2 = np.where(k, f1, np.minimum(f2, d)); f1 = np.where(k, d, f1); idm = np.where(k, cy * nx + cx, idm); ox = np.where(k, qx, ox); oy = np.where(k, qy, oy)
    return f1, f2, idm, ox, oy
def blur(a, s):
    """wrap-around gaussian, s in fractions of the tile"""
    R = C.R; fy = np.fft.fftfreq(R, 1 / R)[:, None]; fx = np.fft.rfftfreq(R, 1 / R)[None]; k = np.exp(-2 * (np.pi * s) ** 2 * (fx * fx + fy * fy))
    if a.ndim == 3: return np.stack([blur(a[..., i], s) for i in range(a.shape[2])], -1)
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=(R, R)).astype(np.float32)
def warp(a, dx, dy):
    """shift lookups by dx, dy (fractions of the tile), bilinear, wrapping"""
    R = C.R; y, x = np.mgrid[0:R, 0:R].astype(np.float32); x = (x + dx * R) % R; y = (y + dy * R) % R; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0; x0 %= R; y0 %= R; x1, y1 = (x0 + 1) % R, (y0 + 1) % R
    if a.ndim == 3: fx, fy = fx[..., None], fy[..., None]
    return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy
def mix(a, b, t): t = np.asarray(t); a = hexc(a) if isinstance(a, str) else np.asarray(a); b = hexc(b) if isinstance(b, str) else np.asarray(b); return (a + (b - a) * (t[..., None] if t.ndim == 2 else t)).astype(np.float32)
def ramp(t, stops):
    t = np.clip(t, 0, 1); k = [s[0] for s in stops]; c = np.array([hexc(s[1]) for s in stops]); return np.stack([np.interp(t, k, c[:, i]) for i in range(3)], -1).astype(np.float32)
def flat(c): return np.broadcast_to(hexc(c) if isinstance(c, str) else np.asarray(c, float), (C.R, C.R, 3)).astype(np.float32).copy()
def cracks(seed, n=5, w=.012, wob=.03):
    a, b = fbm(seed, 2, 60, 1.5), fbm(seed + 1, 2, 60, 1.5); f1, f2, *_ = voro(n, n, seed + 2, .95, (a * wob, b * wob)); m = u01(fbm(seed + 3, 1, 6), -.1, .5); return (1 - sstep(0, w * n, f2 - f1)) * m
def drips(seed, n=36, L=.5):
    """vertical rain streaks: noise that hardly changes downwards"""
    return u01(fbm(seed, 3, 160, 1.1, (1, 14)), .0, .9) * u01(fbm(seed + 5, 1, 9), -.4, .5)
def pick(**k): return k[C.st]
def grime(c, r, seed, dark='#3a332a', amt=.35):
    """large soft staining shared by all outdoor surfaces"""
    k = {'N': 1., 'H': 1.75, 'S': .45}[C.st] * amt; s = u01(fbm(seed, 1, 14, 1.3), -.2, .9) * .6 + drips(seed + 9) * .5; m = np.clip(s * k, 0, .85); return mix(c, c * hexc(dark)[None, None] * 1.5, m), np.clip(r + m * .1, 0, 1)
def moss(c, h, r, seed, amt=.4, col=('#4c5a2a', '#2c3818')):
    """grows in the hollows first"""
    if C.st == 'S': amt *= .25; col = ('#4d9a6a', '#2c6d63')
    if C.st == 'H': amt *= .8; col = ('#3b4024', '#1a1e12')
    lo = h - blur(h, .02); lo = lo / (lo.std() + 1e-9); m = sstep(1.05 - amt, 1.45 - amt, u01(fbm(seed, 2, 30, 1.2), -.9, .9) + fbm(seed + 1, 30, 300, .7) * .18 - lo * .12); t = fbm(seed + 2, 60, 600, .5) * .5 + .5; return mix(c, mix(col[1], col[0], t), m * .92), h + m * .0015 * (1 + t), np.where(m > .02, r * (1 - m) + .95 * m, r)
# ------------------------------------------------------------------ makers: name -> (tile size m, resolution factor, fn)
MK = {}; SOFT = {'mistveil'}; MASK = set()                                                        # MASK: sheets with holes (leaves, signs); their makers return a 5th value, alpha
def mk(name, tile, k=1., mask=False):
    def d(f):
        if name in MK and MK[name][2].__module__ != f.__module__: print(f'MATERIAL NAME TAKEN: {name} is in {MK[name][2].__module__} and in {f.__module__}: rename one of them', flush=True)
        MK[name] = (tile, k, f); MASK.add(name) if mask else None; return f
    return d
_l = []
def load():
    """more materials live in cm/t_*.py"""
    if _l: return
    _l.append(1); import importlib, glob
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 't_*.py'))): importlib.import_module('cm.' + os.path.basename(f)[:-3])
@mk('brick', 1.)
def brick():
    """the burnt clay itself, without joints; every modelled brick shows a random piece of it"""
    n, m, f = fbm(1, 2, 40, 1.4), fbm(2, 8, 200, 1.2), fbm(3, 120, 900, .6); f1, f2, i, *_ = voro(46, 46, 4, 1); pit = (1 - sstep(.05, .34, f1)) * (RNG(5).random(46 * 46)[i] > .72); h = n * .0016 + m * .0012 + f * .00035 - pit * .0032
    c = ramp(n * .32 + m * .26 + .5, pick(N=[(0, '#7a4632'), (.35, '#9c6248'), (.65, '#b57a59'), (1, '#ccA07c')], H=[(0, '#35231c'), (.4, '#5b3b2e'), (.7, '#70503f'), (1, '#8a705b')], S=[(0, '#c96a58'), (.45, '#d97d63'), (.8, '#e48d6e'), (1, '#eea07c')])); c = c * (1 + f[..., None] * pick(N=.10, H=.12, S=.02)); c = mix(c, c * .52, pit); eff = u01(fbm(6, 3, 60, 1.), .45, 1.1); c = mix(c, pick(N='#d9c3a8', H='#8d8676', S='#ffd9a8'), eff * pick(N=.38, H=.35, S=.25)); r = .86 + f * .05 - eff * .03; c, r = grime(c, r, 7, amt=.32)
    if C.st == 'H': c, h, r = moss(c, h, r, 8, .22)
    return h, c, r, 0
def _wall(nx, ny, seed, gap, jit):
    U, W = uv(); wx, wy = fbm(seed, 4, 60, 1.4) * jit, fbm(seed + 1, 4, 60, 1.4) * jit; y = (W + wy * .5) * ny; row = np.floor(y).astype(int); x = (U + wx * .5) * nx + (row % 2) * .5; ix = np.floor(x).astype(int) % nx; idm = (row % ny) * nx + ix; fx, fy = x - np.floor(x), y - np.floor(y); dx = np.minimum(fx, 1 - fx) / nx; dy = np.minimum(fy, 1 - fy) / ny; q = np.maximum(gap * 2.2 - np.stack([dx, dy]), 0); d = np.sqrt((q ** 2).sum(0)); return sstep(gap * 1.75, gap * 1.0, d), idm
@mk('brickwall', 2., 1.)
def brickwall():
    """bricks and lime joints, for far and large walls"""
    nx, ny = pick(N=(7, 28), H=(7, 28), S=(5, 16)); e, i = _wall(nx, ny, 11, pick(N=.0038, H=.0042, S=.007), pick(N=.0022, H=.004, S=.004)); g = RNG(12).random((nx * ny, 4)); h0, c, r, _ = brick(); lost = (g[:, 3] > pick(N=.965, H=.86, S=2))[i]; k = g[:, 0][i]; f = fbm(13, 100, 800, .7)
    c = warp(c, *(g[i][..., 1:3] * 0 + g[i][..., 1:3]).transpose(2, 0, 1)) if False else c; c = c * (.72 + .5 * k)[..., None]; c = mix(c, pick(N='#8d4a35', H='#3b302a', S='#a93d49'), (g[:, 1][i] > .8) * .5); mort = mix(pick(N='#b9a58c', H='#5c564b', S='#f3c79a'), pick(N='#8b7862', H='#37342c', S='#d9926b'), u01(fbm(14, 3, 200, 1.)) ); e = e * (1 - lost * .9); c = mix(mort, c, e); h = e * (.009 + g[:, 2][i] * .005) + h0 * .8 + f * .0006 * (1 - e) + lost * -.006; r = np.where(e > .5, r, .93); c, r = grime(c, r, 15, amt=.45); c, h, r = moss(c, h, r, 16, pick(N=.02, H=.40, S=0)); return h, c, r, 0
@mk('plaster', 3., 1.)
def plaster():
    """old lime render, rain-streaked"""
    n, m, f = fbm(21, 1, 20, 1.4), fbm(22, 6, 120, 1.3), fbm(23, 80, 900, .8); h = n * .003 + m * .0012 + f * .00028; c = ramp(n * .3 + m * .2 + .5, pick(N=[(0, '#c9bfab'), (.5, '#ded6c5'), (1, '#efe9dc')], H=[(0, '#6d695c'), (.5, '#8b8675'), (1, '#a39d8a')], S=[(0, '#f3d9c4'), (.5, '#fff0dc'), (1, '#fff8ea')])); cr = cracks(24, 4, .006) * pick(N=.6, H=1, S=.0); pe = sstep(.52, .60, u01(fbm(26, 2, 50, 1.3), -1, 1) + f * .02) * pick(N=.35, H=1, S=0); pe = pe * u01(fbm(27, 1, 5), -.1, .4)
    _, bc, br, _ = brick(); e, i = _wall(10, 42, 28, .003, .002); under = mix(pick(N='#a8957d', H='#4b463c', S='#e8b68c'), bc * (.8 + .4 * RNG(29).random(420)[i])[..., None], e); c = mix(c, under, pe); h = h - pe * .009 + pe * e * .005 - cr * .003; c = mix(c, c * .35, cr * .8); d = drips(31) * pick(N=.30, H=.72, S=.05) + u01(fbm(33, 2, 30, 1.2), .3, 1.1) * pick(N=.12, H=.45, S=.0); c = mix(c, c * hexc(pick(N='#8b8472', H='#2e2d28', S='#d9a8b8')), np.clip(d, 0, .9)); r = .88 + f * .04; c, h, r = moss(c, h, r, 34, pick(N=.04, H=.40, S=0)); return h, c, r, 0
@mk('limewash', 3., 1.)
def limewash():
    """clean temple white"""
    n, m, f = fbm(41, 1, 20, 1.4), fbm(42, 8, 160, 1.2), fbm(43, 80, 900, .8); h = n * .0016 + m * .0008 + f * .0002; c = ramp(n * .3 + m * .2 + .5, pick(N=[(0, '#dcd8cc'), (.5, '#ece9df'), (1, '#f6f4ee')], H=[(0, '#55544c'), (.5, '#6d6b61'), (1, '#858275')], S=[(0, '#ffe6da'), (.5, '#fff6ea'), (1, '#fffdf6')])); d = drips(44) * pick(N=.26, H=.85, S=.05) + u01(fbm(45, 2, 40, 1.2), .5, 1.2) * pick(N=.12, H=.5, S=0); c = mix(c, c * hexc(pick(N='#858378', H='#23231f', S='#c8b4e0')), np.clip(d, 0, .92)); r = .82 + f * .04; cr = cracks(46, 4, .004) * pick(N=.35, H=.9, S=0); h = h - cr * .002; c = mix(c, c * .4, cr * .7); c, h, r = moss(c, h, r, 47, pick(N=0, H=.16, S=0)); return h, c, r, 0
@mk('stone', 2., 1.)
def stone():
    """weathered stucco of old nagas and elephants: pale, black lichen, green in the hollows"""
    n, m, f = fbm(51, 2, 30, 1.3), fbm(52, 10, 200, 1.1), fbm(53, 100, 900, .7); h = n * .004 + m * .0026 + f * .0005; f1, *_ = voro(60, 60, 54); h = h - (1 - sstep(.05, .3, f1)) * .0016; c = ramp(n * .35 + m * .3 + .5, pick(N=[(0, '#6a665b'), (.4, '#a09a8c'), (.75, '#c6c0b1'), (1, '#dcd7ca')], H=[(0, '#2b2a26'), (.45, '#54514a'), (.8, '#757167'), (1, '#8e897c')], S=[(0, '#8e7f9e'), (.45, '#bcaab8'), (.8, '#e2cfc8'), (1, '#fbead8')])); lo = np.clip((blur(h, .012) - h) / .0035, 0, 1); bl = np.clip(u01(fbm(55, 2, 60, 1.4) + fbm(57, 40, 500, .8) * .22, .0, 1.25) * .75 + lo * .55 + drips(58) * .4, 0, 1) * pick(N=.62, H=.9, S=.12); bl = bl * pick(N=.55, H=.8, S=1); c = mix(c, pick(N='#5d594f', H='#15140f', S='#7a6a94'), bl); r = .9 + f * .04; c, h, r = moss(c, h, r, 56, pick(N=-.25, H=.42, S=.0)); return h, c, r, 0
@mk('rooftile', 1., 1.)
def rooftile():
    """clay of the flat roof tiles (din kho); every modelled tile shows another piece, tint comes from the vertex colour"""
    n, m, f = fbm(61, 2, 40, 1.3), fbm(62, 10, 200, 1.1), fbm(63, 120, 900, .6); h = n * .0012 + m * .0010 + f * .0003; c = ramp(n * .32 + m * .24 + .5, pick(N=[(0, '#6b381f'), (.4, '#9e5b35'), (.75, '#ba7547'), (1, '#cf9d6f')], H=[(0, '#211c19'), (.45, '#3d322b'), (.8, '#544740'), (1, '#6b5e53')], S=[(0, '#c94a3c'), (.45, '#de5d46'), (.8, '#e8704f'), (1, '#f08a5d')])); li = u01(fbm(64, 6, 160, 1.), .38, .8); c = mix(c, pick(N='#8c8a7c', H='#5f6354', S='#ff8f6a'), li * pick(N=.26, H=.55, S=.15)); dk = u01(fbm(65, 2, 60, 1.2), .2, .9); c = mix(c, c * .48, dk * pick(N=.38, H=.75, S=.12)); r = .84 + f * .05 - dk * .06; c, h, r = moss(c, h, r, 66, pick(N=.08, H=.45, S=0)); return h, c, r, 0
@mk('tilefar', 2.04, 1.)
def tilefar():
    """laid roof tiles as a picture, for the lower levels of detail; v runs down the slope"""
    nx, ny = pick(N=(12, 10), H=(12, 10), S=(7, 6)); h0, c, r, _ = rooftile(); U, W = uv(); g = RNG(68).random((ny, nx, 3)); w = fbm(69, 3, 40) * .0012; y = (W + w) * ny; row = np.floor(y).astype(int) % ny; fy = y - np.floor(y); x = U * nx + (row % 2) * .5; ix = np.floor(x).astype(int) % nx; fx = np.abs(x - np.floor(x) - .5) * 2; k = g[row, ix]; lost = k[..., 2] > pick(N=2, H=.95, S=2); gapx = sstep(.93, .985, fx); edge = sstep(.94, .985, fy); sh = sstep(.0, .13, fy)
    c = c * (.78 + .44 * k[..., :1]) * (1 - .55 * gapx[..., None]) * (.42 + .58 * sh)[..., None]; c = np.where(lost[..., None], c * .25, c); h = h0 + fy * .018 * (1 - lost) - gapx * .010 - edge * .012 + k[..., 1] * .003; return h, c, r, 0
@mk('teak', 2., 1.)
def teak():
    """weathered teak, grain along u"""
    wx = fbm(71, 1, 6, 1.6) * .005; U, W = uv(); g = fft_noise(72, 8, 700, .9, (22, 1)); g2 = fft_noise(73, 3, 90, 1.2, (12, 1)); g = warp(g, wx * 0, wx); g2 = warp(g2, wx * 0, wx); f = fft_noise(74, 60, 900, .5, (7, 1)); ck = sstep(.62, 1.15, fft_noise(75, 10, 160, .8, (26, 1))) * u01(fbm(76, 1, 12), -.3, .5); h = g * .0007 + g2 * .0009 - ck * .0045 + f * .0002; t = g2 * .3 + g * .22 + .5; c = ramp(t, pick(N=[(0, '#38241a'), (.4, '#5e3f2c'), (.7, '#7d583e'), (1, '#9b7455')], H=[(0, '#17130f'), (.45, '#2f2822'), (.75, '#463d34'), (1, '#625749')], S=[(0, '#5a2438'), (.45, '#7f3647'), (.8, '#a24c50'), (1, '#c26c5c')])); gy = u01(fbm(77, 1, 30, 1.1), -.2, .8); c = mix(c, ramp(t, pick(N=[(0, '#4d463d'), (1, '#a1978a')], H=[(0, '#25231f'), (1, '#6e6a5f')], S=[(0, '#6a2d44'), (1, '#b45c58')])), gy * pick(N=.55, H=.8, S=.3)); c = mix(c, c * .25, ck); r = .74 + g * .06 + gy * .1; c, h, r = moss(c, h, r, 78, pick(N=0, H=.34, S=0)); return h, c, r, 0
@mk('teakdark', 2., 1.)
def teakdark():
    """oiled dark temple teak"""
    h, c, r, _ = teak(); l = c.mean(-1, keepdims=True); c = mix(l * hexc(pick(N='#8a5a3c', H='#6b5a4a', S='#a0405a')) * 1.35, c, .35) * pick(N=.62, H=.6, S=.72); return h * .8, c.astype(np.float32), np.clip(r - pick(N=.20, H=.02, S=.12), .2, 1), 0
@mk('lacquer', 1., 1.)
def lacquer():
    """red lacquer with stencilled gold leaf (lai kham)"""
    k = kanok_tile(81, 6 if C.st != 'S' else 4); w = fbm(82, 2, 50, 1.2); f = fbm(83, 60, 700, .8); g = sstep(.40, .50, k) * (1 - pick(N=.45, H=.9, S=.0) * u01(w + f * .3, .15, .55)); red = ramp(fbm(84, 1, 30, 1.2) * .4 + .5, pick(N=[(0, '#4f0f0e'), (1, '#741914')], H=[(0, '#2b1110'), (1, '#4e201c')], S=[(0, '#b8202f'), (1, '#e03a3a')])); pe = u01(fbm(85, 3, 90, 1.1), .45, .7) * pick(N=.10, H=.85, S=0); red = mix(red, pick(N='#4a2c1f', H='#2a231d', S='#8d1f35'), pe); gold = ramp(fbm(86, 3, 60, 1.) * .4 + .5, pick(N=[(0, '#a9762b'), (1, '#e2b75a')], H=[(0, '#4d3a1d'), (1, '#8a6d38')], S=[(0, '#ffb52e'), (1, '#ffdd6e')])); c = mix(red, gold, g); h = g * .0006 - pe * .0008 + f * .00012; r = np.where(g > .5, .38, .36 + pe * .45) + f * .04 + pick(N=0, H=.18, S=0); return h, c, r, g * pick(N=.9, H=.75, S=.7)
def _gold(n, m, f, lap):
    """one hue of gold; life comes from roughness and from red bole at worn spots, never from greenish blotches"""
    c = ramp(n * .10 + lap * .16 + .42, pick(N=[(0, '#c8923a'), (.5, '#dba84c'), (1, '#ebc26a')], H=[(0, '#54441f'), (.5, '#7d6534'), (1, '#a08750')], S=[(0, '#eda22c'), (.5, '#ffbe3c'), (1, '#ffd766')])); wr = u01(m + n * .5, pick(N=.88, H=.2, S=3), pick(N=1.35, H=.7, S=4)); c = mix(c, pick(N='#7c3a1e', H='#241a14', S='#d0452a'), wr * .8); vg = u01(fbm(96, 3, 60, 1.1), .1, .7) * pick(N=0, H=.6, S=0); c = mix(c, pick(N='#5f6f56', H='#33483f', S='#4d9a8a'), vg); r = pick(N=.30, H=.52, S=.27) + (lap - .5) * .13 + n * .05 + f * .03 + wr * .4 + vg * .3; return c, r, np.clip(1 - wr - vg, 0, 1) * pick(N=1, H=.9, S=.8)
@mk('gilt', 1., 1.)
def gilt():
    """gold leaf over red bole, plain; square leaves overlap a little"""
    n, m, f = fbm(91, 2, 40, 1.2), fbm(92, 10, 200, 1.), fbm(93, 100, 900, .7); e, i = _wall(9, 9, 94, .0012, .006); lap = RNG(95).random(81)[i]; h = n * .0006 + m * .0004 + f * .00012 + e * .00006; c, r, mt = _gold(n, m, f, lap); return h, c, r, mt
@mk('giltplate', 2.4, 1.)
def giltplate():
    """gilded copper sheets (thong changko) nailed over a stupa: 60 x 40 cm with fine seams and rivets"""
    nx, ny = pick(N=(4, 6), H=(4, 6), S=(3, 4)); n, m, f = fbm(191, 2, 40, 1.2), fbm(192, 10, 200, 1.), fbm(193, 100, 900, .7); e, i = _wall(nx, ny, 194, .0011, .0006); g = RNG(195).random((nx * ny, 3)); lap = g[i, 0]; U, W = uv(); bend = np.sin((U * nx + (np.floor(W * ny) % 2) * .5) * np.pi) ** 2; h = n * .0012 + m * .0003 + f * .0001 + e * .0022 + bend * .0009 * g[i, 1]; k = 26; fx = np.abs(((U * nx + (np.floor(W * ny) % 2) * .5) % 1) - .5) * 2; fy = np.abs((W * ny % 1) - .5) * 2; rv = ((fx > .93) | (fy > .92)) * np.clip(1 - np.hypot((U * nx * 6 % 1) - .5, (W * ny * 5 % 1) - .5) * 5, 0, 1); h = h + rv * .0012; c, r, mt = _gold(n, m, f, lap); seam = 1 - e; c = mix(c, pick(N='#5a3a18', H='#17130d', S='#b8702a'), np.clip(seam * .8 + (blur(seam, .006) * 1.2), 0, 1) * pick(N=.65, H=.9, S=.35)); return h, c, np.clip(r + seam * .3, 0, 1), mt * (1 - seam * .4)
@mk('kanok', 1., 1.)
def kanok():
    """gilded stucco relief: scrolling vine and flame leaves on a dark ground"""
    k = kanok_tile(101, 2); h0, c, r, mt = gilt(); f = fbm(102, 40, 600, .8); g = sstep(.10, .30, k); ground = mix(pick(N='#4a1712', H='#1d1210', S='#1f6f78'), pick(N='#2e1a14', H='#0f0c0a', S='#195560'), u01(fbm(103, 3, 60))); c = mix(ground, c * (.62 + .5 * np.clip(k, 0, 1))[..., None], g); h = np.clip(k, 0, 1.2) * .016 + h0 + f * .0003; return h, c, np.where(g > .5, r, .42), mt * g
@mk('silver', 1., 1.)
def silver():
    """hammered silver and aluminium sheet with embossed vine"""
    k = kanok_tile(111, 2); f1, f2, *_ = voro(60, 60, 112); dent = sstep(0, .7, f1); n, f = fbm(113, 2, 40, 1.2), fbm(114, 80, 800, .7); h = np.clip(k, 0, 1.2) * .009 + (1 - sstep(.05, .2, k)) * dent * -.0012; lo = np.clip(-(h - blur(h, .008)) / .002, 0, 1); c = ramp(.62 + n * .15 - lo * .5, pick(N=[(0, '#3b3d40'), (.5, '#a3a6a8'), (1, '#dcdedd')], H=[(0, '#121314'), (.5, '#46494a'), (1, '#75787a')], S=[(0, '#7d8fd0'), (.5, '#cfdcf5'), (1, '#f6fbff')])); return h, c, pick(N=.34, H=.5, S=.3) + lo * .25 + f * .04, np.full_like(n, pick(N=.95, H=.9, S=.7))
@mk('mosaic', .5, .5)
def mosaic():
    """small mirror-glass tiles between gilt lines"""
    U, W = uv(); n = 16; x, y = U * n, W * n; i = (np.floor(x) + np.floor(y) * n).astype(int); d = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)); e = sstep(.05, .10, d); g = RNG(121).random((n * n, 3)); pal = np.array([hexc(q) for q in pick(N=['#1f6a4a', '#2a4f8e', '#8c1f24', '#c9a24a', '#3b8a7d'], H=['#1c2f27', '#1d2736', '#3a1416', '#5b4c2a', '#25322f'], S=['#17a398', '#2b5fc4', '#f0484f', '#ffc83d', '#7ce0d3'])]); c = pal[(g[:, 0] * 5).astype(int)][i] * (.7 + .6 * g[:, 1][i])[..., None]; c = mix(pick(N='#c49544', H='#4a3b20', S='#ffd35c'), c, e); return e * .0015 + fbm(122, 3, 40) * .0002, c.astype(np.float32), .12 + (1 - e) * .25 + g[:, 2][i] * .12 + pick(N=0, H=.35, S=.1), np.where(e > .5, .55, .95)
@mk('concrete', 3., 1.)
def concrete():
    n, m, f = fbm(131, 1, 20, 1.3), fbm(132, 8, 200, 1.1), fbm(133, 100, 900, .6); f1, *_ = voro(70, 70, 134); hole = (1 - sstep(.03, .16, f1)); h = n * .002 + m * .0008 + f * .0003 - hole * .002; c = ramp(n * .3 + m * .22 + .5, pick(N=[(0, '#7d7b74'), (.5, '#a09d94'), (1, '#c0bdb2')], H=[(0, '#3c3b36'), (.5, '#5c5a52'), (1, '#777469')], S=[(0, '#b49fb4'), (.5, '#d9c5c6'), (1, '#f3e2d6')])); c = mix(c, c * .6, hole * .7); d = drips(135) * pick(N=.45, H=.85, S=.06); c = mix(c, c * hexc(pick(N='#6b675c', H='#23221e', S='#a890c8')), d); cr = cracks(136, 3, .005) * pick(N=.5, H=1, S=0); h -= cr * .003; c = mix(c, c * .4, cr * .8); r = .86 + f * .05; c, h, r = moss(c, h, r, 137, pick(N=.05, H=.42, S=0)); return h, c, r, 0
@mk('paint', 3., .5)
def paint():
    """painted render of town houses, white: the tint gives the colour"""
    n, m, f = fbm(141, 1, 20, 1.3), fbm(142, 8, 200, 1.1), fbm(143, 100, 900, .7); h = n * .0012 + m * .0006 + f * .0003; c = ramp(n * .25 + m * .2 + .55, pick(N=[(0, '#c8c4ba'), (1, '#f0eee8')], H=[(0, '#6f6c62'), (1, '#a6a295')], S=[(0, '#f4e4e4'), (1, '#ffffff')])); d = drips(144) * pick(N=.42, H=.95, S=.06) + u01(fbm(145, 2, 40), .4, 1.1) * pick(N=.15, H=.5, S=0); c = mix(c, c * hexc(pick(N='#7f7a6c', H='#24231e', S='#c9a8d8')), np.clip(d, 0, .9)); pe = u01(fbm(146, 3, 90, 1.1) + f * .15, pick(N=.95, H=.45, S=9), pick(N=1.05, H=.55, S=10)); c = mix(c, pick(N='#a59f92', H='#56524a', S='#ffffff'), pe); h = h - pe * .0012; return h, c, .72 + f * .05 + pe * .15, 0
@mk('metal', 1., .5)
def metal():
    """painted or bare sheet metal, white: the tint gives the colour"""
    n, f = fbm(151, 2, 40, 1.2), fbm(152, 60, 700, .8); rs = u01(fbm(153, 3, 160, 1.2) + f * .1, pick(N=.85, H=.12, S=9), pick(N=1.1, H=.6, S=10)); c = mix(ramp(n * .2 + .6, pick(N=[(0, '#d8d8d6'), (1, '#f2f2f0')], H=[(0, '#8d8b85'), (1, '#b8b5ad')], S=[(0, '#f0ecf6'), (1, '#ffffff')])), ramp(f * .3 + n * .3 + .5, [(0, '#3a1d10'), (.5, '#6e3a1d'), (1, '#96592c')]), rs); return rs * .0007 + n * .0002 + f * .00005, c, np.clip(pick(N=.38, H=.55, S=.34) + n * .06 + rs * .45, 0, 1), np.where(rs > .3, .0, 0.)
@mk('steel', 1., .5)
def steel():
    n, f = fbm(161, 2, 40, 1.2), fft_noise(162, 30, 700, .6, (9, 1)); rs = u01(fbm(163, 3, 160, 1.2), pick(N=.6, H=-.1, S=9), pick(N=1.1, H=.5, S=10)); c = mix(ramp(n * .2 + f * .1 + .5, pick(N=[(0, '#74777a'), (1, '#a9acae')], H=[(0, '#3b3c3c'), (1, '#686866')], S=[(0, '#9fb0d8'), (1, '#dce7fa')])), ramp(n * .3 + .5, [(0, '#33190e'), (.5, '#66351b'), (1, '#8d5228')]), rs); return rs * .0006 + f * .00005, c, np.clip(.36 + n * .08 + f * .05 + rs * .45, 0, 1), np.clip(1 - rs * 1.2, 0, 1)
@mk('asphalt', 3., 1.)
def asphalt():
    f1, f2, i, *_ = voro(190, 190, 171, .95); g = RNG(172).random(190 * 190)[i]; st = 1 - sstep(.25, .55, f1); n, m = fbm(173, 1, 14, 1.3), fbm(174, 6, 80, 1.2); h = st * .0024 * (.4 + g) + n * .004; c = ramp(st * (g * .34 + .12) + n * pick(N=.05, H=.07, S=.07) + m * pick(N=.025, H=.07, S=.07) + .24, pick(N=[(0, '#514f4b'), (.5, '#7f7b75'), (1, '#b2ada3')], H=[(0, '#0d0e0f'), (.5, '#232424'), (1, '#4c4b48')], S=[(0, '#4b3b66'), (.5, '#6a5684'), (1, '#8f7ba4')])); cr = cracks(175, 3, .005, .05) * pick(N=.9, H=1, S=0); h -= cr * .006; c = mix(c, c * pick(N=.42, H=.3, S=.3), cr); wet = u01(n, pick(N=1.4, H=-1.6, S=9), pick(N=2.4, H=2.0, S=10)); r = .88 - st * .06; r = r * (1 - wet) + pick(N=.20, H=.54, S=.20) * wet; h = h * (1 - wet) + (-.001) * wet; c = c * (1 - wet * .45)[..., None]; return h, c, r, 0
@mk('paver', 2., 1.)
def paver():
    """square plaza paving"""
    n = pick(N=5, H=5, S=4); U, W = uv(); x, y = U * n, W * n; i = (np.floor(x) + np.floor(y) * n).astype(int); d = np.minimum(np.minimum(x % 1, 1 - x % 1), np.minimum(y % 1, 1 - y % 1)) / n + fbm(181, 10, 200, 1.) * .0007; e = sstep(.002, .0055, d); g = RNG(182).random((n * n, 3)); m, f, q = fbm(183, 6, 160, 1.1), fbm(184, 100, 900, .7), fbm(185, 1, 14); c = ramp(g[:, 0][i] * .5 + m * .16 + .25, pick(N=[(0, '#989187'), (.5, '#b0a99e'), (1, '#c6bfb3')], H=[(0, '#2f2c28'), (.5, '#47433c'), (1, '#625d53')], S=[(0, '#6f6d9c'), (.5, '#9a93b8'), (1, '#cfc0d2')])) * (1 + f[..., None] * pick(N=.08, H=.1, S=.02)); c = mix(pick(N='#5e574d', H='#16150f', S='#4c4a7a'), c, e); h = e * (.004 + g[:, 1][i] * .003) + m * .0006 + f * .0003 + (g[:, 2][i] - .5) * (x % 1 - .5) * .003 * e; r = .8 + m * .06; c = mix(c, c * .6, u01(q, .1, .9) * pick(N=.20, H=.6, S=.1)); wet = u01(q, pick(N=9, H=-1.6, S=9), pick(N=10, H=2.2, S=10)); r = r * (1 - wet) + pick(N=.24, H=.36, S=.24) * wet; c, h, r = moss(c, h, r, 186, pick(N=.06, H=.45, S=0)); return h, c, r, 0
@mk('bark', 1., 1.)
def bark():
    """fissured bark, trunk axis along u"""
    a, b = fbm(211, 2, 40, 1.3) * .03, fbm(212, 2, 40, 1.3) * .02; f1, f2, i, *_ = voro(6, 26, 213, .9, (a, b)); e = sstep(0, .38, f2 - f1); n, f = fft_noise(214, 8, 300, 1., (6, 1)), fbm(215, 60, 900, .7); h = e * .012 + n * .003 + f * .0008; c = ramp(e * .5 + n * .2 + .18, pick(N=[(0, '#2a211a'), (.5, '#6b5b4a'), (1, '#9a8c78')], H=[(0, '#0c0b09'), (.5, '#2c2822'), (1, '#514b41')], S=[(0, '#43264e'), (.5, '#7d4a63'), (1, '#b97a74')])) * (1 + f[..., None] * pick(N=.1, H=.12, S=.02)); li = u01(fbm(216, 4, 90, 1.), .3, .7) * e; c = mix(c, pick(N='#a9ad97', H='#5f6658', S='#d79a8a'), li * pick(N=.45, H=.4, S=.2)); r = np.full_like(n, .93); c, h, r = moss(c, h, r, 217, pick(N=.2, H=.5, S=.1)); return h, c, r, 0
@mk('rock', 4., 1.)
def rock():
    """karst limestone"""
    a, b = fbm(221, 1, 30, 1.4) * .05, fbm(222, 1, 30, 1.4) * .05; f1, f2, *_ = voro(7, 5, 223, .95, (a, b)); e = sstep(0, .25, f2 - f1); n, m, f = fbm(224, 2, 60, 1.3), fbm(225, 12, 300, 1.), fbm(226, 90, 900, .7); fl = fft_noise(227, 4, 90, 1.1, (1, 8)); h = e * .03 + n * .02 + m * .006 + f * .001 + fl * .012; c = ramp(n * .22 + m * .2 + fl * .2 + e * .15 + .38, pick(N=[(0, '#56534c'), (.5, '#8c887d'), (1, '#c2bdb0')], H=[(0, '#2a2a27'), (.5, '#5c5a53'), (1, '#8f8b7e')], S=[(0, '#6f5c8c'), (.5, '#ab8ea6'), (1, '#f0cdb8')])) * (1 + f[..., None] * pick(N=.08, H=.1, S=.02)); r = np.full_like(n, .9); c, h, r = moss(c, h, r, 228, pick(N=.32, H=.5, S=.25)); return h, c, r, 0
@mk('thatch', 1., 1.)
def thatch():
    """layered dry leaves, straws along v"""
    U, W = uv(); n = 7; e = fbm(231, 6, 300, .8) * .02; y = (W + e) * n; row = np.floor(y); fr = y - row; g = fft_noise(232, 30, 900, .4, (1, 16)); g2 = fft_noise(233, 6, 200, .9, (1, 10)); h = (fr) * .016 + g * .0022 + g2 * .002; c = ramp(g * .28 + g2 * .2 + .25 + fr * .32, pick(N=[(0, '#3a2c1c'), (.5, '#7a6343'), (1, '#b39a6c')], H=[(0, '#12100c'), (.5, '#332d24'), (1, '#5a5142')], S=[(0, '#8a4a3c'), (.5, '#d08a4c'), (1, '#f7c874')])); r = np.full_like(g, .95); c, h, r = moss(c, h, r, 234, pick(N=.1, H=.5, S=0)); return h, c, r, 0
@mk('bamboo', 1., .5)
def bamboo():
    """split bamboo skin, along u; the nodes are modelled"""
    g, n = fft_noise(241, 20, 700, .7, (24, 1)), fbm(242, 2, 60, 1.1); c = ramp(g * .16 + n * .24 + .5, pick(N=[(0, '#7a6330'), (.5, '#a98f4e'), (1, '#cdb87a')], H=[(0, '#2e281a'), (.5, '#4d452f'), (1, '#6e654a')], S=[(0, '#d99a3a'), (.5, '#f2bf55'), (1, '#ffe08a')])); sp = u01(fbm(243, 10, 300, .9), .6, 1.); c = mix(c, c * .45, sp * pick(N=.6, H=.9, S=.1)); return g * .0004 + n * .0003, c, .5 + n * .1 + sp * .2 + pick(N=0, H=.25, S=0), 0
@mk('weave', .5, .5)
def weave():
    """plaited bamboo strips"""
    U, W = uv(); n = 16; x, y = U * n, W * n; o = ((np.floor(x) + np.floor(y)) % 2).astype(bool); fx, fy = x % 1, y % 1; a = np.where(o, np.sin(np.pi * fx) ** .5 * sstep(0, .1, fy) * sstep(1, .9, fy), np.sin(np.pi * fy) ** .5 * sstep(0, .1, fx) * sstep(1, .9, fx)); g = np.where(o, fft_noise(251, 30, 700, .5, (12, 1)), fft_noise(252, 30, 700, .5, (1, 12))); i = (np.floor(x) * 16 + np.floor(y)).astype(int); k = RNG(253).random(256)[i]; c = ramp(k * .35 + g * .16 + .3, pick(N=[(0, '#7d5f36'), (.5, '#ad8a54'), (1, '#d2b57e')], H=[(0, '#231d14'), (.5, '#463c2c'), (1, '#6a5e48')], S=[(0, '#c9762f'), (.5, '#f0a548'), (1, '#ffd587')])) * (.35 + .65 * a)[..., None]; return a * .0022 + g * .0002, c, .7 + g * .06, 0
@mk('cloth', 1., .5)
def cloth():
    """woven cotton, white: the tint gives the colour"""
    U, W = uv(); n = 180; a = np.sin(2 * np.pi * U * n) * np.sin(2 * np.pi * W * n); m, w = fbm(261, 4, 120, 1.2), fbm(262, 1, 10, 1.4); c = ramp(m * .16 + a * .08 + .66, pick(N=[(0, '#b8b4aa'), (1, '#f7f5f0')], H=[(0, '#57534a'), (1, '#a19b8d')], S=[(0, '#efe4ee'), (1, '#ffffff')])); lo = fbm(263, 1, 7, 1.5); st = u01(fbm(263, 2, 40), .2, .9) * pick(N=.12, H=0, S=0) if C.st != 'H' else np.clip(u01(fbm(264, 26, 260, .9) + lo * .75, .75, 1.55) * .72 + u01(fbm(265, 9, 90, 1.) + lo * .9, .95, 1.8) * .42 + u01(lo, .1, 1.5) * .22 + np.exp(-((lo + .18 * fbm(266, 4, 60, 1.2) - .42) / .035) ** 2) * .22, 0, .86); c = mix(c, c * hexc('#54493a'), st); return a * .0003 + w * .002 + m * .0004, c, .93 + a * .02, 0
@mk('paper', 1., .5)
def paper():
    """mulberry paper (sa), white, with long fibres; for lanterns and parasols"""
    f = np.maximum(fft_noise(271, 14, 200, .8, (1, 9)), fft_noise(272, 14, 200, .8, (9, 2))); f = np.maximum(f, fft_noise(273, 14, 160, .8, (4, 5))); n = fbm(274, 2, 60, 1.1); k = u01(f, .7, 1.3); c = mix(ramp(n * .2 + .6, pick(N=[(0, '#e4d9c4'), (1, '#f8f2e4')], H=[(0, '#7f7664'), (1, '#b3a992')], S=[(0, '#ffeed6'), (1, '#fffaf0')])), pick(N='#cdbd9d', H='#5b5342', S='#ffdcae'), k * .5); st = u01(fbm(275, 2, 50), .3, .9) * pick(N=0, H=.7, S=0); c = mix(c, c * hexc('#4b3a26'), st); return k * .0003 + n * .0003, c, .8 + n * .04, 0
@mk('plastic', 1., .25)
def plastic(): n, f = fbm(281, 2, 60, 1.2), fbm(282, 40, 300, .8); c = ramp(n * .15 + .7, pick(N=[(0, '#dcdcda'), (1, '#f4f4f2')], H=[(0, '#77746c'), (1, '#a8a498')], S=[(0, '#f6f0f8'), (1, '#ffffff')])); return f * .00006, c, pick(N=.42, H=.7, S=.4) + n * .06, 0
@mk('rubber', 1., .25)
def rubber(): n, f = fbm(291, 2, 60, 1.2), fbm(292, 40, 300, .8); return f * .0002, ramp(n * .2 + .5, pick(N=[(0, '#141415'), (1, '#2c2b2a')], H=[(0, '#0c0c0c'), (1, '#2b2823')], S=[(0, '#2a2140'), (1, '#443659')])), .82 + n * .06, 0
@mk('glass', 1., .25)
def glass(): n = fbm(301, 1, 30, 1.3); return n * .0002, ramp(n * .25 + .5, pick(N=[(0, '#101a1f'), (1, '#27363d')], H=[(0, '#050708'), (1, '#1d201e')], S=[(0, '#27416e'), (1, '#3f7a9e')])), pick(N=.06, H=.35, S=.08) + u01(n, .2, 1) * .12, pick(N=.0, H=0, S=0)
@mk('water', 4., 1.)
def water():
    a, b = fft_noise(311, 3, 40, 1.3, (1, 1.8)), fft_noise(312, 14, 200, 1.2, (1, 1.4)); h = a * pick(N=.006, H=.0042, S=.02) + b * pick(N=.0018, H=.0009, S=.004); n = fbm(313, 1, 9); return h, ramp(n * .3 + a * .1 + .5, pick(N=[(0, '#2d3222'), (1, '#575738')], H=[(0, '#050807'), (1, '#111a16')], S=[(0, '#1b5f86'), (1, '#2fa7a8')])), pick(N=.05, H=.04, S=.08) + np.zeros_like(a), 0
@mk('soil', 2., .5)
def soil():
    """earth of a garden or field: crumbs and clods of four sizes, none like the next, dust between them, damp patches, a few pale stones and bits of old root"""
    if C.st == 'S': return soil_s()
    n, m, f = fbm(321, 1, 30, 1.35), fbm(322, 12, 260, 1.0), fbm(323, 90, 1000, .5); h = n * .010 + m * .0062 + f * .0016; t = np.zeros_like(n); hole = np.ones_like(n)
    for N_, sd, share, H_, k in ((17, 331, .22, .0170, .34), (41, 332, .40, .0100, .26), (97, 333, .52, .0052, .18), (210, 334, .55, .0024, .12)):
        w = (fbm(sd + 20, N_ * .6, N_ * 5, 1.1) * .13 / N_, fbm(sd + 30, N_ * .6, N_ * 5, 1.1) * .13 / N_); f1, f2, i, *_ = voro(N_, N_, sd, .98, w); q = RNG(sd + 40).random((N_ * N_, 3)); r1 = .26 + .42 * q[:, 1][i]; c = np.clip(1 - f1 / r1, 0, 1); c = np.sqrt(c * (2 - c)) * (q[:, 0][i] < share * (1 + .5 * n)); h = h + c * H_ * (.5 + .8 * q[:, 1][i]) * (1 + .25 * m); t = t + c * k * (.55 + .8 * q[:, 2][i]); hole = hole * (1 - .55 * sstep(.0, .35, c) * sstep(.75, .2, c))
    c = ramp(n * .13 + m * .12 + f * .09 + t * .95 + .25, pick(N=[(0, '#2f1e14'), (.4, '#573b2a'), (.75, '#7d5b43'), (1, '#a07f63')], H=[(0, '#0e0a08'), (.4, '#241c17'), (.75, '#3b3027'), (1, '#54483c')], S=[(0, '#7a3550'), (.5, '#ab5a58'), (1, '#dd9468')])) * hole[..., None]; f1, f2, i, *_ = voro(64, 64, 341, .98); q = RNG(342).random((4096, 2)); st = (1 - sstep(.10, .10 + .26 * q[:, 1][i], f1 * (1 + .5 * m))) * (q[:, 0][i] > .985); c = mix(c, pick(N='#8d7763', H='#4c443c', S='#ffd2a0'), st * .75); h = h + st * .007; d = u01(fbm(343, 1, 16, 1.4), .1, .8); c = c * (1.12 - .24 * d)[..., None]; return h, c, np.clip(.97 - .12 * d, 0, 1), 0
def soil_s():
    f1, f2, i, *_ = voro(44, 44, 321, .95, (fbm(322, 4, 60) * .01, fbm(323, 4, 60) * .01)); k = 1 - sstep(.1, .75, f1); n, f = fbm(324, 2, 60, 1.2), fbm(325, 60, 900, .6); h = k * .018 * (.4 + RNG(326).random(1936)[i]) + n * .01 + f * .002; return h, ramp(k * .3 + n * .2 + f * .12 + .3, pick(N=[(0, '#2b1a10'), (.5, '#55382a'), (1, '#83614a')], H=[(0, '#0e0a08'), (.5, '#241c17'), (1, '#3f352c')], S=[(0, '#7a3550'), (.5, '#ab5a58'), (1, '#dd9468')])), np.full_like(n, .95), 0
@mk('laterite', 3., 1.)
def laterite():
    """red earth of a village track, driven hard: fine grit, a few small stones, dust in the hollows"""
    n, m, f = fbm(331, 2, 30, 1.2), fbm(332, 12, 260, .9), fbm(333, 160, 1000, .35); f1, f2, i, *_ = voro(120, 120, 334); q = RNG(335).random((14400, 2)); st = (1 - sstep(.10, .34, f1)) * (q[:, 0][i] > .90); g1, *_ = voro(300, 300, 336); gr = (1 - sstep(.10, .45, g1)); h = n * .007 + m * .003 + f * .0010 + st * .007 + gr * .0009; c = ramp(n * .16 + m * .22 + .5, pick(N=[(0, '#74493a'), (.5, '#9c6a50'), (1, '#c0967a')], H=[(0, '#241a15'), (.5, '#40302a'), (1, '#5c4a40')], S=[(0, '#a65a4a'), (.5, '#cf8258'), (1, '#efb076')])) * (1 + f[..., None] * .10); c = mix(c, c * .80, gr * .5); c = mix(c, pick(N='#b7977e', H='#5a5048', S='#ffd2a0'), st * (.4 + .5 * q[:, 1][i])); return h, c, np.full_like(n, .95), 0
# ------------------------------------------------------------------ kanok ornament
def leaf_sdf(X, Y, ax, ay, ang, L, wd, curl):
    """flame leaf: tapered, bent stroke. returns 0..1 relief"""
    c, s = math.cos(ang), math.sin(ang); u = ((X - ax) * c + (Y - ay) * s) / L; v = (-(X - ax) * s + (Y - ay) * c) / L; v = v - curl * u * u; w = wd * np.sqrt(np.clip(u, 0, 1)) * np.clip(1 - u, 0, 1) ** .75 * 2.1; k = np.clip(1 - np.abs(v) / np.maximum(w, 1e-4), 0, 1); return np.where((u > 0) & (u < 1), np.sqrt(np.clip(k * (2 - k), 0, 1)) * (.72 + .28 * sstep(.03, .22, np.abs(v) / np.maximum(w, 1e-4))), 0)
def scroll(put, x, y, r, ang, hand, depth, g):
    """one spiral vine with leaves on its outside; put(bbox, fn) draws into the picture"""
    t = np.linspace(0, 1, 70); th = ang + hand * t * 2 * np.pi * 1.32; rad = r * (1 - t) ** .82 * .97 + r * .05; px, py = x + rad * np.cos(th), y + rad * np.sin(th); w = r * (.085 * (1 - t) + .035)
    def stem(X, Y):
        d = np.full(X.shape, 9.); 
        for a in range(0, 69, 1): d = np.minimum(d, np.hypot(X - px[a], Y - py[a]) / w[a])
        k = np.clip(1 - d, 0, 1); return np.sqrt(k * (2 - k)) * .85
    put((x - r * 1.2, y - r * 1.2, x + r * 1.2, y + r * 1.2), stem)
    n = 15
    for q in np.linspace(.0, .86, n):
        a = int(q * 69); tx, ty = px[min(a + 1, 69)] - px[a], py[min(a + 1, 69)] - py[a]; dirn = math.atan2(ty, tx); L = r * (.66 - .40 * q) * (1 + .15 * g.random())
        put((px[a] - L, py[a] - L, px[a] + L, py[a] + L), lambda X, Y, a=a, d=dirn, L=L: leaf_sdf(X, Y, px[a], py[a], d - hand * .70, L, .17, hand * .75))
        if q < .72: L2 = L * .60; put((px[a] - L2, py[a] - L2, px[a] + L2, py[a] + L2), lambda X, Y, a=a, d=dirn, L=L2: leaf_sdf(X, Y, px[a], py[a], d + hand * .75, L, .2, -hand * .5))
    ex, ey = x + r * .02, y + r * .02                                         # flower bud in the eye
    for k in range(6): L = r * .22; put((ex - L, ey - L, ex + L, ey + L), lambda X, Y, k=k: leaf_sdf(X, Y, ex, ey, k * math.pi / 3 + ang, r * .2, .26, 0))
_K = {}
def kanok_tile(seed, n):
    """n x n scrolls that turn into each other, tiling"""
    key = (seed, n, C.R)
    if key in _K: return _K[key]
    R = C.R; H = np.zeros((R, R), np.float32); g = RNG(seed)
    def put(bb, fn):
        x0, y0, x1, y1 = [int(math.floor(q * R)) for q in bb]; ix, iy = np.arange(x0, x1 + 2), np.arange(y0, y1 + 2); X, Y = np.meshgrid((ix + .5) / R, (iy + .5) / R); v = fn(X, Y); S = np.ix_(iy % R, ix % R); H[S] = np.maximum(H[S], v)
    r = .5 / n
    for j in range(n):
        for i in range(n): hand = 1 if (i + j) % 2 == 0 else -1; scroll(put, (i + .5) / n, (j + .5) / n, r * .93, math.pi * (.5 if hand > 0 else 1.5) + (0 if j % 2 else math.pi), hand, 0, g)
    for j in range(n):                                                        # fill the corners between four scrolls
        for i in range(n):
            for k in range(12):
                L = r * (.62 if k % 3 == 0 else .40); a = k * math.pi / 6; x, y = i / n, j / n; put((x - L, y - L, x + L, y + L), lambda X, Y, a=a, x=x, y=y, L=L: leaf_sdf(X, Y, x, y, a, L * .95, .20, .35 if k % 2 else -.35))
    _K[key] = H; return H
# ------------------------------------------------------------------ finishing and files
def painterly(c, h, r):
    """stylish look: colour in brush strokes, shade shifted towards violet, small bumps gone"""
    R = C.R; n = 74; a = fbm(901, 1, 7, 1.4); f1, f2, i, ox, oy = voro(n, int(n * .55), 902, .95, (a * .012, fbm(903, 1, 7) * .012)); N = n * int(n * .55); cnt = np.bincount(i.ravel(), minlength=N).astype(float) + 1e-6; m = np.stack([np.bincount(i.ravel(), c[..., k].ravel(), N) / cnt for k in range(3)], -1)[i]; s = blur(c, .003); j = RNG(904).random(N)[i]; q = m * .55 + s * .45; q = q * (.965 + .07 * j)[..., None]; l = q.mean(-1); q = mix(q, q * np.array([.93, .88, 1.10]), np.clip((.55 - l) * .8, 0, .35)); return q.astype(np.float32), blur(h, .0022), np.clip(blur(r, .003) + (j - .5) * .05, 0, 1)
def normal(h, tile, dx=True):
    """height in metres -> tangent normal; DirectX (green down) for Unreal"""
    R = C.R; k = R / tile / 2; gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k; n = np.stack([-gx, (-gy if dx else gy), np.ones_like(h)], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True) * .5 + .5
def cavity(h, tile):
    o = np.ones_like(h)
    for s, k in ((.003, .5), (.012, .35), (.04, .2)): d = (blur(h, s) - h) / (tile * s * .55); o = o * (1 - k * np.clip(d, 0, 1))
    return o
CLEAN = {'mosaic', 'glass', 'water', 'weave', 'glaze', 'silk', 'lumen', 'aurum', 'scalepave', 'laikham', 'crystal', 'celadon', 'rubber', 'silverwork'}         # never through the brush filter
def make(name, size):
    tile, k, fn = MK[name]; C.R = int(size * k); h, c, r, m, *al = fn(); h = np.asarray(h, np.float32); r = np.broadcast_to(np.asarray(r, np.float32), h.shape); m = np.broadcast_to(np.asarray(m, np.float32), h.shape)
    if C.st == 'S' and name not in CLEAN and not al: c, h, r = painterly(c, h, r)
    if al: c = np.concatenate([c, al[0][..., None]], -1)
    n = normal(h, tile); return np.clip(c, 0, 1), n, np.stack([cavity(h, tile), np.clip(r, .03, 1), np.clip(m, 0, 1)], -1)
def save(path, a, q=92):
    import OpenImageIO as oi
    a = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); s = oi.ImageSpec(a.shape[1], a.shape[0], a.shape[2], 'uint8')
    if path.endswith('.jpg'): s.attribute('Compression', f'jpeg:{q}'); s.attribute('jpeg:subsampling', '4:4:4' if q > 91 or path.endswith('_N.jpg') else '4:2:0')
    o = oi.ImageOutput.create(path); assert o and o.open(path, s), oi.geterror(); o.write_image(a); o.close()
def main(a):
    load(); C.st = a[0]; names = [x for x in a[1:] if '=' not in x] or list(MK); kw = dict(x.split('=', 1) for x in a[1:] if '=' in x); size = int(kw.get('size', 2048)); out = kw.get('out') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'textures', dict(N='normal', H='horror', S='stylish')[C.st]); os.makedirs(out, exist_ok=True)
    for n in names:
        t = time.time(); c, nn, orm = make(n, size); p = os.path.join(out, f'T_CM_{C.st}_{n}_'); save(p + ('BC.png' if c.shape[2] == 4 else 'BC.jpg'), c, 91); save(p + 'N.jpg', nn, 94); save(p + 'ORM.jpg', orm, 88); print(n, C.R, round(time.time() - t, 1), 's', flush=True)
if __name__ == '__main__':
    from cm import tex as T; T.main(sys.argv[1:])
