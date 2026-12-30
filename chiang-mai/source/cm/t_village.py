"""materials of the mountain villages: old wood, carved teak, corrugated iron, cement tiles, river stones, moss, straw, leaves, sign letters"""
import os, json
from .tex import *
from .tex import C, pick, kanok_tile
HERE = os.path.dirname(os.path.abspath(__file__))
@mk('oldwood', 2., 1.)
def oldwood():
    """sun-dried dark house timber: fine straight grain along u, open cracks, silver where the rain reaches it"""
    w = fbm(701, 1, 5, 1.6) * .0035; g = warp(fft_noise(702, 14, 900, .75, (34, 1)), w * 0, w); g2 = warp(fft_noise(703, 4, 120, 1.1, (18, 1)), w * 0, w); f = fft_noise(704, 80, 900, .4, (9, 1)); lg = fbm(705, 1, 9, 1.3)
    ck = sstep(.80, 1.30, warp(fft_noise(706, 14, 190, .8, (40, 1)), w * 0, w)) * u01(fbm(707, 1, 14), -.2, .5); f1, _, i, ox, oy = voro(7, 9, 708, .9); r0 = RNG(709).random(63)[i]; kn = (1 - sstep(.030, .085, np.sqrt(ox * ox * .30 + oy * oy))) * (r0 > .90)          # few, small, soft knots
    h = g * .0005 + g2 * .0006 - ck * .0040 + f * .00018 - kn * .0008; t = g2 * .24 + g * .26 + .5 + lg * .10
    c = ramp(t, pick(N=[(0, '#291c14'), (.4, '#4d392b'), (.7, '#6b523f'), (1, '#8a6f58')], H=[(0, '#1a1410'), (.45, '#352c25'), (.75, '#4b4138'), (1, '#665c50')], S=[(0, '#4a2038'), (.35, '#6B3048'), (.75, '#7c3a52'), (1, '#94485e')])); gy = u01(fbm(710, 1, 26, 1.1) + g * .15, -.15, .85)
    c = mix(c, ramp(t, pick(N=[(0, '#47423b'), (1, '#a39a8c')], H=[(0, '#2a2824'), (1, '#747064')], S=[(0, '#6B3048'), (1, '#8a4458')])), gy * pick(N=.62, H=.75, S=.25)); c = mix(c, c * pick(N=.22, H=.22, S=.6), np.clip(ck + kn * .50, 0, 1)); d = u01(fbm(711, 2, 60, 1.2), .25, .95) * pick(N=.45, H=.7, S=0); c = mix(c, c * .5, d); r = .78 + g * .05 + gy * .09 - d * .06; c, h, r = moss(c, h, r, 712, pick(N=.02, H=.34, S=0)); return h, c, r, 0
@mk('woodcarve', 1., 1.)
def woodcarve():
    """unpainted carved teak: vine and flame leaves in relief, pale and dry on top, dark in the ground"""
    k = kanok_tile(721, 2); h0, _, r, _ = oldwood(); g = fft_noise(722, 14, 700, .8, (20, 1)); s = sstep(.08, .30, k); n = fbm(723, 2, 50, 1.2); t = np.clip(.42 + k * .42 + g * .10 + n * .12, 0, 1)
    c = mix(ramp(g * .2 + .5, pick(N=[(0, '#3c2a1c'), (1, '#634731')], H=[(0, '#1f1913'), (1, '#3b3127')], S=[(0, '#3A1A30'), (1, '#6B3048')])), ramp(t, pick(N=[(0, '#5e4430'), (.5, '#7f6045'), (1, '#a78a6d')], H=[(0, '#3a3128'), (.5, '#5c5144'), (1, '#80745f')], S=[(0, '#a8742c'), (.5, '#D8A23C'), (1, '#f1cb74')])), s); d = u01(fbm(724, 3, 60, 1.2), .3, 1.) * pick(N=.4, H=.75, S=0); c = mix(c, c * .5, d); r = .74 + (1 - s) * .14 + g * .04; h = np.clip(k, 0, 1.2) * .017 + h0 * .7; c, h, r = moss(c, h, r, 725, pick(N=.03, H=.36, S=0)); return h, c, r, 0
@mk('zinc', 2., 1.)
def zinc():
    """galvanised iron sheet, the waves are modelled; u runs down the slope with the rain"""
    n, m, f = fbm(731, 1, 24, 1.3), fbm(732, 6, 160, 1.1), fbm(733, 80, 900, .6); f1, f2, i, *_ = voro(90, 90, 734, .95); sp = RNG(735).random(8100)[i]; run = fft_noise(736, 3, 260, 1., (14, 1)); n2 = fbm(737, 1, 7, 1.0); st_ = fft_noise(739, 5, 320, .9, (26, 1)); w = u01(n2 * .75 + st_ * .55 + run * .30 + m * .12 + f * .14, pick(N=.55, H=-.45, S=5.), pick(N=2.1, H=.75, S=6.))
    base = ramp(n * .16 + sp * .12 + run * .08 + .45, pick(N=[(0, '#6a6a65'), (.5, '#96958e'), (1, '#bfbdb3')], H=[(0, '#404449'), (.5, '#6b6f71'), (1, '#969896')], S=[(0, '#D9553F'), (.5, '#E8694A'), (1, '#F08A5D')])); rust = ramp(m * .3 + run * .22 + f * .10 + .5, pick(N=[(0, '#3a1c10'), (.4, '#6e3a1f'), (.75, '#995a30'), (1, '#bd8450')], H=[(0, '#20120b'), (.45, '#4a2a1a'), (.8, '#784728'), (1, '#9c673c')], S=[(0, '#B8405A'), (1, '#D9553F')])); c = mix(base, rust, w); dk = u01(run + n * .4, .3, 1.2) * pick(N=.35, H=.6, S=0); c = mix(c, c * .45, dk); r = np.clip(.44 + n * .06 + w * .42 + dk * .1, 0, 1); h = w * .0006 * (1 + f) + m * .0002; c, h, r = moss(c, h, r, 738, pick(N=.10, H=.30, S=0)); return h, c, r, np.where(w > .25, .0, pick(N=.22, H=.25, S=.05)) * (1 - dk)
@mk('cementtile', 1., 1.)
def cementtile():
    """old grey cement tiles under lichen, soot and moss"""
    n, m, f = fbm(741, 2, 40, 1.2), fbm(742, 10, 220, 1.), fbm(743, 100, 900, .6); f1, *_ = voro(80, 80, 744); pit = 1 - sstep(.04, .2, f1); c = ramp(n * .28 + m * .24 + .5, pick(N=[(0, '#4a443a'), (.4, '#75695a'), (.75, '#948774'), (1, '#b5a78f')], H=[(0, '#201f1c'), (.45, '#44413b'), (.8, '#656054'), (1, '#8b8271')], S=[(0, '#D9553F'), (.5, '#E8694A'), (1, '#F08A5D')])); li = u01(fbm(745, 8, 200, 1.), .45, .85); c = mix(c, pick(N='#a7a894', H='#6a6f5e', S='#F08A5D'), li * pick(N=.55, H=.5, S=.10)); so = u01(fbm(746, 2, 50, 1.2), .05, .85); c = mix(c, c * .42, so * pick(N=.6, H=.8, S=0)); h = n * .001 + m * .0009 + f * .0003 - pit * .0012; r = .88 + f * .04; c, h, r = moss(c, h, r, 747, pick(N=.40, H=.72, S=.0)); return h, c, r, 0
@mk('cobble', 2., 1.)
def cobble():
    """river stones set in cement, wet in the hollows"""
    a, b = fbm(751, 3, 30, 1.3) * .006, fbm(752, 3, 30, 1.3) * .006; nx, ny = pick(N=(13, 13), H=(13, 13), S=(8, 8)); f1, f2, i, ox, oy = voro(nx, ny, 753, .62, (a, b)); g = RNG(754).random((nx * ny, 4)); dd = (f2 - f1) * (1.25 - .55 * f1); e = sstep(.10, .26, dd) * sstep(.98, .72, f1); dome = np.clip(1 - f1 * f1 * 1.25, 0, 1) ** .6; m, f, q = fbm(755, 8, 200, 1.1), fbm(756, 90, 900, .7), fbm(757, 1, 9)
    st = ramp(g[:, 0][i] * .7 + m * .12 + .12, pick(N=[(0, '#4b4a46'), (.35, '#77736a'), (.7, '#978f82'), (1, '#b7ab99')], H=[(0, '#1a1a19'), (.45, '#35342f'), (1, '#5b574e')], S=[(0, '#8a5a6e'), (.35, '#b98a86'), (.7, '#dcbca0'), (1, '#F6E7CF')])) * (1 + f[..., None] * pick(N=.10, H=.12, S=.02)); st = st * (.97 + .06 * g[:, 1:4][i]); mo = mix(pick(N='#6d675c', H='#26241f', S='#7a4a5e'), pick(N='#4d493f', H='#141310', S='#5e3648'), u01(m)); c = mix(mo, st, e); h = e * (.006 + .020 * dome * (.7 + .5 * g[:, 1][i])) + m * .001 + f * .0004
    wet = np.clip(u01(q, pick(N=-.1, H=-.6, S=9.), pick(N=.8, H=.2, S=10.)) + (1 - e) * pick(N=.45, H=.7, S=0), 0, 1); r = (.80 + m * .05) * (1 - wet) + pick(N=.20, H=.10, S=.5) * wet; c = c * (1 - .38 * wet)[..., None]; c, h, r = moss(c, h, r, 758, pick(N=.22, H=.55, S=.2)); return h, c, r, 0
@mk('riverstone', 1., 1.)
def riverstone():
    """boulder skin: granite speckle, dark water marks"""
    n, m, f = fbm(761, 1, 24, 1.3), fbm(762, 8, 200, 1.1), fbm(763, 120, 900, .5); f1, f2, i, *_ = voro(150, 150, 764, .95); s = RNG(765).random(22500)[i]; c = ramp(n * .30 + m * .22 + .5, pick(N=[(0, '#4a4842'), (.45, '#77736a'), (.8, '#989284'), (1, '#b4ac9b')], H=[(0, '#141413'), (.45, '#2b2a27'), (.8, '#434039'), (1, '#5d584e')], S=[(0, '#8a5a6e'), (.40, '#b98a86'), (.75, '#dcbca0'), (1, '#F6E7CF')])); c = c * (.86 + .28 * s)[..., None] if C.st != 'S' else c; c = mix(c, c * .35, (s > .93) * pick(N=.7, H=.6, S=0)); li = u01(fbm(766, 5, 120, 1.), .5, .85); c = mix(c, pick(N='#aab09a', H='#666b5c', S='#ffe0c8'), li * pick(N=.5, H=.45, S=.1)); h = n * .006 + m * .003 + f * .0005; r = .82 + f * .05; c, h, r = moss(c, h, r, 767, pick(N=.24, H=.52, S=.15)); return h, c, r, 0
@mk('mossmat', .5, .5)
def mossmat():
    n, m, f = fbm(771, 2, 20, 1.2), fbm(772, 10, 120, .9), fbm(773, 60, 500, .3); f1, *_ = voro(26, 26, 774); d = 1 - sstep(.0, .8, f1); h = d * .008 + m * .004 + f * .002; c = ramp(d * .3 + f * .22 + n * .16 + .28, pick(N=[(0, '#1c2410'), (.45, '#41521f'), (.8, '#66782f'), (1, '#93a04c')], H=[(0, '#0b0d08'), (.45, '#1f2415'), (.8, '#343a22'), (1, '#545534')], S=[(0, '#17665f'), (.45, '#2f9a78'), (.8, '#63c48a'), (1, '#b6e69a')])); return h, c, np.full_like(n, .96), 0
@mk('straw', .5, .5)
def straw():
    """dry grass and rice straw, stalks along u"""
    g, g2, f = fft_noise(781, 20, 900, .35, (26, 1)), fft_noise(782, 5, 120, .8, (12, 1)), fft_noise(783, 60, 500, .3, (6, 1)); c = ramp(g * .30 + g2 * .20 + f * .05 + .46, pick(N=[(0, '#3b2e1e'), (.4, '#75603f'), (.75, '#a08a5f'), (1, '#c9b68a')], H=[(0, '#171410'), (.45, '#413c30'), (.8, '#6a6250'), (1, '#9c9174')], S=[(0, '#b5663a'), (.45, '#e09a48'), (.8, '#f8c365'), (1, '#ffe39a')])); st = u01(fbm(784, 2, 30), .2, 1.) * pick(N=.4, H=.5, S=0); c = mix(c, c * hexc(pick(N='#8c877a', H='#5f655a', S='#ffffff')), st); return g * .0012 + g2 * .001, c, .93 + f * .03, 0
@mk('villeaf', 1., .25)
def villeaf():
    """one broad leaf per tile: midrib at v .5, side veins; pale green, the tint makes it darker or yellow"""
    U, W = uv(); y = np.abs(W - .5) * 2; rib = 1 - sstep(.015, .07, y); ve = 1 - sstep(.0, .22, np.abs(((U + y * .22) * 9) % 1 - .5) * 2); n, f = fbm(791, 2, 30, 1.2), fbm(792, 30, 250, .6); c = ramp(n * .25 + f * .08 + .5 - ve * .12, pick(N=[(0, '#45602a'), (.5, '#6f8c3c'), (1, '#9cb35a')], H=[(0, '#23291a'), (.5, '#3d4228'), (1, '#625c3a')], S=[(0, '#2a9a80'), (.5, '#4fc392'), (1, '#a4e6a6')])); c = mix(c, pick(N='#b9c47e', H='#6c6844', S='#d4f5b0'), np.clip(rib + ve * .22, 0, 1) * .7); sp = u01(fbm(793, 6, 90, 1.), .55, .8) * pick(N=.25, H=.95, S=0); c = mix(c, pick(N='#7a5a30', H='#1e150e', S='#ffffff'), sp); return rib * .006 + ve * .002, c, np.full_like(n, pick(N=.52, H=.72, S=.5)) + sp * .2, 0
@mk('logend', 1., .25)
def logend():
    """cut end of a log: year rings round the middle of the tile, bark at the rim, drying cracks"""
    U, W = uv(); x, y = U - .5, W - .5; w = fbm(801, 2, 20, 1.3) * .012; r_ = np.sqrt(x * x + y * y) + w; a = np.arctan2(y, x); rg = .5 + .5 * np.sin(r_ * 2 * np.pi * pick(N=26, H=26, S=11)); k = RNG(802).random(24) * 6.283; ck = np.zeros_like(r_)
    for j, q in enumerate(k[:7]): d = np.abs((a - q + fbm(810 + j, 3, 30, 1.2) * .16 + np.pi) % (2 * np.pi) - np.pi) * r_; ck = np.maximum(ck, (1 - sstep(.0008, .0055, d)) * sstep(.02, .10, r_) * sstep(.18 + .28 * ((j * .37) % 1), .10 + .2 * ((j * .37) % 1), r_) * .75)
    n = fbm(803, 4, 120, 1.); c = ramp(rg * .3 + n * .14 + .42 - r_ * .3, pick(N=[(0, '#7a5a3c'), (.5, '#ad8a62'), (1, '#d3b48a')], H=[(0, '#2a241d'), (.5, '#4b4236'), (1, '#6f6453')], S=[(0, '#e08a58'), (.5, '#f8b878'), (1, '#ffe0a8')])); c = mix(c, pick(N='#3a2a1e', H='#14110e', S='#6d2f48'), np.clip(sstep(.445, .465, r_) + ck * .9, 0, 1)); return rg * .001 - ck * .006, c, .88 + n * .03, 0
@mk('clayjar', 1., .5)
def clayjar():
    """low-fired red-brown water jar"""
    n, m, f = fbm(811, 1, 20, 1.2), fft_noise(812, 8, 300, .9, (1, 12)), fbm(813, 60, 700, .6); c = ramp(n * .25 + m * .12 + .5, pick(N=[(0, '#6e3a24'), (.5, '#9d5d3e'), (1, '#c08561')], H=[(0, '#2a1d16'), (.5, '#4a362a'), (1, '#6b5444')], S=[(0, '#d2553c'), (.5, '#f07f55'), (1, '#ffab78')])); sa = u01(fbm(814, 2, 50, 1.2), .3, .9); c = mix(c, pick(N='#c9b49a', H='#5c594c', S='#ffd0a0'), sa * pick(N=.35, H=.4, S=.1)); r = .82 + f * .05; h = m * .0006 + f * .0002; c, h, r = moss(c, h, r, 815, pick(N=.12, H=.5, S=0)); return h, c, r, 0
@mk('mudbank', 2., 1.)
def mudbank():
    """wet clay of the paddy banks with short grass roots"""
    n, m, f = fbm(821, 1, 20, 1.3), fbm(822, 8, 160, 1.1), fbm(823, 60, 700, .6); f1, f2, *_ = voro(16, 16, 824, .95, (m * .01, n * .01)); cr = (1 - sstep(.0, .10, f2 - f1)) * u01(n, -.1, .6); h = n * .010 + m * .006 + f * .001 - cr * .006 * pick(N=1, H=1, S=0); c = ramp(n * .28 + m * .24 + .5, pick(N=[(0, '#352618'), (.5, '#5b4530'), (1, '#86694b')], H=[(0, '#100d0a'), (.5, '#241d16'), (1, '#3e3428')], S=[(0, '#8a4550'), (.5, '#b8685a'), (1, '#e09870')])); c = mix(c, c * .45, cr * .7); wet = u01(-n - m * .3, .1, .8) * pick(N=.8, H=1, S=.2); r = .92 * (1 - wet) + .30 * wet; c = c * (1 - wet * .3)[..., None]; c, h, r = moss(c, h, r, 826, pick(N=.34, H=.42, S=.3)); return h, c, r, 0
@mk('vilfilm', 1., .5, mask=True)
def vilfilm():
    """milky greenhouse film: folds, dust, tears (many in the horror set). uv 0..1"""
    U, W = uv(); a, b = fft_noise(831, 3, 60, 1.1, (1, 5)), fbm(832, 2, 40, 1.2); c = ramp(a * .10 + b * .10 + .62, pick(N=[(0, '#bcc8be'), (.5, '#dde5dd'), (1, '#f4f7f1')], H=[(0, '#3f443a'), (.5, '#66695a'), (1, '#8a8a76')], S=[(0, '#8fd8d0'), (.5, '#c8f0e4'), (1, '#f4fff6')])); d = u01(fbm(833, 1, 12, 1.3) * .5 + (W - .5) * 1.6, .15, 1.5) * pick(N=.30, H=.8, S=0); c = mix(c, c * hexc(pick(N='#8c8a6a', H='#2c2e22', S='#a0d0c0')), d); t = fft_noise(834, 2, 60, 1.4, (1, 3)) + fbm(835, 20, 200, .8) * .12; al = 1 - sstep(pick(N=1.62, H=.52, S=9), pick(N=1.64, H=.54, S=10), t); return a * .006 + b * .004, c, np.full_like(a, pick(N=.28, H=.6, S=.3)), 0, al
@mk('villetter', 1., 1., mask=True)
def villetter():
    """sheet with the sign words (cm/data/vil_letters.*), white paint; letters flake off with age"""
    a = np.load(os.path.join(HERE, 'data', 'vil_letters.npy')).astype(np.float32) / 255; R = C.R; k = a.shape[0] // R
    if k > 1: a = a[:k * R, :k * R].reshape(R, k, R, k).mean((1, 3))
    elif R > a.shape[0]: a = np.kron(a, np.ones((R // a.shape[0],) * 2, np.float32))
    n, f = fbm(841, 8, 300, 1.), fbm(842, 100, 900, .7); k = np.zeros((R, 1), np.float32) + np.zeros((1, R), np.float32); v = 1 - (np.arange(R) + .5) / R
    for w_, (u0, v0, u1, v1, _) in json.load(open(os.path.join(HERE, 'data', 'vil_letters.json'), encoding='utf8')).items():          # tone marks and vowels stand above the letters and are small: the paint holds there, so that every word stays readable
        i, j = np.flatnonzero((v > v0 - .004) & (v < v1 + .004)), slice(int(u0 * R), int(u1 * R) + 1); q = (v[i] - v0) / (v1 - v0); k[i[0]:i[-1] + 1, j] = (np.ones(len(i)) if w_ == 'menu' else np.clip((q - .48) / .14, 0, 1))[:, None]
    fl = u01(n + f * .3 - .55 * k, pick(N=.75, H=.40, S=9), pick(N=.95, H=.60, S=10)) * (1 - .35 * k); c = ramp(n * .15 + f * .06 + .6, pick(N=[(0, '#cfc8b8'), (1, '#f6f2e8')], H=[(0, '#7c766a'), (1, '#aaa394')], S=[(0, '#fff0dc'), (1, '#ffffff')])); return a * .0004, c, np.full_like(a, pick(N=.6, H=.85, S=.5)), 0, a * (1 - fl)
