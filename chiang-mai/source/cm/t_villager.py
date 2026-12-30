"""materials of the rebuilt mountain villages and Lanna houses. Colours read from photographs of Mae Kampong"""
import numpy as np
from .tex import *
from .geo import sstep, hexc as hexc_
from .tex import mk, C, pick, fbm, fft_noise, voro, uv, ramp, mix, u01, blur, warp, moss, RNG
@mk('fibrecem', 2., 1.)
def fibrecem():
    """old corrugated fibre-cement roof sheet (krabueang lon): brown-grey, black rain streaks down the slope (u), pale lichen spots"""
    n, m, f = fbm(3701, 1, 24, 1.3), fbm(3702, 8, 200, 1.1), fbm(3703, 90, 900, .6); run = fft_noise(3704, 3, 300, 1., (16, 1)); f1, f2, i, *_ = voro(60, 60, 3705, .95); sp = RNG(3706).random(3600)[i]
    c = ramp(n * .22 + m * .16 + run * .16 + .52, pick(N=[(0, '#4b4640'), (.4, '#746d64'), (.75, '#958d82'), (1, '#b3ab9f')], H=[(0, '#1f1e1b'), (.45, '#403d37'), (.8, '#5e5a51'), (1, '#807a6d')], S=[(0, '#D9553F'), (.5, '#E8694A'), (1, '#F08A5D')]))
    dk = u01(run * .8 + n * .5, -.05, 1.) * pick(N=.55, H=.75, S=0); c = mix(c, c * .42, dk); li = (1 - sstep(.10, .34, f1)) * (sp > .80); c = mix(c, pick(N='#c3c0ad', H='#74786a', S='#F08A5D'), li * pick(N=.45, H=.35, S=0)); h = m * .0006 + f * .0003 + li * .0003; r = .90 + f * .04
    c, h, r = moss(c, h, r, 3707, pick(N=.12, H=.55, S=0)); return h, c, r, 0
def _grain(s):
    w = fbm(s, 1, 5, 1.6) * .0035; g = warp(fft_noise(s + 1, 14, 900, .75, (34, 1)), w * 0, w); g2 = warp(fft_noise(s + 2, 4, 120, 1.1, (18, 1)), w * 0, w); f = fft_noise(s + 3, 80, 900, .4, (9, 1)); ck = sstep(.95, 1.45, warp(fft_noise(s + 4, 14, 190, .8, (40, 1)), w * 0, w)) * u01(fbm(s + 5, 1, 14), -.1, .6); return g, g2, f, ck
@mk('oiledteak', 2., 1.)
def oiledteak():
    """teak boards under yearly oil or varnish: honey brown, still glossy in places, greyer where the rain reaches; takes a tint"""
    g, g2, f, ck = _grain(3711); lg = fbm(3717, 1, 9, 1.3); h = g * .0003 + g2 * .0004 - ck * .0025; t = g2 * pick(N=.12, H=.26, S=.26) + g * pick(N=.16, H=.22, S=.22) + .5 + lg * .12
    c = ramp(t, pick(N=[(0, '#6a4a30'), (.4, '#977350'), (.7, '#b08b65'), (1, '#c9a881')], H=[(0, '#1f1510'), (.45, '#403024'), (.75, '#5a4838'), (1, '#77654f')], S=[(0, '#4a2038'), (.35, '#6B3048'), (.75, '#7c3a52'), (1, '#94485e')])); c = mix(c, c * .35, ck); gy = u01(fbm(3718, 1, 26, 1.1) + g * .15, .30, 1.2); c = mix(c, pick(N='#8f7f6d', H='#4e473d', S='#6B3048'), gy * pick(N=.32, H=.8, S=.1)); r = .46 + g * .05 + gy * .3 + ck * .2 + pick(N=0, H=.3, S=0)
    if C.st == 'H': c, h, r = moss(c, h, r, 3719, .30)
    return h, c, np.clip(r, 0, 1), 0
@mk('silverwood', 2., 1.)
def silverwood():
    """boards that have never been oiled: silver-grey, brown only in the lee, white crusts of lichen, deep open grain"""
    g, g2, f, ck = _grain(3721); n, m = fbm(3727, 2, 40, 1.2), fbm(3728, 10, 260, .9); h = g * .0007 + g2 * .0008 - ck * .0045 + f * .0002; t = g2 * .24 + g * .28 + .5
    c = ramp(t, pick(N=[(0, '#4a433b'), (.4, '#776f65'), (.7, '#978f84'), (1, '#b9b2a6')], H=[(0, '#1a1815'), (.45, '#37332d'), (.75, '#524d44'), (1, '#726c60')], S=[(0, '#4a2038'), (.5, '#6B3048'), (1, '#94485e')])); br = u01(n + g * .3, .1, 1.1); c = mix(c, ramp(t, pick(N=[(0, '#3a271b'), (1, '#8d6a4e')], H=[(0, '#1f1712'), (1, '#4a3b2f')], S=[(0, '#6B3048'), (1, '#8a4458')])), br * .65); li = u01(m + n * .3, .65, 1.05); c = mix(c, pick(N='#bdbbae', H='#6b6f62', S='#94485e'), li * .45); c = mix(c, c * .25, ck); r = .86 + g * .04; c, h, r = moss(c, h, r, 3729, pick(N=.06, H=.42, S=0)); return h, c, r, 0
@mk('streamrock', 2., 1.)
def streamrock():
    """granite and gneiss in the bed of the Mae Kampong stream: grey with a warm cast, dark and pale grains, weak rust stains, green film on top"""
    n, m, f = fbm(3731, 1, 24, 1.4), fbm(3732, 8, 240, 1.1), fbm(3733, 120, 900, .5); f1, f2, i, *_ = voro(220, 220, 3734, .95); s = RNG(3735).random(48400)[i]; c = ramp(n * .26 + m * .18 + .5, pick(N=[(0, '#3f3d39'), (.4, '#6f6c65'), (.75, '#918d84'), (1, '#b7b2a7')], H=[(0, '#171513'), (.45, '#34302a'), (.8, '#4f483d'), (1, '#6b6253')], S=[(0, '#8a5a6e'), (.40, '#b98a86'), (.75, '#dcbca0'), (1, '#F6E7CF')])); c = c * (.84 + .30 * s)[..., None] if C.st != 'S' else c; ru = u01(fbm(3736, 1, 16, 1.3), .15, .9); c = mix(c, pick(N='#7f6a50', H='#4a2f1c', S='#dcbca0'), ru * pick(N=.26, H=.4, S=0)); ck = sstep(.9, 1.3, fft_noise(3737, 2, 60, 1.3, (1, 5))); c = mix(c, c * .4, ck * .7); h = n * .010 + m * .003 + f * .0004 - ck * .006; r = .70 + f * .05 - ru * .12; c, h, r = moss(c, h, r, 3738, pick(N=.20, H=.5, S=.1)); return h, c, np.clip(r, .1, 1), 0
@mk('villrock', 2., 1.)
def villrock():
    """the same granite and gneiss under a film of water, beside the falls: shining; grey with a warm cast, dark and pale grains, weak rust stains, green film on top"""
    n, m, f = fbm(3731, 1, 24, 1.4), fbm(3732, 8, 240, 1.1), fbm(3733, 120, 900, .5); f1, f2, i, *_ = voro(220, 220, 3734, .95); s = RNG(3735).random(48400)[i]; c = ramp(n * .26 + m * .18 + .5, pick(N=[(0, '#3f3d39'), (.4, '#6f6c65'), (.75, '#918d84'), (1, '#b7b2a7')], H=[(0, '#171513'), (.45, '#34302a'), (.8, '#4f483d'), (1, '#6b6253')], S=[(0, '#8a5a6e'), (.40, '#b98a86'), (.75, '#dcbca0'), (1, '#F6E7CF')])); c = c * (.84 + .30 * s)[..., None] if C.st != 'S' else c; ru = u01(fbm(3736, 1, 16, 1.3), .15, .9); c = mix(c, pick(N='#7f6a50', H='#4a2f1c', S='#dcbca0'), ru * pick(N=.26, H=.4, S=0)); ck = sstep(.9, 1.3, fft_noise(3737, 2, 60, 1.3, (1, 5))); c = mix(c, c * .4, ck * .7); h = n * .010 + m * .003 + f * .0004 - ck * .006; r = .16 + f * .03 + m * .05; c, h, r = moss(c, h, r, 3738, pick(N=.06, H=.3, S=.1)); r = np.minimum(r, .34); return h, c, np.clip(r, .1, 1), 0
@mk('rustrock', 3., 1.)
def rustrock():
    """bedrock of the Mae Kampong stream, one smooth sheet polished by water: ochre to rust-orange (#a8642c, #c08a4a), bands and dark stains along the flow (v), a few tight joints, black film in the hollows, always damp"""
    n, m, f = fbm(3861, 1, 12, 1.5), fbm(3862, 8, 160, 1.2), fbm(3863, 90, 900, .6); b, b2 = fft_noise(3864, 2, 40, 1.4, (1, 4)), fft_noise(3865, 10, 200, 1.2, (1, 7)); f1, f2, i, *_ = voro(4, 3, 3866, .95, (n * .05 + m * .008, b * .04)); jo = (1 - sstep(.006, .030, f2 - f1)) * u01(fbm(3867, 1, 9), -.2, .3); h = n * .016 + b * .006 + m * .0022 + b2 * .0012 + f * .0003 - jo * .008
    c = ramp(n * .20 + b * .20 + b2 * .10 + m * .12 + .50 + .10 * (RNG(3868).random(12)[i] - .5), pick(N=[(0, '#542c16'), (.30, '#874a22'), (.52, '#a8642c'), (.76, '#c08a4a'), (1, '#d4b07c')], H=[(0, '#140d08'), (.45, '#33211a'), (.8, '#523a26'), (1, '#6e5438')], S=[(0, '#8a3f4c'), (.40, '#c2705c'), (.75, '#e6a878'), (1, '#F6E7CF')])); st_ = u01(b * .6 - n * .5 + m * .25, .28, 1.0) * pick(N=.62, H=.7, S=.1); c = mix(c, c * pick(N=np.array([.30, .27, .27]), H=.4, S=.7), st_); pa = u01(fbm(3869, 3, 50, 1.2) + f * .2, .55, 1.1) * pick(N=.35, H=.15, S=0); c = mix(c, hexc(pick(N='#c9b493', H='#6b5c48', S='#fff0dc')) * np.ones_like(c), pa); c = mix(c, c * .35, jo * .8)
    r = .30 + pa * .30 + f * .05 + m * .05 - st_ * .10; c, h, r = moss(c, h, r, 3870, pick(N=.10, H=.42, S=0)); return h, c, np.clip(r, .12, 1), 0
@mk('frothwater', 1.2, 1.)
def frothwater():
    """broken white water between the stones: strands of froth along v over clear grey water, no holes"""
    U, W = uv(); a = fft_noise(3751, 5, 260, .9, (1, 8)); b = fft_noise(3752, 3, 50, 1.2, (1, 3)); f = fbm(3753, 60, 500, .7); k = u01(a * .5 + b * .6 + f * .22, -.42, .50); c = mix(pick(N='#7f8178', H='#39402f', S='#7fd6da'), pick(N='#f3f3ec', H='#8f9a90', S='#ffffff'), k); return k * .010 + a * .003, c, np.full_like(k, .22) + .25 * k, 0
@mk('agedteak', 2., 1.)
def agedteak():
    """teak boards stained once and faded since: even brown-grey, quiet straight grain, thin open pores, soft weather stains; takes a tint well"""
    g, g2, f, ck = _grain(3761); n, m = fbm(3767, 1, 18, 1.4), fbm(3768, 10, 260, .9); h = g * .0004 + g2 * .0005 - ck * .0028 + f * .0002; t = g2 * .16 + g * .17 + n * .14 + .5
    c = ramp(t, pick(N=[(0, '#4f4137'), (.35, '#6e5d51'), (.65, '#84736a'), (1, '#a2948a')], H=[(0, '#1a1410'), (.45, '#352c25'), (.75, '#4b4138'), (1, '#665c50')], S=[(0, '#4a2038'), (.5, '#6B3048'), (1, '#94485e')])); d = u01(fbm(3769, 2, 60, 1.2), .3, 1.05) * pick(N=.28, H=.6, S=0); c = mix(c, c * .55, d); c = mix(c, c * .35, np.clip(ck, 0, 1) * .8); r = .74 + g * .05 + d * .06; c, h, r = moss(c, h, r, 3770, pick(N=.0, H=.36, S=0)); return h, c, r, 0
@mk('deckwood', 1.2, 1.)
def deckwood():
    """floor boards out in the rain: grey-brown, fine short grain, small checks, worn pale in the middle of the tread; no long smears"""
    w = fbm(3771, 1, 6, 1.6) * .003; g = warp(fft_noise(3772, 30, 900, .7, (11, 1)), w * 0, w); g2 = warp(fft_noise(3773, 8, 160, 1., (7, 1)), w * 0, w); f = fbm(3774, 120, 900, .6); n, m = fbm(3775, 2, 24, 1.3), fbm(3776, 10, 200, 1.); ck = sstep(1.0, 1.5, warp(fft_noise(3777, 24, 260, .8, (12, 1)), w * 0, w)) * u01(fbm(3778, 2, 20), -.1, .7); h = g * .0005 + g2 * .0005 - ck * .003 + f * .0002; t = g * .15 + g2 * .13 + n * .13 + .5
    c = ramp(t, pick(N=[(0, '#5f564c'), (.35, '#7d7266'), (.65, '#94897c'), (1, '#b1a698')], H=[(0, '#1a1815'), (.45, '#37332d'), (.75, '#524d44'), (1, '#726c60')], S=[(0, '#4a2038'), (.5, '#6B3048'), (1, '#94485e')])); d = u01(m + n * .5, .4, 1.3) * pick(N=.30, H=.6, S=0); c = mix(c, c * pick(N='#b5a48c', H='#8f8a7a', S='#ffffff') if False else c * .62, d); c = mix(c, c * .28, np.clip(ck, 0, 1)); r = .84 + g * .04; c, h, r = moss(c, h, r, 3779, pick(N=.03, H=.40, S=0)); return h, c, r, 0
@mk('tunnelfilm', 1., .5, mask=True)
def tunnelfilm():
    """clear farm film grown milky in the sun: long taut folds, dust along the foot, a few drops; torn in the horror set. uv 0..1"""
    U, W = uv(); a, b = fft_noise(3781, 2, 22, 1.4, (1, 7)), fbm(3782, 2, 40, 1.2); f = fft_noise(3783, 10, 120, .9, (1, 9)); c = ramp(a * .09 + b * .06 + f * .04 + .60, pick(N=[(0, '#b4beb6'), (.5, '#d3dad3'), (1, '#eef1ec')], H=[(0, '#3f443a'), (.5, '#66695a'), (1, '#8a8a76')], S=[(0, '#8fd8d0'), (.5, '#c8f0e4'), (1, '#f4fff6')])); d = u01(fbm(3784, 1, 12, 1.3) * .4 + np.abs(W - .5) * 2.0 - .3, .25, 1.3) * pick(N=.34, H=.8, S=0); c = mix(c, c * hexc(pick(N='#a39c80', H='#2c2e22', S='#a0d0c0')), d); t = fft_noise(3785, 2, 60, 1.4, (1, 3)) + fbm(3786, 20, 200, .8) * .12; al = 1 - sstep(pick(N=8, H=.60, S=9), pick(N=9, H=.62, S=10), t); return a * .0010 + f * .0002, c, np.full_like(a, pick(N=.24, H=.6, S=.3)) + d * .3, 0, al
@mk('brookwater', 3., 1.)
def brookwater():
    """clear shallow stream seen from above: brown-grey stones of the bed through moving water, darker hollows, light net of the sun; ripples in the height"""
    dx, dy = fbm(3791, 6, 90, 1.) * .006, fbm(3792, 6, 90, 1.) * .006; q = np.zeros(1); a, b = fft_noise(3793, 3, 34, 1.5, (1, 1.25)), fft_noise(3794, 14, 160, 1.3, (1, 1.2)); n, m = fbm(3795, 1, 10, 1.4), fbm(3796, 20, 300, 1.)
    f1, f2, i, *_ = voro(9, 9, 3797, .95, (dx, dy)); g1, g2, j, *_ = voro(28, 28, 3798, .95, (dx, dy)); k1, k2 = RNG(3799).random((81, 3)), RNG(3800).random((784, 3)); e1, e2 = sstep(.0, .55, f2 - f1), sstep(.0, .60, g2 - g1); big = k1[:, 0][i] > .52; t = np.where(big, k1[:, 1][i], k2[:, 1][j]); e = blur(np.where(big, e1, e2).astype(np.float32), .0030); t = blur(t.astype(np.float32), .0022)
    c = ramp(t * .85 + m * .06 + .06, pick(N=[(0, '#544c3f'), (.4, '#756b59'), (.75, '#8d836f'), (1, '#a59a83')], H=[(0, '#0b0d09'), (.6, '#1c1e16'), (1, '#2c2d22')], S=[(0, '#1b5f86'), (1, '#2fa7a8')])); c = mix(c * .50, c, e); d = u01(n, -.5, 1.0); c = mix(c, hexc(pick(N='#4a4738', H='#0c0f0b', S='#1f7f97')) * np.ones_like(c), .22 + .50 * d); ca = np.clip(1 - np.abs(fft_noise(3790, 6, 60, 1.6)) * 3.2, 0, 1) ** 3; c = c * (1 + ca * pick(N=.22, H=.02, S=.2) * (1 - d))[..., None]; return a * .0040 + b * .0011, c, pick(N=.09, H=.06, S=.08) + b * .015, 0
_G = {}
@mk('vilgoods', 1., 2.)
def vilgoods():
    """printed packaging of the village shops: coffee, tea, honey, dried fruit, snacks, cards. Pictures drawn by data/vilr_goods.py, rectangles in vilr_goods.json; creased film and paper, dust"""
    import OpenImageIO as oi, os
    D_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    if not _G: _G.update({k: oi.ImageBuf(os.path.join(D_, f)).get_pixels(oi.FLOAT)[..., :3].astype(np.float32) for k, f in (('c', 'vilr_goods.png'), ('m', 'vilr_goods_m.png'))})
    R = C.R; fit = lambda a: a.reshape(R, len(a) // R, R, len(a) // R, 3).mean((1, 3)) if len(a) > R else np.repeat(np.repeat(a, R // len(a), 0), R // len(a), 1); c, m = fit(_G['c']), fit(_G['m'])
    n, f = fbm(3841, 3, 60, 1.2), fbm(3842, 90, 900, .7); f1, f2, *_ = voro(70, 60, 3843, .95, (fbm(3844, 6, 80) * .012, fbm(3845, 6, 80) * .012)); cr = np.clip(1 - (f2 - f1) * 5, 0, 1) ** 2; w = fft_noise(3846, 8, 80, 1.2, (1.6, 1)); du = u01(n + f * .2, pick(N=-.2, H=-.7, S=9), pick(N=1.2, H=.5, S=10)) * pick(N=.10, H=.72, S=0)
    fade = pick(N=.04, H=.34, S=0); lum = c.mean(-1, keepdims=True); c = c * (1 - fade) + (lum * .6 + pick(N=.28, H=.10, S=.3)) * fade; c = c * (1 + .16 * m[..., 1] * (w * .8 + cr * .35 - .05))[..., None]; c = mix(c, pick(N='#a89a82', H='#4a4336', S='#ffffff'), du)
    return ((w * .0011 + cr * .0005) * m[..., 1] + (m[..., 2] - .5) * .0009 + f * .00002).astype(np.float32), np.clip(c, 0, 1).astype(np.float32), np.clip(m[..., 0] + du * .5 + cr * m[..., 1] * .06, .08, 1), 0
@mk('paddywater', 4., 1.)
def paddywater():
    """still water a hand deep in a rice field: mud below, the sky above; almost flat"""
    a, n = fft_noise(3831, 3, 26, 1.6), fbm(3832, 1, 14, 1.3); c = ramp(n * .22 + .5, pick(N=[(0, '#7d776a'), (.5, '#a9adab'), (1, '#c9d0d4')], H=[(0, '#22241c'), (1, '#3c4034')], S=[(0, '#1b5f86'), (1, '#2fa7a8')])); return a * pick(N=.0004, H=.0005, S=.0007), c, pick(N=.018, H=.03, S=.08) + np.zeros_like(a), pick(N=.80, H=.6, S=0) + np.zeros_like(a)
@mk('drybamboo', 1., .5)
def drybamboo():
    """bamboo that was cut years ago: pale straw, going grey-brown where rain and sun reach it, fine dark mould specks; along u"""
    g, n = fft_noise(3811, 20, 700, .7, (24, 1)), fbm(3812, 2, 40, 1.2); g2 = fft_noise(3813, 4, 120, 1.1, (14, 1)); c = ramp(g * .14 + g2 * .12 + n * .14 + .52, pick(N=[(0, '#756750'), (.4, '#a39377'), (.7, '#bcac8d'), (1, '#d5c8ab')], H=[(0, '#26221b'), (.5, '#4a4437'), (1, '#6f6757')], S=[(0, '#d99a3a'), (.5, '#f2bf55'), (1, '#ffe08a')])); gy = u01(fbm(3814, 1, 20, 1.2) + g * .2, .0, 1.1); c = mix(c, pick(N='#8a8071', H='#4a473f', S='#f2bf55'), gy * pick(N=.42, H=.5, S=0)); sp = u01(fbm(3815, 14, 400, .8), .75, 1.2); c = mix(c, c * .45, sp * pick(N=.45, H=.9, S=.1)); return g * .0004 + n * .0003, c, .66 + n * .06 + sp * .15 + pick(N=0, H=.15, S=0), 0
@mk('dryweave', .5, .5)
def dryweave():
    """plaited bamboo strips gone pale brown and dusty"""
    U, W = uv(); n = 16; x, y = U * n, W * n; o = ((np.floor(x) + np.floor(y)) % 2).astype(bool); fx, fy = x % 1, y % 1; a = np.where(o, np.sin(np.pi * fx) ** .5 * sstep(0, .1, fy) * sstep(1, .9, fy), np.sin(np.pi * fy) ** .5 * sstep(0, .1, fx) * sstep(1, .9, fx)); g = np.where(o, fft_noise(3821, 30, 700, .5, (12, 1)), fft_noise(3822, 30, 700, .5, (1, 12))); i = (np.floor(x) * 16 + np.floor(y)).astype(int); k = RNG(3823).random(256)[i]
    c = ramp(k * .30 + g * .14 + .36, pick(N=[(0, '#776852'), (.5, '#a59276'), (1, '#c9b999')], H=[(0, '#231f18'), (.5, '#453f34'), (1, '#686154')], S=[(0, '#c9762f'), (.5, '#f0a548'), (1, '#ffd587')])) * (.40 + .60 * a)[..., None]; return a * .0022 + g * .0002, c, .78 + g * .05, 0
@mk('puddle', 2., 1.)
def puddle():
    """thin film of rain water on a cement lane: the same picture as `slab`, a little darker, under a still mirror. Laid with the uv of the paving, the cement runs on below the water and only the reflection shows the shore"""
    from .tex import MK
    h, c, r, *_ = MK['slab'][2](); return h * 0, c * pick(N=.84, H=.84, S=.9), np.full_like(r, .035), 0
@mk('bankearth', 2., 1.)
def bankearth():
    """earth of a stream bank under trees: brown crumbs, small stones half sunk, thin roots that creep over it, fallen leaves; the same in every direction"""
    n, m, f = fbm(3851, 1, 16, 1.25), fbm(3852, 8, 200, 1.), fbm(3853, 110, 1000, .45); f1, f2, i, *_ = voro(46, 46, 3854, .95, (m * .004, blur(m, .002) * .004)); g = RNG(3855).random((2116, 3)); on = g[:, 0][i] > .72; peb = (1 - sstep(.20 + .16 * g[:, 1][i], .30 + .18 * g[:, 1][i], f1)) * on; e1, e2, j, *_ = voro(150, 150, 3856, .95); q = RNG(3857).random((22500, 2)); grit = (1 - sstep(.16, .40, e1)) * (q[:, 0][j] > .74)
    c = ramp(n * .16 + m * .24 + f * .08 + .5, pick(N=[(0, '#4a3525'), (.5, '#7b5c42'), (1, '#a5835f')], H=[(0, '#15110d'), (.5, '#2d251d'), (1, '#4a4034')], S=[(0, '#a65a4a'), (1, '#efb076')])); st = ramp(g[:, 2][i] + m * .10, pick(N=[(0, '#6d675d'), (.5, '#968d7e'), (1, '#b5a78f')], H=[(0, '#2b2a27'), (.5, '#46433d'), (1, '#605b51')], S=[(0, '#a65a4a'), (1, '#efb076')])); h = n * .003 + m * .0030 + f * .0006
    c = mix(c, c * .55, np.clip(blur(peb, .0022) * 1.4, 0, 1) * (1 - peb)); c = mix(c, st, peb * .92); h = h + peb * (.007 + .005 * g[:, 1][i]) * (1 - .5 * np.clip(f1 / .4, 0, 1)); c = mix(c, st * .92, grit * .75 * (1 - peb)); h = h + grit * .0018 * (1 - peb)
    for sd, w, k in ((3860, .0055, 1.), (3864, .0035, .6)):                      # roots: the zero lines of a soft noise, broken off here and there
        a = fbm(sd, 2, 26, 1.9); gx, gy = np.gradient(a); d = np.abs(a) / (np.hypot(gx, gy) * C.R / 2. + 1e-6); r_ = (1 - sstep(.35, 1., d / w)) * u01(fbm(sd + 1, 2, 14, 1.2), .05, .35); c = mix(c, c * .60, np.clip(blur(r_, .003) * 1.3, 0, 1) * (1 - r_) * .8); c = mix(c, hexc_(pick(N='#8a6e52', H='#453a2e', S='#c98a6a')) * (.85 + .3 * u01(m))[..., None], r_ * .9); h = h + r_ * .006 * k
    from .t_groundr import leaves
    pal = [(0, pick(N='#5a3f2b', H='#1f1812', S='#a6503a')), (.35, pick(N='#86643f', H='#392c1f', S='#d9824f')), (.7, pick(N='#a88a5c', H='#54452f', S='#efb460')), (1, pick(N='#94683a', H='#43301e', S='#ffcf70'))]; cov = u01(fbm(3870, 1, 10, 1.2), -.5, .7)
    for k, sd in ((17, 3871), (23, 3881), (31, 3891)): lm, e, z, y = leaves(k, sd, .15, .46); o_ = lm * (z < cov * pick(N=.34, H=.52, S=.2)); lc = ramp((z * 7.3) % 1., pal) * (1 - .30 * (1 - sstep(.0, .035, y)))[..., None] * (.92 + .16 * m[..., None]); c = mix(c, c * .58, np.clip(blur(o_, .003) * .9, 0, 1) * (1 - o_)); c = mix(c, lc, o_); h = h + o_ * (.004 + .004 * e * e)
    return h, c, .92 - .10 * peb + f * .02, 0
