"""materials of the rebuilt city: mixed facing brick of Kad Suan Kaew, invented posters and boards"""
import os
from . import tex as X
from .tex import *
from .tex import fbm, u01, uv, mix, ramp, drips, pick, moss, mk, C, RNG, _wall, cracks, voro
from .t_city import solid
from .geo import hexc, sstep
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
def _kad():
    """the brick as it looks today: even dark red-brown, courses of 6 cm, every course a shade of its own and every brick a little; no clouds, soot and runs are put on under the sills by the models"""
    nx, ny = 14, 44; e, i = _wall(nx, ny, 2611, pick(N=.0016, H=.0020), pick(N=.0005, H=.0011)); g = RNG(2612).random((nx * ny, 4)); co = RNG(2620).random((ny, 3)); n, f = fbm(2614, 10, 120, 1.2), fbm(2615, 120, 900, .6); ro = i // nx
    k = np.clip(.5 + (co[ro][..., 0] - .5) * .62 + (g[:, 0][i] - .5) * .46, 0, 1); c = ramp(k, pick(N=[(0, '#6f4435'), (.5, '#7f4f3d'), (1, '#8f5c47')], H=[(0, '#3a2a24'), (.5, '#4c372e'), (1, '#5c463a')])); da = (g[:, 1][i] > .955) * 1.; c = c * (1 - .11 * da + f * pick(N=.07, H=.10) + n * pick(N=.02, H=.06))[..., None]
    mt = mix(pick(N='#6d5c50', H='#37322b'), pick(N='#7d6b5d', H='#474138'), u01(n, -.6, .6)); c = mix(mt, c, e); h = e * (.0042 + g[:, 2][i] * .0018) + f * .0003; r = np.where(e > .5, .82, .92) + f * .04
    if C.st == 'H': so = np.clip(drips(2617) * .5 + u01(fbm(2618, 3, 40, 1.4), .4, 1.3) * .4, 0, 1) * .45; c = mix(c, c * hexc('#2c2b27'), so); c, h, r = moss(c, h, r, 2619, .08)
    return h, c, np.clip(r, .3, 1), np.zeros_like(n)
@mk('kadbrick', 3., 1.)
def kadbrick():
    """thin facing bricks 20 x 5.5 cm in every colour of the kiln, from cream to plum, laid in pale mortar; soot and lime bloom"""
    if C.st != 'S': return _kad()
    nx, ny = pick(N=(14, 44), H=(14, 44), S=(8, 22)); e, i = _wall(nx, ny, 2611, pick(N=.0019, H=.0023, S=.0040), pick(N=.0007, H=.0014, S=.0016)); g = RNG(2612).random((nx * ny, 4)); n, m, f = fbm(2613, 1, 7, 1.5), fbm(2614, 8, 120, 1.2), fbm(2615, 120, 900, .6)
    k = np.clip(g[:, 0][i] + n * .10, 0, 1); c = ramp(k, pick(N=[(0, '#6c4840'), (.14, '#7f5547'), (.42, '#925f4d'), (.68, '#a16f59'), (.90, '#b08871'), (1, '#bfa288')], H=[(0, '#2a1d1a'), (.2, '#3c2a24'), (.5, '#523a30'), (.8, '#66503f'), (1, '#7f6d58')], S=[(0, '#cf5a44'), (.5, '#e06b4e'), (1, '#ec835f')])); c = c * (1 + f * pick(N=.09, H=.11, S=0) + m * .05)[..., None]
    mt = mix(pick(N='#8f8272', H='#45413a', S='#ffd9b8'), pick(N='#b3a694', H='#5b574d', S='#ffe6cc'), u01(m, -.6, .6)); c = mix(mt, c, e); bl = u01(fbm(2616, 2, 26, 1.3) + f * .1, .30, 1.3) * pick(N=.26, H=.12, S=0); c = mix(c, '#cfc6b6', bl); so = np.clip(drips(2617) * .8 + u01(fbm(2618, 1, 12, 1.4), .2, 1.2) * .5, 0, 1) * pick(N=.30, H=.70, S=0); c = mix(c, c * hexc(pick(N='#6a6058', H='#2c2b27', S='#ffffff')), so)
    h = e * (.0045 + g[:, 1][i] * .0022) + n * .0004 + f * .0003; r = np.where(e > .5, .80, .92) + f * .04
    if C.st == 'H': c, h, r = moss(c, h, r, 2619, .16)
    return h, c, np.clip(r, .3, 1), np.zeros_like(n)
_P = {}
@mk('cityrads', 1., 1.)
def cityrads():
    """sheet of posters and boards, drawn by data/cityr_ads.py; sun and rain have been at them"""
    return _boards('cityr_ads.png')
@mk('cityboards', 1., 1.)
def cityboards():
    """second sheet: cloth banners of the wood shops, film posters, petrol prices; drawn by data/cityr_ads2.py"""
    return _boards('cityr_ads2.png', 1.34)
def _boards(fn, peel=1.02):
    import OpenImageIO as oi
    if fn not in _P: _P[fn] = oi.ImageBuf(os.path.join(DATA, fn)).get_pixels(oi.FLOAT)[..., :3].astype(np.float32)
    a = _P[fn]; R = C.R; k = 2048 // R if R < 2048 else 1; a = a.reshape(2048 // k, k, 2048 // k, k, 3).mean((1, 3)); a = np.repeat(np.repeat(a, R // len(a), 0), R // len(a), 1) if R > len(a) else a
    n, f = fbm(2631, 2, 40, 1.3), fbm(2632, 60, 900, .7); lum = a.mean(-1, keepdims=True); fade = np.clip(pick(N=.20, H=.62, S=0) + n * .12, 0, .9)[..., None]; c = a * (1 - fade) + (lum * .5 + pick(N=.42, H=.16, S=.4)) * fade; di = np.clip(u01(n, .1, 1.) * .5 + drips(2633) * .8, 0, 1) * pick(N=.28, H=.95, S=.0); c = mix(c, c * hexc(pick(N='#7d7364', H='#4a4438', S='#ffffff')), np.clip(di, 0, .9)); pe = u01(n + f * .3, pick(N=peel, H=.50 + .3 * (peel - 1.02), S=9), pick(N=peel + .10, H=.60 + .3 * (peel - 1.02), S=10)); c = mix(c, mix(pick(N='#c9c4b6', H='#a9a498', S='#ffffff'), pick(N='#a39d8f', H='#5d3a25', S='#ffffff'), u01(f)) * pick(N=1, H=.55, S=1), pe)
    return solid(n * .0002 - pe * .0006, np.clip(c, 0, 1).astype(np.float32), np.clip(pick(N=.50, H=.75, S=.45) + di * .2 + f * .03 + pe * .2, .1, 1), np.zeros_like(n))
@mk('citynotes', 1., 1.)
def citynotes():
    """third sheet: hospital signs, ice-box labels, words on shutters, paper notices, price cards; drawn by data/cityr_ads3.py"""
    return _boards('cityr_ads3.png', 1.34)
@mk('tilepale', 2.04, 1.)
def tilepale():
    """laid flat clay tiles in one pale neutral tone: the vertex colour gives each strip its own hue (old roofs that mix orange, rust and slate)"""
    from .tex import tilefar
    st = C.st; h, c, r, m, *_ = tilefar(); l = c.mean(-1, keepdims=True); k = c / np.maximum(l, 1e-3); l = l / l.mean() * pick(N=.70, H=.60, S=.80); c = np.clip(l, 0, 1) * (1 + (k / k.mean((0, 1), keepdims=True) - 1) * .5); return h, np.clip(c, 0, 1).astype(np.float32), r, m
@mk('citygoods', 2., 1.)
def citygoods():
    """a market counter seen from the front: heaps of cellophane bags with crackling, dried fruit, sausages and sweets, each kind in its own patch"""
    f1, f2, i, *_ = voro(25, 18, 2651, .55); a1, a2, j, *_ = voro(6, 5, 2652, .9); od = np.argsort(-f1.ravel()); q = np.zeros(i.max() + 1, int); q[i.ravel()[od]] = j.ravel()[od]; j = q[i]; g = RNG(2653).random((25 * 18 * 9 + 9, 4)); k = RNG(2654).random((6 * 5 * 9 + 9, 4)); pal = np.array([hexc(q) for q in pick(N=['#c98a3c', '#e0b25a', '#8a4a26', '#d9c79a', '#a83226', '#e6ddc8', '#6d7f35', '#b5652c', '#d6793a', '#f0e2b0', '#5a3524', '#c9a24a'], H=['#4a3a24', '#5a4a30', '#37271c', '#57503e', '#472420', '#5f5a4c', '#33381f', '#4a3220', '#54381f', '#625b45', '#2a1d16', '#4f4226'], S=['#ff9f5a', '#ffc95c', '#ff7f6a', '#ffe9c0', '#f05a5a', '#fff2dc', '#7fd0a8', '#ff8f5a', '#ffb07a', '#fff0b0', '#b85a78', '#ffd070'])])
    u = (k[j % len(k), 0] * len(pal)).astype(int); w = (g[i % len(g), 0] < .14); u = np.where(w, (g[i % len(g), 1] * len(pal)).astype(int), u); c = pal[u] * (.78 + .44 * g[i % len(g), 2])[..., None]; e = sstep(.0, .14, f2 - f1); n, m = fbm(2655, 24, 260, 1.), fbm(2656, 90, 900, .7); cr = 1 - np.clip(np.abs(fbm(2658, 14, 160, 1.1)) * 9, 0, 1); dome = np.clip(1 - f1 * 1.1, 0, 1) ** .6 * e; c = c * (.62 + .5 * dome + .10 * m)[..., None]; c = c * (1 - .20 * u01(n, -.4, .6)[..., None]); c = mix(c, np.clip(c * 1.3 + .30, 0, 1), np.clip(cr * .55 + sstep(.5, .9, n) * .3, 0, 1) * dome * pick(N=1, H=.25, S=.6)); c = c * (.42 + .58 * e)[..., None]
    lab = (g[i % len(g), 3] > .80) & (f1 < .26); c = np.where(lab[..., None], np.array(hexc(pick(N='#efeadd', H='#6a6657', S='#ffffff'))) * (.8 + .2 * m)[..., None], c); d = u01(fbm(2657, 2, 30, 1.2), .1, 1.) * pick(N=.10, H=.75, S=0); c = mix(c, hexc(pick(N='#8a8274', H='#3a372e', S='#ffffff')), d)
    return solid(dome * .035 + n * .003 * e + cr * .002, np.clip(c, 0, 1).astype(np.float32), np.clip(pick(N=.30, H=.80, S=.35) + .25 * (1 - e) + .10 * n + d * .2, .1, 1), np.zeros_like(n))
