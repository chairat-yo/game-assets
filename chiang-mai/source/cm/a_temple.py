"""Lanna temple halls"""
import numpy as np, math
from .geo import *
from . import kit as K
from .assets import asset
def zat(st, R, k, x):
    """underside height of the roof at |x| in a section with step k"""
    a, b = K.slopes(st, R, k); return np.interp(x, a[:, 0], a[:, 1]) if x < b[0, 0] else np.interp(x, b[:, 0], b[:, 1])
def stairnaga(st, w, h, run, m, r=.17, head=1., fan=1, rail='limewash'):
    """a pair of nagas as the banisters of a stair that rises towards +y"""
    o = []
    sty = dict(limewash=dict(crestm=st.pick('gilt', None, 'gilt'), belly=st.pick((.96, .90, .74), None, (1, .86, .62)), tint=st.pick((1, .985, .95), (.8, .8, .76), (.16, .62, .60))), mosaic=dict(crestm='gilt', belly=(1.5, 1.2, .7), tint=st.pick((.95, 1.25, .8), (.8, .8, .8), (.55, 1.35, 1.2)))).get(m, {}); m = 'paint' if st.k == 'S' and m == 'limewash' else m
    for s in (-1, 1):
        x = s * (w / 2 + .22); q = r / .17; e = .30 + r * .82; P = [(x, run + .42, h + e - .04), (x, run * .72, h * .72 + e), (x, run * .40, h * .40 + e), (x, run * .12, h * .12 + e), (x, -.26 * q, e + .02), (x, -.66 * q, e + .16 * q), (x, -.86 * q, e + .50 * q), (x, -.78 * q, e + .88 * q), (x, -.70 * q, e + 1.18 * q)]
        o += [K.naga(st, P, r, m, head * 1.22 * q ** .6, fan=fan, scale=.12 * q ** .5, **sty)]; o.append(prism([(-.28, 0), (run + .5, 0), (run + .5, h + .30), (.05, .30), (-.28, .30)], .42, .025 * st.bev, rail).rot('z', 90).mv(x, 0, 0)); o.append(K.base(st, .40 * q, 1.05 * q, .30, rail, .10).mv(x, -.62 * q, 0))
    return join(o)
def viharn(st, W=5.4, H=9.2, E=2.9, secs=((-9, -6.6, 2), (-6.6, -3.8, 1), (-3.8, 5.5, 0), (5.5, 7.5, 1)), bh=1.2, split=.50, wall='limewash', wallh=None, col='lacquer', gild='gilt', wood='teakdark', panel='kanok', tint=(1, 1, 1), tile='rooftile', mos='mosaic', nagam='limewash', plinth='limewash', open_=False, dz=.8, dw=.40, wfront=None, bay=2.4, sill=.9, win=(.95, 1.35), nagar=.17, fin=1., fan=1, doorw=1.6, gap=.32, colr=.22, frame_=None, stair=True, crownridge=False, seed=0, backdoor=False):
    R = K.RoofSpec(W, H, E, secs, split, gap, dz, dw, tint, gild, wood, panel, tile, mos, fin); fr = frame_ or gild; y0, y1 = secs[0][0], secs[-1][1]; o = [K.roof(st, R, seed).mv(0, 0, bh)]; xo = W - 1.05; xi = W * split - .22; kmax = secs[0][2]
    yf, yr = y0 - .10, y1 - .15; o.append(K.base(st, 2 * xo + 1.2, yr - yf, bh, plinth).mv(0, (yf + yr) / 2, 0)); o.append(box(2 * xo + 1.3, yr - yf + .1, .05, .012, 'paver').tint((.85, .62, .5)).mv(0, (yf + yr) / 2, bh + .02))
    yw = wfront if wfront is not None else [s for s in secs if s[2] == 0][0][0] + .5; yb = y1 - .75                                # front wall and back wall
    ys = [];                                                                  # column lines: every gable, then regular bays
    for (a, b, k) in secs:
        if a < yw - .3: ys.append((a + .50, k))
    n = max(1, round((yb - yw) / bay)); lines = [(yw + (yb - yw) * i / n) for i in range(n + 1)]; kk = lambda y: [k for a, b, k in secs if a - .01 <= y <= b + .01][0]
    for y, k in ys + [(y, kk(y)) for y in lines]:
        for s in (-1, 1):
            xok, xik = xo - k * dw * .9, xi - k * dw * split; ho = zat(st, R, k, xok + 1.7 * colr) - .16; hi = zat(st, R, k, xik + 1.9 * colr) - .16; front = y < yw - .2
            if front or open_: o.append(K.column(st, ho, colr, col, gild, foot=plinth).mv(s * xok, y, bh))
            elif wall not in ('planks', 'panels'): o.append(K.pillar(st, .34, ho, wall if wall in ('limewash', 'silver') else 'brick', gild).mv(s * xok, y, bh))
            else: o.append(box(.26, .26, ho, .02 * st.bev, wood, True).mv(s * xok, y, bh))
            o.append(K.column(st, hi, colr * 1.12, col, gild, foot=plinth).mv(s * xik, y, bh)); dp = ho - (zat(st, R, k, xok + .80) - .24); o.append(K.bracket(st, min(1.0, ho * .36), .74, panel, gild, dp).rot('z', 90 * s).mv(s * (xok + .16), y, bh + ho - .02))
            o.append(beam((s * xik, y, bh + ho - .02), (s * (xok + .1), y, bh + ho - .02), .16, .20, .015, wood))
        o.append(beam((-(xi - k * dw * split) - .1, y, bh + zat(st, R, k, xi - k * dw * split) - .30), ((xi - k * dw * split) + .1, y, bh + zat(st, R, k, xi - k * dw * split) - .30), .20, .28, .02, wood))
    y, k = ys[0] if ys else (yw, 0); xok, xik = xo - k * dw * .9, xi - k * dw * split; up, lo = K.slopes(st, R, k); zb = lo[-1, 1] + .35; zm = max(up[-1, 1] - .25, zb + .5); w = 2 * xik - 2 * colr; yg = secs[0][0] + .42 if k == kmax else y
    o.append(K.pelmet(st, w, min(1.15, w * .30), panel, gild).mv(0, yg, bh + zm - .10))
    for s in (-1, 1): w2 = xok - xik - 2 * colr; o.append(K.pelmet(st, w2, min(.62, w2 * .42), panel, gild).mv(s * (xok + xik) / 2, yg, bh + zb - .05))
    hw = zat(st, R, 0, xo) - .16                                               # walls
    def panelwall(w, h, sd):
        if wall == 'panels': return K.panels(st, w, h, wood, seed=sd)
        if wall == 'planks': return K.planks(st, w, h, wood, .24, .05, seed=sd) + box(w, .10, .22, .015, wood).mv(0, 0, h * .32) + box(w, .10, .16, .015, wood).mv(0, 0, h - .1)
        if wall == 'brick': return K.bricks(st, w, h * .62, sd).mv(-w / 2, 0, 0) + K.planks(st, w, h * .38, wood, .2, .05, seed=sd).mv(0, 0, h * .62) + box(w, .14, .12, .015, wood).mv(0, 0, h * .62) + box(w, .20, h * .62, 0, 'brick').mv(0, .14, h * .31)
        return box(w, .30, h, .01, wall, True).mv(0, .12, 0)
    if not open_:
        for a, b in zip(lines[:-1], lines[1:]):
            for s in (-1, 1):
                k = max(kk(a + .05), kk(b - .05)); h_ = zat(st, R, k, xo - k * dw * .9) - .16; p = panelwall(b - a, h_, int(a * 10) + 7)
                if win: p = p + K.window(st, win[0], min(win[1], h_ - sill - .2), fr, wood, m=panel, room=h_ - sill - .30).mv(0, -.05, sill)
                o.append(p.rot('z', 90 * s).mv(s * (xo - k * dw * .9), (a + b) / 2, bh))
    for y, f in ((yw, 1), (yb, -1)):
        if open_ and f > 0: continue
        k = kk(y); a, b = K.slopes(st, R, k); X = np.linspace(-(xo - k * dw * .9), xo - k * dw * .9, 25); Z = np.array([zat(st, R, k, abs(x)) for x in X]) - .12; w = X[-1] - X[0]
        wl = prism(np.r_[[[X[-1], 0]], np.c_[X, Z][::-1], [[X[0], 0]]], .24, .01, wall if wall not in ('planks', 'panels', 'brick') else (wood if wall != 'brick' else 'brickwall')); p = wl.mv(0, .1, 0)
        if f > 0 or backdoor:
            p = p + K.door(st, doorw, min(2.9, hw * .95), 'lacquer', fr, panel).mv(0, -.06, 0)
            if xo - xi > 1.2 and win:
                for s in (-1, 1): p = p + K.window(st, win[0] * .9, min(win[1], hw - sill - .3), fr, wood, m=panel, room=hw - sill - .1).mv(s * (xo + xi) / 2, -.05, sill)
        if wall == 'panels' and f > 0: p = p + K.panels(st, 2 * (xi - colr), hw + .1, wood, seed=3).mv(0, -.06, 0)
        o.append((p if f > 0 else p.rot('z', 180)).mv(0, y, bh))
    if stair:
        run = bh * 1.75; sw = 2.4 * (1 if W < 7 else 1.35); o.append(K.stairs(st, sw, bh, run, plinth).mv(0, yf - .30 - run, 0)); o.append(stairnaga(st, sw, bh, run, nagam, nagar, .95, fan, plinth).mv(0, yf - .30 - run, 0))
    if open_:                                                                 # altar without image: tiers, flowers, parasol
        o += [K.base(st, 3.2 - i * .8, 1.8 - i * .4, .45, 'gilt', .12).mv(0, yb - 1.6, bh + .45 * i) for i in range(3)] + [K.parasol(st, 2.6, .7, 'gilt', 3).mv(0, yb - 1.6, bh + 1.35)]
    if crownridge: h = H + bh + .06; o.append(join([K.chattra(st, .30 - .05 * abs(i), 4, gild).mv(0, (y0 + y1) / 2 + 1.0 + i * .55, h + .1) for i in range(-2, 3)] + [K.base(st, .5, 3.0, .22, gild, .08).mv(0, (y0 + y1) / 2 + 1.0, h + .02)]))
    p = join(o)
    if st.lean: p = p.map(lambda v: np.c_[v[:, 0] + st.lean * np.maximum(v[:, 2] - bh, 0) * (1 + .5 * np.sin(v[:, 1] * .35)), v[:, 1] - st.lean * .6 * np.maximum(v[:, 2] - bh, 0), v[:, 2]])      # old posts lean a little
    return p
@asset('WatPhraSingh_ViharnLaiKham', 'Old City', 'วิหารลายคำ วัดพระสิงห์')
def laikham(st): return viharn(st, W=5.2, H=8.8, E=2.55, secs=((-9.2, -7.0, 2), (-7.0, -4.6, 1), (-4.6, 5.0, 0), (5.0, 7.0, 1)), bh=1.15, colr=.20)
