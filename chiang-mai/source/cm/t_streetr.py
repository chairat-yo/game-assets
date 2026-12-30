"""materials of the rebuilt street set: painted words (white, the tint gives the colour) and printed faces. Pictures come from cm/data/make_street.py"""
import numpy as np, os, json
from .tex import *
from .tex import mk, C, pick, fbm, fft_noise, u01, uv, ramp, mix, drips
from .geo import hexc, sstep
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); _Z = {}
RECT = {k: tuple(v) for k, v in json.load(open(os.path.join(_D, 'street.json'), encoding='utf8')).items()}      # 'A:word' or 'P:face' -> u, v from the top, width, height
def sheet(k):
    """one picture of street.npz at the size that is asked for"""
    if 'd' not in _Z: _Z['d'] = {n: v for n, v in np.load(os.path.join(_D, 'street.npz')).items()}
    a = _Z['d'][k].astype(np.float32) / 255; a = a if a.ndim == 3 else a[..., None]; n, R = a.shape[0], C.R
    if n % R == 0: q = n // R; a = a.reshape(R, q, R, q, -1).mean((1, 3))
    elif R % n == 0: a = np.repeat(np.repeat(a, R // n, 0), R // n, 1)
    return a if a.shape[-1] == 3 else a[..., 0]
@mk('stletter', 1., 1., mask=True)
def stletter():
    """sign writer's paint and cut film on see-through ground"""
    a = sheet('A'); n, f = fbm(1601, 8, 300, 1.), fbm(1602, 120, 900, .6); fl = u01(n + f * .25, pick(N=1.15, H=.42, S=9), pick(N=1.35, H=.60, S=10)); c = ramp(n * .10 + f * .04 + .7, pick(N=[(0, '#d8d4ca'), (1, '#fbf9f4')], H=[(0, '#827c70'), (1, '#b2ac9d')], S=[(0, '#fff4e6'), (1, '#ffffff')]))
    return a * .0001, c, np.full_like(a, pick(N=.45, H=.8, S=.45)), 0, a * (1 - fl)
@mk('stprint', 1., 1., mask=True)
def stprint():
    """number plates, road signs, posters, dials"""
    c, a = sheet('P'), sheet('M'); n, f = fbm(1611, 6, 200, 1.1), fbm(1612, 100, 900, .7); fade = pick(N=.07, H=.40, S=0); c = c * (1 - fade) + fade * np.array(pick(N=(.74, .71, .65), H=(.30, .28, .24), S=(1, 1, 1))); d = np.clip(drips(1613) * pick(N=.22, H=.85, S=0) + u01(n, .3, 1.1) * pick(N=.18, H=.6, S=0), 0, .9); c = mix(c, c * hexc('#6b6250'), d); r = u01(n + f * .3, pick(N=1.25, H=.55, S=9), pick(N=1.4, H=.68, S=10)); c = mix(c, mix('#6d6a64', '#5d3520', u01(f)), r)
    return f * .00003 - r * .0002, np.clip(c, 0, 1), np.clip(pick(N=.38, H=.7, S=.4) + d * .3 + r * .3, 0, 1), 0, a

@mk('stpaint', 2., 1.)
def stpaint():
    """sprayed car body in daily use, white: the tint gives the colour. No chips; the sheet is never quite flat, so reflections swim. Horror: blisters, chalk, rust"""
    n, m, f, w = fbm(1621, 1, 20, 1.3), fbm(1622, 10, 200, 1.1), fbm(1623, 90, 900, .7), fbm(1624, 4, 16, 1.2); du = u01(fbm(1625, 1, 12, 1.2), -.2, .9); q = fbm(1626, 3, 260, 1.25); rs = u01(q + f * .08, pick(N=8., H=.46, S=9), pick(N=9., H=.60, S=10)); bub = u01(q, pick(N=8., H=.30, S=9), pick(N=9., H=.46, S=10)) * (1 - rs)
    c = ramp(n * .12 + .6, pick(N=[(0, '#dedcd7'), (1, '#f4f3f0')], H=[(0, '#7b776d'), (1, '#a9a498')], S=[(0, '#fbf3f3'), (1, '#ffffff')])); c = mix(c, pick(N='#cabfa9', H='#6a5f4c', S='#ffffff'), du * pick(N=.12, H=.45, S=0)); rc = ramp(f * .3 + m * .3 + .5, [(0, '#231610'), (.5, '#6a4128'), (1, '#a4714a')]); c = mix(c, c * .7, bub * .7); c = mix(c, rc, rs); d = drips(1627) * pick(N=.05, H=.7, S=0); c = mix(c, c * .42, d)
    return w * pick(N=.0007, H=.0016, S=0) + f * .00001 + bub * .0006 - rs * .0005 + rs * f * .0003, c, np.clip(pick(N=.24, H=.60, S=.24) + n * .04 + m * .02 + du * pick(N=.14, H=.15, S=0) + rs * .5 + bub * .15, 0, 1), 0
LAMP = dict(rect=(0., 0., .70, .49), round=(0., .51, .49, .49), bike=(.51, .51, .49, .40))      # u, v from the top, width, height
@mk('stlamp', 1., 1.)
def stlamp():
    """headlamp faces: moulded flutes over a reflector bowl with the bulb in the middle, glass a little yellowed. One picture per lamp shape, see LAMP"""
    U, W = uv(); h, c = np.zeros_like(U), np.zeros(U.shape + (3,), np.float32); n = fbm(1631, 3, 60, 1.2)
    for k, (u, v, w, t) in LAMP.items():
        i = (U >= u - .005) & (U < u + w + .005) & (W >= v - .005) & (W < v + t + .005); x, y = ((U - u) / w * 2 - 1), 1 - (W - v) / t * 2; rd_ = k != 'rect'; r = np.hypot(x * (1 if rd_ else 1.35), y * (1 if rd_ else 1.)); nf = 18 if k == 'rect' else 15
        fl = np.abs(((x + 1) / 2 * nf) % 1 - .5) * 2; wv = np.sqrt(np.clip(1 - fl * fl, 0, 1)); a = x + (((x + 1) / 2 * nf) % 1 - .5) * .22                      # each flute shows its own piece of the bowl
        L = .30 + .20 * np.exp(-((y + .36) / .34) ** 2) + .13 * np.exp(-((y - .60) / .22) ** 2) - .07 * np.exp(-((y - .14) / .24) ** 2) - .10 * np.abs(a) + .10 * np.sin(a * 7 + y * 3); L = L * (1 - .55 * np.exp(-(r / .20) ** 2)) + .55 * np.exp(-(np.hypot(x * 1.2, y - .02) / .075) ** 2); L = L * (.88 + .18 * wv) * (1 - .55 * sstep(.86, 1.02, r if rd_ else np.maximum(np.abs(x), np.abs(y)))) + n * .025
        col = ramp(np.clip(L, 0, 1), pick(N=[(0, '#1c1c1a'), (.35, '#6d6c62'), (.7, '#c3c0ad'), (1, '#fbf6df')], H=[(0, '#0e0d0b'), (.5, '#37342a'), (1, '#6e6850')], S=[(0, '#50506a'), (1, '#ffffff')])); h = np.where(i, wv * .0030 + .0025 * (np.abs(y - .0) < .03), h); c = np.where(i[..., None], col, c)
    return h, c, np.clip(pick(N=.10, H=.5, S=.12) + n * .03, 0, 1), 0
@mk('stchrome', 1., .5)
def stchrome():
    """plated or polished bright metal: tubes, lamp shells, bumpers. Fine wiping marks, a little bloom; horror: the plating has lifted and rusts from pits"""
    n, m, f = fbm(1641, 2, 30, 1.2), fbm(1642, 20, 300, 1.), fbm(1643, 100, 500, .7); w = fbm(1644, 2, 400, .8, ax=(.25, 4)); rs = u01(m + n * .4, pick(N=2.6, H=.35, S=9), pick(N=2.9, H=.75, S=10)); c = ramp(.62 + n * .12 + w * .05, pick(N=[(0, '#a9adb0'), (1, '#e9ebec')], H=[(0, '#4e4c48'), (1, '#96938a')], S=[(0, '#dfe4ee'), (1, '#ffffff')])); c = mix(c, ramp(f * .3 + .5, [(0, '#2a1a12'), (1, '#8a5632')]), rs)
    return w * .000015 + n * .00005 - rs * .0002, c, np.clip(pick(N=.15, H=.42, S=.18) + n * .04 + np.abs(w) * .05 + rs * .5, .05, 1), np.clip(1 - rs * 1.2, 0, 1)
@mk('ststeel', 2., .7)
def ststeel():
    """bare stainless sheet of the northern buses: fine brushing, soft oil-canning so that reflections swim, brown water runs, wiped patches; horror: brown film and pits"""
    n, m, f = fbm(1651, 1, 14, 1.3), fbm(1652, 12, 240, 1.1), fbm(1653, 100, 900, .7); w = fbm(1654, 2, 700, .75, ax=(.12, 6)); d = np.clip(drips(1655) * pick(N=.42, H=1., S=0), 0, 1); du = u01(fbm(1656, 2, 30, 1.2), pick(N=.1, H=-.6, S=9), pick(N=1.3, H=.7, S=10)); rs = u01(m + n * .4, pick(N=2.3, H=.5, S=9), pick(N=2.7, H=.95, S=10))
    c = ramp(.55 + n * .14 + w * .06, pick(N=[(0, '#8f8f8b'), (1, '#d2d2cd')], H=[(0, '#46423b'), (1, '#86817a')], S=[(0, '#dfe4ee'), (1, '#ffffff')])); c = mix(c, c * hexc('#a08d70'), d * .7); c = mix(c, hexc('#8a8272'), du * pick(N=.10, H=.50, S=0)); c = mix(c, ramp(f * .3 + .5, [(0, '#2a1a12'), (1, '#8a5632')]), rs)
    return n * .0011 + w * .00002 + m * .00006 - rs * .0002, c, np.clip(pick(N=.27, H=.50, S=.2) + np.abs(w) * .06 + n * .04 + d * .16 + du * pick(N=.10, H=.22, S=0) + rs * .4, .05, 1), np.clip(1 - rs * 1.2 - du * pick(N=.10, H=.45, S=0) - d * pick(N=.15, H=.3, S=0), 0, 1)
@mk('stpolish', 2., .7)
def stpolish():
    """polished aluminium sheet of a country bus: mirror with fine scratches along the body, soft oil-canning, brown streaks that run down from the windows; horror: brown film and pits"""
    n, m, f = fbm(1671, 1, 14, 1.3), fbm(1672, 12, 240, 1.1), fbm(1673, 100, 900, .7); w = fbm(1674, 2, 700, .75, ax=(12, .1)); d = np.clip(drips(1675) * pick(N=.55, H=1., S=0), 0, 1); hz = np.clip(.5 + .9 * fbm(1676, 1, 20, 1.2), 0, 1); rs = u01(m + n * .4, pick(N=3.2, H=.6, S=9), pick(N=3.6, H=1.05, S=10))
    c = ramp(.60 + n * .10 + w * .05, pick(N=[(0, '#a9aba9'), (1, '#e4e5e1')], H=[(0, '#4a463e'), (1, '#8b867e')], S=[(0, '#dfe4ee'), (1, '#ffffff')])); c = mix(c, c * hexc('#9a8468'), d * .75); c = mix(c, hexc('#8f8778'), hz * pick(N=.10, H=.45, S=0)); c = mix(c, ramp(f * .3 + .5, [(0, '#2a1a12'), (1, '#8a5632')]), rs)
    return n * .0012 + w * .000015 + m * .00004 - rs * .0002, c, np.clip(pick(N=.15, H=.48, S=.15) + np.abs(w) * .05 + d * .24 + hz * pick(N=.10, H=.2, S=0) + rs * .4, .05, 1), np.clip(1 - rs * 1.2 - hz * pick(N=.06, H=.4, S=0) - d * pick(N=.18, H=.3, S=0), 0, 1)
def goldpaint(fold):
    """bronze-gold paint on cast cement and steel: lemon gold, brushed, a few worn spots; fold: height of the cast skin folds"""
    U, W = uv(); n, m, f = fbm(1661, 2, 20, 1.2), fbm(1662, 6, 60, 1.3), fbm(1663, 120, 900, .7); h = m * .00010 + f * .000015; lo = np.zeros_like(n)
    if fold:                                                                       # faint level creases in one window in the middle of the picture; they fade out on all sides, so the patch has no visible edge
        a, b = fbm(1664, 2, 7, 1.4), fbm(1665, 3, 24, 1.1); ln = np.clip(1 - np.abs(((W * 37 + .40 * a + .16 * b) % 1) - .5) * 2, 0, 1) ** 2.2
        k = (1 - sstep(.15, .27, np.abs(W - .5) + .02 * b)) * (1 - sstep(.18, .44, np.abs(U - .5) + .06 * a)) * (.35 + .65 * u01(fbm(1666, 3, 12, 1.2), -.5, .5)); lo = ln * k; h = h - lo * fold
    c = ramp(n * .12 + m * .06 + .5 - lo * .18, pick(N=[(0, '#b87d2c'), (.5, '#e0a94a'), (1, '#f2cb78')], H=[(0, '#4c4224'), (.5, '#7a6c3c'), (1, '#9c8c54')], S=[(0, '#eda22c'), (.5, '#ffbe3c'), (1, '#ffd766')]))
    wr = u01(m + n * .5 + f * .15, pick(N=1.62, H=.45, S=3), pick(N=1.85, H=1.0, S=4)); c = mix(c, pick(N='#8a7f6a', H='#3a332a', S='#d0452a'), wr * .85); vg = u01(fbm(1667, 3, 60, 1.1), .1, .7) * pick(N=0, H=.45, S=0); c = mix(c, '#46604c', vg)
    return h, c, np.clip(pick(N=.31, H=.62, S=.3) + m * .04 + lo * .10 + wr * .35, .1, 1), np.clip(1 - wr * .9 - vg * .7, 0, 1)
@mk('stgold', .5, 1.)
def stgold(): return goldpaint(0.)
@mk('stgoldskin', .5, 1.)
def stgoldskin(): return goldpaint(.00050)
