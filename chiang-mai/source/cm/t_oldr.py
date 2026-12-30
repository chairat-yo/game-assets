"""materials of the rebuilt old city (walls, gates, ruins, Wat Umong). Colours read from photographs"""
import numpy as np
from .tex import *
from .geo import sstep
from .tex import mk, C, pick, fbm, voro, uv, ramp, mix, u01, blur, grime, drips, cracks, moss, RNG
@mk('firebrick', 1., 1.)
def firebrick():
    """handmade brick of the rebuilt walls, dull red-brown to maroon: wire-cut face, sand grain, a few pits, thin dust. No joints"""
    n, m, f, w = fbm(1701, 2, 30, 1.3), fbm(1702, 8, 160, 1.1), fbm(1703, 140, 900, .5), fbm(1704, 6, 260, .9, (7, 1)); f1, f2, i, *_ = voro(40, 40, 1705, 1); pit = (1 - sstep(.05, .28, f1)) * (RNG(1706).random(1600)[i] > .84); h = n * .0012 + m * .0008 + f * .0003 + w * .0007 - pit * .0026
    c = ramp(n * .30 + m * .22 + w * .10 + .5, pick(N=[(0, '#844c3d'), (.35, '#a66b59'), (.68, '#b97f6b'), (1, '#d0a793')], H=[(0, '#30201b'), (.4, '#4c332a'), (.7, '#60463c'), (1, '#776152')], S=[(0, '#c96a58'), (.5, '#d97d63'), (1, '#eea07c')])); c = c * (1 + f[..., None] * .08); c = mix(c, c * .50, pit); c = mix(c, pick(N='#d2bdac', H='#6a6557', S='#ffd9a8'), u01(fbm(1707, 3, 60, 1.), .5, 1.2) * pick(N=.12, H=.20, S=.20)); r = .87 + f * .04
    if C.st == 'H': c, h, r = moss(c, h, r, 1708, .20)
    return h, c, r, 0
@mk('gatebrick', 1., 1.)
def gatebrick():
    """Lanna brick after six hundred rains: pinkish grey-brown, chipped and sandy"""
    n, m, f = fbm(1711, 2, 24, 1.4), fbm(1712, 6, 120, 1.2), fbm(1713, 90, 900, .6); f1, f2, i, *_ = voro(30, 30, 1714, 1); q = RNG(1715).random(900)[i]; chip = (1 - sstep(.10, .42, f1)) * (q > .62); h = n * .0030 + m * .0026 + f * .0006 - chip * .0050
    c = ramp(n * .34 + m * .30 + .5, pick(N=[(0, '#7d5f54'), (.35, '#a27f70'), (.66, '#bb9988'), (1, '#d5bfb1')], H=[(0, '#3b2d27'), (.4, '#5e4a40'), (.7, '#78645a'), (1, '#958577')], S=[(0, '#c96a58'), (.5, '#d97d63'), (1, '#eea07c')])); c = c * (1 + f[..., None] * .13); c = mix(c, c * .58, chip * .8); s = u01(fbm(1716, 4, 70, 1.), .3, 1.); c = mix(c, pick(N='#5d5650', H='#2c2b27', S='#d97d63'), s * .38); r = .90 + f * .04
    if C.st == 'H': c, h, r = moss(c, h, r, 1717, .26)
    return h, c, r, 0
@mk('lichenbrick', 1., 1.)
def lichenbrick():
    """the same brick under a crust of black algae and grey-green lichen, as on the north-east bastion"""
    n, m, f = fbm(1721, 2, 24, 1.3), fbm(1722, 8, 140, 1.1), fbm(1723, 90, 900, .6); f1, f2, i, *_ = voro(26, 26, 1724, 1, (m * .012, n * .012)); q = RNG(1725).random(676)[i]; disc = (1 - sstep(.22, .60, f1 + m * .10)) * (q > .35); h = n * .0028 + m * .0024 + f * .0007 + disc * .0008
    c = ramp(n * .3 + m * .3 + .5, pick(N=[(0, '#474a4c'), (.45, '#656a6b'), (.8, '#7d8280'), (1, '#8d8580')], H=[(0, '#15170f'), (.45, '#292c22'), (.8, '#43483a'), (1, '#5d5d4e')], S=[(0, '#7d8f8a'), (1, '#b9c8bc')])); c = mix(c, mix(pick(N='#8b9a94', H='#5c6a54', S='#a9c8b8'), pick(N='#a9b5ae', H='#77836a', S='#cfe0cc'), u01(f, -.8, .8)), disc * u01(fbm(1726, 2, 12), -.35, .5) * .80); return h, c * (1 + f[..., None] * .08), .93 + f * .03, 0
@mk('greywood', 2., 1.)
def greywood():
    """teak that has stood in sun and rain for decades: silver-brown, open cracks along the grain (u)"""
    n, g, f, b = fbm(1731, 1, 10, 1.2), fbm(1732, 3, 420, 1.0, (12, 1)), fbm(1733, 20, 900, .6, (9, 1)), fbm(1734, 2, 40, 1.2, (3, 1)); ck = u01(fbm(1735, 4, 130, 1.05, (26, 1)), .62, .86); h = g * .0016 + f * .0004 - ck * .0060
    c = ramp(g * .34 + n * .24 + f * .08 + .5, pick(N=[(0, '#3a2f2a'), (.35, '#5a4b42'), (.68, '#77685c'), (1, '#988a7c')], H=[(0, '#1d1a17'), (.4, '#34302b'), (.75, '#4b463e'), (1, '#666054')], S=[(0, '#6b3048'), (1, '#a2566a')])); c = mix(c, pick(N='#7a5033', H='#3a2a1e', S='#8a4a3c'), u01(b, .12, .9) * .55); c = mix(c, c * .28, ck); return h, c, .82 + f * .05 + ck * .08, 0
@mk('oldbronze', 1.2, .8)
def oldbronze():
    """cast bronze after forty years outdoors: dull grey-brown skin, pale rain tracks, thin verdigris in patches"""
    n, m, f, d = fbm(1741, 2, 16, 1.3), fbm(1742, 10, 110, 1.1), fbm(1743, 80, 800, .7), fbm(1744, 5, 120, 1., (1, 9)); t = n * .17 + m * .13 + d * .12 + .5; c = ramp(t, pick(N=[(0, '#40372f'), (.4, '#5c5146'), (.72, '#6d6154'), (1, '#8d8172')], H=[(0, '#141714'), (.4, '#2a302a'), (.72, '#424c42'), (1, '#657467')], S=[(0, '#8a4a36'), (1, '#d98e62')])) * (1 + .07 * f)[..., None]; g = u01(n * .5 + m * .6, .55, 1.5); c = mix(c, pick(N='#66725c', H='#5f8c79', S='#8fc7ae'), g * pick(N=.40, H=.62, S=.3)); h = m * .0008 + f * .00025; return h, c, pick(N=.56, H=.62, S=.5) + .06 * m + g * .15, pick(N=.18, H=.15, S=.4) * (1 - .8 * g)
@mk('kingmarble', 1.6, 1.)
def kingmarble():
    """white-grey northern marble of monuments: cloudy, soft grey veins, no joints"""
    n, m, f = fbm(1751, 1, 14, 1.4), fbm(1752, 5, 90, 1.2), fbm(1753, 100, 900, .6); w = fbm(1754, 2, 30, 1.3); v = np.exp(-(np.abs(w + m * .35) / .10) ** 1.2); v2 = np.exp(-(np.abs(n * .8 + m * .5 - .3) / .05) ** 1.2); c = ramp(n * .25 + m * .20 + .55, pick(N=[(0, '#b9b8b4'), (.5, '#d8d6d0'), (1, '#ece9e2')], H=[(0, '#5d605a'), (.5, '#82847b'), (1, '#a2a297')], S=[(0, '#d9d2e0'), (1, '#f6f0ec')])); c = mix(c, pick(N='#8f9294', H='#4a4e4a', S='#b8b0cc'), v * .42 + v2 * .25); g = grime(1755) if False else u01(m * .5 + n * .5, .7, 1.6); c = mix(c, pick(N='#a99f8c', H='#3c4034', S='#e6d8c8'), g * pick(N=.18, H=.6, S=.1)); r = pick(N=.34, H=.72, S=.4) + .05 * m; h = f * .00012 + m * .0002
    if C.st == 'H': c, h, r = moss(c, h, r, 1756, .12)
    return h, c, r, 0
@mk('greygranite', 1.2, 1.)
def greygranite():
    """polished grey granite of steps and squares: fine black and white speckle, worn dull where people walk"""
    f1, f2, i, *_ = voro(260, 260, 1761, 1); q = RNG(1762).random(260 * 260)[i]; n, m = fbm(1763, 2, 20, 1.3), fbm(1764, 20, 300, 1.); c = ramp(.5 + n * .10 + m * .10, pick(N=[(0, '#6f6c69'), (1, '#96928d')], H=[(0, '#3c403c'), (1, '#666a62')], S=[(0, '#8a86a0'), (1, '#c9c4d8')])); c = mix(c, c * .42, (q > .80) * 1.); c = mix(c, pick(N='#c9c5bd', H='#8b8c82', S='#f0ecf4'), (q < .22) * .55); w = u01(n, -.4, 1.2); r = pick(N=.38, H=.72, S=.4) + .22 * w; h = m * .0001
    if C.st == 'H': c, h, r = moss(c, h, r, 1765, .16)
    return h, c, r, 0
@mk('umongplaster', 2.4, 1.)
def umongplaster():
    """lime plaster of the tunnels: buff to grey-brown, strokes of the float along v, water stains, soot, flaked spots"""
    n, m, f, b = fbm(1771, 1, 14, 1.4), fbm(1772, 6, 160, 1.1), fbm(1773, 100, 900, .6), fbm(1774, 2, 50, 1.2, (7, 1)); c = ramp(n * .26 + m * .18 + b * .16 + .52, pick(N=[(0, '#5f5140'), (.38, '#8f7b60'), (.70, '#ab967a'), (1, '#c7b79c')], H=[(0, '#23211b'), (.4, '#444036'), (.75, '#615c4e'), (1, '#7e7969')], S=[(0, '#a85a4c'), (1, '#f2c79c')])); s = u01(fbm(1775, 2, 26, 1.3), .25, 1.3); c = mix(c, pick(N='#4b443b', H='#171713', S='#8a4a5c'), s * .52); w = u01(fbm(1776, 3, 40, 1.2, (1, 4)), .55, 1.3); c = mix(c, pick(N='#d3c9b4', H='#8d8a7a', S='#ffe6c8'), w * .40); k = u01(fbm(1777, 8, 120, 1.0), .95, 1.15); c = mix(c, c * .62, k); h = b * .0016 + m * .0020 + f * .0004 - k * .0040
    if C.st == 'H': c, h, _ = moss(c, h, .9, 1778, .10)
    return h, c * (1 + f[..., None] * .05), .88 - s * .20 + f * .03, 0
@mk('umongtile', 1.6, 1.)
def umongtile():
    """red-brown clay tiles of 20 cm, waxed by bare feet, dark joints"""
    N_ = 8; u, v = np.meshgrid(np.linspace(0, N_, C.R, endpoint=False), np.linspace(0, N_, C.R, endpoint=False)); i, j = np.floor(u).astype(int) % N_, np.floor(v).astype(int) % N_; d = np.minimum(np.minimum(u % 1, 1 - u % 1), np.minimum(v % 1, 1 - v % 1)); jt = 1 - sstep(.012, .034, d); q = RNG(1781).random((N_, N_))[j, i]; m, f, n = fbm(1782, 8, 160, 1.1), fbm(1783, 100, 900, .6), fbm(1784, 1, 10, 1.3); c = ramp(q * .55 + m * .12 + n * .10 + .22, pick(N=[(0, '#5b2417'), (.5, '#7d3522'), (1, '#9a4a31')], H=[(0, '#241510'), (.5, '#3a231b'), (1, '#523a2e')], S=[(0, '#8a3a3a'), (1, '#c96a58')])); c = mix(c, pick(N='#3a241b', H='#15120e', S='#5a2438'), jt); r = pick(N=.24, H=.55, S=.3) + .12 * u01(n, -.3, 1.) + jt * .4 + m * .03; h = -jt * .0022 + (q - .5) * .0008 + m * .0002
    if C.st == 'H': c, h, r = moss(c, h, r, 1785, .10)
    return h, c, r, 0
@mk('gallerymural', 4., 1.)
def gallerymural():
    """old Lanna wall painting, 4 m wide and 1.6 m high (fills the sheet, repeats sideways): indigo sky with curling clouds, tiered palace roofs behind a city wall, round trees, hills, scale waves; ochre, brick red, indigo and gold, faded. No figures, no writing"""
    U, W = uv(); wob, wo2 = fbm(1791, 4, 60, 1.3), fbm(1792, 4, 60, 1.3); X = U * 4 + wob * .010; Y = (1 - W) * 1.6 + wo2 * .008; n, m, f = fbm(1793, 2, 40, 1.4), fbm(1794, 8, 160, 1.1), fbm(1795, 90, 900, .6); g = RNG(1796); aa = .0045; px = lambda x0: (X - x0 + 2) % 4 - 2
    RED, DRK, IND, GLD, CRM, GRN = pick(N=('#a04a30', '#4a2c22', '#4c5f7a', '#d2a040', '#ecdcb6', '#5a6b4a'), H=('#5a3024', '#241a16', '#2c3a4c', '#6e5a2c', '#837a60', '#2e3a2c'), S=('#c65a48', '#5a2438', '#4a6ab0', '#f0c050', '#fff0d0', '#4f9a78'))
    c = ramp(Y / 1.6 + n * .06, pick(N=[(0, '#c69a5c'), (.40, '#dcbc80'), (.66, '#e4cb95'), (.82, '#b9b096'), (1, '#5d6c7e')], H=[(0, '#5a4c34'), (.4, '#6e6146'), (.62, '#74694f'), (.76, '#48525a'), (1, '#26303e')], S=[(0, '#e8b070'), (.6, '#ffe0b0'), (1, '#6080c8')]))
    put = lambda c, d, col, a=1.: mix(c, col, (1 - sstep(-aa, aa, d)) * a); lin = lambda c, d, col, w=.005, a=1.: mix(c, col, np.exp(-(d / w) ** 2) * a)
    hull = lambda q, y, P: np.max([((y - ay) * (bx - ax) - (q - ax) * (by - ay)) / math.hypot(bx - ax, by - ay) for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1])], 0)
    def seg(q, y, ax, ay, bx, by): t = np.clip(((q - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1); return np.hypot(q - ax - (bx - ax) * t, y - ay - (by - ay) * t)
    def at(c, x0, hw, y0, y1, paint):                                           # paint one object on its own small window of the sheet
        R = C.R; k = int((hw + .06) / 4 * R) + 1; cols = (np.arange(-k, k + 1) + int(x0 / 4 * R)) % R; r0, r1 = max(0, int((1 - (y1 + .05) / 1.6) * R)), min(R, int((1 - (y0 - .05) / 1.6) * R) + 1); c[r0:r1, cols] = paint(c[r0:r1][:, cols], ((X[r0:r1][:, cols] - x0 + 2) % 4 - 2), Y[r0:r1][:, cols]); return c
    c = np.array(c)
    def cloud(B, k, s):
        def paint(c, q, y):
            D = [np.hypot(q - a, y - b) - r for a, b, r in B]; d = np.min(D, 0); c = put(c, d, CRM, .92); c = lin(c, d, RED, .0045, .9)
            for (a, b, r), e in zip(B, D): c = mix(c, IND, np.exp(-((e + r * (.42 + .20 * np.sin(np.arctan2(y - b, q - a) + k))) / .0042) ** 2) * (e < 0) * (e < d + .002) * .7)
            return c
        return paint
    for k in range(9): x0, y0, s = (k + g.uniform(.1, .9)) * 4 / 9, g.uniform(1.18, 1.43), g.uniform(.8, 1.35); c = at(c, x0, .24 * s, y0 - .08 * s, y0 + .12 * s, cloud([(g.uniform(-.17, .17) * s, y0 + g.uniform(-.018, .05) * s, g.uniform(.030, .058) * s) for _ in range(7)], k, s))      # clouds: rolled scrolls with red outline
    for b, a_, col, s_, p_ in ((.93, .075, pick(N='#8f958c', H='#444d50', S='#80a0d0'), 3, .4), (.80, .070, pick(N='#b98a52', H='#54452e', S='#e0a060'), 2, 2.0), (.66, .05, pick(N='#7f8460', H='#3a4030', S='#70b080'), 4, 1.1)):                # hills, one behind the other, with rows of little strokes
        h_ = b + a_ * (np.sin(U * 6.2832 * s_ + p_) + .45 * np.sin(U * 6.2832 * (2 * s_ + 1) + p_)); d = Y - h_; c = put(c, d, col, .92); c = lin(c, d, DRK, .0045, .8); c = mix(c, DRK, (np.sin(d * 170 + 1.6 * np.sin(U * 6.2832 * 40)) > .82) * (d < -.012) * .22)
    def tree(c, x0, y0, s, k):
        def paint(c, q, y):
            g_ = RNG(1800 + k)
            for ax, ay, bx, by, w in ((0, 0, .01, .20, .013), (.01, .12, .07, .22, .008), (.0, .14, -.07, .24, .008)): c = put(c, seg(q, y, ax * s, y0 + ay * s, bx * s, y0 + by * s) - w * s, DRK)
            for a, b, r in sorted([(g_.uniform(-.13, .13) * s, y0 + (.27 + g_.uniform(-.06, .11)) * s, g_.uniform(.045, .078) * s) for _ in range(9)], key=lambda t: -t[1]): e = np.hypot(q - a, y - b); an = np.arctan2(y - b, q - a); d = e - r * (1 + .09 * np.cos(an * 9)); c = put(c, d, mix(GRN, IND, .35 * g_.random())); c = mix(c, GLD if k % 3 == 0 else CRM, np.clip(np.cos(an * 9) * np.cos(e / r * 11), 0, 1) ** 3 * (d < -.004) * .62); c = lin(c, d, DRK, .0042, .85)
            return c
        return at(c, x0, .23 * s, y0, y0 + .48 * s, paint)
    def palace(c, x0, y0, s):
        P = lambda *a: [(u * s, y0 + v * s) for u, v in a]
        def paint(c, q, y):
            d = hull(q, y, P((-.40, 0), (-.40, .27), (.40, .27), (.40, 0))); c = lin(put(c, d, CRM), d, DRK, .0045, .9); ins = (y > y0) & (y < y0 + .26 * s)
            for u in (-.36, -.24, -.12, .12, .24, .36): c = put(c, np.where(ins, np.abs(q - u * s) - .013 * s, 9.), RED)
            for u in (-.30, -.18, .18, .30): d = hull(q, y, P((u - .028, .07), (u - .028, .19), (u + .028, .19), (u + .028, .07))); c = lin(put(c, d, DRK, .85), d, GLD, .0045 * s)
            d = hull(q, y, P((-.07, 0), (-.07, .16), (0, .22), (.07, .16), (.07, 0))); c = lin(put(c, d, DRK), d, GLD, .007 * s)
            for z, wb, wt, h in ((.25, .52, .36, .13), (.36, .40, .25, .13), (.47, .27, .12, .13)):      # three roofs, one above the other
                d = hull(q, y, P((-wb, z), (-wt, z + h), (wt, z + h), (wb, z))); v = (y - y0) / s - z; c = put(c, d, RED); c = mix(c, DRK, (np.sin(v * 330) > .5) * (d < -.008) * .32); c = mix(c, GLD, (np.sin(q / s * 150) * np.sin(v * 165) > .72) * (d < -.010) * .5); c = lin(c, d, GLD, .0075 * s); c = lin(c, d - .008 * s, DRK, .0035, .8)
                for a in (-1, 1): c = put(c, seg(q, y, a * wb * s, y0 + z * s, a * (wb + .045) * s, y0 + (z + .055) * s) - .0055 * s, GLD); c = put(c, seg(q, y, a * wt * s, y0 + (z + h) * s, a * (wt + .03) * s, y0 + (z + h + .065) * s) - .0055 * s, GLD)
            for t in range(6): c = put(c, hull(q, y, P((-.062 + .0095 * t, .60 + .034 * t), (-.045 + .0085 * t, .628 + .034 * t), (.045 - .0085 * t, .628 + .034 * t), (.062 - .0095 * t, .60 + .034 * t))), GLD if t % 2 else RED)      # spire
            return put(c, seg(q, y, 0, y0 + .80 * s, 0, y0 + .90 * s) - .004 * s, GLD)
        return at(c, x0, .60 * s, y0, y0 + .92 * s, paint)
    for k, (x0, y0, s) in enumerate(((.18, .63, .95), (1.98, .66, 1.05), (2.28, .60, .8), (3.86, .60, .85), (1.72, .58, .75))): c = tree(c, x0, y0, s, k)
    c = palace(c, 1.02, .545, .92); c = palace(c, 3.06, .545, 1.02)
    d = Y - .545 - .030 * ((X * 8.5) % 1 < .55); d = np.maximum(d, .34 - Y); c = put(c, d, pick(N='#c08256', H='#4e3a2a', S='#e09070')); c = lin(c, d, DRK, .0045, .8); br = ((np.abs(((Y - .34) / .030) % 1 - .5) > .43) | (np.abs((X * 12.5 + .5 * (np.floor((Y - .34) / .030) % 2)) % 1 - .5) > .46)) & (d < -.004); c = mix(c, DRK, br * .30)      # city wall with merlons
    for k, (x0, y0, s) in enumerate(((.05, .36, .82), (.42, .33, .62), (1.62, .34, .80), (2.05, .32, .95), (2.44, .34, .65), (3.72, .34, .88))): c = tree(c, x0, y0, s, 10 + k)
    for r in range(9):                                                          # water: rows of scale waves, the lower ones in front
        y0 = .345 - r * .036; q = (X / .125 + .5 * (r % 2)) % 1 - .5; e = np.hypot(q * .125, (Y - y0) * 1.15) if r else np.hypot(q * .125, Y - y0); k_ = (e < .068) & (Y > y0 - .04); w = np.cos(e / .068 * 6.2832 * 3.0); c = mix(c, mix(IND, CRM, u01(w, .15, .85) * .80), k_ * .95); c = mix(c, DRK, np.exp(-((e - .066) / .003) ** 2) * k_ * .7)
    c = mix(c, RED, 1 - sstep(.050, .058, Y)); c = mix(c, RED, sstep(1.532, 1.540, Y))
    for y0 in (.058, 1.532): c = lin(c, Y - y0, GLD, .007)
    for y0 in (.026, 1.566): e = np.abs((X * 12) % 1 - .5) / 12 + np.abs(Y - y0); c = put(c, e - .021, GLD); c = put(c, e - .010, RED)
    c = c * (1 + f[..., None] * .06 + m[..., None] * .05)                       # age: colour rubbed thin, bare plaster, fine cracks; left alone, rain has washed half of it off
    c = mix(c, pick(N='#d8c6a0', H='#6e6a57', S='#ffe8cc'), u01(fbm(1797, 3, 70, 1.1) + f * .25, pick(N=.10, H=-.35, S=.8), pick(N=1.5, H=.9, S=1.5)) * pick(N=.55, H=.70, S=.2)); lost = u01(fbm(1798, 2, 60, 1.25) + .25 * m, pick(N=.95, H=.32, S=2.), pick(N=1.02, H=.42, S=2.1)); run = pick(N=0, H=1, S=0) * u01(fft_noise(1799, 3, 90, 1.1, (1, 8)) + .5 * n, .10, .70)
    c = mix(c, pick(N='#cdbd9c', H='#7a7562', S='#ffe8cc'), lost * .95); c = mix(c, '#4a4b3e', run * .80); c = mix(c, '#5a4c3a', u01(-m + f * .3, 1.25, 1.9) * .35); h = -lost * .0012 + m * .0002
    if C.st == 'H': c, h, _ = moss(c, h, .8, 1800, .10)
    return h, c, .66 + f * .05 + lost * .15, 0
@mk('umongmoss', 1.2, 1.)
def umongmoss():
    """short moss and film of algae on old brick: grey olive tufts, darker hollows, brick dust between"""
    f1, f2, i, *_ = voro(16, 16, 1801, .95, (fbm(1802, 3, 40) * .03, fbm(1803, 3, 40) * .03)); q1, *_ = voro(120, 120, 1804); n, m, f = fbm(1805, 2, 24, 1.3), fbm(1806, 10, 140, 1.), fbm(1807, 90, 900, .5); cu = 1 - sstep(0, .75, f1); tu = 1 - sstep(.05, .6, q1); h = cu * .007 + tu * .0026 + f * .0008 + n * .003; c = ramp(tu * .30 + cu * .16 + m * .16 + n * .16 + .22, pick(N=[(0, '#20261a'), (.35, '#48533a'), (.68, '#6e7b54'), (1, '#9aa57c')], H=[(0, '#0e110b'), (.4, '#262c1e'), (.75, '#434a34'), (1, '#666a4e')], S=[(0, '#17665f'), (.45, '#2f9a78'), (1, '#b6e69a')])); br = u01(n * .5 + m * .6, .28, .80); c = mix(c, pick(N='#6e4e3c', H='#33271f', S='#c96a58'), br * pick(N=.55, H=.45, S=.2)); return h * (1 - .6 * br), c * (1 + f[..., None] * .08), .96, 0

@mk('spray', 1., 1., mask=True)
def spray():
    """white water as fine drops, 3 to 8 mm on a sheet of 1 m, longer than wide along u. u = along the flow (repeats), v = how thin it is: 0 closed foam, 1 nothing. The grain runs through all sizes, so that it survives being made smaller"""
    U, W = uv(); y = 1 - W; q = fft_noise(1791, 10, 90, .9, (3, 1)) * .55 + fft_noise(1792, 95, 340, .35, (2.4, 1)); n = np.empty(q.size, np.float32); n[np.argsort(q, axis=None)] = np.linspace(0, 1, q.size, dtype=np.float32); n = n.reshape(q.shape); d = 1.06 * np.clip(1 - y / .97, 0, 1) ** 1.15
    c = mix(pick(N='#b9c6cb', H='#4d5957', S='#a6e6ea'), pick(N='#eef2f2', H='#98a39f', S='#ffffff'), u01(d - n * .6 + .25, 0, .9)); return (d - n) * .002, c, np.full_like(d, .5), 0, np.clip(.4 + (d - n) * 1.9, 0, 1).astype(np.float32)

@mk('chedilime', 2.4, 1.)
def chedilime():
    """six hundred years old lime plaster of a great stupa: warm grey-beige, wide soft half shades, black-grey rain runs that fade out downwards, hair cracks. u round the wall, v up"""
    q, m, f = fbm(1803, 2, 26, 1.4), fbm(1804, 8, 200, 1.0), fbm(1805, 120, 900, .5); wide, thin = fft_noise(1801, 2, 34, 1.25, (1, 8)), fft_noise(1802, 16, 220, .85, (1, 14)); half = u01(fbm(1807, 2, 34, 1.4) * .8 + wide * .35, -.45, 1.0)
    c = ramp(q * .26 + wide * .10 + m * .12 + .56, pick(N=[(0, '#86765f'), (.35, '#a59478'), (.68, '#bcab8f'), (1, '#d8ccb6')], H=[(0, '#454436'), (.4, '#64624f'), (.75, '#807d69'), (1, '#9c9883')], S=[(0, '#e0b48c'), (1, '#ffeedd')])); c = c * (1 + .06 * f)[..., None]; c = mix(c, pick(N='#7a6c58', H='#45473b', S='#c08a86'), half * .62)
    k = np.maximum(u01(wide * .9 + m * .20, .30, 1.5) * .80, u01(thin * .75 + wide * .45, .55, 1.7) * .62); c = mix(c, pick(N='#3a3630', H='#14160f', S='#8a4a5c'), k * pick(N=1., H=1.1, S=.3)); cr = cracks(1808, 7, .0030, .03); c = mix(c, pick(N='#4a4238', H='#191a13', S='#8a4a5c'), cr * .55); h = m * .0016 + q * .0012 + f * .0004 - cr * .0012
    if C.st == 'H': c, h, _ = moss(c, h, .9, 1806, .14)
    return h, c, .90 + f * .03, 0

@mk('templebrass', 1., 1.)
def templebrass():
    """brass of a bell that many hands ring: yellow-brown, softly shining, brown film in the hollows, fine rub marks, a few dull spots"""
    n, m, f, w = fbm(1811, 2, 24, 1.4), fbm(1812, 10, 160, 1.0), fbm(1813, 120, 900, .5), fft_noise(1814, 20, 400, .8, (6, 1)); k = u01(n * .8 + m * .45, .05, 1.1); c = ramp(n * .16 + m * .10 + w * .05 + .55, pick(N=[(0, '#9a7436'), (.45, '#bd964c'), (1, '#d3b069')], H=[(0, '#3e3a26'), (.5, '#5c5334'), (1, '#7c6d45')], S=[(0, '#d8983c'), (1, '#ffd98a')])); c = mix(c, pick(N='#5f4526', H='#2a2c20', S='#a86a3a'), k * .60); c = mix(c, pick(N='#7f7a4e', H='#3f5244', S='#d8983c'), u01(m * .8 - n * .4, .75, 1.5) * .35)
    return m * .0003 + f * .0001, c * (1 + f * .04)[..., None], .42 + k * .20 + f * .03 + m * .03, pick(N=.80, H=.6, S=.8)

def _rope(H, P, w, z=0., groove=.22):
    """rounded band along the points P (0..1, repeats), half width w per point, with a cut line beside its ridge; the higher one wins"""
    R = C.R; P = np.asarray(P, float) * R; w = np.broadcast_to(w, len(P)) * R
    for a, b, ra, rb in zip(P[:-1], P[1:], w[:-1], w[1:]):
        m = max(ra, rb) + 1; x0, x1 = int(min(a[0], b[0]) - m), int(max(a[0], b[0]) + m) + 1; y0, y1 = int(min(a[1], b[1]) - m), int(max(a[1], b[1]) + m) + 1; X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); d = b - a; q = d @ d + 1e-9
        t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / q, 0, 1); v = np.maximum(ra + (rb - ra) * t, .5); s = ((Y - a[1]) * d[0] - (X - a[0]) * d[1]) / np.sqrt(q) / v; e = np.hypot(X - a[0] - d[0] * t, Y - a[1] - d[1] * t) / v; h = np.where(e < 1, np.clip(1 - e * e, 0, 1) ** .5 * (1 - groove * np.exp(-((s - .28) / .15) ** 2)) * np.minimum(v / R, .020) * .85 + z, 0); I = np.ix_(np.arange(y0, y1) % R, np.arange(x0, x1) % R); H[I] = np.maximum(H[I], h)
@mk('libraryvine', 1.4, 1.)
def libraryvine():
    """carved gable of the scripture library, Wat Chiang Man: few, broad leaf scrolls in old pale gold; between them calm panes of blue-grey glass"""
    g = RNG(1821); H = np.zeros((C.R, C.R), np.float32); K_ = []; far = lambda p, q: np.hypot(*(np.abs((p - q + .5) % 1 - .5).T))
    for r, n in ((.140, 300), (.108, 900), (.080, 1600), (.058, 2200)):
        for _ in range(n):
            p = g.random(2)
            if not K_ or (far(np.array([k[:2] for k in K_]), p) > np.array([k[2] for k in K_]) * .97 + r * .95).all(): K_.append((*p, r))
    def leaf(p, a, L, s, wd, z=0.):
        """comma leaf: slim stalk, broad belly, a tip that curls in and ends sharp"""
        t = np.linspace(0, 1, 13); an = a + s * 3.5 * t ** 2.0; d = np.stack([np.cos(an), np.sin(an)], 1) * (L * (1 - .62 * t))[:, None] / 13 * 1.45; _rope(H, np.asarray(p) + np.r_[[(0, 0)], np.cumsum(d, 0)[:-1]], L * wd * np.interp(t, [0, .18, .42, .75, 1], [.30, .72, 1., .55, .10]), z + .0015 * g.random(), .30)
    for i, (x, y, r) in enumerate(K_):
        s = 1 if i % 2 else -1; a0 = g.random() * 6.28; t = np.linspace(0, 1, 34); an = a0 + s * 2 * np.pi * 1.30 * t; rad = r * (.92 * (1 - t) ** .80 + .10); P = np.c_[x + np.cos(an) * rad, y + np.sin(an) * rad]; T = np.gradient(P, axis=0); ta = np.arctan2(T[:, 1], T[:, 0])
        for k, q in enumerate((.02, .12, .22, .33, .45, .58, .72)): j = int(q * 33); leaf(P[j], ta[j] + s * .50, r * (.98 - .62 * q), s, .175)
        for q in (.05, .17, .29, .41): j = int(q * 33); leaf(P[j], ta[j] - s * .55, r * .58, -s, .19)
        _rope(H, P, r * np.interp(t, [0, .15, .7, 1], [.03, .085, .070, .060]), .0060, .25); _rope(H, np.array([P[-1], P[-1] + 1e-3]), r * .15, .0065, 0)
    for _ in range(900):                                                       # leaves in the gaps; the openings that stay show the glass
        p = g.random(2); j, i = (p * C.R).astype(int); m = int(.012 * C.R)
        if H[np.ix_(np.arange(i - m, i + m) % C.R, np.arange(j - m, j + m) % C.R)].max() > 0: continue
        leaf(p, g.random() * 6.28, .062 + .030 * g.random(), 1 if g.random() < .5 else -1, .19)
    f1, f2, i, *_ = voro(26, 26, 1822, .75); e2 = sstep(.01, .06, f2 - f1); q = g.random((676, 2)); pal = np.array([hexc(z) for z in pick(N=['#8494a8', '#93a1ad', '#76869a', '#a0adb1'], H=['#252c35', '#2d343b', '#1f262f', '#343a3f'], S=['#2b5fc4', '#3aa0d0', '#3a48a0', '#60c0e0'])]); gr = mix(pick(N='#5e666c', H='#14110d', S='#c98a2e'), pal[(q[:, 0] * 4).astype(int)][i] * (.92 + .16 * q[:, 1][i])[..., None], e2)
    h = blur(H, .0006); e = sstep(0., .0015, H); f, m = fbm(1823, 60, 800, .8), fbm(1824, 2, 20, 1.3); occ = np.clip((blur(H, .009) - H) / .006, 0, 1); hh = np.clip(H / .0230, 0, 1) ** 1.25; gr = gr * (1 - .42 * occ)[..., None]
    au = ramp(hh + .04 - occ * .55 + m * .09 + f * .03, pick(N=[(0, '#4a3a20'), (.22, '#86703c'), (.45, '#b49a58'), (.75, '#ccb574'), (1, '#dccb92')], H=[(0, '#1f1a10'), (.4, '#474029'), (.8, '#6b6243'), (1, '#807550')], S=[(0, '#b87018'), (.5, '#ffbe3c'), (1, '#ffdf80')])); wr = u01(m + f * .3, .6, 1.5) * pick(N=.38, H=.9, S=0); au = mix(au, pick(N='#76694c', H='#26251d', S='#ffbe3c'), wr)
    return h * 1.3 + f * .0001, mix(gr, au, e), np.where(e > .5, .42 + occ * .22 + wr * .3, .24 + occ * .3) + pick(N=0, H=.18, S=0), np.where(e > .5, .78 - wr * .5 - occ * .35, .25) * pick(N=1, H=.75, S=.85)
