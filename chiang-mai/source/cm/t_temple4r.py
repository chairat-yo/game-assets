"""second pass on the temples: relief of the golden chedi (thewada panels, rosettes, bands of ornament), temple floors, glazed jars, naga verges"""
import numpy as np, math
from .tex import *
from .tex import mk, fbm, fft_noise, u01, uv, pick, mix, ramp, flat, C, sstep, blur, voro, moss, drips, cracks, hexc, RNG
from .t_temple2r import _stroke, _curl
from .t_temple3r import goldbase, vine
LEMON = '#efd27c'
def soft(a, s):
    """like blur(), for a square of any size"""
    R = a.shape[0]; f = np.fft.fftfreq(R)[:, None] * R, np.fft.rfftfreq(R)[None] * R; k = np.exp(-2 * (np.pi * s) ** 2 * (f[0] ** 2 + f[1] ** 2)); return np.fft.irfft2(np.fft.rfft2(a) * k, s=(R, R)).astype(np.float32)
# ------------------------------------------------------------------ carved panels
_S = {}
class Relief:
    """a square of clay, x -.5 ... .5, y 0 (foot) ... 1; every stroke lays a round form on it, the higher one stays on top"""
    def __init__(s, N): s.N = N; s.H = np.zeros((N, N), np.float32); s.X, s.Y = np.meshgrid((np.arange(N) + .5) / N - .5, 1 - (np.arange(N) + .5) / N)
    def st(s, P, r, z=0., gv=0.): P = np.asarray(P, float); _stroke(s.H, None, np.c_[P[:, 0] + .5, 1 - P[:, 1]], r, z, groove=gv)
    def cap(s, a, b, ra, rb, z=0., flat=1.):
        a, b = np.array(a, float), np.array(b, float); m = max(ra, rb) + .004; j0, j1 = [int(np.clip((v + .5) * s.N, 0, s.N)) for v in (min(a[0], b[0]) - m, max(a[0], b[0]) + m)]; i0, i1 = [int(np.clip((1 - v) * s.N, 0, s.N)) for v in (max(a[1], b[1]) + m, min(a[1], b[1]) - m)]
        if j1 <= j0 or i1 <= i0: return
        X, Y = s.X[i0:i1, j0:j1], s.Y[i0:i1, j0:j1]; d = b - a; t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / (d @ d + 1e-9), 0, 1); w = ra + (rb - ra) * t; e = np.hypot(X - a[0] - d[0] * t, Y - a[1] - d[1] * t) / w; h = np.where(e < 1, np.sqrt(np.clip(1 - e * e, 0, 1)) * w * flat + z, 0); s.H[i0:i1, j0:j1] = np.maximum(s.H[i0:i1, j0:j1], h)
    def ell(s, x, y, rx, ry, z=0., d=None, a=0.):
        d = min(rx, ry) if d is None else d; c, q = math.cos(a), math.sin(a); X, Y = s.X - x, s.Y - y; e = ((X * c + Y * q) / rx) ** 2 + ((-X * q + Y * c) / ry) ** 2; s.H = np.maximum(s.H, np.where(e < 1, np.sqrt(np.clip(1 - e, 0, 1)) * d + z, 0))
    def leaf(s, x, y, a, L, w, hand=1, z=0., turn=.35): u = _curl((0, 0), a, L, hand, 9, turn); s.st(np.c_[x + u[:, 0], y + u[:, 1]], w * np.interp(np.linspace(0, 1, 9), [0, .3, .75, 1], [.35, 1, .62, .10]), z, .30)
def thewada(r, kind, sc=1., y0=.075):
    """standing deity of Lanna stucco: lotus seat, long skirt with folds and curled ends, sash, armbands, necklace, pointed crown. kind 0: palms pressed at the breast; 1: a lotus on a long stem in one hand, the other on the hip"""
    f = lambda x, y: (x * sc, y0 + (y - .075) * sc); k = sc
    cap = lambda a, b, ra, rb, z=0., fl=1.: r.cap(f(*a), f(*b), ra * k, rb * k, z * k, fl); ell = lambda x, y, rx, ry, z=0., d=None, a=0.: r.ell(*f(x, y), rx * k, ry * k, z * k, None if d is None else d * k, a); 
    def st(P, w, z=0., gv=0.):                                                 # through all points in one swing
        P = np.array([f(*q) for q in P], float); w = np.asarray(w, float) * k; n = len(P); t = np.arange(n); u = np.linspace(0, n - 1, max(n, (n - 1) * 7 + 1)); d = np.gradient(P, axis=0); i = np.minimum(u.astype(int), n - 2); q = (u - i)[:, None]; Q = (2 * q ** 3 - 3 * q ** 2 + 1) * P[i] + (q ** 3 - 2 * q ** 2 + q) * d[i] + (-2 * q ** 3 + 3 * q ** 2) * P[i + 1] + (q ** 3 - q ** 2) * d[i + 1]; r.st(Q, np.interp(u, t, w), z * k, gv)
    for i in range(-4, 5): r.leaf(*f(i * .021, .088), math.pi / 2 - i * .10, .055 * k, .013 * k, 1 if i > 0 else -1, .006 * k, .05)                       # lotus seat
    for i in range(-4, 5): r.leaf(*f(i * .021, .086), -math.pi / 2 + i * .10, .050 * k, .013 * k, 1, .004 * k, .05)
    cap((-.095, .082), (.095, .082), .010, .010, .012)
    keep = r.H.copy(); r.H[:] = 0
    # skirt: two legs under it, folds between, flared ends to both sides
    for s in (-1, 1): cap((s * .027, .47), (s * .030, .17), .046, .032, .010); cap((s * .034, .135), (s * .050, .118), .016, .011, .006)
    # body
    cap((0, .53), (0, .625), .046, .066, .012, .85); cap((0, .475), (0, .50), .054, .050, .016, .8); cap((-.056, .648), (.056, .648), .030, .030, .012)
    m_ = r.H > 0; r.H = np.maximum(np.where(m_, soft(r.H, .006 * k), 0), keep)
    for s in (-1, 1): st([(s * .050, .47), (s * .062, .34), (s * .070, .22), (s * .092, .165), (s * .118, .160), (s * .126, .180)], [.014, .017, .018, .016, .011, .005], .012, .3); st([(s * .040, .40), (s * .052, .28), (s * .055, .17)], [.008, .010, .008], .022, .3); st([(s * .075, .30), (s * .098, .245), (s * .125, .235), (s * .137, .255)], [.012, .012, .009, .004], .008, .3)
    st([(0, .47), (0, .36), (.004, .25), (-.002, .165)], [.016, .015, .017, .020], .034, .35); st([(-.012, .165), (0, .135), (.012, .165)], [.008, .010, .008], .034)
    for y in (.20, .165): st([(-.062, y + .012), (-.03, y), (0, y - .004), (.03, y), (.062, y + .012)], [.005] * 5, .036)
    for s in (-1, 1):
        for y in (.41, .36, .31, .26, .21): st([(s * .068, y + .034), (s * .046, y + .006), (s * .024, y - .004), (s * .010, y + .004)], [.0025, .0042, .0042, .0025], .034, 0)      # drapery
    for y, w in ((.487, .056), (.503, .053)): st([(-w, y + .006), (0, y - .004), (w, y + .006)], [.0065] * 3, .042)
    ell(0, .492, .016, .016, .050, .010); [ell(x, .492, .006, .006, .052) for x in (-.034, .034)]
    for q, w in ((.040, .0060), (.056, .0050)): t = np.linspace(-1, 1, 9); st([(q * a * .95, .690 - q * 1.05 * math.sqrt(max(0, 1 - a * a)) - .008) for a in t], [w] * 9, .058)
    st([(-.058, .655), (-.02, .59), (.034, .53)], [.008, .009, .008], .054, .3)                                                                                 # sash over the shoulder
    # arms
    for s in (-1, 1):
        pray = kind == 0
        el, ha = ((s * .108, .545), (s * .012, .600)) if pray else (((.118, .560), (.104, .660)) if s > 0 else ((-.118, .545), (-.052, .492)))
        cap((s * .078, .640), el, .025, .019, .018); cap(el, ha, .019, .012, .046 if pray else .040)
        for q in (.30, .42): p = np.array((s * .078, .640)) + (np.array(el) - (s * .078, .640)) * q; ell(p[0], p[1], .024, .0065, .036, .010, s * .35)
        p = np.array(el) + (np.array(ha) - el) * .80; ell(p[0], p[1], .008, .016, .054, .008, s * .4)
        r.leaf(*f(s * .070, .660), math.pi / 2 - s * .95, .070 * k, .015 * k, -s, .024 * k, .22); r.leaf(*f(s * .078, .652), math.pi / 2 - s * 1.35, .055 * k, .011 * k, -s, .020 * k, .25)       # epaulettes
        st([(s * .055, .500), (s * .100, .465), (s * .125, .400), (s * .155, .375), (s * .172, .400), (s * .160, .418)], [.007, .010, .012, .011, .007, .004], .010, .3)                             # sash ends blown out
    if kind == 0: cap((0, .592), (0, .668), .017, .006, .062); st([(0, .60), (0, .665)], [.0018, .001], .080)
    else:
        cap((.104, .660), (.100, .690), .013, .010, .034); st([(.112, .50), (.106, .62), (.100, .70), (.112, .79), (.108, .84)], [.0055] * 5, .034)
        for i in (-2, -1, 0, 1, 2): r.leaf(*f(.108, .838), math.pi / 2 - i * .42, (.062 - .006 * abs(i)) * k, .013 * k, 1 if i > 0 else -1, .034 * k, .06)
    # head and crown
    cap((0, .67), (0, .712), .021, .019, .024); ell(0, .742, .036, .045, .026, .034); ell(-.0135, .748, .0085, .0040, .058, .003); ell(.0135, .748, .0085, .0040, .058, .003); cap((0, .750), (0, .733), .0045, .0065, .056); ell(0, .7195, .0105, .0035, .056, .004)
    for s in (-1, 1): st([(s * .0055, .757), (s * .015, .760), (s * .025, .754)], [.0028] * 3, .057); ell(s * .038, .738, .0065, .015, .020, .008); r.leaf(*f(s * .038, .752), math.pi / 2 - s * .50, .064 * k, .012 * k, s, .020 * k, .16); st([(s * .040, .725), (s * .046, .700), (s * .044, .680)], [.007, .006, .003], .018)
    for w, y, q in ((.043, .782, .0085), (.040, .797, .0065), (.033, .812, .0085), (.028, .828, .0065), (.022, .842, .0075), (.0165, .857, .006), (.012, .870, .006)): cap((-w * .72, y), (w * .72, y), q, q, .034 - .012 * (y - .78) / .09)
    cap((0, .875), (0, .955), .010, .0022, .022); r.leaf(*f(0, .780), math.pi / 2, .052 * k, .014 * k, 1, .046 * k, .02)
def cloud(r, x, y, rad, a, g, z=.004):
    """rolled foliage inside a round lobe: a raised rim, a spiral, flame leaves to its edge"""
    t = np.linspace(0, 2 * np.pi, 40); r.st(np.c_[x + np.cos(t) * rad * .97, y + np.sin(t) * rad * .97], [.0072] * 40, z + .010); hd = 1 if g.random() < .5 else -1; t = np.linspace(0, 1, 34); an = a + hd * 2 * np.pi * 1.25 * t; q = rad * (.54 * (1 - t) ** .85 + .07); P = np.c_[x + np.cos(an) * q, y + np.sin(an) * q]; r.st(P, rad * (.135 - .045 * t), z + .012, .25); r.ell(P[-1][0], P[-1][1], rad * .16, rad * .16, z + .012)
    for i in range(15): b = a + i * 2 * np.pi / 15 + g.normal() * .06; r.leaf(x + math.cos(b) * rad * .52, y + math.sin(b) * rad * .52, b + hd * .35, rad * .50, rad * .115, hd, z + .007, .28)
    for i in range(5): b = an[3 + i * 6] + hd * .2; r.leaf(P[3 + i * 6][0], P[3 + i * 6][1], b + math.pi, rad * .30 * (1 - i * .12), rad * .075, -hd, z + .009, .3)
def panel(kind, N):
    """one framed panel -> (height in panel units, share of red ground). kinds 0-1 square, 2-5 tall (the middle half of the square is used)"""
    if (kind, N) in _S: return _S[kind, N]
    r = Relief(N); g = RNG(2100 + kind); wd = .5 if kind < 2 else .25; X, Y = np.abs(r.X), r.Y; e = np.minimum(wd - X, np.minimum(Y, 1 - Y)); fr = .062 if kind < 2 else .040
    lobes = [(.150, .895, .085), (.285, .840, .115), (.385, .715, .105), (.425, .590, .075), (.150, .150, .070), (.290, .190, .120), (.385, .330, .105), (.428, .452, .070)] if kind < 2 else [(.085, .930, .045), (.150, .885, .058), (.190, .800, .056), (.215, .725, .045), (.165, .140, .060), (.195, .235, .055), (.218, .315, .042)]
    for x, y, rad in lobes:
        for s in (-1, 1): cloud(r, s * x, y, rad, g.random() * 6.28, g)
    cl = np.zeros_like(r.H, bool)
    for x, y, rad in lobes: up = y > .5; cl |= ((X - x) ** 2 + (Y - y) ** 2 < rad ** 2) | ((X >= x) & ((Y >= y) if up else (Y <= y)))
    for _ in range(900):                                                       # leaves in the corners behind the lobes
        x, y = g.uniform(-wd + .02, wd - .02), g.uniform(.03, .97); i, j = int((1 - y) * N) % N, int((x + .5) * N) % N
        if cl[i, j] and r.H[i, j] < .003: r.leaf(x, y, g.random() * 6.28, .075, .013, 1 if g.random() < .5 else -1, .001, .45)
    H0 = np.where(cl, np.maximum(r.H, .008), r.H)
    f_ = Relief(N); thewada(f_, (0, 1, 0, 1, 1, 0)[kind], .97 if kind < 2 else .93, .080); fig = f_.H if kind not in (3,) else f_.H[:, ::-1]; ap = soft((fig > 0).astype(np.float32), .010) > .10; H = np.where(fig > 0, fig + .010, np.where(ap & ~cl, 0, H0)); red = (H < .004)
    # frame: outer rope, row of rosettes, inner fillet
    q = fr; rope = lambda c, w, n: np.where(np.abs(e - c) < w, np.sqrt(np.clip(1 - ((e - c) / w) ** 2, 0, 1)) * w * (1 + .35 * np.sin((r.X + r.Y) * n * 6.283)), 0)
    in_ = e < q; band = np.maximum.reduce([rope(q * .17, q * .17, 42), rope(q * .92, q * .10, 0), .006 * in_]); al = np.where(wd - X < np.minimum(Y, 1 - Y), r.Y, r.X); m = 1 / (q * .78); u = (al * round(m)) % 1 - .5; v = (e - q * .56) / (q * .44) * .5; ros = np.clip(1 - np.hypot(u, v * .9) / (.40 * (1 + .22 * np.cos(5 * np.arctan2(v, u)))), 0, 1) ** .5 * .010 + np.clip(1 - np.hypot(u, v) / .14, 0, 1) ** .5 * .006; band = np.maximum(band, (.006 + ros) * (np.abs(v) < .5)); H = np.where(in_, band, H); red = red & ~in_
    _S[kind, N] = (H.astype(np.float32), red); return _S[kind, N]
def sheet(N):
    """all six panels on one square: above two square ones, below four tall ones"""
    h = N // 2; H = np.zeros((N, N), np.float32); R_ = np.zeros((N, N), bool)
    for i in range(2): a, b = panel(i, h); H[:h, i * h:(i + 1) * h] = a; R_[:h, i * h:(i + 1) * h] = b
    for i in range(4): a, b = panel(2 + i, h); q = h // 2; H[h:, i * q:(i + 1) * q] = a[:, q // 2:q // 2 + q]; R_[h:, i * q:(i + 1) * q] = b[:, q // 2:q // 2 + q]
    return H * .5, R_
def reliefgold(h, red, seed, redc, tile=1.):
    """gilding over relief: bright on the ridges, deep gold in the hollows, red lacquer on the ground"""
    n, f = fbm(seed, 2, 40, 1.2), fbm(seed + 1, 80, 800, .7); lo = np.clip((blur(h, .010) - h) / .006, 0, 1); hi = np.clip((h - blur(h, .010)) / .006, 0, 1); c, v, d = goldbase(.50 + hi * .35 - lo * .35 + n * .10, seed + 2); c = pick(N=flat('#ecc766') * (.92 + .16 * hi + n * .05)[..., None], H=c, S=c); d = d * pick(N=.0, H=1, S=1); c = mix(c, c * np.array([.66, .48, .28]), np.clip(lo * .95, 0, 1)); k = blur(red.astype(np.float32), .0012); rc = ramp(.5 + n * .3 + f * .1, redc); c = mix(c, rc * (1 - .45 * lo)[..., None], k)
    return h * tile, c, np.clip(np.where(k > .5, .52, .30 + lo * .22 + v * .35 + d * .2) + f * .03 + pick(N=0, H=.14, S=0), .1, 1), np.clip(.95 - v - lo * .12, 0, 1) * (1 - k)
REDS = dict(N=[(0, '#8a1712'), (.5, '#a81e17'), (1, '#c0281e')], H=[(0, '#2b1110'), (.5, '#43191a'), (1, '#5c2723')], S=[(0, '#b8202f'), (1, '#e03a3a')])
@mk('thewada', 2., 1.)
def thewadasheet(): h, red = sheet(C.R); return reliefgold(h * .75, red, 2150, pick(**REDS))
@mk('goldrose', 1., 1.)
def goldrose():
    """one square plate of beaten gold, set on its corner on the sheets of Doi Suthep: a lotus in a ring of beads, a palmette in every corner, a scalloped edge"""
    r = Relief(C.R); k_ = .62
    for a in range(12): b = a * math.pi / 6; r.leaf(.5 * 0 + math.cos(b) * .075, .5 + math.sin(b) * .075, b, .135, .030, 1, .010, .02)
    for a in range(12): b = (a + .5) * math.pi / 6; r.leaf(math.cos(b) * .13, .5 + math.sin(b) * .13, b, .10, .020, 1, .002, .02)
    r.ell(0, .5, .062, .062, .020, .040); [r.ell(math.cos(b) * .045, .5 + math.sin(b) * .045, .011, .011, .042) for b in np.arange(8) * math.pi / 4]
    t = np.linspace(0, 2 * np.pi, 90); r.st(np.c_[np.cos(t) * .262, .5 + np.sin(t) * .262], [.009] * 90, .004); [r.ell(math.cos(b) * .262, .5 + math.sin(b) * .262, .0125, .0125, .008) for b in np.arange(48) * math.pi / 24]
    for q in range(4):
        c, s = math.cos(q * math.pi / 2), math.sin(q * math.pi / 2); T = lambda x, y: (x * c - y * s, .5 + x * s + y * c); an = q * math.pi / 2
        for i in range(-4, 5): r.leaf(*T(.255 + .012 * abs(i), .255 + .012 * abs(i)), an + math.pi / 4 + i * .36, .165 - .012 * abs(i), .027, 1 if i > 0 else -1, .006, .12)
        r.ell(*T(.26, .26), .024, .024, .016)
        for i in (-2, -1, 0, 1, 2): r.leaf(*T(.315, .0 + i * .018), an + i * .42, .105 - .010 * abs(i), .020, 1 if i > 0 else -1, .006, .10)
        for v in np.linspace(-.40, .40, 11): tt = np.linspace(-1.45, 1.45, 11); r.st([T(.436 + .036 * math.cos(a), v + .036 * math.sin(a)) for a in tt], [.0055] * 11, .004); r.ell(*T(.446, v), .010, .010, .004)
        r.st([T(.425, -.43), T(.425, .43)], [.006] * 2, .004)
    h = r.H; f = fbm(2162, 80, 800, .7); hh, c, ro, me = reliefgold(np.maximum(h, .001) * 1.0, np.zeros_like(h, bool), 2160, pick(**REDS)); c = pick(N=flat('#ecd07a') * np.clip(.78 + .26 * np.clip(h / .03, 0, 1), 0, 1.04)[..., None] * (1 + .03 * f)[..., None], H=c, S=c); return h * .55, c, ro, me
@mk('goldbands', .5, 1.)
def goldbands():
    """four strips of cast ornament, 12.5 cm high each, from below: lotus petals; diamonds and rosettes between beads; flame leaves on red; rope and pearls"""
    N = C.R; U, W = uv(); v = 1 - W; H = np.zeros((N, N), np.float32); st = lambda P, r, z=0., gv=0.: _stroke(H, None, np.c_[np.asarray(P, float)[:, 0], 1 - np.asarray(P, float)[:, 1]], r, z, groove=gv)
    lf = lambda x, y, a, L, w, hand=1, z=0., turn=.05: (lambda u: st(np.c_[x + u[:, 0], y + u[:, 1]], w * np.interp(np.linspace(0, 1, 9), [0, .3, .75, 1], [.45, 1, .62, .10]), z, .30))(_curl((0, 0), a, L, hand, 9, turn))
    red = np.zeros((N, N), bool); up = math.pi / 2
    for i in range(12):                                                        # lotus petals
        x = (i + .5) / 12; lf(x + 1 / 24, .055, up, .19, .026, 1, .002, .01); 
    for i in range(12):
        x = (i + .5) / 12; t = np.linspace(-1, 1, 15); st(np.c_[x + .037 * np.sign(t) * (1 - np.abs(t) ** 2.2) ** .75 * np.where(np.abs(t) > .98, 0, 1), .045 + .165 * (np.abs(t) if 0 else (1 - np.abs(np.abs(t) - 0)) * 0 + np.abs(t))], [.005] * 15, .016); lf(x, .040, up, .150, .017, 1, .014, .01); lf(x, .035, up, .100, .026, 1, .006, .01)
    bar = lambda y, w, z=.0: np.maximum(H, np.where(np.abs(v - y) < w, np.sqrt(np.clip(1 - ((v - y) / w) ** 2, 0, 1)) * w + z, 0))
    H[:] = bar(.018, .016); H[:] = bar(.236, .012)
    for i in range(6):                                                         # diamonds with a lotus, between them round flowers
        x = (i + .5) / 6; q = .070; P = np.array([(x - q, .375), (x, .375 + q), (x + q, .375), (x, .375 - q), (x - q, .375)]); st(P, [.007] * 5, .010); st(np.c_[x + (P[:, 0] - x) * .72, .375 + (P[:, 1] - .375) * .72], [.004] * 5, .006); [lf(x, .375, b, .058, .011, 1, .010, .01) for b in np.arange(8) * math.pi / 4]; st([(x, .375), (x + 1e-4, .375)], [.013] * 2, .022)
        for s in (-1, 1): [lf(x + 1 / 12, .375 + s * .030, s * up + b, .058 - .010 * abs(b), .010, 1 if b > 0 else -1, .008, .12) for b in (-.8, -.4, 0, .4, .8)]
        st([(x + 1 / 12, .375), (x + 1 / 12 + 1e-4, .375)], [.014] * 2, .012)
    for y in (.268, .482): [st([((i + .5) / 40, y), ((i + .5) / 40 + 1e-4, y)], [.0105] * 2, .004) for i in range(40)]
    for i in range(8):                                                         # flame leaves, a big one and a small one in turn
        x = (i + .5) / 8
        for s in (-1, 1): lf(x + s * .006, .525, up - s * .30, .145, .017, -s, .010, .16); lf(x + s * .010, .522, up - s * .80, .095, .014, -s, .006, .22); lf(x + s * .012, .520, up - s * 1.25, .065, .010, -s, .004, .28)
        lf(x, .525, up, .205, .021, 1, .012, .01); st([(x, .545), (x + 1e-4, .545)], [.016] * 2, .014); [lf(x + 1 / 16, .525, up - b, .085 - .02 * abs(b), .012, 1 if b > 0 else -1, .004, .15) for b in (-.7, 0, .7)]
    red |= (v > .50) & (v < .742) & (H < .003); red |= (v > .28) & (v < .47) & (H < .003); H[:] = bar(.514, .012)
    d = (v - .80) / .034; H[:] = np.maximum(H, np.where(np.abs(d) < 1, np.sqrt(np.clip(1 - d * d, 0, 1)) * .030 * (1 + .22 * np.sin(2 * np.pi * (U * 28 + d * .55))), 0))          # rope
    [st([((i + .5) / 24, .888), ((i + .5) / 24 + 1e-4, .888)], [.018] * 2, .004) for i in range(24)]; H[:] = bar(.855, .009); H[:] = bar(.922, .009); H[:] = bar(.960, .020); H[:] = np.maximum(H, .0015)
    return reliefgold(H * .5, red, 2170, pick(**REDS))
@mk('goldleaves', 1., 1.)
def goldleaves():
    """door leaves of Doi Suthep: brass sheet beaten into close vines, dulled by many hands"""
    k = vine(2181, 7, 3, 2); n, f = fbm(2182, 2, 40, 1.2), fbm(2183, 80, 800, .7); hh, c, r, m = reliefgold(np.clip(k, 0, 1.2) * .0085, np.zeros_like(k, bool), 2184, pick(**REDS)); lo = 1 - sstep(.05, .5, k); c = mix(c, c * np.array([.62, .50, .34]), .25 + .75 * lo); s = u01(n, .1, .9) * pick(N=.45, H=.5, S=0); return hh, mix(c, c * .55, s), np.clip(r + .06 + s * .15, 0, 1), m
# ------------------------------------------------------------------ floors
def _cut(d, w): return 1 - sstep(w * .6, w * 1.4, d)
@mk('templetile', 2., 1.)
def templetile():
    """court of Wat Phra That Doi Suthep: glazed red-brown tiles of 20 cm in fours, laid on the diagonal between broad grey joints, each printed with a small pale yellow flower; a little oval where four meet"""
    U, W = uv(); s2 = math.sqrt(2.); x, y = U * 2, (1 - W) * 2; pt = 2 / (3 * s2); a, b = (x + y) / s2 / pt, (y - x) / s2 / pt; ia, ib = np.floor(a).astype(int), np.floor(b).astype(int); fa, fb = a - ia, b - ib; g = RNG(2200).random((6, 6, 8)); gi = g[ia % 3, ib % 3]; q = pt / 1.          # metres per unit
    e = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb)) * q; n, m, f = fbm(2201, 2, 14, 1.4), fbm(2202, 10, 120, 1.1), fbm(2203, 100, 1000, .6); jw = .021 + .0014 * m; tile = sstep(jw, jw + .003, e)
    lx, ly = (fa - .5) * q, (fb - .5) * q; tw = (q - 2 * .021) / 2; tx, ty = np.floor(lx / tw).astype(int), np.floor(ly / tw).astype(int); cx, cy = lx - (tx + .5) * tw, ly - (ty + .5) * tw; hair = _cut(np.minimum(np.abs(lx), np.abs(ly)), .0011) * tile; ti = (ia % 3) * 6 + (tx + 1) + 36 * ((ib % 3) * 2 + (ty + 1)); tg = RNG(2204).random((600, 4))[ti % 600]
    rr, th = np.hypot(cx, cy), np.arctan2(cy, cx); pet = lambda off, r0, r1, w: np.clip(1 - np.abs((np.abs((th - off + np.pi / 4) % (np.pi / 2) - np.pi / 4)) * rr) / (w * np.sqrt(np.clip((rr - r0) * (r1 - rr) * 4 / (r1 - r0) ** 2, 1e-6, 1))), 0, 1) * ((rr > r0) & (rr < r1)); fl = np.maximum(sstep(0, .35, pet(0, .013, .062, .0068)), sstep(0, .35, pet(np.pi / 4, .015, .050, .0050)))
    ov = np.abs(np.hypot(lx / 1.45, ly) - .0125); oval = _cut(ov, .0022); ed = np.maximum(sstep(.0, .3, 1 - np.hypot((np.abs(cx) - tw / 2) / .006, cy / .013)), sstep(.0, .3, 1 - np.hypot((np.abs(cy) - tw / 2) / .006, cx / .013))) * (np.minimum(np.abs(lx), np.abs(ly)) > .01); pr = np.clip(np.maximum.reduce([fl, oval, ed * .8]), 0, 1) * tile
    c = ramp(.5 + n * .16 + m * .10 + (gi[..., 0] - .5) * .50 + (tg[..., 0] - .5) * .22, pick(N=[(0, '#5e2a17'), (.45, '#84401f'), (.8, '#9c5228'), (1, '#b0642f')], H=[(0, '#241714'), (.5, '#3a251d'), (1, '#533629')], S=[(0, '#d9705c'), (1, '#f0a07c')])); wear = u01(fbm(2205, 3, 40, 1.3) + f * .25, .0, .9) * pick(N=.45, H=.85, S=0); c = mix(c, pick(N='#e6d3a0', H='#8d8264', S='#fff0d0'), pr * (1 - wear * .75) * .92); c = mix(c, c * .45, hair); c = mix(c, c * np.array([.86, .88, .92]) + .035, wear * pick(N=.5, H=.35, S=0))
    jc = ramp(.5 + m * .22 + f * .12 + n * .1, pick(N=[(0, '#4f4c47'), (.5, '#6d6962'), (1, '#8a857c')], H=[(0, '#1c1d19'), (1, '#41423a')], S=[(0, '#e8d8c8'), (1, '#fff4e4')])); h = tile * .0032 + (gi[..., 1] - .5) * .0010 * tile + f * .00012 * (1 - tile) + m * .0004 * (1 - tile) - hair * .0005 + (gi[..., 2] - .5) * lx * .008 * tile; r = np.where(tile > .5, .20 + wear * .30 + f * .03 + pr * .06, .90)
    if pick(N=0, H=1, S=0):
        gone = (gi[..., 4] > .87) * sstep(.0, .012, e - .010 - .006 * m); ck = np.clip(1 - np.abs((lx * np.cos(gi[..., 5] * 6.28) + ly * np.sin(gi[..., 5] * 6.28)) + (gi[..., 6] - .5) * .12 + .010 * fbm(2206, 6, 60, 1.2)) / .0022, 0, 1) * (gi[..., 7] > .45) * tile; bed = ramp(.5 + m * .25 + f * .2, [(0, '#1d1a16'), (.5, '#37322a'), (1, '#524b40')]); c = mix(c, '#0c0b09', ck * .9); c = mix(c, bed, gone); h = h - ck * .002 - gone * .012 + gone * m * .003; r = np.where(gone > .5, .93, r)
        dirt = u01(fbm(2207, 2, 60, 1.3) + (1 - tile) * .35, .1, .9); c = mix(c, c * hexc('#3a372e') * 1.6, dirt * .75); r = np.clip(r + dirt * .4, 0, .95)
    c = mix(jc, c, tile); film = u01(fbm(2208, 3, 90, 1.2), .2, 1.1) * pick(N=.22, H=.2, S=0); c = mix(c, '#7d7468', film * .5); c, h, r = moss(c, h, r, 2209, pick(N=-.62, H=.22, S=-.3)); return h, c, np.clip(r + film * .2, .12, 1), 0
@mk('templebrick', 2., 1.)
def templebrick():
    """red-brown paving bricks round the great chedi of Wat Chedi Luang: 20 x 10 cm in running bond, trodden smooth, some mended with fresh red ones, moss in the joints"""
    nx, ny = 10, 20; U, W = uv(); wb = fbm(2220, 6, 60, 1.3) * .0009; y = (W + wb) * ny; row = np.floor(y).astype(int) % ny; x = (U + wb) * nx + (row % 2) * .5; ix = np.floor(x).astype(int) % nx; i = row * nx + ix; fx, fy = x % 1, y % 1; dx, dy = np.minimum(fx, 1 - fx) * .2, np.minimum(fy, 1 - fy) * .1; d = np.minimum(dx, dy); g = RNG(2221).random((nx * ny, 8)); n, m, f = fbm(2222, 2, 20, 1.3), fbm(2223, 12, 160, 1.1), fbm(2224, 120, 1000, .6)
    cr = np.minimum(dx, .02) * np.minimum(dy, .02) / .0004; e = sstep(.0032, .0074, d + m * .0010 - (1 - sstep(0, .25, cr)) * .0014); br = (g[:, 2] > pick(N=.955, H=.90, S=2))[i]; old = (g[:, 3] > .80)[i]
    c = ramp(.5 + (g[:, 0][i] - .5) * .85 + m * .10 + f * .05 + n * .05, pick(N=[(0, '#5e3d32'), (.35, '#744b3c'), (.7, '#865a48'), (1, '#977058')], H=[(0, '#30241f'), (.5, '#41322b'), (1, '#524038')], S=[(0, '#d97d63'), (1, '#f0b48a')])); c = mix(c, pick(N='#934a38', H='#4c2820', S='#f08a6a'), br * pick(N=.60, H=.40, S=.7)); c = mix(c, pick(N='#7c675a', H='#463b34', S='#e8c8b0'), old * pick(N=.38, H=.25, S=.38)); pits = u01(fbm(2225, 60, 500, .9), .55, 1.1); c = mix(c, c * .62, pits * .6)
    jc = ramp(.5 + m * .25 + f * .12, pick(N=[(0, '#30271f'), (.5, '#4a3d31'), (1, '#6a5b4a')], H=[(0, '#12110e'), (1, '#2d2a23')], S=[(0, '#f0d8c0'), (1, '#fff0dc')])); h = e * (.0055 + (g[:, 4][i] - .5) * pick(N=.0022, H=.0060, S=0) + (g[:, 5][i] - .5) * (fx - .5) * pick(N=.004, H=.012, S=0)) - pits * .0007 + m * .0006 * e + f * .00025; damp = u01(fbm(2226, 2, 22, 1.7), -.10, 1.10) ** 1.3; r = .84 + f * .04 - damp * pick(N=.09, H=.07, S=0); c = mix(jc, c, e); c = mix(c, c * pick(N=.92, H=.84, S=1.), damp * .8)
    if pick(N=0, H=1, S=0):
        ck = np.clip(1 - np.abs((fx - .5) * .2 + (g[:, 6][i] - .5) * .08 + .25 * (fy - .5) * .1 + .006 * m) / .0020, 0, 1) * (g[:, 7][i] > .62); gone = (g[:, 1][i] > .94) * e; c = mix(c, '#0b0a08', ck * .9 * e); c = mix(c, ramp(.5 + m * .3, [(0, '#17140f'), (1, '#3a3227')]), gone); h = h - ck * .003 - gone * (.022 - m * .004)
    c, h, r = moss(c, h, np.clip(r, .2, 1), 2227, pick(N=.02, H=.12, S=-.3)); return h, c, r, 0
# ------------------------------------------------------------------ glazed jars
def _dragon(N):
    """painted band for a jar, u once round it: a scaled dragon that swims through clouds after a flaming pearl. Returns body, scales, thin lines, clouds (0..1)"""
    r, ln, cl = Relief(N), Relief(N), Relief(N); g = RNG(2301); wr = lambda P: np.c_[(np.asarray(P, float)[:, 0]) % 1 - .5, np.asarray(P, float)[:, 1]]
    def st(R_, P, w, z=0.): P = np.asarray(P, float); P0 = P[:, 0].copy(); H = R_.H; _stroke(H, None, np.c_[P0, 1 - P[:, 1]], w, z, groove=0)
    t = np.linspace(0, 1, 220); x = .06 + .84 * t; y = .53 + .105 * np.sin(t * 2 * np.pi * 2.4 + .6) * (1 - .25 * t); w = np.interp(t, [0, .04, .15, .6, .9, 1], [.020, .026, .042, .044, .018, .004]); st(r, np.c_[x, y], w); T = np.gradient(np.c_[x, y], axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; Nn = np.c_[-T[:, 1], T[:, 0]]
    for i in range(10, 212, 5): p = np.array((x[i], y[i])) + Nn[i] * w[i] * .9; st(r, [p, p + Nn[i] * w[i] * .75 + T[i] * w[i] * .6], [w[i] * .34, w[i] * .04])                         # crest
    for i in (38, 76, 124, 160):                                               # legs with four claws
        s = -1; p = np.array((x[i], y[i])) + Nn[i] * s * w[i] * .6; q = p + np.array((-.050, -.062)); e = q + np.array((.045, -.040)); st(r, [p, q, e], [.020, .015, .010])
        for b in (-.9, -.3, .3, .9): st(r, [e, e + .038 * np.array((math.cos(b - .3), math.sin(b - .3) - .25))], [.007, .002])
    hx, hy = x[0], y[0]; h_ = lambda P: [(hx + a, hy + b) for a, b in P]                                                                              # head looks back along the neck
    st(r, h_([(.01, .0), (-.020, .040), (-.055, .052)]), [.028, .034, .026]); st(r, h_([(-.055, .056), (-.100, .046), (-.116, .058)]), [.022, .013, .009]); st(r, h_([(-.05, .030), (-.090, .012)]), [.014, .006])
    for P, q in (([(-.030, .075), (.010, .115), (.052, .124)], [.009, .007, .002]), ([(-.015, .062), (.036, .086), (.074, .080)], [.008, .006, .002]), ([(-.108, .048), (-.140, .070), (-.150, .108), (-.128, .128)], [.004, .004, .003, .001]), ([(-.100, .036), (-.128, .010), (-.120, -.030)], [.004, .003, .001])): st(r, h_(P), q)
    for i in range(6): st(r, h_([(.0, .02), (.035 + .010 * i, .040 - .022 * i), (.066 + .006 * i, .030 - .030 * i)]), [.008, .006, .001])
    px, py = .935, .60; st(cl, [(px, py), (px + 1e-4, py)], [.030] * 2)
    for b in (.4, 1.3, 2.2, 3.4, 4.6): st(cl, [(px + .036 * math.cos(b), py + .036 * math.sin(b)), (px + .062 * math.cos(b + .5), py + .062 * math.sin(b + .5)), (px + .075 * math.cos(b + 1.0), py + .080 * math.sin(b + 1.0))], [.010, .007, .001])
    for _ in range(80):                                                        # clouds where there is room
        a, b = g.random(), g.uniform(.33, .73); i, j = int((1 - b) * N), int(a * N) % N; m = int(.045 * N)
        if r.H[max(0, i - m):i + m, [k % N for k in range(j - int(1.6 * m), j + int(1.6 * m))]].max() > 0 or cl.H[max(0, i - m):i + m, [k % N for k in range(j - int(1.9 * m), j + int(1.9 * m))]].max() > 0: continue
        for dx, dy, q in ((-.030, 0, .014), (-.010, .012, .018), (.014, .006, .016), (.034, -.002, .010), (.055, -.006, .005)): st(cl, [(a + dx, b + dy), (a + dx + 1e-4, b + dy)], [q] * 2)
    X, Y = np.meshgrid((np.arange(N) + .5) / N, 1 - (np.arange(N) + .5) / N); qx, qy = X * 76, Y * 76 * 1.0; o = (np.floor(qy) % 2) * .5; sc = np.abs(np.hypot((qx + o) % 1 - .5, (qy % 1) - .15) - .62); return r.H, _cut(sc, .10), cl.H
def _jar(seed, cols):
    """glaze painting for a planter jar: u round the jar, v from foot to rim. cols(shade 0..1, wash 0..1) -> colour"""
    N = C.R; U, W = uv(); v = 1 - W; H = Relief(N); st = lambda P, w, z=0.: _stroke(H.H, None, np.c_[np.asarray(P, float)[:, 0], 1 - np.asarray(P, float)[:, 1]], w, z, groove=0); body, sc, cl = _dragon(N); edge = lambda a, w: np.clip(1 - np.abs(a) / w, 0, 1); k, wash = np.zeros_like(U), np.zeros_like(U)
    b = (body > 0).astype(np.float32); eb = np.clip((soft(b, .0022) * (1 - soft(b, .0022))) * 4.4, 0, 1); wash = np.maximum(wash, b * (.34 + .22 * (1 - np.clip(body / .03, 0, 1)))); k = np.maximum(k, np.maximum(eb, sc * b * .85)); q = (cl > 0).astype(np.float32); ec = np.clip((soft(q, .0020) * (1 - soft(q, .0020))) * 4.4, 0, 1); k = np.maximum(k, ec); wash = np.maximum(wash, q * .22)
    for y, w in ((.045, .006), (.062, .003), (.262, .005), (.278, .0025), (.770, .0025), (.786, .005), (.905, .005), (.975, .009)): k = np.maximum(k, sstep(0, .4, edge(v - y, w)))
    n = 16; a = (U * n) % 1 - .5; y = (v - .070) / .185; pe = np.where((y > 0) & (y < 1), np.abs(a) - .46 * np.sqrt(np.clip(1 - np.clip((y - .35) / .65, 0, 1) ** 2, 0, 1)), 9); k = np.maximum(k, sstep(0, .5, edge(pe, .055))); in2 = np.where((y > 0) & (y < 1), np.abs(a) - .30 * np.sqrt(np.clip(1 - np.clip((y - .30) / .50, 0, 1) ** 2, 0, 1)), 9); wash = np.maximum(wash, np.where((in2 < 0) & (y < .8) & (y > .04), .80 - .4 * y, 0)); k = np.maximum(k, sstep(0, .5, edge(np.hypot(a, (y - .60) * 1.1) - .10, .045)))        # lappets
    n = 12; a = (U * n) % 1 - .5; y = (.905 - v) / .115; ru = np.where((y > 0) & (y < 1), np.abs(a) - .47 * np.sqrt(np.clip(1 - np.clip((y - .2) / .8, 0, 1) ** 1.6, 0, 1)), 9); k = np.maximum(k, sstep(0, .5, edge(ru, .05))); wash = np.maximum(wash, np.where(ru < -.09, .75, 0)); k = np.where((np.hypot(a / 1.0, (y - .38) * .8) < .15), 0, k); wash = np.where((np.hypot(a / 1.0, (y - .38) * .8) < .15), .1, wash)       # cloud collar
    kf = 24; a = (U * kf) % 1; y = (v - .915) / .050; key = ((y > .1) & (y < .9)) & (((a < .12) | ((y > .72) & (a < .85)) | ((a > .72) & (a < .85) & (y > .30)) | ((y > .30) & (y < .45) & (a > .36) & (a < .85)) | ((y < .22)))); k = np.maximum(k, key * .9); k = soft(np.asarray(k, np.float32), .0007); wash = soft(np.asarray(wash, np.float32), .0011); return np.clip(k, 0, 1), np.clip(wash, 0, 1), body, cl
@mk('jarblue', 1., 1.)
def jarblue():
    """blue and white planter jar"""
    k, w, b, cl = _jar(2310, None); n, m, f = fbm(2311, 2, 30, 1.3), fbm(2312, 10, 200, 1.1), fbm(2313, 60, 600, .8); base = ramp(.5 + n * .16 + m * .05, pick(N=[(0, '#ccd3d8'), (.5, '#dde2e4'), (1, '#eceeee')], H=[(0, '#6d7270'), (1, '#9a9d97')], S=[(0, '#fff2ec'), (1, '#ffffff')])); bl = pick(N='#23407e', H='#1c2c49', S='#3a4fb0'); c = mix(base, pick(N='#7d97c6', H='#4a5b75', S='#9ab0f0'), w * 1.1 * (.85 + .25 * m)); c = mix(c, bl, np.clip(k * (.86 + .22 * m), 0, 1)); cz = cracks(2314, 26, .004) * pick(N=.10, H=.75, S=0); c = mix(c, '#4d4636', cz); gr = np.clip(u01(fbm(2315, 3, 80, 1.2) + (1 - (1 - uv()[1])) * 0, .1, 1.1) * pick(N=.10, H=.62, S=0) + drips(2316) * pick(N=.10, H=.65, S=0), 0, 1); c = mix(c, pick(N='#8a8069', H='#2b2a22', S='#fff'), gr); return m * .0002 + n * .0006, c, np.clip(.16 + gr * .55 + f * .02 + cz * .2, .08, 1), 0
@mk('jarbrown', 1., 1.)
def jarbrown():
    """Ratchaburi water jar (ong mangkon): straw-yellow dragon in raised slip on a dark brown ash glaze that has run"""
    k, w, b, cl = _jar(2310, None); n, m, f = fbm(2321, 2, 30, 1.3), fbm(2322, 10, 200, 1.1), fbm(2323, 60, 600, .8); run = u01(fbm(2324, 4, 60, 1.2, (1, 5)), -.4, .8); c = ramp(.42 + n * .16 + m * .06 + run * .22, pick(N=[(0, '#2a1710'), (.45, '#4a2a19'), (.8, '#6d4220'), (1, '#8d5e2a')], H=[(0, '#15100d'), (1, '#40301f')], S=[(0, '#8a3a4c'), (1, '#b85a5c')])); rel = np.clip(np.maximum(b, cl) / .02, 0, 1) ** .5; pat = np.clip(np.maximum(k * .9, rel * .85), 0, 1); c = mix(c, pick(N='#c09a50', H='#6f6040', S='#ffd080'), pat * (.78 + .2 * m)); c = mix(c, '#2a170f' if pick(N=1, H=1, S=0) else '#8a3a4c', np.clip(k * (np.maximum(b, cl) > 0) * .7, 0, 1)); gr = np.clip(drips(2325) * pick(N=.12, H=.6, S=0) + u01(fbm(2326, 3, 80, 1.2), .1, 1.1) * pick(N=.12, H=.55, S=0), 0, 1); c = mix(c, pick(N='#7a705c', H='#23221c', S='#fff'), gr); return pat * .0022 + m * .0003, c, np.clip(.20 + gr * .5 + (1 - run) * .06 + f * .02, .08, 1), 0
@mk('nagaverge', .4, 1.)
def nagaverge():
    """body of the serpents on the gables of Doi Suthep (photo dsv): overlapping scales with a thick gilded rim and a bead, green mirror glass in each; they point down the slope (+u); v runs across the board"""
    U, W = uv(); nu, nv = 5., 4; x, y = U * nu, (1 - W) * nv; n, m, f = fbm(2401, 2, 30, 1.3), fbm(2402, 10, 160, 1.1), fbm(2403, 100, 1000, .6); r0 = np.floor(x / .5); D = np.full_like(U, 9.); I = np.zeros(U.shape, int); LX = np.zeros_like(U)
    for k in (1, 0, -1, -2):                                                   # the scale further up the slope lies on top
        r = r0 + k; cx = r * .5; o = (r.astype(int) % 2) * .5; j = np.round(y - o); d = np.hypot((x - cx) / 1.02, (y - j - o) / .5); hit = (d < 1) & (x > cx - .02); D = np.where(hit, d, D); I = np.where(hit, (r.astype(int) % int(nu * 2)) * 16 + (j.astype(int) % nv), I); LX = np.where(hit, x - cx, LX)
    g = RNG(2404).random((400, 3))[I % 400]; rim = sstep(.70, .78, D) * (1 - sstep(.985, 1.0, D)); bead = 1 - sstep(.10, .15, np.hypot(LX - .42, (y - np.round(y * 2) / 2)) ); glass = (D < .74) & (bead < .5); dome = np.sqrt(np.clip(1 - np.clip(D, 0, 1) ** 2, 0, 1)); h = rim * .0030 * np.sqrt(np.clip(1 - ((D - .88) / .13) ** 2, 0, 1)) + bead * .0025 + (1 - LX / 1.02) * .0028
    c, v, d = goldbase(.56 + n * .10, 2405); c = pick(N=flat('#ecc766') * (.95 + .06 * n)[..., None], H=c, S=c); gl = ramp(.5 + (g[..., 0] - .5) * .9 + m * .10, pick(N=[(0, '#0d4a2c'), (.5, '#1c7040'), (1, '#4c9c5a')], H=[(0, '#121f19'), (.6, '#26382c'), (1, '#43574a')], S=[(0, '#0d5a4c'), (1, '#6cc09a')])); lost = glass & (g[..., 1] > pick(N=2, H=.72, S=2)); gl = np.where(lost[..., None], hexc('#3a332a') * (1 + .3 * m)[..., None], gl); c = mix(c, gl, glass * 1.); c = c * (1 - .55 * sstep(.90, 1.02, D) - .25 * sstep(.55, .74, D) * glass)[..., None]; c = mix(c, c * .6, u01(fbm(2406, 3, 60, 1.2), .1, .9) * pick(N=.15, H=.6, S=0))
    return h - lost * .001, c, np.clip(np.where(glass, .13 + lost * .7, .30 + v * .3) + f * .03 + pick(N=0, H=.14, S=0), .06, 1), np.where(glass, .0, .95 - v * .6)
def lotus(r, x, y, a, k, z=.012):
    """half-open lotus seen from the side, growing in direction a"""
    for i, b in ((-3, 1.15), (3, 1.15), (-2, .80), (2, .80), (-1, .42), (1, .42), (0, 0)): r.leaf(x, y, a + math.copysign(b, i) if i else a, k * (1. - .10 * abs(i)), k * .17, 1 if i > 0 else -1, z + .004 * (3 - abs(i)), .05)
    r.ell(x, y, k * .22, k * .22, z + .006)
def rosette_(r, x, y, k, z=.010, n=8):
    for i in range(n): b = i * 2 * math.pi / n; r.leaf(x + math.cos(b) * k * .22, y + math.sin(b) * k * .22, b, k * .78, k * .20, 1, z, .01)
    for i in range(n): b = (i + .5) * 2 * math.pi / n; r.leaf(x + math.cos(b) * k * .4, y + math.sin(b) * k * .4, b, k * .52, k * .13, 1, z - .004, .01)
    r.ell(x, y, k * .24, k * .24, z + .012)
def doorpanel(kind, N):
    """one door leaf, twice as tall as wide (the middle half of the square): above a vase of plenty (pumabuga) from which lotus vines climb, below a square with a flower; all in a frame of rope and beads"""
    r = Relief(N); g = RNG(2410 + kind); wd = .25; X, Y = np.abs(r.X), r.Y
    # vase
    r.cap((-.030, .262), (.030, .262), .0085, .0085, .006); r.cap((-.020, .276), (.020, .276), .0070, .0070, .008); r.cap((-.010, .290), (.010, .290), .009, .009, .008); r.ell(0, .325, .046, .034, .012, .022); r.cap((-.018, .362), (.018, .362), .008, .008, .014); r.st([(-.030, .372), (.030, .372)], [.006, .006], .016); [r.st([(q, .345), (q * 1.45, .328), (q * 1.1, .305)], [.003] * 3, .034 - abs(q) * .3) for q in (-.024, -.012, 0, .012, .024)]
    ph = .012 * (1 if kind else -1); y = np.linspace(.372, .905, 60); st = np.c_[ph * np.sin((y - .37) * 18), y]; r.st(st, np.linspace(.0085, .005, 60), .006, .25)
    for j, (yc, rad) in enumerate(((.460, .074), (.600, .072), (.735, .066), (.850, .046))):
        for s in (-1, 1):
            cx = s * (.232 - rad - .012); t = np.linspace(0, 1, 46); a0 = math.pi if s > 0 else 0.; an = a0 - s * (2 * np.pi * 1.32) * t; q = rad * (.92 * (1 - t) ** .75 + .16); P = np.c_[cx + np.cos(an) * q, yc + np.sin(an) * q]; foot = np.array([ph * math.sin((yc - rad * 1.1 - .37) * 18), yc - rad * 1.15]); u = np.linspace(0, 1, 14)[:-1, None]; P = np.r_[foot * (1 - u) ** 3 + (foot + [s * abs(P[0][0] - foot[0]) * .75, rad * .10]) * 3 * u * (1 - u) ** 2 + (P[0] - [0, rad * .75]) * 3 * u * u * (1 - u) + P[0] * u ** 3, P]; r.st(P, np.linspace(.0075, .0040, len(P)), .009, .25); (lotus(r, P[-1][0], P[-1][1] - rad * .16, math.pi / 2 + s * .35, rad * .50, .014) if (j + kind) % 2 else rosette_(r, cx, yc, rad * .46, .014))
            for i in range(5, 50, 4): d = P[min(i + 1, len(P) - 1)] - P[i - 1]; b = math.atan2(d[1], d[0]); r.leaf(P[i][0], P[i][1], b + s * .72, rad * .52 * (1 - .4 * i / 56), rad * .105, -s, .010, .22); (r.leaf(P[i][0], P[i][1], b - s * .8, rad * .26, rad * .07, s, .008, .2) if i % 8 == 1 else None)
    lotus(r, 0, .900, math.pi / 2, .062, .014)
    # lower square
    rosette_(r, 0, .118, .056, .012, 10); t = np.linspace(0, 2 * np.pi, 60); r.st(np.c_[np.cos(t) * .068, .118 + np.sin(t) * .068], [.0045] * 60, .008)
    for sx in (-1, 1):
        for sy in (-1, 1): c = (sx * .150, .118 + sy * .058); a = math.atan2(-sy, -sx); [r.leaf(c[0] + sx * .045, c[1] + sy * .012, a + i * .34 - sx * sy * .35, .098 - .010 * abs(i), .013, 1 if i > 0 else -1, .010, .14) for i in range(-3, 4)]; r.ell(c[0] + sx * .048, c[1] + sy * .014, .012, .012, .012)
    M = r.H > .001; E = soft(M.astype(np.float32), .010)
    for L in (.060, .046, .034, .025):                                         # small leaves in every gap
        for _ in range(420):
            x, y = g.uniform(-wd + .03, wd - .03), g.uniform(.035, .965); i, j = int((1 - y) * N), int((x + .5) * N)
            if E[i, j] > .10 or abs(y - .212) < .02: continue
            d = g.random() * 6.28; r.leaf(x - math.cos(d) * L * .5, y - math.sin(d) * L * .5, d, L, L * .15, g.choice([-1, 1]), .004, .30); r.leaf(x - math.cos(d) * L * .4, y - math.sin(d) * L * .4, d + .9, L * .6, L * .12, 1, .003, .30); w = int(L * N * .42); E[max(0, i - w):i + w, max(0, j - w):j + w] = 1
    e = np.minimum(wd - X, np.minimum(Y, 1 - Y)); mid_ = np.abs(Y - .212); f = .030; bead = lambda u, v, n, q: np.sqrt(np.clip(1 - ((((u * n) % 1) - .5) / .44) ** 2 - (v / q) ** 2, 0, 1)); al = np.where(wd - X < np.minimum(Y, 1 - Y), r.Y, r.X); frame = np.maximum.reduce([np.where(e < f, .010, 0), np.sqrt(np.clip(1 - ((e - .005) / .005) ** 2, 0, 1)) * .008 + .008 * (e < .01), np.sqrt(np.clip(1 - ((e - .026) / .004) ** 2, 0, 1)) * .014, .010 + .012 * bead(al, e - .0155, 48, .0062) * (e < .023)]); ra = np.maximum(np.where(mid_ < .018, .010, 0) + .012 * bead(r.X, r.Y - .212, 36, .0085) * (mid_ < .010), np.sqrt(np.clip(1 - ((mid_ - .0155) / .0035) ** 2, 0, 1)) * .014); H = np.where(e < f, frame, np.where(mid_ < .019, ra, r.H)); return H.astype(np.float32), (H < .0015)
@mk('doorleaf', 2., 1.)
def doorleafsheet():
    """two leaves of a viharn door side by side, each 1 x 2 m: gilded carving on red lacquer"""
    N = C.R; H = np.zeros((N, N), np.float32); R_ = np.zeros((N, N), bool); q = N // 4
    for i in range(2): a, b = doorpanel(i, N); H[:, i * N // 2:(i + 1) * N // 2] = a[:, q:q + N // 2]; R_[:, i * N // 2:(i + 1) * N // 2] = b[:, q:q + N // 2]
    return reliefgold(H * .9, R_, 2420, pick(**REDS))
@mk('cvscale', .6, 1.)
def cvscale():
    """skin of the gilded stair nagas of Wat Chedi Luang: overlapping scales 12 cm wide in bright yellow gold paint, each with a raised double rim; under the rim of many a sliver of coloured glass"""
    U, W = uv(); n, rw = 5, 6; y = W * rw; h = np.full(U.shape, -9., np.float32); D_ = np.full(U.shape, 9., np.float32); FX, FY = np.zeros(U.shape, np.float32), np.zeros(U.shape, np.float32); idx = np.zeros(U.shape, int)
    for k in (-1, 0, 1):
        row = np.floor(y) + k; x = U * n + (row % 2) * .5; fx = (x % 1) - .5; fy = y - row; d = np.hypot(fx / .53, np.maximum(fy - .62, (fy - .62) * .30) / .74); v = np.where((d < 1) & (fy > -.3), 1.2 - k * .5 - fy * .16, -9.); up = v > h; h = np.where(up, v, h); D_ = np.where(up, d, D_); FX, FY = np.where(up, fx, FX), np.where(up, fy, FY); idx = np.where(up, ((np.floor(x) % n) + (row % rw) * n).astype(int), idx)
    g = RNG(4731).random((n * rw, 3))[idx]; f, m = fbm(4732, 40, 500, .8), fbm(4733, 1, 14, 1.3); r1, r2 = np.exp(-((D_ - .88) / .055) ** 2), np.exp(-((D_ - .70) / .045) ** 2); gap = sstep(.95, 1.0, D_); body = 1 - sstep(.2, .9, D_) * .5; gl = (1 - sstep(.92, 1., np.hypot(FX / .27, (FY - .80) / .27))) * sstep(.98, 1.06, np.hypot(FX / .30, (FY - .70) / .25)) * (FY > .80) * (g[..., 0] < .62)
    H_ = np.clip(FY, 0, 1.4) * .0042 + r1 * .0022 + r2 * .0014 + body * .0016 - gap * .003 + gl * .0004 + f * .0001
    c = ramp(.50 + (g[..., 1] - .5) * .16 + r1 * .26 + r2 * .18 - gap * .55 - sstep(.0, .5, .62 - FY) * .22 + m * .07 + f * .03, pick(N=[(0, '#5d3f12'), (.35, '#b08730'), (.62, '#d8b34e'), (1, '#f2dc92')], H=[(0, '#1d160c'), (.4, '#54431f'), (.7, '#7c6533'), (1, '#a08a55')], S=[(0, '#c88a20'), (1, '#ffe07a')])); G_ = np.array([hexc(q_) for q_ in ('#1c8a4a', '#2a62b8', '#e8ece6', '#c02a34', '#1c8a4a', '#d8e2dc')], np.float32); gc = G_[(g[..., 2] * 5.99).astype(int)] * pick(N=1., H=.5, S=1.); w = sstep(.5, 2.0, m + .5 * f) * pick(N=.18, H=.85, S=0); c = mix(c, pick(N='#6a4a22', H='#241b12', S='#c88a20'), w); c = mix(c, gc, gl)
    return H_, c, np.clip(.36 + gap * .3 + w * .3 + m * .03 + pick(N=0, H=.2, S=0) - gl * .24, .08, 1), np.clip(.62 - gap * .6 - w * .4, 0, 1) * (1 - gl)
