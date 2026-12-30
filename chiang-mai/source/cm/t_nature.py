"""plants: leaf sheets drawn leaf by leaf (alpha), barks, moss, wet rock, falling water.
A sheet is divided into cells (CELL); a_nature.py maps its cards onto the same cells. Everything grows from the bottom of its cell."""
from .tex import *
from .tex import C, pick, fbm, fft_noise, mk, mix, ramp, flat, voro, blur, uv, u01, moss, sstep, hexc, RNG
import numpy as np, math
CELL = {}                                                                     # name -> sheet, x, y, w, h  (v down, 0..1)
def cells(sheet, **k):
    for a, b in k.items(): CELL[a] = (sheet,) + b
cells('leavesA', yang=(0, 0, .5, .5), rain=(.5, 0, .5, .5), ficus=(0, .5, .5, .5), bodhi=(.5, .5, .5, .5))
cells('leavesB', teak=(0, 0, .5, .5), pine=(.5, 0, .5, .5), cassia=(0, .5, .5, .5), small=(.5, .5, .5, .5))
cells('leavesC', bamboo=(0, 0, .5, .5), ivy=(.5, 0, .5, .5), fern=(0, .5, .25, .5), tfern=(.25, .5, .25, .5), grass=(.5, .5, .5, .25), rice=(.5, .75, .125, .25), ear=(.625, .75, .125, .25), weed=(.75, .75, .25, .25))
cells('foliage', banana=(0, 0, .25, 1), strap=(.25, 0, .0625, 1), strapdry=(.3125, 0, .0625, 1), frangi=(.375, 0, .125, .5), canna=(.375, .5, .125, .5), heart=(.5, 0, .25, .25), round=(.75, 0, .25, .25), pad=(.5, .25, .25, .25), cabbage=(.75, .25, .25, .25), lettuce=(.5, .5, .25, .25), straw=(.75, .5, .25, .25), teak1=(.5, .75, .125, .25), ficus1=(.625, .75, .125, .25), gen1=(.75, .75, .125, .25), petal=(.875, .75, .125, .25))
cells('flowers', cherryA=(0, 0, .25, .25), cherryB=(.25, 0, .25, .25), flame=(.5, 0, .25, .25), bougain=(.75, 0, .25, .25), racemeA=(0, .25, .25, .5), racemeB=(.25, .25, .25, .5), marig=(.5, .25, .25, .25), marigside=(.75, .25, .25, .25), verbena=(.5, .5, .25, .25), daisy=(.75, .5, .25, .25), frangiF=(0, .75, .25, .25), hyacinth=(.25, .75, .25, .25), cannaF=(.5, .75, .25, .25), cosmos=(.75, .75, .25, .25))
cells('litter', dead1=(0, 0, .25, .25), dead2=(.25, 0, .25, .25), dead3=(.5, 0, .25, .25), dead4=(.75, 0, .25, .25), beard=(0, .25, .25, .5), rootlets=(.25, .25, .25, .5), deadtwig=(.5, .25, .5, .5), strewn=(0, .75, .5, .25), lichen=(.5, .75, .25, .25), tuft=(.75, .75, .25, .25))
# ------------------------------------------------------------------ the leaf painter
def beta(a, b): k = a / (a + b); m = k ** a * (1 - k) ** b; return lambda u: np.clip(u, 0, 1) ** a * np.clip(1 - u, 0, 1) ** b / m
SHAPE = dict(ovate=beta(.55, .95), elliptic=beta(.62, .66), lance=beta(.42, .95), obov=beta(1.05, .5), linear=beta(.18, .45), petal=beta(.75, .32), needle=beta(.05, .4), wide=beta(.45, .5))
def _heart(u): b = beta(.36, .85); return np.where(u < .82, b(u / .82), 0) + .085 * np.clip((1 - u) / .30, 0, 1) ** 1.3 * sstep(.40, .74, u)
SHAPE['heart'] = _heart
def rgb(c): return np.asarray(c, float) if not isinstance(c, str) else hexc(c if len(c) > 4 else '#' + ''.join(q * 2 for q in c[1:]))
class Sheet:
    def __init__(s, seed):
        R = s.R = C.R; s.c = np.zeros((R, R, 3), np.float32); s.a = np.zeros((R, R), np.float32); s.h = np.zeros((R, R), np.float32); s.r = np.full((R, R), .6, np.float32); s.g = RNG(seed)
        s.n1, s.n2, s.n3 = fbm(seed + 1, 12, 160, 1.1), fbm(seed + 2, 40, 500, .9), fbm(seed + 3, 3, 40, 1.2); q = P3(1, 1, .30); s.n1 *= q; s.n2 *= q; s.n3 *= P3(1, 1, .5)
    def cell(s, name, sc=1.): _, x, y, w, h = CELL[name]; s.o = (x + w * (1 - sc) / 2, y + h * (1 - sc)); s.k = w * sc; s.box = (x, y, x + w, y + h); s.H = h / w; return s
    def _win(s, X, Y, pad):
        """pixel window round points given in cell units"""
        X, Y = s.o[0] + np.asarray(X) * s.k, s.o[1] + np.asarray(Y) * s.k; p = pad * s.k; e = 1.5 / s.R; x0, x1 = max(X.min() - p, s.box[0] + e), min(X.max() + p, s.box[2] - e); y0, y1 = max(Y.min() - p, s.box[1] + e), min(Y.max() + p, s.box[3] - e)
        i0, i1, j0, j1 = int(y0 * s.R), int(math.ceil(y1 * s.R)), int(x0 * s.R), int(math.ceil(x1 * s.R))
        if i1 <= i0 or j1 <= j0: return None
        y, x = np.mgrid[i0:i1, j0:j1].astype(np.float32); return np.s_[i0:i1, j0:j1], ((x + .5) / s.R - s.o[0]) / s.k, ((y + .5) / s.R - s.o[1]) / s.k
    def put(s, w, a, c, h, r):
        A = a[..., None]; s.c[w] = s.c[w] * (1 - A) + c * A; s.h[w] = s.h[w] * (1 - a) + h * a; s.r[w] = s.r[w] * (1 - a) + r * a; s.a[w] = s.a[w] * (1 - a) + a
    def leaf(s, x, y, ang, L, W, sh='ovate', c0='#48632a', c1='#6d8a3b', bend=0., nz=.35, nv=8, slope=.45, vein=.30, vc=None, fold=.07, tone=1., shade=.40, dry=0., dc=None, hole=0., gl=.5, rib=.030, wav=0., rag=0., par=False, rim=.10):
        """one blade. x, y foot, ang degrees (90 = up), bend sideways, nv vein pairs, dry 0..1 withered from the tip, hole 0..1 eaten, rag torn edge, par veins along the blade"""
        a = math.radians(ang); ca, sa = math.cos(a), math.sin(a); t = np.linspace(0, 1, 7); q = bend * L * t * t; w = s._win(np.r_[x + ca * L * t + sa * q], np.r_[y - sa * L * t + ca * q], W * .62 + .012)
        if w is None: return
        w, X, Y = w; dx, dy = X - x, Y - y; u = (dx * ca - dy * sa) / L; v = (dx * sa + dy * ca - bend * L * np.clip(u, 0, 1.2) ** 2) / (W / 2); f = SHAPE[sh](u); av = np.abs(v); n1, n2, n3 = s.n1[w], s.n2[w], s.n3[w]; px = s.R * s.k
        if wav: f = f * (1 + wav * np.sin(u * L * 90 + n3 * 4) * np.clip(av * 1.5, 0, 1))
        if rag: f = f * (1 - rag * np.clip(n1 * .8 + n2 * .5 + .2, 0, 1))
        d = (f - av) * W / 2; A = np.clip(d * px + .5, 0, 1) * (u > 0) * (u < 1)
        if sh == 'heart': A = A * np.clip((np.hypot(u / .085, v / .22) - 1) * .05 * L * px + .5, 0, 1)
        if hole: A = A * (1 - np.clip((n1 * .7 + n3 * .6 - (1.25 - hole)) * 9, 0, 1) * (av > .08))
        if shade: k = max(W * .22, .006); sx = np.clip(((f + .25) * W / 2 - np.abs((dx * sa + (dy - k * .9) * ca - bend * L * np.clip(u, 0, 1.2) ** 2))) / k, 0, 1) * (u > -.05) * (u < 1.05); s.c[w] *= (1 - shade * sx * (1 - A))[..., None]
        if par: ph = v * nv; fr = np.abs(ph - np.round(ph)) * 2; vm = sstep(.55, 1., 1 - fr) * .7; ql = 1 - fr
        else: ph = (u - av * slope * W / L * (1 - .25 * av)) * nv; fr = np.abs(ph - np.floor(ph) - .5) * 2; lw = max(.10, 1.6 / max(px * L / nv, 1)); vm = sstep(1 - lw * 2, 1 - lw * .4, fr) * np.clip(1.05 - av / np.maximum(f, .05), 0, 1) ** .6; ql = 1 - fr
        mrib = np.exp(-(v * W / 2 / np.maximum(rib * W * (1.15 - u), 1.1 / px)) ** 2); c = rgb(c0) + (rgb(c1) - rgb(c0)) * np.clip(u * .7 + n3 * nz + .15, 0, 1)[..., None]; e = np.clip(d / (W * .5), 0, 1)
        lum = tone * (1 + n1 * .10 + n2 * .06 + (ql - .5) * vein * .30) * (1 + fold * np.tanh(v * 6)) * (1 - rim * (1 - sstep(0, .22, e))); c = c * lum[..., None]; vv = rgb(vc) if vc is not None else np.minimum((rgb(c0) + rgb(c1)) / 2 * 1.45 + .06, 1)
        c = c + (vv - c) * (np.clip(vm * vein + mrib * min(1, vein * 2.2), 0, 1) * tone)[..., None]
        if dry: k = np.clip((u * 1.1 + (1 - e) * .8 + n1 * .5 + n3 * .5 - 1.75 + dry * 1.9) * 2.2, 0, 1); dc = dc or P3('#8d6a35', '#4c3822', '#ffffff'); c = c + (rgb(dc) * (.85 + .25 * n2[..., None]) * tone - c) * k[..., None]
        if hole: k = np.clip((n1 * .7 + n3 * .6 - (1.0 - hole)) * 5, 0, 1); c = c * (1 - .5 * k)[..., None]
        edge = np.clip(1 - (av / np.maximum(f, .02)) ** 2, 0, 1); h = W * s.k * (.10 * edge + .05 * vein * ql * edge - .05 * mrib * (1 if vein else 0)); s.put(w, A, np.clip(c, 0, 1), h, np.clip(gl + n2 * .06, .1, 1))
    def stem(s, pts, r0, r1, c, shade=.35, tone=1.):
        """twig through points"""
        P = np.asarray(pts, float); n = len(P) - 1
        for i in range(n):
            a, b = P[i], P[i + 1]; ra, rb = r0 + (r1 - r0) * i / n, r0 + (r1 - r0) * (i + 1) / n; w = s._win([a[0], b[0]], [a[1], b[1]], ra + .012)
            if w is None: continue
            w, X, Y = w; d = b - a; l = float(d @ d) + 1e-12; t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / l, 0, 1); r = np.maximum(ra + (rb - ra) * t, .75 / (s.R * s.k)); e = np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1]); A = np.clip((r - e) * s.R * s.k + .5, 0, 1)
            if shade: s.c[w] *= (1 - shade * np.clip(1.6 - e / (r * 2 + .004), 0, 1) * (1 - A))[..., None]
            k = np.clip(1 - (e / r) ** 2, 0, 1); s.put(w, A, np.clip(rgb(c) * (tone * (.72 + .36 * np.sqrt(k)) + s.n2[w] * .07)[..., None], 0, 1), np.sqrt(k) * r * s.k * .8, .8)
    def disc(s, x, y, r, c, c2=None, bump=0., shade=.3, gl=.6):
        w = s._win([x], [y], r * 1.4)
        if w is None: return
        w, X, Y = w; e = np.hypot(X - x, Y - y) / r; A = np.clip((1 - e) * r * s.R * s.k + .5, 0, 1); s.c[w] *= (1 - shade * np.clip(1.5 - e, 0, 1) * (1 - A))[..., None]; k = np.clip(1 - e * e, 0, 1); c = rgb(c) + (rgb(c2 if c2 is not None else c) - rgb(c)) * k[..., None]; s.put(w, A, np.clip(c * (.8 + .3 * k + s.n2[w] * bump)[..., None], 0, 1), np.sqrt(k) * r * s.k * .5, gl)
    def done(s, gain=1., grey=.28):
        if C.st == 'H': l = (s.c @ np.array([.3, .59, .11], np.float32))[..., None]; s.c = s.c + (l * np.array([1.03, 1., .92], np.float32) - s.c) * grey; s.r = np.maximum(s.r, .76)       # withered: less colour, no shine
        a = np.clip(s.a, 0, 1); s.c = s.c * np.asarray(P3(gain, 1.28 * (1. + (np.mean(gain) - 1) * 1.05), 1.), np.float32); c = bleed(s.c, a); return s.h, c, s.r, 0, a
def bleed(C_, a):
    """leaf colour carried on under the clear part, so that edges and small mip levels have no halo"""
    lv = [(C_.astype(np.float32), a.astype(np.float32))]
    while lv[-1][1].shape[0] > 4 and lv[-1][1].shape[0] % 2 == 0: c, w = lv[-1]; f = lambda q: (q[::2, ::2] + q[1::2, ::2] + q[::2, 1::2] + q[1::2, 1::2]) / 4; lv.append((f(c), f(w)))
    c, w = lv[-1]; col = c / np.maximum(w, 1e-4)[..., None]; m = c.reshape(-1, 3).sum(0) / max(w.sum(), 1e-4); col = np.where((w < 1e-3)[..., None], m, col)
    for c, w in lv[-2::-1]:
        up = np.repeat(np.repeat(col, 2, 0), 2, 1); up = (up + np.roll(up, 1, 0) + np.roll(up, 1, 1) + np.roll(up, (1, 1), (0, 1))) / 4; k = np.clip(w * 4, 0, 1)[..., None]; col = c / np.maximum(w, 1e-3)[..., None] * k + up * (1 - k)
    return np.clip(col, 0, 1)
def P3(N, H, S): return pick(N=N, H=H, S=S)
def curve2(x, y, ang, L, bend, n=9): a = math.radians(ang); t = np.linspace(0, 1, n); q = bend * L * t * t; return np.stack([x + math.cos(a) * L * t + math.sin(a) * q, y - math.sin(a) * L * t + math.cos(a) * q], 1)
def at(P, t): i = t * (len(P) - 1); k = min(int(i), len(P) - 2); f = i - k; d = P[k + 1] - P[k]; return P[k] + d * f, math.degrees(math.atan2(-d[1], d[0]))
def vary(g, c, v=.10, h=.05): return np.clip(rgb(c) * (1 + (g.random() - .5) * 2 * v) * (1 + (g.random(3) - .5) * 2 * h), 0, 1)
def twiggy(s, name, L, W, sh, pal, twig, side=5, per=5, spread=(38, 78), lead=.80, nv=9, keep=1., tipn=4, old=.06, oldc='#b59a3c', hang=0., reach=.42, sc=1., **kw):
    """branchlet with side twigs. pal: list of (c0, c1); leaves are foreshortened and shaded as if they faced different ways"""
    s.cell(name, sc); g = s.g; main = curve2(.5, .995, 90 + g.uniform(-5, 5), lead, g.uniform(-.10, .10)); T = [(main, .0085, .0035)]; todo = []
    for i in range(side):
        t = .10 + .68 * (i + .5 * g.random()) / max(side, 1); p, a = at(main, t); sg = 1 if i % 2 else -1; b = curve2(p[0], p[1], a + sg * g.uniform(38, 62), reach * (1.12 - .55 * t) * g.uniform(.85, 1.1), sg * g.uniform(-.05, .28)); T.append((b, .0052, .0022))
    for q, r0, r1 in T: s.stem(q, r0, r1, twig)
    for j, (q, r0, r1) in enumerate(T):
        n = per + (3 if j == 0 else 0)
        for k in range(n): t = (.30 if j == 0 else .22) + (.72 if j == 0 else .76) * (k + .6 * g.random()) / n; p, a = at(q, min(t, .99)); todo.append((p, a + (1 if k % 2 else -1) * g.uniform(*spread), .8 + .25 * g.random()))
        for k in range(tipn): p, a = at(q, 1.); todo.append((p, a + (k - (tipn - 1) / 2) * 44 + g.uniform(-12, 12), 1.))
    g.shuffle(todo)
    for i, (p, a, k) in enumerate(todo):
        if g.random() > keep: continue
        z = i / len(todo); fw, fl = g.uniform(.55, 1), g.uniform(.72, 1.06); c0, c1 = pal[int(g.random() ** 1.3 * len(pal))]; o = g.random() < old; c0, c1 = (vary(g, oldc), vary(g, oldc)) if o else (vary(g, c0), vary(g, c1)); tn = (.66 + .42 * z) * g.uniform(.86, 1.12)
        if hang: a = a + hang * math.sin(math.radians(a + 90)) * (1 if math.cos(math.radians(a)) > 0 else -1) * -1
        Lk = L * k * fl; e = curve2(p[0], p[1], a, L * .10, 0, 2)
        s.stem(e, .0022, .0018, twig if not isinstance(twig, str) else c0, .2); s.leaf(e[-1][0], e[-1][1], a, Lk, W * k * fw, sh, c0, c1, bend=g.uniform(-.16, .16), nv=nv, tone=tn, **kw)
# ------------------------------------------------------------------ tree leaves
def dead(): return C.st == 'H'
def calm(c): return c if C.st != 'S' else (c * .30 + blur(c, .06) * .70).astype(np.float32)          # stylish barks: large quiet areas
@mk('leavesA', 1., 1., mask=True)
def leavesA():
    """yang na, rain tree, fig, bodhi"""
    s = Sheet(1100); g = s.g; tw = P3('#6e5a42', '#39322a', '#c9a58a')
    # yang na: ovate leathery blades with straight parallel veins
    twiggy(s, 'yang', *P3((.205, .115), (.20, .10), (.30, .19)), 'ovate', P3([('#41592a', '#66803a'), ('#3a5228', '#5a7638'), ('#47632c', '#6f8a40'), ('#6d7d42', '#8b9852')], [('#4b4427', '#6b5a33'), ('#3c3a22', '#55502c'), ('#5a4426', '#7d5f35')], [('#bcd3c0', '#f2f6dc'), ('#cbe0c6', '#fbfbe6')]), tw, side=P3(6, 5, 5), per=P3(4, 3, 2), tipn=P3(4, 3, 3), nv=P3(15, 13, 5), vein=P3(.36, .3, .16), keep=P3(1, .62, 1), old=P3(0, .3, 0), oldc=P3('#a8984a', '#4a2f1c', '#fff'), dry=P3(.05, .62, 0), sc=P3(.90, .92, .80), dc=P3('#8d6a35', '#46301d', '#fff'), hole=P3(.08, .38, 0), gl=.48)
    # rain tree: twice-feathered leaves
    s.cell('rain', .76); main = curve2(.5, .995, 91, .72, .05); s.stem(main, .0085, .004, tw); LV = []
    for i, (t, a, l) in enumerate(P3([(.20, 158, .50), (.34, 24, .50), (.56, 138, .47), (.72, 44, .45), (.98, 98, .40)], [(.2, 150, .45), (.5, 40, .42), (.72, 128, .36), (.98, 85, .28)], [(.20, 150, .46), (.26, 32, .46), (.62, 128, .42), (.70, 52, .42), (.98, 90, .30)])): p, b = at(main, t); LV.append((p, a + g.uniform(-6, 6), l))
    for p, a, l in LV:
        ra = curve2(p[0], p[1], a, l, g.uniform(-.12, .12) + (.10 if a < 90 else -.10)); s.stem(ra, .0036, .0016, P3('#7d8a45', '#4a4028', '#dfe9cf')); np_ = P3(5, 5, 4); tn = g.uniform(.82, 1.08)
        for i in range(np_):
            t = .20 + .80 * i / (np_ - 1)
            for sg in (-1, 1):
                q, b = at(ra, min(t, .995)); ll = l * (P3(.46, .40, .40) - .10 * abs(t - .55)) * g.uniform(.85, 1.1); pi = curve2(q[0], q[1], b + sg * (66 - 30 * t), ll, sg * .12); s.stem(pi, .0022, .001, P3('#7d8a45', '#4a4028', '#dfe9cf'), .2); nl = P3(9, 7, 5)
                for j in range(nl):
                    u = .10 + .90 * j / (nl - 1)
                    for s2 in (-1, 1):
                        if g.random() > P3(.98, .55, 1): continue
                        e, d = at(pi, min(u, .995)); z = P3(.031, .034, .062) * (.75 + .5 * u); c0, c1 = [(('#46602a', '#6f8c3c'), ('#53702f', '#83a048'), ('#3b5426', '#5d7a34')), (('#4a4326', '#6b5a33'), ('#3a3520', '#544a2a')), (('#c5dcc4', '#f4f8de'), ('#b6d0be', '#e8f1d4'))]['NHS'.index(C.st)][int(g.random() * P3(3, 2, 2))]; s.leaf(e[0], e[1], d + s2 * (58 - 22 * u), z, z * P3(.46, .42, .62), 'elliptic', vary(g, c0), vary(g, c1), nv=4, vein=P3(.16, .1, 0), tone=tn * g.uniform(.84, 1.12), shade=.30, dry=P3(0, .4, 0), gl=.6)
    # fig (banyan): glossy ellipses with a pale rib, in rosettes
    twiggy(s, 'ficus', *P3((.170, .082), (.165, .07), (.27, .165)), 'elliptic', P3([('#33502a', '#4b6d33'), ('#3c5c2e', '#5f803c'), ('#2f4926', '#456231'), ('#7f9a4a', '#a6b65c')], [('#3b3a24', '#55502d'), ('#47391f', '#6a5230'), ('#2c2c1c', '#43402a')], [('#b4cfc0', '#e9f2d8'), ('#c6ddc8', '#f8fae4')]), P3('#857865', '#39322a', '#c9a58a'), side=P3(7, 5, 5), per=P3(5, 3, 2), tipn=P3(5, 4, 4), nv=P3(9, 8, 4), vein=P3(.26, .22, .14), keep=P3(1, .6, 1), old=P3(0, .35, 0), oldc=P3('#b5a248', '#4a2f1c', '#fff'), dry=P3(.02, .6, 0), sc=P3(.92, .92, .82), dc=P3('#8d6a35', '#3f2b1b', '#fff'), hole=P3(.05, .35, 0), gl=P3(.34, .6, .45))
    # bodhi: hearts with a long drip tip on long stalks, hanging
    s.cell('bodhi', P3(1, 1, .86)); main = curve2(.5, .995, 92, .70, .08); s.stem(main, .0085, .0035, P3('#93826a', '#39322a', '#c9a58a')); T = [main]
    for i in range(6): p, a = at(main, .16 + .13 * i); sg = 1 if i % 2 else -1; b = curve2(p[0], p[1], a + sg * g.uniform(40, 60), .34 - .025 * i, sg * .12); s.stem(b, .005, .002, P3('#93826a', '#39322a', '#c9a58a')); T.append(b)
    todo = [(j, k) for j in range(len(T)) for k in range(P3(7 if j == 0 else 5, 3, 4 if j == 0 else 3))]; g.shuffle(todo)
    for i, (j, k) in enumerate(todo):
        q = T[j]; n = 7 if j == 0 else 5; p, a = at(q, min(.99, .25 + .75 * (k + .5) / n)); sg = 1 if (k + j) % 2 else -1; a = a + sg * g.uniform(50, 105) if k < n - 1 else a + g.uniform(-25, 25); L = P3(.215, .20, .30) * g.uniform(.72, 1.05); pe = curve2(p[0], p[1], a, L * .42, sg * .25); c0, c1 = P3([('#3f5f2c', '#6b8b3c'), ('#4b6e31', '#7f9c46'), ('#6f8c42', '#95a452'), ('#37522a', '#547534')], [('#4a4326', '#6b5a33'), ('#5a3d22', '#7d5a35')], [('#bcd6c2', '#f2f8dc'), ('#cbe2ca', '#fdfde8')])[int(g.random() ** 1.4 * P3(4, 2, 2))]
        s.stem(pe, .0024, .0018, P3('#a3a45c', '#4a4028', '#e9efd4'), .2); _, b = at(pe, 1.); s.leaf(pe[-1][0], pe[-1][1], b, L, L * .80 * g.uniform(.6, 1), 'heart', vary(g, c0), vary(g, c1), bend=g.uniform(-.14, .14), nv=P3(8, 7, 4), slope=.75, vein=P3(.42, .34, .18), tone=(.72 + .36 * i / len(todo)) * g.uniform(.88, 1.1), dry=P3(.04, .6, 0), dc=P3('#8d6a35', '#46301d', '#fff'), hole=P3(.05, .4, 0), gl=.42, wav=P3(.02, .06, 0))
    return s.done((1.44, 1.42, 1.26))
@mk('leavesB', 1., 1., mask=True)
def leavesB():
    """teak, khasi pine, golden shower, small glossy leaves (tea, hedges, bougainvillea)"""
    s = Sheet(1200); g = s.g
    twiggy(s, 'teak', *P3((.31, .20), (.30, .17), (.38, .27)), 'elliptic', P3([('#4c6a2f', '#76904a'), ('#425e2b', '#668240'), ('#5c7536', '#88994e'), ('#7d8246', '#a39a58')], [('#5a4a2a', '#7d6236'), ('#4a3a22', '#664a2a')], [('#c0d6be', '#f4f7da'), ('#cde0c4', '#fcfbe4')]), P3('#8b7a58', '#3f362b', '#c9a58a'), side=P3(4, 4, 3), per=P3(2, 2, 1), tipn=P3(3, 2, 3), nv=P3(9, 8, 5), slope=.62, vein=P3(.44, .36, .18), spread=(48, 82), keep=P3(1, .7, 1), old=P3(0, .4, 0), oldc=P3('#a8874a', '#54361f', '#fff'), dry=P3(.10, .7, 0), sc=.80, dc=P3('#94683a', '#4c321e', '#fff'), hole=P3(.16, .45, 0), wav=P3(.035, .07, .0), gl=.68, reach=.36)
    # pine: needles in threes, long and slightly drooping, from the twig ends
    s.cell('pine'); br = P3('#7d5a3c', '#3a2f26', '#a8707a'); main = curve2(.5, .995, 90, .60, .04); s.stem(main, .012, .007, br); T = [(main, .5)]
    for i in range(P3(5, 4, 4)): p, a = at(main, .22 + .16 * i); sg = 1 if i % 2 else -1; b = curve2(p[0], p[1], a + sg * g.uniform(34, 52), .30 - .03 * i, sg * -.18); s.stem(b, .008, .005, br); T.append((b, .30))
    J = []
    for q, t0 in T:
        for k in range(P3(74, 26, 24)): t = t0 + (1 - t0) * g.random() ** .7; p, a = at(q, min(t, .995)); sp = (1.15 - .75 * (t - t0) / (1 - t0)) * 62; J.append((p, a + g.uniform(-sp, sp), g.uniform(.20, .31) * P3(1, .9, .95)))
    g.shuffle(J)
    for i, (p, a, L) in enumerate(J): z = i / len(J); c = P3(('#42663a', '#749a50', '#a2b262'), ('#3a3522', '#5d4b2b', '#6b4d2a'), ('#a8cdc0', '#d6ecd4', '#f6fbe2'))[min(2, int(g.random() * 2 + z * .9))]; s.leaf(p[0], p[1], a, L, P3(.0072, .0066, .020), 'needle', vary(g, c), vary(g, c, .05), bend=(.24 if math.cos(math.radians(a)) > 0 else -.24) * g.random(), nv=2, vein=.0, fold=.16, tone=.62 + .50 * z, shade=.22, gl=.5, rim=0)
    # golden shower: few large paired leaflets
    s.cell('cassia', .82); tw = P3('#8a7a56', '#3f362b', '#c9a58a'); main = curve2(.5, .995, 88, .62, -.06); s.stem(main, .009, .004, tw); LV = []
    for i, (t, a, l) in enumerate(((.12, 150, .46), (.20, 32, .46), (.45, 134, .45), (.55, 50, .44), (.98, 104, .36), (.98, 66, .34))):
        if C.st == 'H' and i in (0, 3): continue
        p, b = at(main, t); q = curve2(p[0], p[1], a, l, .16 if a < 90 else -.16); s.stem(q, .004, .002, P3('#93a052', '#4a4028', '#dfe9cf')); LV.append(q)
    for q in LV:
        n = P3(5, 5, 3)
        for k in range(n):
            for sg in (-1, 1):
                if g.random() > P3(1, .7, 1): continue
                t = .22 + .78 * k / (n - 1); p, b = at(q, min(t, .995)); c0, c1 = P3([('#4f7431', '#7c9c48'), ('#5d8237', '#93ad55'), ('#456a2e', '#6c8c40')], [('#5a4a2a', '#7d6236'), ('#4d4526', '#6d5e34')], [('#c4dcc2', '#f4f8da'), ('#d4e6c8', '#fdfce4')])[int(g.random() * P3(3, 2, 2))]; L = P3(.155, .15, .21) * g.uniform(.85, 1.1); s.leaf(p[0], p[1], b + sg * (64 - 30 * t), L, L * .52 * g.uniform(.65, 1), 'ovate', vary(g, c0), vary(g, c1), bend=sg * .10, nv=P3(12, 10, 4), vein=P3(.24, .22, .12), tone=g.uniform(.76, 1.1), dry=P3(.04, .55, 0), hole=P3(.03, .35, 0), gl=.5)
    twiggy(s, 'small', *P3((.115, .056), (.11, .05), (.20, .125)), 'elliptic', P3([('#3a5a2a', '#587a35'), ('#446630', '#6e8f40'), ('#325024', '#4a6a2f'), ('#86a24a', '#b3c266')], [('#3f3a22', '#5d5230'), ('#4b3a22', '#6a4e2c')], [('#b8d3c0', '#eef5da'), ('#cde3c9', '#fcfde6')]), P3('#6e5a42', '#39322a', '#c9a58a'), side=P3(8, 7, 6), per=P3(7, 5, 3), tipn=P3(5, 3, 4), nv=6, vein=P3(.24, .18, .10), keep=P3(1, .5, 1), old=P3(0, .3, 0), oldc=P3('#b5a248', '#4a2f1c', '#fff'), dry=P3(.02, .5, 0), sc=P3(.95, .95, .80), hole=P3(.04, .3, 0), gl=P3(.40, .6, .5), reach=.46, lead=.86)
    return s.done((1.44, 1.42, 1.26))
def feather(s, name, n, sub, c0, c1, rach, tw=(46, 78), lw=.24, bend=.03, keep=1., tone=1., L=.96, wmax=.46, full=.32):
    """fern frond: rachis with n pairs of pinnae; sub>0: each pinna carries leaflets"""
    s.cell(name); g = s.g; H = s.H; ra = curve2(.5, H * .998, 90, H * L, bend, 24); J = []
    for i in range(n):
        t = .10 + .90 * (i / (n - 1)) ** .92; w = wmax * (sstep(0, full, t - .04) * .85 + .15) * (1 - sstep(.45, 1.02, t) ** 1.15 * .97)
        for sg in (-1, 1):
            if g.random() < keep: J.append((t, sg, w * g.uniform(.92, 1.06)))
    for t, sg, w in J:
        p, a = at(ra, min(t, .998)); ang = a + sg * (tw[1] - (tw[1] - tw[0]) * t) + g.uniform(-3, 3); z = g.uniform(.80, 1.12) * tone
        if not sub: s.leaf(p[0], p[1], ang, w, max(w * lw, .016) * g.uniform(.9, 1.1), 'lance', vary(g, c0), vary(g, c1), bend=sg * -.12, nv=9, vein=P3(.22, .16, .0), tone=z, shade=.35, dry=P3(.02, .5, 0), gl=.6); continue
        q = curve2(p[0], p[1], ang, w, sg * -.10); s.stem(q, .0032, .0012, rach, .2); m = max(3, int(sub * w / wmax) + 2)
        for k in range(m):
            u = (k + .35) / m; e, b = at(q, min(u, .995)); l = max(w * .20 * (1.08 - u) + .010, .012)
            for s2 in (-1, 1): s.leaf(e[0], e[1], b + s2 * 64, l, l * P3(.42, .36, .62), 'lance', vary(g, c0, .06), vary(g, c1, .06), nv=4, vein=0, tone=z * g.uniform(.9, 1.08), shade=.22, dry=P3(0, .5, 0), gl=.6, rim=.05)
    s.stem(ra, P3(.013, .011, .018), .003, rach)
def ear(s):
    """rice panicle: branchlets pressed to the stalk, two rows of grains with short awns; the foot is below"""
    s.cell('ear', .94); g = s.g; H = s.H; st_ = P3('#a9a04a', '#5d4d2e', '#efe6b8'); ra = curve2(.5, H * .998, 90, H * .97, .05); s.stem(ra, .016, .006, st_); J = []
    for i in range(P3(11, 8, 6)):
        t = .10 + .84 * i / P3(10, 7, 5); sg = 1 if i % 2 else -1; p, a = at(ra, t); l = H * .30 * (1 - .45 * t); q = curve2(p[0], p[1], a + sg * 24, l, -sg * .16); s.stem(q, .009, .004, st_); n = P3(8, 6, 3)
        for k in range(n): e, b = at(q, .12 + .88 * k / (n - 1)); J.append((e, b + (1 if k % 2 else -1) * 17))
    J += [(at(ra, .75 + .245 * k / 5)[0], 90 + (1 if k % 2 else -1) * 15) for k in range(6)]; g.shuffle(J)
    for i, (e, b) in enumerate(J): c0, c1 = P3([('#a8782c', '#dcb55c'), ('#b98a35', '#e8c873'), ('#8f8a3a', '#c4bd62')], [('#4a3823', '#7b6240'), ('#3a2c1d', '#5f4a30')], [('#f0b84c', '#ffe08a'), ('#f6c860', '#fff0a8')])[int(g.random() * P3(3, 2, 2))]; s.leaf(e[0], e[1], b, P3(.17, .16, .27), P3(.070, .060, .125), 'elliptic', vary(g, c0), vary(g, c1), nv=2, par=True, vein=.22, fold=.10, tone=.76 + .36 * i / len(J), gl=.55)
@mk('leavesC', 1., 1., mask=True)
def leavesC():
    """bamboo, creeper, ferns, grass, rice, weeds"""
    s = Sheet(1300); g = s.g; s.cell('bamboo', .90); tw = P3('#9aa04e', '#6a5c3a', '#e0d8a8'); main = curve2(.5, .995, 91, .84, .10); s.stem(main, .0062, .0025, tw); T = [(main, 6)]
    for i in range(9): p, a = at(main, .08 + .10 * i); sg = 1 if i % 2 else -1; b = curve2(p[0], p[1], a + sg * g.uniform(34, 58), (.42 - .022 * i) * g.uniform(.85, 1.1), sg * .22); s.stem(b, .0034, .0015, tw); T.append((b, 4))
    J = []
    for q, n in T:
        for k in range(n):
            t = .25 + .75 * (k + .5) / n
            for m in range(P3(4, 2, 2)): p, a = at(q, min(t, .995)); J.append((p, a + g.uniform(-58, 58), g.uniform(.13, .24)))
    g.shuffle(J)
    for i, (p, a, L) in enumerate(J):
        c0, c1 = P3([('#577a30', '#86a449'), ('#4a6a2b', '#6f8f3e'), ('#6f8a40', '#9ca652'), ('#94874a', '#b8a562')], [('#5f5230', '#8a7444'), ('#4b4028', '#6b5a38')], [('#c6dfc4', '#f8fadc'), ('#d8eacb', '#ffffe8')])[int(g.random() ** 1.5 * P3(4, 2, 2))]; s.leaf(p[0], p[1], a, L * P3(1, 1, 1.15), P3(.024, .020, .050) * g.uniform(.7, 1.1), 'lance', vary(g, c0), vary(g, c1), bend=(.22 if math.cos(math.radians(a)) > 0 else -.22) * g.random(), nv=3, par=True, vein=P3(.12, .1, .0), tone=(.70 + .40 * i / len(J)) * g.uniform(.9, 1.1), shade=.32, dry=P3(.10, .55, 0), gl=.6)
    # creeper: overlapping leaves hanging down like tiles
    s.cell('ivy'); g2 = [(g.uniform(.10, .90), g.uniform(.06, .80)) for _ in range(P3(92, 44, 30))]; st_ = [curve2(x0, .99, 90 + g.uniform(-14, 14), .90, g.uniform(-.15, .15), 14) for x0 in (.22, .42, .6, .8)]
    for q in st_: s.stem(q, .006, .003, P3('#6b5136', '#33291f', '#b98a80'))
    g2.sort(key=lambda q: -q[1] + g.random() * .25)
    for i, (x, y) in enumerate(g2):
        c0, c1 = P3([('#36552a', '#5a7c38'), ('#43662f', '#6f9144'), ('#2e4824', '#456630'), ('#6d7036', '#99904a')], [('#4d4430', '#6b6045'), ('#4e382b', '#6a5140')], [('#b8d3c0', '#eef5da'), ('#cde3c9', '#fcfde6')])[int(g.random() ** 1.6 * P3(4, 2, 2))]; a = 270 + g.uniform(-42, 42); L = P3(.125, .12, .24) * g.uniform(.6, 1.1); tn = (.66 + .42 * i / len(g2)) * g.uniform(.88, 1.1); kw = dict(nv=5, slope=.7, vein=P3(.36, .3, .15), dry=P3(.02, .5, 0), hole=P3(.03, .3, 0), gl=.45)
        for da, k in ((58, .62), (-58, .62)): s.leaf(x, y, a + da, L * k, L * .46, 'ovate', vary(g, c0, 0, .01), c1, tone=tn * .97, **kw)
        s.leaf(x, y, a, L, L * .74, 'ovate', c0, c1, tone=tn, **kw)
    feather(s, 'fern', P3(30, 26, 13), 0, *P3(('#4a7030', '#7fa04a'), ('#4a3f25', '#6e5632'), ('#c0dcc4', '#f6fadc')), P3('#7a7440', '#3a2f20', '#e2dcae'), lw=P3(.15, .13, .32), keep=P3(1, .8, 1), full=.18)
    feather(s, 'tfern', P3(26, 22, 11), P3(15, 13, 7), *P3(('#41672c', '#719442'), ('#4a3f25', '#6e5632'), ('#c0dcc4', '#f6fadc')), P3('#6e5a34', '#33291c', '#e2c8a0'), keep=P3(1, .7, 1), bend=.02)
    def blades(name, n, w, H, pal, lean, wid=1., curl=.45, tops=0):
        s.cell(name, .92); g = s.g; q = [(g.normal(0, w), g.random()) for _ in range(n)]; q.sort(key=lambda a: -a[1])
        for x, z in q: a = 90 - x / max(w, 1e-3) * lean * .5 + g.uniform(-lean, lean) * .35; h = s.H * H * g.uniform(.55, 1.) * (1 - .25 * abs(a - 90) / 60); c0, c1 = pal[int(g.random() ** 1.4 * len(pal))]; s.leaf(np.clip(.5 + x, .06, .94), s.H * .998, a, h, wid * g.uniform(.7, 1.15), 'linear', vary(g, c0), vary(g, c1), bend=(1 if a < 90 else -1) * g.random() * curl, nv=2, par=True, vein=.10, fold=.12, tone=1.05 - .4 * z, shade=.3, dry=P3(.10, .5, 0), dc=P3('#b09a5a', '#6a5434', '#fff'), gl=.65)
    blades('grass', P3(150, 95, 42), .17, .98, P3([('#4a6428', '#7d9444'), ('#5b7430', '#93a552'), ('#405a26', '#64803a'), ('#a39452', '#c7b677')], [('#57492c', '#8a7448'), ('#40381f', '#665734')], [('#aed0b8', '#f0f8d4'), ('#c4dfc0', '#ffffe4')]), 46, P3(.0095, .008, .024))
    blades('rice', P3(80, 60, 26), .10, .95, P3([('#5d8a2c', '#92b84a'), ('#6d9a34', '#a9c658'), ('#4e7a28', '#7ea43e')], [('#5f5230', '#8f7a4a'), ('#4b4028', '#75623c')], [('#c2dfb4', '#fbfed0'), ('#d6eabc', '#ffffe0')]), 15, P3(.034, .028, .092), .16)
    ear(s)
    s.cell('weed')
    for i in range(P3(34, 20, 14)): a = g.uniform(8, 172); L = g.uniform(.18, .46); c0, c1 = P3([('#46642c', '#76924a'), ('#577434', '#8ba352')], [('#4d4126', '#6b5a33')], [('#b8d3c0', '#eef5da')])[int(g.random() * P3(2, 1, 1))]; q = curve2(.5 + g.uniform(-.06, .06), .99, a, L, .1 if a < 90 else -.1); s.stem(q, .006, .004, c0); s.leaf(q[-1][0], q[-1][1], a + g.uniform(-25, 25), .20, .105, 'obov', vary(g, c0), vary(g, c1), nv=6, tone=.72 + .4 * i / 34, dry=P3(.05, .5, 0))
    return s.done((1.32, 1.30, 1.16))
# ------------------------------------------------------------------ single leaves for modelled plants
@mk('foliage', 1., 1., mask=True)
def foliage():
    """whole leaves, one per cell: banana, palm strap, frangipani, canna, heart, lotus pad, cabbage ..."""
    s = Sheet(1400); g = s.g; s.cell('banana'); H = s.H; c0, c1 = P3(('#4f7d2c', '#86ad45'), ('#4a3c22', '#6e5630'), ('#bfdcb8', '#f4f9d2')); s.leaf(.5, H * .995, 90, H * .985, .92, 'wide', c0, c1, nv=P3(58, 50, 12), slope=.10, vein=P3(.30, .28, .16), vc=P3('#b9cf7c', '#7c6a44', '#ffffff'), rib=.035, fold=.05, shade=0, dry=P3(.06, .85, 0), dc=P3('#9a7a3a', '#5b4226', '#fff'), gl=.42)
    U, W = uv(); q = np.zeros_like(s.a, bool)                                 # tears along the side veins
    for i in range(P3(15, 46, 4)): y = g.uniform(.10, .93) * H; sg = g.choice([-1, 1]); dep = g.uniform(.10, .45) if C.st != 'H' else g.uniform(.0, .3); xx = (U - s.o[0]) / s.k - .5; yy = W * 4 - y + sg * xx * -.0 + np.abs(xx) * .10 + s.n3 * .02; wd = P3(.007, .020, .012) * np.clip((np.abs(xx) - dep) / .4, 0, 1) * 1.6; q |= (np.abs(yy) < wd) & (xx * sg > dep) & (U < .25)
    s.a = np.where(q, 0, s.a); s.c = np.where(q[..., None], 0, s.c)
    for nm, pal in (('strap', P3(('#456b2a', '#7d9c42', '#c3c878'), ('#5b4d2c', '#77623a', '#94804f'), ('#c2dcb8', '#f6fad4', '#ffffff'))), ('strapdry', P3(('#7a5c34', '#a88752', '#c9ac74'), ('#2f261a', '#4a3b26', '#6b573a'), ('#e8b890', '#ffe0b0', '#fff3d6')))):
        _, x, y, w, h = CELL[nm]; j = np.s_[:, int(x * s.R):int(round((x + w) * s.R))]; v = (U[j] - x) / w * 2 - 1; f = fft_noise(1410 if nm == 'strap' else 1411, 30, 600, .5, (1, 40))[j]; n = s.n3[j]; c = rgb(pal[0]) + (rgb(pal[1]) - rgb(pal[0])) * np.clip(.5 + f * P3(.35, .4, .08) + n * .25, 0, 1)[..., None]; c = c * (1 + .07 * np.tanh(v * 8))[..., None]; k = np.exp(-(v / .10) ** 2); c = c + (rgb(pal[2]) - c) * (k * .75)[..., None]; s.c[j] = np.clip(c, 0, 1); s.a[j] = 1; s.h[j] = (.004 * (1 - v * v) + f * .0004 + k * .0008) * w * 8; s.r[j] = P3(.5, .85, .5) + f * .04
    one = lambda nm, L, W, sh, c, **k: (s.cell(nm), s.leaf(.5, s.H * .995, 90, s.H * L, W, sh, *c, shade=0, **k))
    one('frangi', .98, .72, 'obov', P3(('#47692f', '#75914a'), ('#5a4526', '#7d6036'), ('#bcd8c0', '#f2f8d8')), nv=P3(20, 18, 7), slope=.25, vein=P3(.40, .3, .16), vc=P3('#a8ba74', None, '#fff'), dry=P3(.05, .7, 0), hole=P3(0, .3, 0), gl=.42)
    one('canna', .98, .86, 'ovate', P3(('#3d6a30', '#6c9444'), ('#4d3f24', '#6e5630'), ('#b4d6bc', '#eef7d4')), nv=P3(26, 24, 8), slope=.32, vein=P3(.30, .3, .14), dry=P3(.05, .8, 0), hole=P3(0, .3, 0), gl=.42)
    one('heart', .985, .80, 'heart', P3(('#44682e', '#7a9b45'), ('#5a4526', '#80613a'), ('#bcd8c0', '#f4f9da')), nv=P3(9, 8, 5), slope=.72, vein=P3(.46, .4, .2), vc=P3('#c3c983', '#8c7850', '#fff'), dry=P3(.05, .6, 0), hole=P3(0, .4, 0), wav=.02, gl=.40)
    one('teak1', .98, .92, 'elliptic', P3(('#4c6a2f', '#7a934c'), ('#5a4526', '#7d6036'), ('#c0d8be', '#f4f8da')), nv=P3(10, 9, 6), slope=.6, vein=P3(.46, .4, .2), dry=P3(.16, .7, 0), hole=P3(.12, .4, 0), wav=.03, gl=.7)
    one('ficus1', .98, .78, 'elliptic', P3(('#33502a', '#54763a'), ('#4a3f24', '#665330'), ('#b4d0c0', '#ecf4d8')), nv=P3(9, 9, 5), vein=P3(.30, .3, .15), dry=P3(.03, .6, 0), gl=.32)
    one('gen1', .98, .62, 'ovate', P3(('#46682d', '#789646'), ('#54432a', '#735a34'), ('#bcd8c0', '#f2f8d8')), nv=P3(9, 8, 5), vein=P3(.32, .3, .15), dry=P3(.05, .6, 0), gl=.45)
    one('petal', .98, .86, 'petal', P3(('#f4e6d4', '#e58fae'), ('#8d7a68', '#7d4a4e'), ('#fff2e0', '#ff7f9c')), nv=9, par=True, vein=P3(.10, .16, 0), vc=P3('#f6c6d2', '#5a3436', '#fff'), dry=P3(0, .5, 0), gl=.5, rim=.02)
    # round leaves, drawn from polar coordinates
    def polar(nm): _, x, y, w, h = CELL[nm]; j = np.s_[int(y * s.R):int(round((y + h) * s.R)), int(x * s.R):int(round((x + w) * s.R))]; X, Y = ((U[j] - x) / w * 2 - 1), ((W[j] - y) / h * 2 - 1); return j, X, Y, np.hypot(X, Y), np.arctan2(X, -Y), s.R * w / 2
    j, X, Y, r, th, px = polar('pad'); n = P3(22, 20, 12); c0, c1 = P3(('#3f6f3a', '#83a95e'), ('#3a3a26', '#6b5c38'), ('#a6d6c4', '#eefada')); rim_ = .955 + .018 * np.sin(th * 7) + s.n3[j] * P3(.012, .05, .006); fr = np.abs((th / (2 * np.pi) * n) % 1 - .5) * 2; bw = np.clip(r * 2.2 - .5, 0, 1); ve = sstep(1 - .10 / np.maximum(r, .12), 1, fr) * (1 - r * .75) + sstep(.86, 1, np.abs(((th / (2 * np.pi) * n * 2 + .5) % 1) - .5) * 2) * bw * .35; A = np.clip((rim_ - r) * px + .5, 0, 1); notch = np.abs(np.arctan2(X, Y)) < .05 * np.clip(r * 1.4 - .1, 0, 1); A = A * (1 - notch); q = np.clip(s.n1[j] * .7 + s.n3[j] * .6 - P3(1.15, .45, 9), 0, 1) * 4; c = rgb(c0) + (rgb(c1) - rgb(c0)) * np.clip(.55 - r * .35 + s.n3[j] * .3, 0, 1)[..., None]; c = c * (1 + s.n2[j] * .05)[..., None]; c = c + (rgb(P3('#b9d08a', '#8d7a50', '#ffffff')) - c) * np.clip(ve * .6, 0, 1)[..., None]; c = c + (rgb(P3('#8a6d3a', '#2c2116', '#fff')) - c) * np.clip(q + sstep(.90, .97, r) * P3(.6, .9, 0), 0, 1)[..., None]; s.c[j] = np.clip(c, 0, 1) * A[..., None]; s.a[j] = A; s.h[j] = .004 * ve + .012 * (1 - r) ** 2; s.r[j] = P3(.46, .8, .45)
    j, X, Y, r, th, px = polar('round'); f = .93 * (1 - .06 * np.cos(th * 2)) + s.n3[j] * .02; A = np.clip((f - r) * px + .5, 0, 1); c0, c1 = P3(('#3f7030', '#7ba648'), ('#45391f', '#6b552f'), ('#acd8ba', '#f0fad2')); v = np.arctan2(X, 1.15 - Y); ve = np.abs(np.sin(v * 26)); c = rgb(c0) + (rgb(c1) - rgb(c0)) * np.clip(.6 - Y * .25 + s.n3[j] * .3, 0, 1)[..., None]; c = c * (.93 + .1 * ve + s.n2[j] * .05)[..., None] * (1 - .25 * sstep(.75, 1, r / f))[..., None]; s.c[j] = np.clip(c, 0, 1) * A[..., None]; s.a[j] = A; s.h[j] = .0012 * ve + .01 * np.clip(1 - r, 0, 1); s.r[j] = P3(.34, .7, .4)
    def brassica(nm, c0, c1, vc, frill, nr, cut):
        j, X, Y, r, th, px = polar(nm); a = np.arctan2(X, 1.0 - Y * 1.0); R2 = np.hypot(X, 1.0 - Y); rim = 1.62 * (1 - .46 * (a / 1.2) ** 2) * (1 + frill * np.sin(a * 34 + s.n3[j] * 5) * .5 + frill * np.sin(a * 13 + 1.7) * .7 + s.n1[j] * frill * .5); A = np.clip((rim - R2) * px + .5, 0, 1) * (np.abs(a) < 1.25) * (np.abs(X) < .985) * (Y > -.985) * (R2 > .02); ph = a * nr / 1.2; wv = s.n3[j] * .5; fr = np.abs(((ph + wv * R2) % 1) - .5) * 2; ve = sstep(1 - .12 / np.maximum(R2, .2), 1., fr) * np.clip(1.15 - R2 / rim, 0, 1); b2 = np.abs(((R2 * 6 - np.abs(((ph + wv * R2) % 1) - .5) * 2.2 + s.n1[j] * .2) % 1) - .5) * 2; ve2 = sstep(.86, 1, b2) * .45; mr = np.exp(-(X / (.07 * np.clip(1.2 - R2 / 1.8, .1, 2))) ** 2) * np.clip(1.4 - R2 / rim * 1.1, 0, 1); c = rgb(c0) + (rgb(c1) - rgb(c0)) * np.clip(R2 / rim * .9 + s.n3[j] * .25, 0, 1)[..., None]; pu = np.clip((1 - ve) * (1 - ve2) , 0, 1); c = c * (.90 + .16 * pu + s.n2[j] * .04)[..., None]; c = c + (rgb(vc) - c) * np.clip(ve * .55 + ve2 * .35 + mr * .9, 0, 1)[..., None]
        if C.st == 'H': k = np.clip((R2 / rim * 1.4 + s.n1[j] * .6 - .9) * 2, 0, 1); c = c + (rgb('#4a3520') - c) * k[..., None]; A = A * (s.n1[j] + s.n3[j] < .75)
        s.c[j] = np.clip(c, 0, 1) * A[..., None]; s.a[j] = A; s.h[j] = .010 * pu * .5 + .006 * mr; s.r[j] = P3(.5, .8, .5)
    brassica('cabbage', *P3(('#b9cf9c', '#5f8f63', '#dbe8c4'), ('#7d7a55', '#4b4a30', '#9a9068'), ('#e9f7d4', '#9ad9bc', '#ffffff')), P3(.05, .07, .06), 5, 0)
    brassica('lettuce', *P3(('#d8e6a4', '#7fb23f', '#eef4cc'), ('#7d7a4a', '#5a4a28', '#9a8c5c'), ('#fbffd6', '#c2ee9a', '#ffffff')), P3(.13, .15, .12), 4, 0)
    s.cell('straw'); c = P3(('#3f6a2d', '#6b9440'), ('#4a3f24', '#665330'), ('#b0d6bc', '#ecf6d2'))
    for a in (178, 2, 90): s.leaf(.5, .62, a, .47 if a != 90 else .56, .46, 'wide', *c, nv=P3(9, 8, 5), slope=.55, vein=P3(.42, .3, .16), wav=.055, shade=.3, dry=P3(.03, .6, 0), gl=.5)
    s.stem([(.5, .995), (.5, .62)], .016, .013, P3('#8d9a52', '#4a4028', '#e9efd4'))
    return s.done((1.18, 1.16, 1.10))
# ------------------------------------------------------------------ flowers
def blossom(s, x, y, r, n, c0, c1, sh='petal', wid=.95, rot=0., eye=None, eyer=.16, sq=1., tone=1., stam=0, stc='#ffe9b0', rows=1, vein=.12, off=.06):
    """flower seen from above; sq < 1 = tilted away"""
    g = s.g
    for q in range(rows):
        for k in range(n):
            a = rot + 360 * (k + .5 * (q % 2)) / n + g.uniform(-5, 5); rr = r * (1 - .28 * q); ra = math.radians(a); f = math.hypot(math.cos(ra), math.sin(ra) * sq); aa = math.degrees(math.atan2(math.sin(ra) * sq, math.cos(ra))); s.leaf(x + math.cos(ra) * r * off, y - math.sin(ra) * r * off * sq, aa, rr * f, rr * wid * (.6 + .4 * sq if f > .8 else 1) * 2 * math.sin(math.pi / max(n, 3)) * 1.05, sh, vary(g, c0, .04, .02), vary(g, c1, .05, .02), nv=3, par=True, vein=vein, nz=.10, fold=.05, tone=tone * g.uniform(.90, 1.06), shade=.28, gl=.65, rim=.04, dry=P3(0, .35, 0), dc='#4a2f1f')
    for k in range(stam): a = g.uniform(0, 360); q = curve2(x, y, a, r * g.uniform(.25, .45), 0, 2); s.stem(q, r * .012 + .0006, r * .010 + .0005, stc, 0); s.disc(q[-1][0], q[-1][1], r * .035 + .001, stc, shade=0)
    if eye is not None: s.disc(x, y, r * eyer, eye[0], eye[1], .1)
@mk('flowers', 1., 1., mask=True)
def flowers():
    s = Sheet(1500); g = s.g; grn = P3(('#5d7f3a', '#8fae55'), ('#4a4028', '#6b5a38'), ('#a6d6b8', '#eaf7cc'))
    # wild himalayan cherry: clusters of five-petalled pink flowers along a bare twig
    for nm, n in (('cherryA', P3(26, 13, 9)), ('cherryB', P3(20, 9, 7))):
        s.cell(nm); main = curve2(.5, .995, 90, .80, g.uniform(-.1, .1)); s.stem(main, .016, .007, P3('#5a4038', '#2c2320', '#8d5a70')); pts = []
        for i in range(n): p, a = at(main, .12 + .88 * (i + .5) / n); sg = 1 if i % 2 else -1; d = g.uniform(.10, .36) * (1 - .25 * i / n); b = a + sg * g.uniform(25, 105); q = curve2(p[0], p[1], b, d, sg * .2); s.stem(q, .006, .004, P3('#8a5a48', '#3a2c26', '#d88a98')); pts.append(q[-1])
        for k, p in enumerate(pts): c0, c1 = P3([('#e67ba2', '#fccbda'), ('#dc6a96', '#f8b8cd'), ('#ee98b6', '#fee3ea')], [('#4e2f33', '#7d5a58'), ('#5c3a3c', '#8d6e68')], [('#ff6f96', '#ffc2cc'), ('#ff86a4', '#ffd8d4')])[int(g.random() * P3(3, 2, 2))]; blossom(s, np.clip(p[0], .12, .88), np.clip(p[1], .12, .97), P3(.105, .10, .165) * g.uniform(.8, 1.1), 5, c0, c1, 'petal', .84, g.uniform(0, 72), sq=g.uniform(.45, 1), tone=.78 + .28 * k / n, stam=P3(9, 5, 0), stc=P3('#ffe2a8', '#6e5a40', '#fff0b0'), eye=('#a83560', '#c94f7c') if C.st != 'H' else ('#2c1a1c', '#3a2426'), eyer=.10)
        for k in range(P3(5, 0, 2)): p, a = at(main, g.uniform(.3, 1)); s.leaf(p[0], p[1], a + g.uniform(-70, 70), .20, .06, 'lance', '#7d6a35', '#a88a48', nv=8, tone=.95)
    # flame tree: scarlet, one petal white and red
    s.cell('flame'); main = curve2(.5, .995, 90, .55, .0); s.stem(main, .014, .008, grn[0])
    for k in range(P3(20, 9, 9)):
        a = g.uniform(0, 360); d = .40 * math.sqrt(g.random()); x, y = .5 + d * math.cos(math.radians(a)), .47 - d * .95 * math.sin(math.radians(a)); r = P3(.125, .11, .17) * g.uniform(.8, 1.1); c0, c1 = P3([('#b3230f', '#e8481c'), ('#c42c10', '#f2642a')], [('#33150f', '#5a2417'), ('#41201a', '#6b3a28')], [('#ff4a33', '#ff8a5c'), ('#ff3b3f', '#ff6f5c')])[k % 2]; rot = g.uniform(0, 72); blossom(s, x, y, r, 5, c0, c1, 'obov', .72, rot, None, sq=g.uniform(.55, 1), tone=.76 + .3 * k / 20, stam=P3(6, 3, 0), stc=P3('#e8481c', '#4a2417', '#ffd0a0')); s.leaf(x, y, rot + 36, r * .85, r * .42, 'obov', P3('#f6e2c0', '#6b5a48', '#fff0d8'), P3('#f0a48a', '#5a4038', '#ffc8b0'), nv=3, par=True, vein=.2, vc='#c42c10', tone=.95)
    # bougainvillea: papery bracts in threes with a small cream flower
    s.cell('bougain'); main = curve2(.5, .995, 90, .70, .05); s.stem(main, .012, .006, P3('#6e5a42', '#33291f', '#a8707a'))
    for k in range(P3(9, 7, 4)): p, a = at(main, g.random()); s.leaf(p[0], p[1], a + g.uniform(-95, 95), .24, .13, 'ovate', *grn, nv=6, tone=.8, dry=P3(0, .5, 0))
    for k in range(P3(24, 11, 9)): d = .37 * math.sqrt(g.random()); a = g.uniform(0, 6.28); x, y = .5 + d * math.cos(a), .46 - d * 1.05 * math.sin(a); c0, c1 = P3([('#b81f6c', '#e0479a'), ('#a51a62', '#d23a8c')], [('#3f1f30', '#6b3a50'), ('#54343a', '#7d5a58')], [('#ff4f93', '#ff8fc0'), ('#ff5f7c', '#ff9fb0')])[k % 2]; r = P3(.115, .105, .18) * g.uniform(.8, 1.15); blossom(s, x, y, r, 3, c0, c1, 'ovate', .52, g.uniform(0, 120), None, sq=g.uniform(.6, 1), tone=.74 + .34 * k / 24, vein=.22, off=.02); s.disc(x, y, r * .17, P3('#f4e9c4', '#6b5a48', '#fff6d0'), shade=.2)
    # golden shower: hanging raceme (drawn upwards, the card hangs down)
    for nm, n in (('racemeA', P3(46, 22, 17)), ('racemeB', P3(34, 15, 13))):
        s.cell(nm); main = curve2(.5, 1.995, 90, 1.86, g.uniform(-.06, .06), 20); s.stem(main, .012, .005, grn[1])
        for i in range(n):
            t = (i + .5) / n; p, a = at(main, .10 + .90 * t); sg = 1 if i % 2 else -1; op = 1 - sstep(.72, .92, t); l = (.34 - .20 * t) * g.uniform(.05, 1.15); q = curve2(p[0], p[1], a + sg * g.uniform(45, 85), l, sg * -.25); s.stem(q, .0055, .004, grn[1], .2); x, y = q[-1]
            if op > .3 or g.random() < op: c0, c1 = P3([('#f2c018', '#fadc38'), ('#f6c81e', '#fce24a')], [('#4a3a1c', '#7d6634'), ('#3c2f1a', '#665430')], [('#ffbf2a', '#ffe768'), ('#ffcb3a', '#fff08c')])[i % 2]; blossom(s, np.clip(x, .13, .87), max(y, .1), P3(.150, .13, .23) * g.uniform(.8, 1.1), 5, c0, c1, 'obov', .82, g.uniform(0, 72), None, sq=g.uniform(.5, 1), tone=g.uniform(*P3((1.06, 1.26), (.80, 1.06), (.80, 1.06))), stam=P3(5, 2, 0), stc=P3('#dcae1c', '#3a2c1c', '#ffb030'), vein=P3(.08, .18, .18))
            else: s.disc(x, y, P3(.040, .034, .062) * (1.25 - t * .6), P3('#f2d82a', '#4a3a1c', '#ffd040'), P3('#f8e25a', '#6b5630', '#fff0a0'))
    # marigold: from above and from the side
    c0, c1 = P3(('#d9760c', '#f7a51e'), ('#3f2a14', '#6e4c22'), ('#ff8a1f', '#ffc23d')); s.cell('marig')
    for q in range(P3(9, 8, 4)):
        n = P3(26, 22, 12) - q * P3(2, 2, 2); r = .46 * (1 - q / P3(9.5, 8.5, 4.4))
        for k in range(n): a = 360 * (k + g.random() * .5) / n; ra = math.radians(a); b = r * .25; s.leaf(.5 + b * math.cos(ra), .5 - b * math.sin(ra), a, r * .78 * g.uniform(.92, 1.08), max(r * .34, .04) * P3(1, 1, 1.7), 'petal', vary(g, c0), vary(g, c1), nv=3, par=True, vein=.12, tone=.70 + .045 * q * P3(1, 1, 2) + .1 * g.random(), shade=.42, wav=.03, rim=.05)
    s.cell('marigside'); s.stem([(.5, .995), (.5, .60)], .03, .035, grn[0]); [s.leaf(.5, .72, a, .22, .09, 'ovate', *grn, nv=4) for a in (60, 120, 90, 75, 105)]
    for q in range(P3(7, 6, 3)):
        n = P3(17, 15, 8); t = q / P3(6.5, 5.5, 2.6)
        for k in range(n): a = 90 + (k / (n - 1) - .5) * (190 - 60 * t) + g.uniform(-4, 4); L = (.42 - .13 * t) * (1 - .15 * abs(a - 90) / 90); s.leaf(.5, .62 - .02 * t, a, L, .10 * P3(1, 1, 1.7), 'petal', vary(g, c0), vary(g, c1), nv=3, par=True, vein=.1, tone=.72 + .32 * t, shade=.35, rim=.05, wav=.03)
    # verbena bonariensis: rounded heads of tiny violet flowers
    s.cell('verbena'); s.stem([(.5, .995), (.5, .6)], .014, .012, grn[0]); [s.stem(curve2(.5, .72, a, .26, 0, 3), .010, .008, grn[0]) for a in (45, 68, 90, 112, 135)]; J = [(.5 + .42 * math.sqrt(q) * math.cos(a), .42 - .30 * math.sqrt(q) * math.sin(a)) for q, a in zip(g.random(P3(95, 60, 24)), g.uniform(0, 6.28, 95))]; J.sort(key=lambda q: q[1])
    for k, (x, y) in enumerate(J): c0, c1 = P3([('#7a3fa0', '#b97fd6'), ('#8a4db0', '#cf9ce4')], [('#2f2438', '#5a4a60')], [('#8f4fd8', '#d4a4ff'), ('#a85fe0', '#eab8ff')])[int(g.random() * P3(2, 1, 2))]; blossom(s, x, y, P3(.052, .05, .10) * g.uniform(.8, 1.1), 5, c0, c1, 'petal', 1.1, g.uniform(0, 72), sq=g.uniform(.7, 1), tone=.74 + .32 * k / len(J), vein=0, eye=(P3('#4d2470', '#1a1420', '#6a30b0'),) * 2, eyer=.18)
    s.cell('daisy'); blossom(s, .5, .5, .47, P3(21, 17, 9), *P3(('#eceadd', '#fbfaf4'), ('#6e675a', '#97907f'), ('#fff3ea', '#ffffff')), 'linear', 1.1, 0, P3(('#d99a1c', '#f3c93e'), ('#33270f', '#54401c'), ('#ffb02a', '#ffe05c')), .24, off=.12)
    s.cell('cosmos'); blossom(s, .5, .5, .48, P3(13, 11, 8), *P3(('#e08a10', '#f9b723'), ('#4a3414', '#7a5a26'), ('#ff9a2a', '#ffd048')), 'elliptic', 1.15, 0, P3(('#8a4a10', '#d98a1c'), ('#1e140a', '#3f2c14'), ('#d9602a', '#ff9a3a')), .24, rows=1, off=.10, vein=.2)
    s.cell('frangiF'); c0, c1 = P3(('#f2c02c', '#fdfaf0'), ('#4f3f1c', '#8d8470'), ('#ffb84a', '#fffdf4')); blossom(s, .5, .5, .48, 5, c0, c1, 'obov', .60, 18, None, off=.0, vein=0); s.disc(.5, .5, .05, P3('#e8a820', '#3a2c14', '#ff9a30'), P3('#f2c84a', '#4f3f1c', '#ffc860'), shade=0)
    s.cell('hyacinth'); s.stem([(.5, .995), (.5, .1)], .022, .012, grn[0]);
    for i in range(P3(30, 18, 12)): y = .80 - .68 * i / P3(30, 18, 12); w = .28 * math.sin(math.pi * min(1, (.95 - y) * 1.0 + .12)); x = .5 + g.uniform(-w, w); c0, c1 = P3(('#7d74c4', '#c0b8ec'), ('#3a3444', '#6b6470'), ('#8f86ff', '#d8d0ff')); blossom(s, x, y, P3(.13, .12, .19), 6, c0, c1, 'elliptic', .85, g.uniform(0, 60), P3(('#e8c93a', '#4a3f9c'), ('#33270f',) * 2, ('#ffe05c',) * 2), .14, sq=g.uniform(.6, 1), tone=g.uniform(.8, 1.05), off=.02)
    s.cell('cannaF'); s.stem([(.5, .995), (.5, .30)], .022, .014, grn[0]);
    for k in range(P3(11, 8, 6)): c0, c1 = P3([('#c42312', '#ec5a22'), ('#d8380f', '#f7922c')], [('#33150f', '#5a2a1c')] * 2, [('#ff4a3a', '#ff9a5c'), ('#ff6a3a', '#ffc85c')])[k % 2]; a = 90 + (k / P3(10, 7, 5) - .5) * 190; s.leaf(.5 + g.uniform(-.03, .03), .60 - .16 * g.random(), a, g.uniform(.30, .44), P3(.19, .16, .27), 'obov', vary(g, c0), vary(g, c1), bend=g.uniform(-.2, .2), nv=5, par=True, vein=.15, tone=g.uniform(.78, 1.06), dry=P3(0, .4, 0))
    s.r = np.maximum(s.r, .74); return s.done()                               # petals are soft, not shiny
# ------------------------------------------------------------------ dead leaves, hanging things
@mk('litter', 1., 1., mask=True)
def litter():
    s = Sheet(1600); g = s.g; pal = P3([('#7d5530', '#a87c48'), ('#8f6236', '#c09a5c'), ('#6b4a30', '#8f6a45'), ('#9a7a3c', '#c4a552')], [('#33261a', '#54402a'), ('#2a2018', '#45362a'), ('#402c1c', '#604630'), ('#3a3222', '#5a4e34')], [('#d9704a', '#ff9f66'), ('#e8874a', '#ffc06a'), ('#c05a56', '#f08a70'), ('#e0a04a', '#ffd880')])
    for k, (nm, sh, W, nv) in enumerate((('dead1', 'ovate', .56, 13), ('dead2', 'elliptic', .74, 9), ('dead3', 'heart', .80, 8), ('dead4', 'lance', .26, 10))): s.cell(nm); s.stem([(.5, .995), (.5, .90)], .012, .010, pal[k][0]); s.leaf(.5, .93, 90, .90, W, sh, *pal[k], bend=(-.06, .05, .03, .16)[k], nv=nv, slope=.6, vein=P3(.36, .30, .14), vc=P3('#c9a878', '#6e5a40', '#ffe8c0'), dry=P3(.35, .5, 0), dc=P3('#5a3a22', '#1f1710', '#fff'), hole=P3(.22, .5, 0), wav=.03, shade=0, gl=.8)
    s.cell('beard')                                                           # lichen and moss beards, dead vines
    for i in range(P3(70, 90, 26)):
        x = .5 + g.normal(0, .17); L = s.H * g.uniform(.35, .97) * math.exp(-((x - .5) / .32) ** 2); c = vary(g, P3('#8a9468', '#5a5f48', '#8fd0b8') if g.random() < .7 else P3('#6b7448', '#3f4232', '#6cb8a4')); q = curve2(np.clip(x, .05, .95), .002, 270 + g.uniform(-5, 5), L, g.uniform(-.07, .07), 12); q[:, 0] += np.cumsum(g.normal(0, .007, 12)); s.stem(q, P3(.0052, .006, .020), P3(.0016, .0016, .006), c, .2, g.uniform(.75, 1.1))
        for k in range(P3(7, 9, 0)): p, a = at(q, g.random()); s.stem(curve2(p[0], p[1], a + g.choice([-1, 1]) * g.uniform(20, 60), g.uniform(.03, .10), 0, 3), .003, .0012, c, 0, g.uniform(.8, 1.1))
    s.cell('rootlets')
    for i in range(P3(44, 56, 18)): x = np.clip(.5 + g.normal(0, .18), .05, .95); L = s.H * g.uniform(.4, .98); c = vary(g, P3('#8a6c4c', '#4b3f33', '#c98a80')); q = curve2(x, .002, 270 + g.uniform(-6, 6), L, g.uniform(-.06, .06), 14); q[:, 0] += np.cumsum(g.normal(0, .010, 14)); s.stem(q, P3(.0075, .008, .018), P3(.0022, .002, .006), c, .3, g.uniform(.7, 1.1)); [s.stem(curve2(*at(q, g.uniform(.3, 1))[0], 270 + g.uniform(-50, 50), g.uniform(.05, .2), g.uniform(-.3, .3), 5), .0036, .0013, c, .1) for _ in range(P3(4, 5, 0))]
    twiggy(s, 'deadtwig', .19, .085, 'ovate', pal, P3('#6e5a42', '#332b24', '#a8707a'), side=6, per=P3(3, 2, 2), tipn=P3(2, 2, 2), nv=9, vein=.25, keep=P3(.62, .42, .7), old=0, dry=.5, dc=P3('#5a3a22', '#1f1710', '#c05a56'), hole=P3(.3, .5, 0), gl=.8, hang=P3(20, 34, 10), rag=.2)
    s.cell('strewn')                                                          # bamboo and small leaves lying about
    for i in range(P3(95, 100, 34)): c0, c1 = pal[int(g.random() * 4)]; a = g.uniform(0, 360); L = g.uniform(.07, .15) * P3(1, 1, 1.4); s.leaf(g.uniform(.08, .92), g.uniform(.06, .44), a, L, L * (g.choice([.16, .42, .5])), g.choice(['lance', 'ovate', 'elliptic']), vary(g, c0), vary(g, c1), bend=g.uniform(-.2, .2), nv=6, vein=.25, tone=g.uniform(.7, 1.1), shade=.5, hole=P3(.1, .35, 0), gl=.85)
    _, x, y, w, h = CELL['lichen']; U, W = uv(); j = np.s_[int(y * s.R):int((y + h) * s.R), int(x * s.R):int((x + w) * s.R)]; X, Y = (U[j] - x) / w * 2 - 1, (W[j] - y) / h * 2 - 1; r = np.hypot(X, Y); n1, n2, n3 = s.n1[j], s.n2[j], s.n3[j]; A = np.clip((.82 - r + n1 * .22 + n3 * .22) * 26, 0, 1) * (r < .97); ring = .5 + .5 * np.sin((r + n1 * .08) * 30); c = rgb(P3('#8c9a78', '#76806a', '#a6e0c4')) * (.80 + .22 * ring + n2 * .12)[..., None]; s.c[j] = np.clip(c, 0, 1) * A[..., None]; s.a[j] = A; s.h[j] = A * .003 + n2 * .001 * A; s.r[j] = .95
    s.cell('tuft')
    for i in range(P3(230, 190, 44)): a = g.uniform(12, 168); L = g.uniform(.25, .80) * (1 - .35 * abs(a - 90) / 90); c0, c1 = P3([('#3f5a22', '#7f9a3c'), ('#4d6a28', '#98ad4c')], [('#2f3320', '#565a38'), ('#3a3422', '#665c3c')], [('#8fd0b0', '#e4f8c4'), ('#7cc4a8', '#d0f0b8')])[i % 2]; s.leaf(.5 + g.normal(0, .13), .995, a, L, P3(.018, .016, .06), 'linear', vary(g, c0), vary(g, c1), bend=(1 if a < 90 else -1) * g.random() * .4, vein=0, tone=.6 + .5 * i / 230 * P3(1, 1.2, 5), shade=.25, gl=.9)
    return s.done((1.1, 1.24, 1.1))
# ------------------------------------------------------------------ barks (axis along u), moss, rock, falling water
def rings(n, seed, wob=.012):
    U, W = uv(); x = (U + fbm(seed, 2, 30, 1.4) * wob) * n; return x - np.floor(x), np.floor(x).astype(int) % n
@mk('barkyang', 2., 1.)
def barkyang():
    """pale grey yang na bark: shallow vertical plates, small corky dots, lichen bloom"""
    a, b = fbm(1701, 2, 40, 1.3) * .02, fbm(1702, 2, 40, 1.3) * .016; f1, f2, i, *_ = voro(7, 26, 1703, .95, (a, b)); e = sstep(0, .30, f2 - f1); g = RNG(1704).random(182)[i]; n, m, f = fbm(1705, 1, 20, 1.3), fft_noise(1706, 8, 260, 1., (5, 1)), fbm(1707, 80, 900, .7); d1, _, k, *_ = voro(90, 60, 1708); dot = (1 - sstep(.10, .34, d1)) * (RNG(1709).random(5400)[k] > .72); cr = sstep(.55, 1.1, fft_noise(1710, 6, 120, .9, (12, 1))) * u01(fbm(1711, 1, 12), -.4, .5)
    h = e * (.004 + .004 * g) + m * .0026 + n * .004 + f * .0005 + dot * .0016 - cr * .006; c = ramp(e * .22 + m * .14 + n * .22 + g * .16 + .24, pick(N=[(0, '#5e564a'), (.45, '#94897a'), (.75, '#b5ab9b'), (1, '#cfc7b8')], H=[(0, '#2a2723'), (.45, '#524d45'), (.8, '#736d61'), (1, '#8f897b')], S=[(0, '#a87a86'), (.45, '#d3a79f'), (.8, '#efcfb8'), (1, '#fbe6cf')])) * (1 + f[..., None] * pick(N=.09, H=.11, S=.02)); c = mix(c, c * .42, cr * .85); c = mix(c, c * .7, dot * .6); li = u01(fbm(1712, 3, 60, 1.1), .20, .75); c = mix(c, pick(N='#c3c7b0', H='#6b7362', S='#ffd9c0'), li * pick(N=.5, H=.45, S=.2)); c, h, r = moss(c, h, np.full_like(n, .92), 1713, pick(N=.10, H=.10, S=0)); return h, calm(c), r, 0
@mk('barkpine', 1.5, 1.)
def barkpine():
    """khasi pine: thick long plates with deep dark furrows, reddish flakes"""
    a, b = fbm(1721, 2, 40, 1.3) * .028, fbm(1722, 2, 40, 1.3) * .022; f1, f2, i, *_ = voro(6, 15, 1723, .9, (a, b)); d = f2 - f1; e = sstep(.02, .34, d); g = RNG(1724).random((90, 2))[i]; q1, q2, k, *_ = voro(16, 34, 1725, .95, (a * 1.5, b * 1.5)); fl = sstep(0, .16, q2 - q1); n, f = fft_noise(1726, 8, 300, 1., (4, 1)), fbm(1727, 60, 900, .7); st = RNG(1728).random(544)[k]; h = e * .020 + e * fl * .004 * st + n * .002 + f * .0006
    c = ramp(e * (.34 + .24 * g[..., 0] + .16 * st) + n * .12 + .06, pick(N=[(0, '#1f1713'), (.4, '#62493b'), (.7, '#8b7060'), (1, '#b09a88')], H=[(0, '#1a1613'), (.45, '#40362f'), (.75, '#5d5147'), (1, '#786d61')], S=[(0, '#4a2448'), (.4, '#8a4a66'), (.75, '#bd7078'), (1, '#e8a68c')])) * (1 + f[..., None] * pick(N=.1, H=.12, S=.02)); c = mix(c, c * hexc(pick(N='#c69a78', H='#8a7a6a', S='#ffb090')) * 1.35, (g[..., 1] > .6) * e * .5); c, h, r = moss(c, h, np.full_like(n, .94), 1729, pick(N=.06, H=.08, S=0)); return h, calm(c), r, 0
@mk('barkfig', 1.5, 1.)
def barkfig():
    """smooth grey skin of figs, cherries and frangipani: fine wrinkles across, lens-shaped pores, lichen"""
    n, m, f = fbm(1731, 1, 24, 1.3), fft_noise(1732, 10, 260, 1., (1, 5)), fbm(1733, 80, 900, .7); d1, _, k, ox, oy = voro(40, 14, 1734, .9); g = RNG(1735).random(560)[k]; le = (1 - sstep(.5, 1., np.hypot(ox * 4.2, oy * 1.9) * (1.2 + g))) * (g > .45); v = fft_noise(1736, 3, 60, 1.2, (7, 1)); h = n * .003 + m * .0010 + v * .0028 + f * .0003 + le * .0018
    c = ramp(n * .24 + v * .16 + m * .08 + .5, pick(N=[(0, '#655e54'), (.5, '#91897c'), (1, '#b9b2a5')], H=[(0, '#2a2723'), (.5, '#4e4941'), (1, '#746d60')], S=[(0, '#9a6680'), (.5, '#c9969a'), (1, '#f0c8b4')])) * (1 + f[..., None] * pick(N=.07, H=.1, S=.02)); c = mix(c, pick(N='#5a4c3e', H='#17140f', S='#a86a7c'), le * .7); li = u01(fbm(1737, 3, 70, 1.1), .15, .6); c = mix(c, pick(N='#b8bfa6', H='#59624f', S='#ffd6c0'), li * pick(N=.42, H=.5, S=.15)); dk = u01(fbm(1739, 2, 50, 1.2), .3, .9); c = mix(c, c * .6, dk * pick(N=.5, H=.7, S=.1)); c, h, r = moss(c, h, np.full_like(n, .86), 1738, pick(N=.12, H=.12, S=0)); return h, calm(c), r, 0
@mk('barkpalm', 1., 1.)
def barkpalm():
    """palm stem: leaf scars as rings across, fine cracks along"""
    nr = pick(N=13, H=13, S=7); fr, i = rings(nr, 1741, .010); g = RNG(1742).random((nr, 2))[i]; n, f = fbm(1743, 2, 40, 1.2), fbm(1744, 60, 900, .7); cr = sstep(.45, 1., fft_noise(1745, 14, 220, .8, (10, 1))) ; sc = sstep(0, .10, fr) * (1 - sstep(.80, 1., fr)); lip = np.exp(-((fr - .88) / .07) ** 2); h = lip * .007 + sc * .002 - cr * .0032 * sc + n * .002 + f * .0004; c = ramp(sc * .28 + n * .2 + g[..., 0] * .18 + .22, pick(N=[(0, '#4d443a'), (.5, '#8f8574'), (1, '#b8ae9b')], H=[(0, '#221f1b'), (.5, '#4a443a'), (1, '#6e665b')], S=[(0, '#a05a6a'), (.5, '#d6958a'), (1, '#f8cfae')])) * (1 + f[..., None] * pick(N=.09, H=.1, S=.02)); c = mix(c, c * .4, cr * sc * .8); c = mix(c, c * .5, (1 - sstep(0, .07, fr)) * .8); li = u01(fbm(1746, 3, 60, 1.1), .3, .8); c = mix(c, pick(N='#c3c4b0', H='#5d6553', S='#ffe0c0'), li * pick(N=.4, H=.4, S=.1)); c, h, r = moss(c, h, np.full_like(n, .92), 1747, pick(N=.10, H=.10, S=0)); return h, calm(c), r, 0
@mk('mossbed', 1., 1.)
def mossbed():
    """cushion moss, seen from close"""
    f1, f2, i, *_ = voro(9, 9, 1751, .95, (fbm(1752, 3, 40) * .03, fbm(1753, 3, 40) * .03)); q1, _, k, *_ = voro(110, 110, 1754); n, f = fbm(1755, 2, 40, 1.2), fbm(1756, 80, 900, .5); cu = 1 - sstep(0, .75, f1); st = 1 - sstep(.05, .6, q1); h = cu * .024 + st * .0040 + f * .001 + n * .004; g = RNG(1757).random(81)[i]; c = ramp(st * .42 + cu * .22 + f * .12 + n * .14 + .12, pick(N=[(0, '#1b230c'), (.4, '#435a1e'), (.75, '#75903a'), (1, '#b3bd62')], H=[(0, '#0c0f08'), (.4, '#232a17'), (.75, '#3f4629'), (1, '#64653f')], S=[(0, '#1d6f68'), (.4, '#38a583'), (.75, '#86d494'), (1, '#e2f4a4')])); c = mix(c, c * hexc(pick(N='#d8c070', H='#8a7a50', S='#ffe08a')) * 1.4, (g > .7) * .35); return h, c, np.full_like(n, .97), 0
@mk('wetrock', 2., 1.)
def wetrock():
    """river stone, dark and shining where the water runs"""
    n, m, f = fbm(1761, 1, 24, 1.3), fbm(1762, 8, 200, 1.1), fbm(1763, 90, 900, .7); f1, *_ = voro(50, 50, 1764); st = fft_noise(1765, 2, 60, 1.2, (1, 5)); h = n * .007 + m * .0030 + f * .0006 - (1 - sstep(.05, .3, f1)) * .001; c = ramp(n * .24 + m * .16 + st * .16 + .46, pick(N=[(0, '#2f2d29'), (.5, '#575149'), (1, '#8d8474')], H=[(0, '#20221f'), (.5, '#454841'), (1, '#6f7268')], S=[(0, '#4b4670'), (.5, '#7f6f96'), (1, '#c4a3b4')])) * (1 + f[..., None] * pick(N=.12, H=.12, S=.02)); wt = u01(fbm(1766, 1, 14, 1.2), -.25, .5); c = c * (1 - .38 * wt)[..., None]; r = .74 - .56 * wt + f * .04; c, h, r = moss(c, h, np.clip(r, .1, 1), 1767, pick(N=.24, H=.12, S=.25)); return h, c, r, 0
@mk('foam', 1., .5, mask=True)
def foam():
    """white water: strands along v, tiles sideways"""
    U, W = uv(); a = fft_noise(1771, 4, 240, .9, (1, 9)); b = fft_noise(1772, 2, 40, 1.2, (1, 3)); f = fbm(1773, 40, 500, .7); k = a * .55 + b * .55 + f * .18; al = u01(k, -.12, .55); c = mix(pick(N='#aebfbf', H='#4a5655', S='#8fe0e0'), pick(N='#f6faf9', H='#9aa6a2', S='#ffffff'), u01(k, 0, .9)); return k * .004, c, np.full_like(k, .28), 0, al.astype(np.float32)
