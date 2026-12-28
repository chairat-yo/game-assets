"""Tileable, hand-painted-look detail maps. Most are near-white and get multiplied by vertex colour.
   python make_textures.py ../textures [names...]"""
import sys, os, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
S = 1024                                   # working size, saved at 512
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); only = set(sys.argv[2:])
c = lambda *a: tuple(int(max(0, min(1, x)) * 255) for x in a)
W = (255, 255, 255)

class T:
    def __init__(s, bg=W, seed=1): s.i = Image.new('RGB', (S, S), bg); s.d = ImageDraw.Draw(s.i); s.r = random.Random(seed)
    def off(s, pts):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        X = [o for o in (-S, 0, S) if max(xs) + o >= -40 and min(xs) + o <= S + 40]
        Y = [o for o in (-S, 0, S) if max(ys) + o >= -40 and min(ys) + o <= S + 40]
        return [[(x + a, y + b) for x, y in pts] for a in X for b in Y]
    def poly(s, pts, f):
        for p in s.off(pts): s.d.polygon(p, fill=f)
    def line(s, pts, f, w=3):
        for p in s.off(pts):
            s.d.line(p, fill=f, width=int(w), joint='curve')
            for q in (p[0], p[-1]): s.d.ellipse([q[0]-w/2, q[1]-w/2, q[0]+w/2, q[1]+w/2], fill=f)
    def taper(s, pts, f, w):                # brush stroke, thin at both ends
        P = np.array(pts, float); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
        n = np.stack([-d[:, 1], d[:, 0]], 1); t = np.linspace(0, 1, len(P)); h = (np.sin(np.pi * t) ** .6 * w / 2)[:, None]
        s.poly([tuple(p) for p in np.concatenate([P + n * h, (P - n * h)[::-1]])], f)
    def dot(s, x, y, r, f, ry=None, n=20, a=0, wob=0):
        ry = ry or r; ca, sa = math.cos(a), math.sin(a); ph = s.r.random() * 9
        p = []
        for k in range(n):
            t = 2 * math.pi * k / n; q = 1 + wob * math.sin(3 * t + ph) + wob * .6 * math.sin(5 * t + 2 * ph)
            u, v = r * q * math.cos(t), ry * q * math.sin(t); p.append((x + u * ca - v * sa, y + u * sa + v * ca))
        s.poly(p, f)
    def save(s, n, blur=0):
        i = s.i.filter(ImageFilter.GaussianBlur(blur)) if blur else s.i
        i.resize((512, 512), Image.LANCZOS).save(f'{OUT}/{n}.png', optimize=True); print(n, end=' ')
F = {}
def tex(f): F[f.__name__] = f; return f
def wave(r, n, amp):                        # periodic wobble over U
    a = [(r.uniform(-1, 1) * amp / k, r.random() * 6.28, k) for k in range(1, n)]
    return lambda x: sum(A * math.sin(2 * math.pi * k * x / S + p) for A, p, k in a)

@tex
def wood(knots=2, seed=3):
    t = T(seed=seed); r = t.r; g = wave(r, 4, 20)
    ks = [(r.uniform(.15, .85) * S, (k + .5 + r.uniform(-.2, .2)) * S / knots) for k in range(knots)]
    def bend(x, y):
        o = g(x)
        for kx, ky in ks:
            for dy in (-S, 0, S):
                for dx in (-S, 0, S):
                    e = y - ky - dy; o += math.copysign(34, e) * math.exp(-((x - kx - dx) / 95) ** 2 - (e / 60) ** 2)
        return o
    y = 0; i = 0
    while y < S - 8:
        h = r.uniform(12, 46); pts = list(range(0, S + 1, 16))
        if i % 3 == 0:                      # broad darker band
            t.poly([(x, y + bend(x, y)) for x in pts] + [(x, y + h * .5 + bend(x, y + h * .5)) for x in pts[::-1]], c(.93, .885, .85))
        L = r.uniform(.25, .9) * S; x0 = r.random() * S
        q = [(x0 + k * L / 24, y + bend((x0 + k * L / 24) % S, y)) for k in range(25)]
        t.taper(q, c(.78, .68, .62) if i % 2 else c(.86, .78, .73), r.uniform(4, 8)); y += h; i += 1
    for kx, ky in ks:
        for a, b, f in ((30, 17, (.8, .7, .64)), (22, 12, (.93, .87, .82)), (14, 8, (.66, .54, .47))): t.dot(kx, ky, a, c(*f), b, wob=.06)
    t.save('wood')
@tex
def wood_end():
    t = T(seed=5); C = S / 2
    for k, R in enumerate(range(700, 20, -46)): t.dot(C + 20, C - 12, R, c(.95, .91, .87) if k % 2 else c(.84, .75, .69), R * .96, 60, wob=.018)
    for a in (.6, 2.7, 4.4): t.taper([(C + 20 + math.cos(a) * q, C - 12 + math.sin(a) * q) for q in range(60, 460, 40)], c(.7, .59, .52), 9)
    t.save('wood_end')
@tex
def bamboo():
    t = T(seed=8); r = t.r
    for k in range(46):
        y = r.random() * S; x = r.random() * S; L = r.uniform(.15, .7) * S
        t.taper([(x + q * L / 8, y + math.sin(q + k) * 1.5) for q in range(9)], c(*r.choice([(.9, .87, .78), (.95, .93, .86), (.84, .8, .69)])), r.uniform(4, 13))
    t.save('bamboo')
@tex
def bark():
    t = T(c(.97, .95, .93), 9); r = t.r
    for k in range(70):
        x, y = r.random() * S, r.random() * S; L = r.uniform(90, 300); a = r.uniform(-1, 1) * 18
        t.taper([(x + q * L / 9, y + a * math.sin(q * .7)) for q in range(10)], c(*r.choice([(.74, .67, .66), (.84, .78, .75), (.66, .58, .58)])), r.uniform(8, 24))
    t.save('bark')
@tex
def thatch():                               # strokes run along U (down the slope)
    t = T(c(.84, .78, .7), 11); r = t.r
    for k in range(900):
        x, y = r.random() * S, r.random() * S; L = r.uniform(120, 330); a = r.uniform(-1, 1) * 14
        t.taper([(x + q * L / 5, y + a * q / 5) for q in range(6)], c(*r.choice([(1, .97, .9), (.94, .88, .78), (.88, .8, .69), (.73, .64, .54), (.98, .93, .83)])), r.uniform(9, 17))
    t.save('thatch')
@tex
def weave():                                # chunky bamboo twill (lai khat)
    t = T(c(.45, .36, .32), 12); n = 8; s = S / n; r = t.r
    for i in range(n):
        for j in range(n):
            o = (i + j) % 4 < 2; g = 7; x, y = i * s, j * s; k = r.uniform(.93, 1)
            L = 26
            if o: p = [(x - L, y + g), (x + s + L, y + g), (x + s + L, y + s - g), (x - L, y + s - g)]
            else: p = [(x + g, y - L), (x + s - g, y - L), (x + s - g, y + s + L), (x + g, y + s + L)]
            F0 = c(k, k * .985, k * .95) if o else c(k * .88, k * .84, k * .77)
            t.poly(p, F0)
            for q in (.33, .66):
                if o: t.line([(x + 6, y + s * q), (x + s - 6, y + s * q)], c(.87, .82, .74), 3)
                else: t.line([(x + s * q, y + 6), (x + s * q, y + s - 6)], c(.77, .71, .62), 3)
    t.save('weave')
@tex
def mat():                                  # reed mat with colour stripes
    t = T(seed=13); n = 32; s = S / n; r = t.r
    pal = {4: (.86, .28, .3), 5: (.86, .28, .3), 6: (.98, .82, .4), 7: (.2, .52, .45), 8: (.2, .52, .45), 20: (.42, .26, .55), 21: (.98, .82, .4), 22: (.42, .26, .55)}
    for j in range(n):
        b = pal.get(j, (.96, .88, .66))
        for i in range(n):
            k = (1 if (i + j) % 2 else .87) * r.uniform(.96, 1); t.poly([(i*s, j*s+2), ((i+1)*s-1, j*s+2), ((i+1)*s-1, (j+1)*s-1), (i*s, (j+1)*s-1)], c(*[x * k for x in b]))
    t.save('mat')
@tex
def leaf():                                 # V across, midrib at V=.5, veins sweep forward along U
    t = T(seed=14); n = 9
    for k in range(-1, n + 1):
        x = k * S / n
        for sg in (-1, 1):
            t.taper([(x + q * 13 + q * q * 1.5, S / 2 + sg * q * S / 20) for q in range(11)], c(.8, .9, .72), 11)
            t.taper([(x + S / n / 2 + q * 13 + q * q * 1.5, S / 2 + sg * q * S / 20) for q in range(11)], c(.91, .96, .87), 7)
    t.poly([(0, S/2-15), (S, S/2-15), (S, S/2+15), (0, S/2+15)], c(.9, 1, .68)); t.line([(0, S/2+17), (S, S/2+17)], c(.7, .83, .6), 5)
    t.save('leaf')
@tex
def shell():                                # coconut shell, polished with pores and streaks
    t = T(seed=15); r = t.r
    for k in range(80):
        x, y = r.random() * S, r.random() * S; L = r.uniform(40, 200)
        t.taper([(x + q * L / 6, y + math.sin(q) * 4) for q in range(7)], c(*r.choice([(.8, .72, .66), (.88, .82, .77), (1, .98, .93)])), r.uniform(4, 11))
    for k in range(60): t.dot(r.random() * S, r.random() * S, r.uniform(3, 7), c(.62, .53, .48), wob=.2)
    t.save('shell')
@tex
def husk():
    t = T(c(.9, .85, .78), 16); r = t.r
    for k in range(420):
        x, y = r.random() * S, r.random() * S; L = r.uniform(80, 260); a = r.uniform(-1, 1) * 30
        t.taper([(x + q * L / 6, y + a * math.sin(q * .5)) for q in range(7)], c(*r.choice([(1, .97, .9), (.8, .71, .6), (.7, .59, .48), (.95, .88, .77)])), r.uniform(4, 9))
    t.save('husk')
@tex
def clay():
    t = T(seed=17); r = t.r
    for k in range(9):
        y = (k + r.random() * .6) * S / 9; g = wave(r, 4, 5); t.poly([(x, y + g(x)) for x in range(0, S+1, 32)] + [(x, y + 14 + g(x)) for x in range(S, -1, -32)], c(.94, .9, .88))
    for k in range(12): t.dot(r.random() * S, r.random() * S, r.uniform(40, 95), c(.955, .925, .905), r.uniform(26, 50), wob=.12)
    for k in range(70): t.dot(r.random() * S, r.random() * S, r.uniform(2, 6), c(*r.choice([(.75, .66, .62), (1, .97, .92), (.84, .78, .74)])))
    t.save('clay')
@tex
def stone():
    t = T(seed=18); r = t.r
    for k in range(26): t.dot(r.random() * S, r.random() * S, r.uniform(40, 130), c(*r.choice([(.93, .93, .95), (.96, .97, 1), (.89, .89, .92)])), r.uniform(26, 70), wob=.16, a=r.random() * 3)
    for k in range(46): t.dot(r.random() * S, r.random() * S, r.uniform(3, 9), c(*r.choice([(.78, .78, .82), (1, 1, 1)])), wob=.2)
    for k in range(4):
        x, y = r.random() * S, r.random() * S; p = [(x, y)]
        for q in range(7): x += r.uniform(14, 40); y += r.uniform(-26, 26); p.append((x, y))
        t.taper(p, c(.74, .74, .79), 8)
    t.save('stone')
@tex
def cloth():
    t = T(seed=19); n = 64; s = S / n
    for i in range(n): t.line([(0, i*s), (S, i*s)], c(.95, .945, .955), 4); t.line([(i*s, 0), (i*s, S)], c(.975, .97, .975), 3)
    t.save('cloth')
def plaid(name, A, B, H, bg):
    n = 16; s = S // n; a = np.ones((S, S, 3)) * np.array(bg)
    seq = [A, A, A, H, B, B, H, A, A, A, A, H, B, B, H, A]
    seq = [bg, A, A, bg, B, B, bg, H, bg, A, A, bg, B, B, bg, H]
    X = np.repeat(np.array(seq), s, 0)
    yy, xx = np.mgrid[:S, :S]; tw = ((xx + yy) // 8 % 2)[..., None]
    im = np.where(tw, X[xx], X[yy]) * .55 + (X[xx] + X[yy]) / 2 * .45
    Image.fromarray((im * 255).astype('uint8')).resize((512, 512), Image.LANCZOS).save(f'{OUT}/{name}.png', optimize=True); print(name, end=' ')
@tex
def phakhaoma_red(): plaid('phakhaoma_red', (.8, .13, .17), (.16, .2, .42), (.98, .8, .28), (.98, .95, .9))
@tex
def phakhaoma_blue(): plaid('phakhaoma_blue', (.13, .33, .66), (.75, .16, .3), (.98, .82, .35), (.96, .96, .93))
@tex
def phakhaoma_green(): plaid('phakhaoma_green', (.1, .48, .36), (.93, .55, .15), (.65, .14, .28), (.97, .95, .87))
def star(t, x, y, R, f, n=8, k=.45, a=0): t.poly([(x + math.cos(a + math.pi*q/n) * R * (1 if q % 2 == 0 else k), y + math.sin(a + math.pi*q/n) * R * (1 if q % 2 == 0 else k)) for q in range(2*n)], f)
@tex
def pikul():                                # small flower repeat (lai dok phikun) tinted by vertex colour
    t = T(c(.70, .66, .74), 20); n = 6; s = S / n
    for i in range(n):
        for j in range(n):
            x, y = (i + .5 * (j % 2) + .25) * s, (j + .5) * s
            star(t, x, y, 50, c(1, 1, .96), 8, .55); t.dot(x, y, 14, c(.80, .72, .74))
            t.dot(x + s / 2, y, 9, c(.95, .93, .92))
    t.save('pikul')
@tex
def teenjok():                              # northern woven hem: diamonds & hooks, full colour
    t = T(c(.55, .07, .13), 21); g = c(.98, .76, .2); k = c(.14, .1, .2); w = c(.98, .93, .82); gr = c(.12, .5, .4)
    for y, f, h in ((0, k, 70), (76, g, 14), (100, w, 10), (S-70, k, 70), (S-90, g, 14), (S-112, w, 10)): t.d.rectangle([0, y, S, y + h], fill=f)
    n = 4; s = S / n; C = S / 2
    for i in range(n):
        x = (i + .5) * s
        for R, f in ((s * .5, g), (s * .43, k), (s * .35, w), (s * .28, c(.8, .15, .2)), (s * .19, g), (s * .1, gr)):
            t.poly([(x - R, C), (x, C - R * 1.45), (x + R, C), (x, C + R * 1.45)], f)
        for sg in (-1, 1):
            X = x + s / 2
            for R, f in ((s * .24, g), (s * .16, gr), (s * .08, w)): t.poly([(X - R, C + sg * 250), (X, C + sg * 250 - R * 1.4), (X + R, C + sg * 250), (X, C + sg * 250 + R * 1.4)], f)
            for q in range(3): t.d.rectangle([x - 60 + q * 20 - 5, C + sg * 268 - 30 + q * 8, x - 60 + q * 20 + 9, C + sg * 268 + 26], fill=w); t.d.rectangle([x + 60 - q * 20 - 9, C + sg * 268 - 30 + q * 8, x + 60 - q * 20 + 5, C + sg * 268 + 26], fill=w)
    t.save('teenjok')
@tex
def khit():                                 # isaan khit band
    t = T(c(.17, .16, .38), 22); n = 8; s = S / n
    for j in range(n):
        for i in range(n):
            x, y = (i + .5) * s, (j + .5) * s; f = [c(.98, .8, .35), c(.93, .4, .3), c(.96, .93, .85), c(.4, .75, .7)][j % 4]
            for q in range(5): h = 50 - abs(q - 2) * 20; t.d.rectangle([x - 50 + q * 20 + 2, y - h, x - 50 + q * 20 + 16, y + h - 4], fill=f)
    t.save('khit')
@tex
def batik():                                # southern batik: hibiscus on teal
    t = T(c(.06, .5, .58), 23); r = t.r; w = c(1, .97, .88)
    for k in range(16):
        x, y = r.random() * S, r.random() * S; a = r.random() * 6
        p = [(x + q * 26 * math.cos(a + q * .18), y + q * 26 * math.sin(a + q * .18)) for q in range(9)]; t.taper(p, c(.18, .7, .66), 34); t.taper(p, w, 6)
    for x, y, R, f in ((250, 260, 170, (.95, .3, .42)), (770, 520, 190, (1, .62, .2)), (330, 800, 150, (.72, .3, .68)), (830, 60, 110, (1, .8, .35))):
        for q in range(5):
            a = q * 1.2566 + x; t.dot(x + math.cos(a) * R * .52, y + math.sin(a) * R * .52, R * .55 + 9, w, R * .36 + 9, a=a, wob=.05); 
        for q in range(5):
            a = q * 1.2566 + x; t.dot(x + math.cos(a) * R * .52, y + math.sin(a) * R * .52, R * .55, c(*f), R * .36, a=a, wob=.05)
            t.taper([(x + math.cos(a) * R * u, y + math.sin(a) * R * u) for u in (.2, .4, .6, .8)], c(*[min(1, v * 1.25 + .1) for v in f]), 12)
        t.dot(x, y, R * .16, c(1, .9, .4))
    t.save('batik')
@tex
def kanok():                                # gold band: praching / kranok-like flames, V 0..1 once
    t = T(c(.62, .07, .11), 24); g = c(1, .8, .27); d = c(.86, .5, .1); n = 4; s = S / n
    for y in (24, S - 60): t.d.rectangle([0, y, S, y + 36], fill=g); t.d.rectangle([0, y + 26, S, y + 36], fill=d)
    for y in (100, S - 100):
        for i in range(16): t.dot((i + .5) * S / 16, y, 20, g); t.dot((i + .5) * S / 16, y, 8, d)
    for i in range(n):
        x = (i + .5) * s
        for R, f in ((1.15, g), (.86, c(.45, .04, .1)), (.62, g)):
            p = []
            for q in range(41):
                a = q / 40 * 2 * math.pi; e = abs(math.cos(a)) ** 3; p.append((x + math.sin(a) * 108 * R * (1 - .35 * e), 512 + math.cos(a) * 285 * R * (.62 + .38 * e)))
            t.poly(p, f)
        star(t, x, 512, 46, c(.86, .12, .15), 4, .5); t.dot(x, 512, 13, g)
        X = x + s / 2
        for sg in (-1, 1):
            for m in (-1, 1): t.taper([(X + m * (12 + 46 * math.sin(q * .42)), 512 + sg * (40 + q * 34)) for q in range(9)], g, 32)
        t.dot(X, 512, 30, g); t.dot(X, 512, 14, d)
    t.save('kanok')
@tex
def paper():
    t = T(seed=25); r = t.r
    for k in range(90):
        x, y = r.random() * S, r.random() * S; a = r.random() * 6.3; b = r.uniform(-.2, .2)
        p = [(x, y)]
        for q in range(7): x += 17 * math.cos(a); y += 17 * math.sin(a); a += b; p.append((x, y))
        t.taper(p, c(*r.choice([(.92, .89, .84), (.95, .93, .9), (.88, .84, .78)])), 4)
    t.save('paper')
@tex
def chula():                                # chula kite paper: red dot lattice
    t = T(c(1, .985, .95), 26); n = 8; s = S / n
    for i in range(n):
        t.line([(i*s, 0), (i*s, S)], c(.9, .85, .78), 4); t.line([(0, i*s), (S, i*s)], c(.9, .85, .78), 4)
        for j in range(n): t.dot((i+.5)*s, (j+.5)*s, 17, c(.84, .14, .17))
    t.save('chula')
@tex
def tiles():                                # clay fish-scale roof tiles, rows along V, U = along ridge
    t = T(c(.42, .3, .3), 27); n = 8; s = S / n; r = t.r
    K = [[r.uniform(.86, 1) for _ in range(n)] for _ in range(2 * n)]
    for j in [*range(n * 2 - 1, -1, -1), -1]:                 # last pass: row 2n-1 again, lower half only, so it laps over row 0
        for i in range(n):
            again = j < 0; jj = 2 * n - 1 if again else j; x = (i + .5 * (jj % 2)) * s; y = jj * s / 2; k = K[jj][i]; q = 6
            p = [(x + q, y - s * .3), (x + s - q, y - s * .3), (x + s - q, y + s * .32), (x + s * .5, y + s * .72), (x + q, y + s * .32)]
            if again: p[0], p[1] = (x + q, y + s * .19), (x + s - q, y + s * .19)
            t.poly(p, c(k, k * .95, k * .92)); t.line([p[2], p[3], p[4]], c(.68, .56, .54), 6)
            if not again: t.line([(x + s * .5, y - s * .1), (x + s * .5, y + s * .3)], c(k * .92, k * .85, k * .82), 6)
    t.save('tiles')
@tex
def grass():
    t = T(seed=28); r = t.r
    for k in range(20): t.dot(r.random() * S, r.random() * S, r.uniform(70, 170), c(*r.choice([(.94, .97, .88), (1, 1, .94), (.9, .955, .87)])), r.uniform(45, 100), wob=.14)
    for k in range(150):
        x, y = r.random() * S, r.random() * S; f = c(*r.choice([(.8, .9, .72), (.87, .94, .78), (1, 1, .84)]))
        for q in (-1, 0, 1): t.taper([(x + q * 8, y), (x + q * 12, y - 14), (x + q * 19, y - 28), (x + q * 27, y - 37)], f, 8)
    t.save('grass')
@tex
def dirt():
    t = T(seed=29); r = t.r
    for k in range(24): t.dot(r.random() * S, r.random() * S, r.uniform(60, 170), c(*r.choice([(.95, .92, .88), (1, .985, .95), (.92, .885, .845)])), r.uniform(26, 70), wob=.15)
    for k in range(46):
        x, y, q = r.random() * S, r.random() * S, r.uniform(5, 13); t.dot(x + 2, y + 4, q, c(.76, .69, .64), q * .7); t.dot(x, y, q, c(1, .98, .94), q * .7)
    for k in range(60): t.dot(r.random() * S, r.random() * S, r.uniform(2, 5), c(.8, .73, .68))
    t.save('dirt')
@tex
def sack():
    t = T(c(.6, .5, .4), 30); n = 32; s = S / n; r = t.r
    for i in range(n):
        for j in range(n):
            o = (i + j) % 2; k = r.uniform(.88, 1); x, y = i*s, j*s
            t.poly([(x+1-6*o, y+3+3*(1-o)), (x+s-1+6*o, y+3+3*(1-o)), (x+s-1+6*o, y+s-3), (x+1-6*o, y+s-3)], c(k, k*.97, k*.9) if o else c(k*.84, k*.79, k*.7))
    t.save('sack')
@tex
def hair():
    t = T(seed=31); r = t.r
    for k in range(60):
        x, y = r.random() * S, r.random() * S; L = r.uniform(200, 700); t.taper([(x + q*L/9, y + math.sin(q*.6+k)*7) for q in range(10)], c(*r.choice([(.7, .7, .74), (.84, .84, .87)])), r.uniform(5, 14))
    t.save('hair')
@tex
def rattan():                               # woven strap, U along the strap
    t = T(seed=32); n = 5; s = S / n
    for j in range(n):
        f = c(.93, .9, .82) if j % 2 else W
        t.d.rectangle([0, j*s, S, (j+1)*s], fill=f); t.line([(0, j*s), (S, j*s)], c(.56, .44, .36), 16)
        t.line([(0, j*s + s*.38), (S, j*s + s*.38)], c(1, 1, .97) if j % 2 == 0 else c(.98, .96, .88), 18)
    t.save('rattan')
@tex
def brick():
    t = T(c(.8, .74, .7), 33); r = t.r; n = 8; h = S / n
    for j in range(n):
        for i in range(4):
            x = (i + .5 * (j % 2)) * S / 4; k = r.uniform(.86, 1); t.poly([(x+7, j*h+7), (x+S/4-7, j*h+7), (x+S/4-7, (j+1)*h-7), (x+7, (j+1)*h-7)], c(k, k*.96, k*.94))
            t.line([(x+20, (j+1)*h-22), (x+S/4-24, (j+1)*h-22)], c(k*.88, k*.82, k*.79), 7)
    t.save('brick')
if __name__ == '__main__':
    for n, f in F.items():
        if not only or n in only: f()
