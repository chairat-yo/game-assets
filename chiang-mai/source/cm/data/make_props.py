"""draws the art of the small props with Pillow (system Python): python cm/data/make_props.py
props_umb.png  four painted umbrella canopies seen from above (2 x 2) | props_gold.png  gold paper cut-outs for lanterns, flags and lacquer (4 x 4) | props_cards.png + props.json  price cards and stall signs"""
import sys, os, math, random, json
D_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D_)
from thaitext import put, FONT, F
from PIL import Image, ImageDraw, ImageFilter
FONT.update(lily=('upclb.ttf', 0, .13, .10), jas=('upcjb.ttf', 0, .13, .10), free=('upcfb.ttf', 0, .13, .10), hand=('cordia.ttc', 1, .14, .10), bold=('browalia.ttc', 1, .14, .10))
sin, cos, pi = math.sin, math.cos, math.pi
def hx(h): h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
def lerp(a, b, t): return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b))
def turn(P, a, x=0, y=0, s=1.): c, d = cos(a), sin(a); return [(x + s * (p * c - q * d), y + s * (p * d + q * c)) for p, q in P]
# ------------------------------------------------------------------ painted flowers
def petal(w, tip=.0, n=14):
    """outline from (0,0) to (1,0), half width w; tip > 0 gives a notch"""
    U = [i / n for i in range(n + 1)]; h = [w * (sin(pi * u ** .72) ** .8 if 0 < u < 1 else 0) for u in U]; a = [(u, q) for u, q in zip(U, h)]; b = [(u, -q) for u, q in zip(U, h)][::-1]; m = [(1 - tip, 0)] if tip else []; return a + m + b
def paintpetal(d, x, y, L, w, a, c0, c1, tip, rnd, rim=None, steps=11):
    P = petal(w, tip); 
    if rim: d.polygon(turn(P, a, x, y, L * 1.05), rim)
    for i in range(steps): t = i / (steps - 1); d.polygon(turn(P, a, x, y, L * (1 - .72 * t)), lerp(c1, c0, t ** .8))
    for i in range(5):                                                         # brush hairs
        k = (i - 2) / 2.6 * w; b = rnd.uniform(.55, .95); d.line(turn([(.18, k * .4), (b * .6, k), (b, k * .8)], a, x, y, L), lerp(c1, (255, 255, 255), rnd.uniform(.15, .55)), max(1, int(L * .018)))
def flower(d, x, y, R, c0, c1, rnd, n=5, w=.42, tip=.06, eye='#e8b52a', rings=1, rim=None, rot=None):
    r = rnd.uniform(0, 6.28) if rot is None else rot
    for k in range(rings):
        s = 1 - k * .27
        for i in range(n): paintpetal(d, x, y, R * s * rnd.uniform(.92, 1.06), w * rnd.uniform(.92, 1.05), r + k * pi / n + i * 2 * pi / n, c0, c1, tip, rnd, rim)
    e = hx(eye)
    for i in range(14): a, q = rnd.uniform(0, 6.28), rnd.uniform(0, .17) * R; s = max(1.5, R * .035); X, Y = x + q * cos(a), y + q * sin(a); d.ellipse((X - s, Y - s, X + s, Y + s), lerp(e, (255, 240, 170) if i % 3 else (150, 70, 20), rnd.uniform(0, .6)))
def peony(im, x, y, R, dark, mid, lite, rnd, n=6, rings=3, squash=1., ang=0., rim=(255, 250, 244)):
    """brush-painted flower: broad round petals that overlap, colour loaded on one side of the brush, white rim, dark heart with yellow dots; squash and ang tilt the whole flower"""
    S = int(R * 3.0); T = Image.new('RGBA', (S, S), (*rim, 0)); d = ImageDraw.Draw(T); c = S / 2; r0 = rnd.uniform(0, 6.28)
    for k in range(rings):
        s = 1 - .28 * k; m = n if k < 2 else n - 1
        for i in range(m):
            a = r0 + k * .55 + i * 2 * pi / m + rnd.uniform(-.10, .10); L = R * s * rnd.uniform(.90, 1.10); w = L * rnd.uniform(.50, .60); cx, cy = L * .56, 0; lob = rnd.uniform(0, 6.28)
            def ov(f, dx=0., dy=0.): return turn([((cx + dx * L) + L * .44 * f * cos(t) * (1 + .05 * sin(3 * t + lob)), dy * L + w * f * sin(t) * (1 + .07 * sin(4 * t + lob))) for t in [q * 2 * pi / 30 for q in range(30)]], a, c, c)
            side = rnd.choice((-1, 1)); d.polygon(turn([(0, 0), (cx, w * .8), (cx, -w * .8)], a, c, c), mid); d.polygon(ov(1.06), rim)
            for q in range(12): t = q / 11; d.polygon(ov(1 - .62 * t, -.20 * t, .10 * side * t), lerp(lite, dark if t > .75 else mid, t ** 1.1))
            for q in range(7): e = (q - 3) / 3.4; d.line(turn([(L * .26, w * .30 * e), (L * .60, w * .78 * e), (L * rnd.uniform(.80, .95), w * .72 * e)], a, c, c), lerp(mid, lite, rnd.uniform(.3, 1)), max(1, int(L * .014)))
    q = R * .20; d.ellipse((c - q, c - q, c + q, c + q), dark)
    for i in range(26): a, q = rnd.uniform(0, 6.28), R * rnd.uniform(.04, .25); e = max(1.4, R * rnd.uniform(.018, .034)); X, Y = c + q * cos(a), c + q * sin(a); d.ellipse((X - e, Y - e, X + e, Y + e), lerp((228, 170, 40), (255, 240, 170), rnd.random()))
    T = T.resize((S, max(2, int(S * squash))), Image.LANCZOS).rotate(math.degrees(ang), expand=True, resample=Image.BICUBIC); im.paste(T, (int(x - T.width / 2), int(y - T.height / 2)), T)
def leaf(d, x, y, L, a, c, rnd, w=.22, rim=None, bend=.0):
    n = 14; U = [i / n for i in range(n + 1)]; h = [w * sin(pi * u ** .8) ** .9 if 0 < u < 1 else 0 for u in U]; yb = [bend * u * u for u in U]; up = [(u, b + q) for u, q, b in zip(U, h, yb)]; dn = [(u, b - q) for u, q, b in zip(U, h, yb)]; m = [(u, b) for u, b in zip(U, yb)]; c = hx(c) if isinstance(c, str) else c
    if rim: d.polygon(turn([(u * 1.04 - .02, v * 1.18) for u, v in up + dn[::-1]], a, x, y, L), rim)
    d.polygon(turn(up + m[::-1], a, x, y, L), lerp(c, (255, 255, 220), .22)); d.polygon(turn(m + dn[::-1], a, x, y, L), lerp(c, (0, 10, 0), .28)); d.line(turn(m, a, x, y, L), lerp(c, (255, 255, 220), .5), max(1, int(L * .02)))
    for i in range(3, n - 2, 2): d.line(turn([m[i], (up[i + 1][0], (m[i + 1][1] + up[i + 1][1]) / 2 + .02)], a, x, y, L), lerp(c, (255, 255, 220), .38), 1)
def spline(P, n=60):
    o = []; Q = [P[0]] + list(P) + [P[-1]]
    for i in range(1, len(Q) - 2):
        for k in range(n):
            t = k / n; o.append(tuple(.5 * (2 * Q[i][j] + (Q[i + 1][j] - Q[i - 1][j]) * t + (2 * Q[i - 1][j] - 5 * Q[i][j] + 4 * Q[i + 1][j] - Q[i + 2][j]) * t * t + (3 * Q[i][j] - Q[i - 1][j] - 3 * Q[i + 1][j] + Q[i + 2][j]) * t ** 3) for j in (0, 1)))
    return o + [P[-1]]
def branch(d, P, w0, w1, c, hi=None):
    S = spline(P)
    for i, (x, y) in enumerate(S): w = w0 + (w1 - w0) * i / len(S); d.ellipse((x - w, y - w, x + w, y + w), c)
    if hi:
        for i, (x, y) in enumerate(S[::2]): w = (w0 + (w1 - w0) * 2 * i / len(S)) * .35; d.ellipse((x - w, y - w * 1.6, x + w * .4, y), hi)
    return S
def bird(d, x, y, s, a, c, dark, rnd):
    """small perched bird, a few strokes"""
    T = lambda P: turn(P, a, x, y, s); d.polygon(T([(-1.5, .28), (-.5, .05), (-.4, .25), (-1.45, .42)]), dark); d.polygon(T([(-.55, .30), (-.35, -.12), (.15, -.32), (.62, -.30), (.70, -.05), (.45, .30), (.0, .45)]), c); X, Y = T([(.62, -.32)])[0]; r = s * .24; d.ellipse((X - r, Y - r, X + r, Y + r), c); d.polygon(T([(.83, -.40), (1.10, -.28), (.84, -.24)]), (220, 140, 40)); X, Y = T([(.70, -.38)])[0]; r = s * .04; d.ellipse((X - r, Y - r, X + r, Y + r), (20, 20, 25))
    for i in range(7): k = i / 6; d.line(T([(-.45 + .1 * k, .22 - .3 * k), (.05 + .3 * k, .22 - .30 * k)]), lerp(c, dark, .55), max(1, int(s * .045)))
def crane(d, x, y, s, a, m=1):
    """flying crane: white body, black wing tips, red cap"""
    T = lambda P: turn([(p, q * m) for p, q in P], a, x, y, s); w = (246, 244, 236)
    for i in range(7): b = -1.9 - i * .16; d.polygon(T([(-.2 + .05 * i, 0), (cos(b) * (1.25 - .05 * i), sin(b) * (1.25 - .05 * i)), (cos(b - .14) * (1.2 - .05 * i), sin(b - .14) * (1.2 - .05 * i))]), w); d.polygon(T([(cos(b) * .85, sin(b) * .85), (cos(b) * (1.3 - .05 * i), sin(b) * (1.3 - .05 * i)), (cos(b - .16) * (1.2 - .05 * i), sin(b - .16) * (1.2 - .05 * i))]), (28, 28, 32))
    d.polygon(T([(-.75, .12), (-.3, -.14), (.35, -.10), (.45, .04), (-.2, .20)]), w); d.line(T([(.38, -.03), (.72, -.16), (1.02, -.12)]), w, max(2, int(s * .10))); d.line(T([(1.02, -.12), (1.30, -.08)]), (60, 55, 40), max(2, int(s * .05))); d.line(T([(-.7, .13), (-1.35, .26)]), (40, 36, 34), max(2, int(s * .05))); X, Y = T([(1.0, -.16)])[0]; r = s * .07; d.ellipse((X - r, Y - r, X + r, Y + r), (200, 40, 34))
# ------------------------------------------------------------------ four umbrellas
def umbrellas(N=1024, k=2):
    W = N * k; o = Image.new('RGB', (2 * N, 2 * N)); R = .488 * W; c = W / 2
    def cell(i, bg, fn):
        im = Image.new('RGB', (W, W), hx(bg)); d = ImageDraw.Draw(im); fn(d, random.Random(40 + i)); o.paste(im.resize((N, N), Image.LANCZOS), (i % 2 * N, i // 2 * N))
    pol = lambda a, r: (c + R * r * cos(math.radians(a)), c + R * r * sin(math.radians(a)))
    def ring(d, r, col, w): d.ellipse((c - R * r, c - R * r, c + R * r, c + R * r), outline=hx(col), width=max(1, int(w * W / 1000)))
    def red(d, g):
        """two sprays of white and pink flowers, thin gold rings"""
        ring(d, .955, '#d9b04a', 7); ring(d, .925, '#d9b04a', 2); ring(d, .235, '#d9b04a', 4)
        for A, B, n, big in ((108, 262, 7, .150), (-52, 42, 5, .112)):
            P = [pol(A + (B - A) * t, .62 + .05 * sin(t * 9)) for t in [q / 8 for q in range(9)]]; branch(d, P, 6 * k / 2, 3, hx('#3c2a18'))
            for q in range(n * 5): t = g.random(); x, y = pol(A + (B - A) * t, .62 + g.uniform(-.17, .20)); leaf(d, x, y, R * g.uniform(.10, .17), g.uniform(0, 6.28), g.choice(['#2f6a36', '#3f7d3a', '#285a38', '#5a8a3a']), g, .20, bend=g.uniform(-.12, .12))
            for q in range(n * 3): t = g.random(); x, y = pol(A + (B - A) * t, .62 + g.uniform(-.24, .26)); r = R * g.uniform(.022, .036); peony(d._image, x, y, r, (190, 70, 100), (240, 190, 200), (252, 240, 236), g, 5, 1)
            for q in range(n):
                t = (q + .5) / n; x, y = pol(A + (B - A) * t, .61 + (.07 if q % 2 else -.05)); s = big * R * (1.12 - .9 * abs(t - .5)) * g.uniform(.82, 1.12); ink = [((150, 34, 70), (226, 120, 146), (252, 226, 228)), ((190, 104, 40), (244, 214, 160), (254, 250, 238)), ((120, 20, 56), (206, 74, 110), (244, 188, 202))][q % 3]; peony(d._image, x, y, s, *ink, g, 5 + q % 2, 3, g.uniform(.66, 1.), g.uniform(0, 6.28))
    def yellow(d, g):
        """pink-red flowers across the middle with three small birds (photo from Bo Sang)"""
        S = branch(d, [pol(205, .80), pol(200, .45), pol(150, .28), pol(95, .42), pol(62, .72)], 5, 3, hx('#4a3a1c'))
        for q in range(46): x, y = S[g.randrange(len(S))]; leaf(d, x + g.uniform(-.13, .13) * R, y + g.uniform(-.13, .13) * R, R * g.uniform(.10, .20), g.uniform(0, 6.28), g.choice(['#4d7a34', '#6a9440', '#2f6434']), g, .10, bend=g.uniform(-.35, .35))
        for q in range(34): x, y = S[int(g.uniform(.03, .99) * len(S))]; r = R * g.uniform(.050, .080); peony(d._image, x + g.uniform(-.17, .17) * R, y + g.uniform(-.17, .17) * R, r, (150, 24, 48), g.choice([(214, 62, 84), (226, 96, 112), (200, 44, 70)]), (250, 206, 200), g, 5, 1 + (q % 3 > 0), g.uniform(.62, 1.), g.uniform(0, 6.28))
        for q in range(20): x, y = S[g.randrange(len(S))]; r = R * .013; X, Y = x + g.uniform(-.24, .24) * R, y + g.uniform(-.24, .24) * R; d.ellipse((X - r, Y - r, X + r, Y + r), (206, 52, 70))
        for a, r, t in ((185, .52, .2), (150, .20, -.5), (98, .30, .3)): bird(d, *pol(a, r), R * .085, t, (238, 240, 240), (120, 134, 150), g)
    def river(d, g):
        """river village on the left half of a red canopy, dabbed with a loaded brush: trees, stilt houses, water (photo of a shop front in Bo Sang)"""
        A0, A1 = 292, 72; inner = lambda t: .17 + .07 * sin(t * 11) + .05 * sin(t * 23 + 1) + .55 * max(0, abs(t - .5) * 2 - .74) / .26; at = lambda t, u: pol(A0 + (A1 - A0) * t, inner(t) + (.945 - inner(t)) * u)
        def dab(x, y, r, col, sq=.6, a=0.): d.polygon(turn([(cos(q * 1.047) * r, sin(q * 1.047) * r * sq) for q in range(6)], a, x, y), col)
        for _ in range(9500): t = g.random(); u = 1 - g.random() ** 1.25 * 1.02; x, y = at(t, max(u, -.03)); dab(x, y, R * g.uniform(.012, .034), g.choice([(22, 34, 34), (30, 48, 44), (18, 26, 34), (40, 58, 50)]), .5, g.uniform(-.5, .5))
        S = spline([at(.05, .60), at(.20, .74), at(.34, .56), at(.50, .74), at(.66, .60), at(.80, .74), at(.94, .66)], 40)          # water
        for q, (x, y) in enumerate(S): w = R * (.045 + .060 * q / len(S) + .018 * sin(q * .11)); d.ellipse((x - w, y - w * .75, x + w, y + w * .75), (40, 56, 84))
        for _ in range(900): q = g.randrange(len(S)); x, y = S[q]; w = R * (.040 + .055 * q / len(S)); X, Y = x + g.uniform(-1, 1) * w, y + g.uniform(-.8, .8) * w; L = R * g.uniform(.010, .040); d.line((X - L, Y, X + L, Y + g.uniform(-2, 2)), lerp((52, 74, 108), (206, 216, 226), g.random() ** 1.7), g.choice([2, 3, 4]))
        def tree(x, y, h, lite):
            d.line((x, y, x + h * .05, y - h * .55), (52, 38, 28), max(2, int(h * .05)))
            for cs, n, r in (((20, 40, 30), 46, .085), ((52, 88, 48), 60, .062), (lite, 64, .044), (lerp(lite, (255, 252, 214), .55), 34, .030)):
                for _ in range(n): a = g.uniform(0, 6.28); q = g.random() ** .6; dab(x + cos(a) * q * h * .42 + (0 if n < 50 else -h * .05), y - h * .62 + sin(a) * q * h * .38 - (h * .07 if n in (64, 34) else 0), h * r * g.uniform(.6, 1.3), lerp(cs, (20, 40, 30), g.uniform(0, .25)), .55, g.uniform(-.7, .7))
        def house(x, y, h, m=1):
            T = lambda P: [(x + m * p * h, y + q * h) for p, q in P]
            for p in (-.42, -.14, .16, .44): d.line(T([(p, .0), (p, .50)]), (44, 32, 26), max(2, int(h * .045)))
            d.polygon(T([(-.46, -.34), (.18, -.34), (.18, .06), (-.46, .06)]), (120, 84, 56)); d.polygon(T([(.18, -.34), (.50, -.30), (.50, .04), (.18, .06)]), (78, 54, 40)); d.rectangle((*sorted((T([(-.20, 0)])[0][0], T([(-.06, 0)])[0][0])), 0, 0)[:0] or (min(T([(-.22, 0)])[0][0], T([(-.05, 0)])[0][0]), y - .24 * h, max(T([(-.22, 0)])[0][0], T([(-.05, 0)])[0][0]), y + .05 * h), (40, 28, 24))
            for q in range(5): d.line(T([(-.46 + .16 * q, -.34), (-.46 + .16 * q, .06)]), (92, 62, 42), 2)
            d.polygon(T([(-.62, -.28), (-.34, -.82), (.34, -.82), (.26, -.28)]), (150, 112, 84)); d.polygon(T([(.34, -.82), (.64, -.24), (.26, -.28)]), (84, 58, 48)); d.line(T([(-.36, -.83), (.36, -.83)]), (236, 224, 200), max(2, int(h * .035)))
            for q in range(7): d.line(T([(-.34 + .10 * q, -.80), (-.60 + .135 * q, -.30)]), lerp((150, 112, 84), (244, 232, 210), .25 + .5 * (q % 2)), max(1, int(h * .018)))
            d.line(T([(-.60, .07), (.56, .05)]), (206, 178, 140), max(2, int(h * .03)))
        G = [(206, 196, 92), (226, 214, 130), (170, 186, 84), (232, 226, 176)]
        for t in (.06, .13, .22, .30, .39, .47, .56, .64, .73, .82, .90, .95): tree(*at(t, g.uniform(.10, .30)), R * g.uniform(.20, .29) * (1 if .12 < t < .9 else .7), g.choice(G))
        for t, u, h, m in ((.16, .56, .17, 1), (.24, .60, .13, -1), (.55, .42, .13, 1), (.72, .44, .19, -1), (.80, .46, .15, 1)): house(*at(t, u), R * h, m)
        for t in (.10, .20, .29, .45, .60, .69, .77, .87): tree(*at(t, g.uniform(.84, .98)), R * g.uniform(.13, .20), g.choice(G))
        for t in (.36, .42, .50, .66, .86): x, y = at(t, .52); d.polygon(turn([(-1, .3), (-.7, -.4), (-.1, -.7), (.6, -.35), (1, .3)], 0, x, y, R * .045), (118, 104, 92)); d.polygon(turn([(-.7, -.4), (-.1, -.7), (.2, -.1), (-.5, .1)], 0, x, y, R * .045), (222, 208, 186))
        for q in (.22, .52, .78): x, y = S[int(q * len(S))]; d.polygon(turn([(-1, -.1), (-.8, .22), (.8, .22), (1.05, -.16), (.7, .02), (-.7, .02)], .08, x, y, R * .070), (70, 46, 32)); d.line(turn([(-.2, 0), (-.25, -.7)], 0, x, y, R * .070), (240, 226, 200), 3)
        for _ in range(420): t = g.random(); x, y = at(t, g.uniform(-.10, .05)); dab(x, y, R * g.uniform(.006, .014), g.choice(G + [(60, 96, 52)]), .6, g.uniform(-.8, .8))
    def green(d, g):
        """cherry branch, bamboo, two cranes and a red sun; black scalloped border (photo from Bo Sang)"""
        k_ = hx('#17231a'); n = 48
        for r, w in ((.90, 9), (.86, 4)): ring(d, r, '#17231a', w)
        for i in range(n):
            a = i * 360 / n; b = [pol(a + 360 / n * t, .985 - .050 * sin(pi * t)) for t in [q / 10 for q in range(11)]]; d.line(b, k_, int(W * .007)); x, y = pol(a + 180 / n, .955); r = R * .010; d.ellipse((x - r * .7, y - r * .7, x + r * .7, y + r * .7), k_)
        x, y = pol(48, .56); r = R * .085; d.ellipse((x - r, y - r, x + r, y + r), (188, 40, 36))
        for q in range(9): x, y = pol(-80 + q * 21, .5 + .22 * (q % 3) / 2); [leaf(d, x, y, R * g.uniform(.12, .2), 1.2 + g.uniform(-1.1, 1.1), '#2d6a3c', g, .09) for _ in range(5)]
        S = branch(d, [pol(196, .84), pol(186, .56), pol(200, .36), pol(150, .22), pol(110, .20), pol(60, .30), pol(30, .56), pol(-4, .74)], 17, 5, k_); S += branch(d, [pol(186, .56), pol(160, .62), pol(128, .70)], 8, 3, k_) + branch(d, [pol(200, .36), pol(232, .50), pol(246, .70)], 8, 3, k_) + branch(d, [pol(30, .56), pol(52, .66), pol(70, .72)], 6, 2, k_)
        for q in range(96): x, y = S[g.randrange(len(S))]; peony(d._image, x + g.gauss(0, .055) * R, y + abs(g.gauss(0, .09)) * R, R * g.uniform(.020, .036), (200, 80, 70), (244, 206, 196), (253, 248, 240), g, 5, 1, g.uniform(.7, 1.), g.uniform(0, 6.28))
        crane(d, *pol(-122, .46), R * .15, .1); crane(d, *pol(-62, .50), R * .14, 2.9, -1)
    def blue(d, g):
        """orchids and leaves with white outlines on a deep violet blue"""
        w = (240, 238, 232); ring(d, .95, '#cfc6e6', 3)
        for A, sg in ((200, 1), (20, -1)):
            S = branch(d, [pol(A, .92), pol(A - 12 * sg, .62), pol(A - 38 * sg, .56), pol(A - 66 * sg, .74)], 5, 2, w)
            for q in range(11): x, y = S[int((q + .5) / 11 * len(S) * .8)]; leaf(d, x, y, R * g.uniform(.20, .31), math.radians(A + 180) + g.uniform(-1.5, 1.5), g.choice(['#2f7a44', '#3f8c4a', '#276440']), g, .19, w, g.uniform(-.2, .2))
            for t, s in ((.18, 1.), (.40, .85), (.60, .7), (.78, .5)):
                x, y = S[int(t * len(S))]; x += g.uniform(-.05, .05) * R; y += g.uniform(-.05, .05) * R; r = R * .155 * s; a0 = g.uniform(-.5, .5) - 1.57
                for i, (da, ln, wd) in enumerate(((1.57 + .6, .95, .28), (1.57 - .6, .95, .28), (3.14 + 1.57, .95, .27), (0, 1.02, .46), (3.14, 1.02, .46))): paintpetal(d, x, y, r * ln, wd, a0 + da + 1.57, (250, 226, 238), (196, 92, 168) if A == 200 else (226, 104, 62), .0, g, w)
                paintpetal(d, x, y, r * .62, .42, a0 + 3.14, (246, 210, 90), (140, 34, 96), .1, g, w)
    cell(0, '#b02c22', red); cell(1, '#c42a20', river); cell(2, '#5a9a4a', green); cell(3, '#3a3a86', blue); return o
# ------------------------------------------------------------------ gold paper
def flame(L, w, curl=.25, n=16):
    """kanok flame from (0,0) up +x, bending to +y"""
    U = [i / n for i in range(n + 1)]; h = [w * (u ** .5) * (1 - u) ** .8 * 2.1 for u in U]; m = [(u, curl * u * u) for u in U]; return [((u) * L, (y + q) * L) for (u, y), q in zip(m, h)] + [((u) * L, (y - q) * L) for (u, y), q in list(zip(m, h))[::-1]]
def gold(N=1024, k=3):
    n = N // 4 * k; o = Image.new('L', (N, N)); 
    def cell(i, j, fn, wi=1): im = Image.new('L', (n * wi, n)); d = ImageDraw.Draw(im); fn(d, n / 2 * wi, n / 2, n); o.paste(im.resize((N // 4 * wi, N // 4), Image.LANCZOS), (i * N // 4, j * N // 4))
    def star4(d, x, y, s, f=255):
        for q in range(8):
            a = q * pi / 4; big = q % 2 == 0; L0 = .47 if big else .33
            for m in (1, -1):
                for L, w, cu, t in ((L0, .11, .05, .10), (L0 * .74, .12, .55, .30)): d.polygon(turn([(p, z * m) for p, z in flame(L * s, w, cu)], a + m * t, x, y), f)
        for q in range(8): a = q * pi / 4; L0 = .47 if q % 2 == 0 else .33; d.polygon(turn([(.13 * s, 0), (L0 * .52 * s, .020 * s), (L0 * .80 * s, 0), (L0 * .52 * s, -.020 * s)], a, x, y), 0)
        for r, c in ((.125, 0), (.105, f), (.066, 0), (.045, f)): d.ellipse((x - r * s, y - r * s, x + r * s, y + r * s), c)
    def prajam(d, x, y, n): star4(d, x, y, n * .98)
    def corner(d, x, y, n):
        e = n * .47; d.polygon([(x, y - e), (x + e, y), (x, y + e), (x - e, y)], 255); t = n * .415; d.polygon([(x, y - t), (x + t, y), (x, y + t), (x - t, y)], 0); star4(d, x, y, n * .74)
        for q in range(4):
            for m in (1, -1): d.polygon(turn([(p, z * m) for p, z in flame(n * .30, .16, .35)], q * pi / 2 + pi / 4 + m * .5, x + n * .30 * cos(q * pi / 2 + pi / 4), y + n * .30 * sin(q * pi / 2 + pi / 4)), 255)
    def rosette(d, x, y, n):
        for i in range(16): d.polygon(turn(petal(.17), i * pi / 8, x, y, n * .47), 255); d.line(turn([(.18, 0), (.36, 0)], i * pi / 8, x, y, n * 1.), 0, max(2, n // 90))
        for r, c in ((.20, 0), (.175, 255), (.10, 0), (.07, 255)): d.ellipse((x - r * n, y - r * n, x + r * n, y + r * n), c)
    def band1(d, x, y, n):                                                   # a row of standing kanok between two rules
        W = 2 * x; m = 16; s = W / m; d.rectangle((0, n * .02, W, n * .10), 255); d.rectangle((0, n * .90, W, n * .98), 255); d.rectangle((0, n * .14, W, n * .165), 255)
        for i in range(m):
            X = (i + .5) * s; Y = n * .90
            for q in (1, -1): [d.polygon(turn([(p, z * q) for p, z in flame(n * L, w, cu)], -pi / 2 + q * t, X, Y), 255) for L, w, cu, t in ((.70, .075, .03, .02), (.46, .085, .45, .30), (.30, .10, .75, .62))]
            d.polygon(turn([(.06 * n, 0), (.20 * n, .018 * n), (.40 * n, 0), (.20 * n, -.018 * n)], -pi / 2, X, Y), 0); r = n * .028; [d.ellipse((i * s + e - r, n * .56 - r, i * s + e + r, n * .56 + r), 255) for e in ((0, W) if i == 0 else (0,))]
    def band2(d, x, y, n):                                                   # lozenges and dots
        W = 2 * x; m = 16; s = W / m
        for a, b in ((.10, .16), (.20, .225), (.775, .80), (.84, .90)): d.rectangle((0, n * a, W, n * b), 255)
        for i in range(m): X = (i + .5) * s; e = s * .46; d.polygon([(X, y - n * .24), (X + e, y), (X, y + n * .24), (X - e, y)], 255); e *= .62; d.polygon([(X, y - n * .15), (X + e, y), (X, y + n * .15), (X - e, y)], 0); r = s * .13; d.ellipse((X - r, y - r, X + r, y + r), 255); r = s * .07; [d.ellipse((i * s - r, y + q * n * .19 - r, i * s + r, y + q * n * .19 + r), 255) for q in (-1, 1)]; [d.ellipse((i * s - r + W * (i == 0), y + q * n * .19 - r, i * s + r + W * (i == 0), y + q * n * .19 + r), 255) for q in (-1, 1)]
    def crown(d, x, y, n, foot=False):                                       # head and foot of a paper tung
        P = []
        for i in range(161):                                                 # stepped outline of five lobes, each with a turned-up tip
            t = i / 160; k = t * 5; e = k % 1; P.append((-(.42 * (1 - t) ** .75 + .055 * (1 - t * .6) * (e ** .6 * (1 - e) ** 1.6 * 4.2 - .35)), .48 - .96 * t - .035 * e * (1 - t)))
        P = P + [(-a, b) for a, b in P[::-1]]; S = -1 if foot else 1; d.polygon([(x + a * n, y + S * b * n) for a, b in P], 255)
        for m in (1, -1):
            for L, w, a, cu, Y in ((.50, .07, .04, .05, .38), (.44, .08, .34, .4, .38), (.32, .09, .72, .55, .40), (.24, .09, .10, .3, -.02)): Q = turn([(p, z * m) for p, z in flame(L * n, w, cu)], -S * pi / 2 + m * a * S, x, y + S * Y * n); d.line(Q + Q[:1], 0, max(2, n // 110))
        d.line([(x - .36 * n, y + S * .43 * n), (x + .36 * n, y + S * .43 * n)], 0, n // 80)
    def tri(d, x, y, n):                                                     # corner ornament
        for L, cu, a in ((.95, -.10, .06), (.95, .10, pi / 2 - .06), (.74, .30, .22), (.74, -.30, pi / 2 - .22), (.58, .45, .50), (.58, -.45, pi / 2 - .50), (.60, 0, pi / 4)): d.polygon(turn(flame(n * L, .075, cu), a, n * .05, n * .05), 255)
        d.line([(n * .025, n * .96), (n * .025, n * .025), (n * .96, n * .025)], 255, n // 36)
    def diamond(d, x, y, n): e = n * .46; d.polygon([(x, y - e), (x + e * .72, y), (x, y + e), (x - e * .72, y)], 255); e *= .74; d.polygon([(x, y - e), (x + e * .72, y), (x, y + e), (x - e * .72, y)], 0); star4(d, x, y, n * .46)
    def drop(d, x, y, n):
        for q in (1, -1): [d.polygon(turn([(p, z * q) for p, z in flame(n * L, w, cu)], -pi / 2 + q * t, x, n * .97), 255) for L, w, cu, t in ((.94, .085, .02, .015), (.62, .09, .35, .22), (.40, .10, .65, .50))]
        d.polygon(turn([(.10 * n, 0), (.28 * n, .022 * n), (.60 * n, 0), (.28 * n, -.022 * n)], -pi / 2, x, n * .97), 0)
    def fretted(d, x, y, n):                                                 # pierced square, repeats
        d.rectangle((0, 0, n, n), 255); [d.ellipse((x + n * .27 * cos(q * pi / 4) - n * .07, y + n * .27 * sin(q * pi / 4) - n * .07, x + n * .27 * cos(q * pi / 4) + n * .07, y + n * .27 * sin(q * pi / 4) + n * .07), 0) for q in range(8)]; d.ellipse((x - n * .12, y - n * .12, x + n * .12, y + n * .12), 0); [d.polygon([(a, b), (a + n * .13 * s, b + n * .04 * t), (a + n * .17 * s, b + n * .17 * t), (a + n * .04 * s, b + n * .13 * t)], 0) for a, b, s, t in ((n * .04, n * .04, 1, 1), (n * .96, n * .04, -1, 1), (n * .04, n * .96, 1, -1), (n * .96, n * .96, -1, -1))]
    cell(0, 0, prajam); cell(1, 0, corner); cell(2, 0, rosette); cell(3, 0, diamond); cell(0, 1, band1, 4); cell(0, 2, band2, 4); cell(0, 3, crown); cell(1, 3, tri); cell(2, 3, drop); cell(3, 3, fretted); return o
# ------------------------------------------------------------------ price cards and signs
R_, B_, K_, G_, W_, Y_ = '#b8241c', '#1c3f94', '#26221f', '#1d6a3a', '#f2efe6', '#f0d23a'
CARDS = [  # name, width, height, paper, frame, lines (text, font, share of the height, colour, y)
    ('saiua', 300, 200, W_, R_, [('ไส้อั่ว', 'jas', .42, R_, .30), ('โลละ 320 บาท', 'hand', .32, B_, .72)]), ('namphrik', 300, 200, W_, R_, [('น้ำพริกหนุ่ม', 'jas', .34, G_, .30), ('ถุงละ 40 บาท', 'hand', .32, B_, .72)]), ('khaepmu', 300, 200, W_, R_, [('แคบหมู', 'jas', .42, R_, .30), ('ถุงละ 35 บาท', 'hand', .32, B_, .72)]), ('muyo', 300, 200, W_, R_, [('หมูยอ', 'jas', .42, R_, .30), ('ท่อนละ 50', 'hand', .34, B_, .72)]),
    ('kaiyang', 300, 200, W_, R_, [('ไก่ย่าง', 'jas', .42, R_, .30), ('ไม้ละ 20 บาท', 'hand', .32, B_, .72)]), ('khaoniao', 300, 200, W_, R_, [('ข้าวเหนียว', 'jas', .36, G_, .30), ('ห่อละ 10 บาท', 'hand', .32, B_, .72)]),
    ('mango', 240, 200, '#f6e98a', None, [('มะม่วง', 'hand', .42, B_, .30), ('โลละ 40', 'hand', .42, R_, .72)]), ('longan', 240, 200, '#f6e98a', None, [('ลำไย', 'hand', .42, B_, .30), ('โลละ 50', 'hand', .42, R_, .72)]), ('orange', 240, 200, '#f6e98a', None, [('ส้ม', 'hand', .42, B_, .30), ('3 โล 100', 'hand', .42, R_, .72)]), ('durian', 240, 200, W_, None, [('หมอนทอง', 'hand', .38, B_, .28), ('หวาน มัน', 'hand', .38, B_, .70)]), ('mangosteen', 240, 200, '#f6e98a', None, [('มังคุด', 'hand', .42, B_, .30), ('โลละ 60', 'hand', .42, R_, .72)]), ('strawberry', 240, 200, W_, None, [('สตรอว์เบอร์รี่', 'hand', .32, R_, .30), ('ถาดละ 80', 'hand', .40, B_, .72)]), ('b20', 200, 200, W_, None, [('20', 'hand', .72, R_, .42), ('บาท', 'hand', .26, B_, .84)]), ('b100', 200, 200, '#f6e98a', None, [('100', 'hand', .62, R_, .40), ('ทุกชิ้น', 'hand', .28, B_, .82)]), ('b199', 200, 200, W_, None, [('199', 'hand', .62, R_, .40), ('บาท', 'hand', .28, B_, .82)]), ('b350', 200, 200, W_, None, [('350', 'hand', .62, R_, .40), ('บาท', 'hand', .28, B_, .82)]),
    ('b_saiua', 900, 200, R_, None, [('ไส้อั่วแม่คำแก้ว', 'lily', .50, '#fff2c8', .38), ('แคบหมู  น้ำพริกหนุ่ม  ของฝากเชียงใหม่', 'bold', .24, W_, .80)]), ('b_flower', 700, 200, '#f4f0e4', None, [('ดอกไม้สด  พวงมาลัย', 'lily', .42, '#b02a6a', .36), ('กาดดอกไม้ ต้นลำไย', 'bold', .28, G_, .78)]), ('b_cloth', 700, 200, '#26356e', None, [('ผ้าชาวเขา เสื้อปัก กระเป๋า', 'lily', .34, '#f4e6a0', .36), ('งานฝีมือ ทำเองทุกชิ้น', 'bold', .28, W_, .78)]), ('b_lantern', 700, 200, '#f4f0e4', None, [('โคมล้านนา  โคมไฟผ้า', 'lily', .42, R_, .36), ('รับสั่งทำ', 'bold', .28, K_, .78)]), ('b_sin', 700, 200, '#7a1f3a', None, [('ผ้าซิ่นตีนจก  ผ้าทอมือ', 'lily', .40, '#f2d58a', .36), ('แม่แจ่ม  สันกำแพง', 'bold', .28, W_, .78)]), ('b_fruit', 700, 200, '#2a7a40', None, [('ผลไม้สด  ชิมก่อนซื้อ', 'lily', .42, '#fff2a0', .36), ('หวาน กรอบ อร่อย', 'bold', .28, W_, .78)]),
    ('menu', 420, 560, '#2b3a33', '#7a5a38', [('วันนี้มี', 'jas', .10, Y_, .10), ('ไส้อั่ว ........ 40', 'hand', .10, W_, .25), ('แคบหมู ....... 35', 'hand', .10, W_, .38), ('น้ำพริกหนุ่ม .. 40', 'hand', .10, W_, .51), ('ข้าวเหนียว ... 10', 'hand', .10, W_, .64), ('แกงฮังเล ..... 60', 'hand', .10, W_, .77), ('ขอบคุณเจ้า', 'jas', .09, '#f0a8b8', .91)]),
]
def zodiac(N=2048, k=2):
    """gold prints on the one-colour tung: the twelve animals of the Lanna years (the elephant stands for the last one), 4 x 4 cells; then corner ornament, crown, tail flame, band"""
    S = N // 4 * k; out = Image.new('L', (S * 4, S * 4), 0)
    class Pen:
        def __init__(s, c): s.i = Image.new('L', (S, S), 0); s.d = ImageDraw.Draw(s.i); s.c = c
        def xy(s, x, y): return (x + 1) * S / 2, (1 - y) * S / 2
        def limb(s, P, W, f=255):                                              # stroke with changing width through the points
            Q = spline(P, 70); n = len(Q)
            for i, (x, y) in enumerate(Q):
                t = i / (n - 1) * (len(W) - 1); j = min(int(t), len(W) - 2); r = (W[j] + (W[j + 1] - W[j]) * (t - j)) * S / 2; X, Y = s.xy(x, y); s.d.ellipse((X - r, Y - r, X + r, Y + r), f)
        def oval(s, x, y, a, b, ang=0, f=255): q = [(a * cos(t / 40 * 6.2832), b * sin(t / 40 * 6.2832)) for t in range(40)]; c, e = cos(math.radians(ang)), sin(math.radians(ang)); s.d.polygon([s.xy(x + p * c - r * e, y + p * e + r * c) for p, r in q], f)
        def poly(s, P, f=255): s.d.polygon([s.xy(*p) for p in P], f)
        def cut(s, P, w=.012): s.limb(P, [w * .4, w, w * .4], 0)
        def leg(s, x, y, L, w, bend=.05, hind=False): g = -.60; s.limb([(x, y), (x + (bend if hind else -bend * .5), (y + g) / 2 + .02), (x + (0 if hind else 0), g + .05)], [w * 1.5, w * .85, w * .62]); s.oval(x - .025, g + .035, w * 1.15, .038)
        def curl(s, x, y, r, a=0, w=.02, m=1): s.limb([(x + m * r * (1 - t / 14) * cos(a + t * .55), y + r * (1 - t / 14) * sin(a + t * .55)) for t in range(12)], [w, w * .8, w * .4])
    def quad(p, cy=-.02, rx=.42, ry=.19, lw=.055, x0=-.27, x1=.30, chest=1.):
        p.oval(.02, cy, rx, ry); p.oval(x0 + .02, cy + .02, ry * 1.05 * chest, ry * 1.12 * chest); p.oval(x1 + .02, cy + .02, ry * 1.05, ry * 1.10)
        for q, h in ((x0 - .05, 0), (x0 + .09, 0), (x1 - .02, 1), (x1 + .13, 1)): p.leg(q, cy - .06, 0, lw, .06, bool(h))
        p.cut([(x0 + .13, cy + .15), (x0 + .20, cy), (x0 + .12, cy - .14)]); p.cut([(x1 - .13, cy + .13), (x1 - .17, cy), (x1 - .08, cy - .14)])
    A = [Pen(i) for i in range(16)]
    p = A[0]; p.oval(.10, -.18, .38, .26, 8); p.oval(-.32, -.10, .20, .145, 18); p.limb([(-.40, -.10), (-.58, -.19), (-.66, -.22)], [.10, .05, .02]); p.oval(-.27, .08, .085, .095); p.oval(-.17, .06, .07, .085); p.limb([(.44, -.24), (.70, -.36), (.78, -.10), (.62, .10), (.74, .28)], [.045, .035, .028, .02, .008]); [p.leg(x, -.34, 0, .045) for x in (-.18, -.06, .20, .32)]; p.oval(-.43, -.07, .018, .018, 0, 0); p.cut([(.02, -.02), (.06, -.18), (.16, -.34)])
    p = A[1]; quad(p, .02, .46, .22, .062); p.limb([(-.30, .12), (-.46, .16), (-.56, .12)], [.18, .14, .11]); p.oval(-.60, .06, .13, .095, 30); p.limb([(-.52, .18), (-.46, .36), (-.60, .50)], [.035, .028, .006]); p.limb([(-.58, .18), (-.70, .34), (-.62, .50)], [.035, .026, .006]); p.oval(-.45, .16, .09, .035, -20); p.limb([(.46, .08), (.58, -.06), (.56, -.36)], [.03, .018, .018]); p.oval(.56, -.40, .035, .07); p.oval(-.22, .22, .13, .09); p.oval(-.62, .09, .016, .016, 0, 0)
    p = A[2]; quad(p, .00, .44, .18, .062); p.oval(-.48, .16, .17, .155); p.oval(-.60, .09, .085, .07); p.oval(-.56, .31, .05, .05); p.oval(-.38, .31, .05, .05); p.limb([(-.32, .08), (-.40, .12)], [.17, .15]); p.limb([(.44, .06), (.66, .10), (.62, .38), (.46, .44), (.50, .56)], [.035, .032, .030, .026, .014]); [p.cut([(x, .17), (x + .035, .06), (x + .01, -.05)], .020) for x in (-.18, -.09, .0, .09, .18, .27, .36)]; [p.cut([(-.42 + i * .05, .26 - i * .03), (-.36 + i * .04, .18 - i * .03)], .014) for i in range(3)]; p.oval(-.55, .17, .018, .018, 0, 0)
    p = A[3]; p.oval(.14, -.22, .34, .27, 10); p.oval(-.18, -.14, .20, .22); p.oval(-.32, .10, .165, .13, 10); p.limb([(-.28, .18), (-.18, .40), (-.16, .62)], [.045, .06, .018]); p.limb([(-.22, .16), (-.04, .34), (.04, .54)], [.045, .055, .016]); p.oval(.48, -.24, .075, .075); p.limb([(.18, -.40), (.02, -.50), (-.12, -.55)], [.09, .06, .035]); p.leg(-.26, -.24, 0, .045); p.leg(-.16, -.24, 0, .045); p.oval(-.38, .12, .018, .018, 0, 0); p.cut([(.02, .0), (.0, -.20), (.10, -.36)])
    p = A[4]; B = [(.62, -.10), (.44, .12), (.24, -.14), (.02, -.40), (-.16, -.10), (-.06, .14), (-.30, .32)]; p.limb([(.76, .16)] + B, [.008, .05, .075, .09, .10, .10, .095, .09]); p.oval(-.38, .34, .15, .085, 12); p.limb([(-.40, .30), (-.56, .26), (-.62, .30)], [.05, .03, .012]); [p.limb([(-.30, .38), (-.22 + i * .05, .56 + .03 * i), (-.34 + i * .10, .70 - i * .02)], [.05, .03, .006]) for i in range(3)]; Q = spline([(.76, .16)] + B, 12); [p.poly([(x - .03, y + .05), (x + .05, y + .16), (x + .05, y + .04)]) for x, y in Q[14:80:6]]; [p.oval(x, y, .030, .012, 40, 0) for x, y in Q[12:80:4]]; p.oval(-.42, .37, .018, .018, 0, 0)
    p = A[5]; p.limb([(.66, .02), (.52, -.22), (.26, -.10), (.10, -.34), (-.16, -.44), (-.40, -.28), (-.24, -.08), (.02, -.04), (.06, .20), (-.16, .34), (-.36, .30)], [.010, .035, .055, .065, .072, .075, .075, .07, .06, .05, .045]); p.oval(-.40, .31, .105, .062, 10); p.limb([(-.48, .30), (-.62, .28)], [.010, .006]); p.oval(-.43, .33, .016, .016, 0, 0); Q = spline([(.26, -.10), (.10, -.34), (-.16, -.44), (-.40, -.28), (-.24, -.08), (.02, -.04), (.06, .20)], 9); [p.oval(x, y, .022, .030, 0, 0) for x, y in Q[2:52:3]]
    p = A[6]; quad(p, .04, .42, .175, .048); p.limb([(-.28, .10), (-.42, .30), (-.50, .44)], [.17, .12, .09]); p.limb([(-.48, .46), (-.62, .34), (-.70, .24)], [.085, .06, .045]); p.poly([(-.50, .50), (-.46, .64), (-.42, .50)]); p.limb([(.44, .12), (.62, .06), (.64, -.18), (.58, -.42)], [.03, .055, .055, .010]); [p.limb([(-.42 + i * .045, .50 - i * .085), (-.32 + i * .04, .46 - i * .08), (-.27 + i * .04, .36 - i * .07)], [.03, .025, .006]) for i in range(5)]; p.oval(-.53, .42, .015, .015, 0, 0); p.cut([(-.05, .20), (.0, .12), (.10, .21)], .014)
    p = A[7]; quad(p, .00, .38, .175, .042); p.limb([(-.26, .08), (-.38, .22), (-.44, .30)], [.14, .10, .08]); p.oval(-.50, .28, .125, .072, 28); p.limb([(-.58, .20), (-.56, .06)], [.025, .006]); p.limb([(-.44, .36), (-.32, .52), (-.16, .50)], [.032, .024, .006]); p.limb([(-.48, .36), (-.40, .56), (-.26, .60)], [.030, .022, .006]); p.oval(-.38, .28, .075, .028, -25); p.limb([(.38, .12), (.50, .22), (.48, .10)], [.045, .035, .008]); p.oval(-.51, .31, .015, .015, 0, 0)
    p = A[8]; p.limb([(.18, -.42), (.20, -.10), (-.02, .16)], [.20, .185, .14]); p.oval(-.10, .34, .155, .15); p.oval(-.18, .29, .085, .075); p.oval(.05, .36, .045, .055); p.limb([(-.06, .12), (-.30, .02), (-.44, .20), (-.50, .30)], [.06, .046, .040, .034]); p.limb([(.02, .08), (-.16, -.14), (-.34, -.20)], [.055, .044, .034]); p.limb([(.16, -.44), (-.14, -.22), (-.20, -.54)], [.10, .07, .045]); p.oval(-.26, -.58, .10, .035); p.limb([(.30, -.46), (.62, -.44), (.62, -.08), (.44, .10), (.56, .28)], [.03, .028, .026, .022, .010]); p.oval(-.19, .36, .017, .017, 0, 0); p.oval(-.54, .36, .055, .07)
    p = A[9]; p.oval(.02, -.06, .30, .20, 14); p.limb([(-.18, .04), (-.30, .26), (-.32, .40)], [.15, .09, .065]); p.oval(-.34, .43, .085, .072); p.poly([(-.40, .45), (-.54, .40), (-.40, .38)]); [p.oval(-.38 + i * .055, .53 + .012 * (i % 2), .034, .055) for i in range(4)]; p.oval(-.38, .32, .03, .06); [p.limb([(.22, .02), (.40 + .05 * i, .30 - .05 * i), (.62, .26 - .17 * i), (.70 - .02 * i, .04 - .18 * i)], [.05, .042, .034, .008]) for i in range(4)]; [p.limb([(x, -.20), (x + .02, -.40), (x, -.58)], [.05, .018, .016]) for x in (-.04, .10)]; [p.limb([(x, -.58), (x + e, -.61)], [.014, .008]) for x in (-.04, .10) for e in (-.10, -.05, .06)]; p.cut([(-.06, .06), (.10, -.06), (.24, -.04)], .014); p.cut([(-.04, -.02), (.08, -.12), (.20, -.10)], .012); p.oval(-.36, .45, .014, .014, 0, 0)
    p = A[10]; quad(p, .00, .38, .155, .046); p.limb([(-.26, .06), (-.38, .20)], [.14, .11]); p.oval(-.44, .28, .125, .105); p.limb([(-.48, .25), (-.62, .22)], [.065, .042]); p.poly([(-.42, .34), (-.34, .50), (-.30, .32)]); p.poly([(-.50, .36), (-.46, .50), (-.40, .36)]); p.limb([(.38, .10), (.56, .20), (.58, .38), (.46, .40)], [.042, .038, .030, .010]); p.oval(-.47, .30, .015, .015, 0, 0)
    p = A[11]; quad(p, .04, .46, .27, .085, -.22, .30, .95); p.oval(-.44, .20, .20, .20); p.limb([(-.54, .20), (-.68, .0), (-.70, -.26), (-.60, -.44), (-.50, -.38)], [.10, .075, .055, .042, .022]); p.limb([(-.54, .06), (-.70, .02), (-.80, .10)], [.026, .022, .006], 255); p.oval(-.30, .18, .12, .17, 10); p.cut([(-.38, .32), (-.42, .16), (-.34, .02), (-.24, .02)], .014); p.limb([(.48, .14), (.56, -.02), (.54, -.24)], [.022, .014, .020]); p.oval(-.52, .26, .016, .016, 0, 0)
    p = A[12]; p.poly([(-1, 1), (.72, 1), (.40, .86), (-.60, .84), (-.84, .60), (-.86, -.40), (-1, -.72)]); [p.curl(x, y, r, a, .034, m) for x, y, r, a, m in ((-.50, .56, .20, 1.2, 1), (-.10, .66, .16, 1.4, 1), (.22, .74, .12, 1.4, 1), (-.62, .14, .16, .4, 1), (-.70, -.16, .12, .4, 1))]; p.limb([(-.60, .60), (-.30, .30), (-.16, .02), (-.26, -.10)], [.05, .06, .03, .008])
    p = A[13]; p.poly([(x, y) for x, y in spline([(-.92, -1), (-.86, -.62), (-.52, -.50), (-.62, -.18), (-.34, .02), (-.36, .34), (-.12, .54), (0, 1), (.12, .54), (.36, .34), (.34, .02), (.62, -.18), (.52, -.50), (.86, -.62), (.92, -1)], 160)]); [p.limb([(m * .30, -.60), (m * .16, -.30), (m * .06, .06), (0, .40)], [.018, .022, .02, .008], 0) for m in (-1, 1)]; p.oval(0, -.62, .13, .16, 0, 0); p.oval(0, -.62, .07, .10)
    p = A[14]; p.poly([(x, -y) for x, y in spline([(-.92, -1), (-.90, -.50), (-.50, -.42), (-.58, -.04), (-.22, .10), (-.26, .46), (0, 1), (.26, .46), (.22, .10), (.58, -.04), (.50, -.42), (.90, -.50), (.92, -1)], 160)]); [p.curl(m * .30, .52, .20, 1.5, .022, m) for m in ()]; [p.limb([(m * .44, .70), (m * .20, .40), (0, .0)], [.02, .024, .008], 0) for m in (-1, 1)]
    p = A[15]; p.poly([(-1, .22), (1, .22), (1, .14), (-1, .14)]); p.poly([(-1, -.14), (1, -.14), (1, -.22), (-1, -.22)]); [p.oval(-.875 + i * .25, 0, .085, .10) for i in range(8)]
    for q in A:                                                                 # each animal as large as its field allows: 94 % of the width, 68 % of the height, standing in the middle
        if q.c < 12: b = q.i.getbbox(); f = min(.94 * S / (b[2] - b[0]), .68 * S / (b[3] - b[1])); c = q.i.crop(b); c = c.resize((round(c.width * f), round(c.height * f)), Image.LANCZOS); q.i = Image.new('L', (S, S), 0); q.i.paste(c, ((S - c.width) // 2, (S - c.height) // 2))
        out.paste(q.i, (q.c % 4 * S, q.c // 4 * S))
    return out.resize((N, N), Image.LANCZOS)
def cards(W=2048, H=1024):
    im = Image.new('RGB', (W, H), hx('#e8e4da')); rc = {}; x = y = 6; row = 0; g = random.Random(5)
    for n, w, h, bg, fr, L in sorted(CARDS, key=lambda c: (-c[2], -c[1])):
        w, h = round(w * .78), round(h * .78)
        if x + w + 6 > W: x = 6; y += row + 8; row = 0
        assert y + h <= H, n; q = 3; c = Image.new('RGB', (w * q, h * q), hx(bg)); d = ImageDraw.Draw(c)
        if fr: d.rectangle((0, 0, w * q - 1, h * q - 1), outline=hx(fr), width=int((.045 if n != 'menu' else .03) * h * q))
        for t, f, s, col, v in L: put(d, w * q / 2 + g.uniform(-.01, .01) * w * q, v * h * q, t, f, s * h * q * 1.25, hx(col), maxw=w * q * .88)
        if L[0][1] == 'hand' or n == 'menu':                                  # marker pen: slightly wavy, not quite level
            ph, am = g.uniform(0, 6), h * q * .008; c = c.transform(c.size, Image.MESH, [((i * w * q // 12, 0, (i + 1) * w * q // 12, h * q), sum(((X, Y) for X, Y in ((i * w * q // 12, int(am * sin(i * 1.3 + ph))), (i * w * q // 12, h * q + int(am * sin(i * 1.3 + ph))), ((i + 1) * w * q // 12, h * q + int(am * sin((i + 1) * 1.3 + ph))), ((i + 1) * w * q // 12, int(am * sin((i + 1) * 1.3 + ph))))), ())) for i in range(12)], Image.BILINEAR, fillcolor=hx(bg))
        im.paste(c.resize((w, h), Image.LANCZOS), (x, y)); rc[n] = [(x + 1) / W, (y + 1) / H, (w - 2) / W, (h - 2) / H]; x += w + 8; row = max(row, h)
    return im, rc
if __name__ == '__main__':
    a = sys.argv[1:] or ['umb', 'gold', 'cards']
    if 'umb' in a: umbrellas().save(D_ + '/props_umb.png')
    if 'zod' in a: zodiac().save(D_ + '/props_zod.png')
    if 'gold' in a: gold().save(D_ + '/props_gold.png')
    if 'cards' in a: im, rc = cards(); im.save(D_ + '/props_cards.png'); json.dump(rc, open(D_ + '/props.json', 'w'), indent=0)
