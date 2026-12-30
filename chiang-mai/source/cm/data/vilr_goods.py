"""Printed packaging for the village shops of cm/b_village.py. Every name and mark is invented. python cm/data/vilr_goods.py  (system Python with Pillow)
-> vilr_goods.png (colour), vilr_goods_m.png (red: roughness, green: creases, blue: height), vilr_goods.json (rectangles: u, v from the top, width, height)"""
import sys, os, math, random, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import city_text as Q
from PIL import Image, ImageDraw, ImageFont, ImageFilter
F_ = 'C:/Windows/Fonts/'; B, U, SR, SRI, HW, TH = (F_ + f for f in ('leelawdb.ttf', 'LeelawUI.ttf', 'georgiab.ttf', 'georgiai.ttf', 'segoeprb.ttf', 'upcib.ttf'))
N, K = 2048, 2; IMG, MAP, R = Image.new('RGB', (N, N), '#8a8478'), Image.new('RGB', (N, N), (180, 60, 128)), {}; g = random.Random(11)
def hx(c): return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(c, str) else tuple(c)
def mix(a, b, k): a, b = hx(a), hx(b); return tuple(int(p + (q - p) * k) for p, q in zip(a, b))
class Cell:
    """one printed face, drawn at double size in its own little picture"""
    def __init__(s, k, x, y, w, h, bg, rough=.7, crease=.3): s.k, s.x, s.y, s.w, s.h, s.bg = k, x, y, w, h, hx(bg); s.im = Image.new('RGB', (w * K, h * K), s.bg); s.d = ImageDraw.Draw(s.im); s.mm = Image.new('RGB', (w * K, h * K), (int(rough * 255), int(crease * 255), 128)); s.e = ImageDraw.Draw(s.mm); R[k] = (x / N, y / N, w / N, h / N)
    def p(s, *a): return [v * K for v in a]
    def pts(s, P): return [(x * K, y * K) for x, y in P]
    def rect(s, x0, y0, x1, y1, c, r=0, rough=None, out=None, wd=2):
        s.d.rounded_rectangle(s.p(x0, y0, x1, y1), r * K, hx(c) if c else None, hx(out) if out else None, int(wd * K))
        if rough is not None: s.e.rounded_rectangle(s.p(x0, y0, x1, y1), r * K, (int(rough * 255), 40, 140))
    def ell(s, x0, y0, x1, y1, c, out=None, wd=2): s.d.ellipse(s.p(x0, y0, x1, y1), hx(c) if c else None, hx(out) if out else None, int(wd * K))
    def poly(s, P, c): s.d.polygon(s.pts(P), hx(c))
    def line(s, P, c, wd=2): s.d.line(s.pts(P), hx(c), max(1, int(wd * K)), joint='curve')
    def grad(s, y0, y1, a, b): n = max(1, int((y1 - y0) * K)); [s.d.line((0, y0 * K + j, s.w * K, y0 * K + j), mix(a, b, j / n)) for j in range(n)]
    def t(s, cx, cy, tx, h, c, font=B, w=None, ang=0):
        """text centred on cx, cy, about h high, not wider than w"""
        w = (s.w * .86 if w is None else w) * K; z = h * K
        while z > 9:
            f = ImageFont.truetype(font, int(z)); l, tp, r, b = Q.box_(tx, f)
            if r - l <= w: break
            z *= .95
        if ang:
            q = Image.new('L', (r - l + 40, b - tp + 40)); Q.put(ImageDraw.Draw(q), (20 - l, 20 - tp), tx, 255, f); q = q.rotate(ang, expand=True, resample=Image.BICUBIC); s.im.paste(Image.new('RGB', q.size, hx(c)), (int(cx * K - q.size[0] / 2), int(cy * K - q.size[1] / 2)), q); return
        Q.put(s.d, (cx * K - (l + r) / 2, cy * K - (tp + b) / 2), tx, hx(c), f)
    def small(s, x0, y0, x1, n, c, h=4, gap=7):
        """lines of small print that nobody can read"""
        for i in range(n):
            x = x0
            while x < x1 - 4: q = g.uniform(5, 18); s.d.rectangle(s.p(x, y0 + i * gap, min(x + q, x1), y0 + i * gap + h * .5), hx(c)); x += q + 3
    def bar(s, x, y, w=44, h=20):
        s.d.rectangle(s.p(x - 3, y - 3, x + w + 3, y + h + 7), (244, 244, 240)); u = x
        while u < x + w: q = g.choice((1, 1, 2, 3)) * .8; s.d.rectangle(s.p(u, y, min(u + q, x + w), y + h), (25, 25, 25)); u += q + g.choice((1, 1.6, 2.4))
        s.small(x + 2, y + h + 2, x + w - 2, 1, '#333333', 4)
    def seal(s, y0, y1, wd=2.2):
        """welded end of a bag: fine ribs across"""
        x = 0; q = s.im.crop([int(v) for v in s.p(0, y0, s.w, y1)]); dk = Image.eval(q, lambda v: int(v * .78))
        while x < s.w: b = [int(v) for v in s.p(x, 0, min(x + wd * .5, s.w), y1 - y0)]; s.im.paste(dk.crop(b), (b[0], int(y0 * K))); s.e.rectangle(s.p(x, y0, x + wd * .5, y1), (90, 20, 60)); s.e.rectangle(s.p(x + wd * .5, y0, x + wd, y1), (90, 20, 200)); x += wd
    def gloss(s, a=.30, n=5, y0=0, y1=None):
        """light on creased film"""
        y1 = s.h if y1 is None else y1; q = Image.new('L', s.im.size); d = ImageDraw.Draw(q)
        for i in range(n): x = g.uniform(.04, .96) * s.w; L = g.uniform(.2, .6) * (y1 - y0); u = g.uniform(y0, y1 - L); m = g.uniform(-14, 14); w = g.uniform(1.5, 6); d.polygon(s.pts([(x, u), (x + w, u + L * .4), (x + m, u + L), (x - w * .5, u + L * .5)]), int(255 * a * g.uniform(.5, 1)))
        for x in (3, s.w - 5): d.rectangle(s.p(x, y0, x + 1.6, y1), int(255 * a * .8))
        s.im.paste((255, 255, 255), (0, 0), q.filter(ImageFilter.GaussianBlur(1.6 * K)))
    def shade(s, a=.35):
        """darker towards the sides, where the bag turns away"""
        w = s.im.size[0]; q = Image.new('L', (w, 1)); q.putdata([int(255 * a * abs(2 * (i + .5) / w - 1) ** 4) for i in range(w)]); s.im.paste((0, 0, 0), (0, 0), q.resize(s.im.size))
    def valve(s, x, y, r=8):
        s.ell(x - r - 1, y - r - 1, x + r + 1, y + r + 1, mix(s.bg, '#000000', .35)); s.ell(x - r, y - r, x + r, y + r, mix(s.bg, '#d8d8d4', .45)); s.ell(x - r * .62, y - r * .62, x + r * .62, y + r * .62, mix(s.bg, '#808080', .5)); s.e.ellipse(s.p(x - r, y - r, x + r, y + r), (110, 0, 230)); s.e.ellipse(s.p(x - r * .62, y - r * .62, x + r * .62, y + r * .62), (110, 0, 90))
        for i in range(5): a = i * 1.257; q = r * .32; s.ell(x + math.cos(a) * q - 1, y + math.sin(a) * q - 1, x + math.cos(a) * q + 1, y + math.sin(a) * q + 1, '#1a1a1a')
    def done(s): IMG.paste(s.im.resize((s.w, s.h), Image.LANCZOS), (s.x, s.y)); MAP.paste(s.mm.resize((s.w, s.h), Image.BOX), (s.x, s.y))
# ---- small drawings
def hills(c, y, h, cols, x0=0, x1=None):
    x1 = c.w if x1 is None else x1
    for i, col in enumerate(cols):
        u = y + h * i / len(cols); P = [(x0, y + h)]; a = g.uniform(0, 6)
        for j in range(33): x = x0 + (x1 - x0) * j / 32; P.append((x, u + h * .20 * (math.sin(j * .42 + a) + .5 * math.sin(j * 1.1 + a * 2) + .25 * math.sin(j * 2.3 + a))))
        c.poly(P + [(x1, y + h)], col)
def leaf(c, x, y, L, a, col, w=.36):
    ca, sa = math.cos(a), math.sin(a); f = lambda u, v: (x + (u * ca - v * sa) * L, y + (u * sa + v * ca) * L); n = 9; up = [f(i / n, -w / 2 * math.sin(math.pi * (i / n) ** .8)) for i in range(n + 1)]; dn = [f(i / n, w / 2 * math.sin(math.pi * (i / n) ** .8)) for i in range(n, -1, -1)]; c.poly(up + dn, col); c.line([f(0, 0), f(.96, 0)], mix(col, '#ffffff', .35), .8)
def branch(c, x, y, L, a, green, red, n=5):
    c.line([(x, y), (x + math.cos(a) * L, y + math.sin(a) * L)], mix(green, '#3a2a18', .5), 2)
    for i in range(n):
        u = (i + .5) / n; px, py = x + math.cos(a) * L * u, y + math.sin(a) * L * u; [leaf(c, px, py, L * .42 * (1 - .4 * u), a + s * .9, mix(green, '#000000', .12 * (s > 0))) for s in (-1, 1)]
        for k, (q, e) in enumerate(((-4, 4), (4, 5), (0, -5))): c.ell(px + q - 4, py + e - 4, px + q + 5, py + e + 5, mix(red, '#000000', .15 * k)); c.ell(px + q - 2, py + e - 2.6, px + q, py + e - .6, '#ffffff')
def cupart(c, x, y, s, col):
    c.d.pieslice(c.p(x - s, y - s, x + s, y + s), 0, 180, hx(col)); c.d.arc(c.p(x + s * .75, y - s * .1, x + s * 1.45, y + s * .55), -90, 120, hx(col), int(s * .16 * K)); c.rect(x - s * 1.2, y + s * 1.05, x + s * 1.2, y + s * 1.18, col, 2)
    for q in (-1, 0, 1): c.line([(x + q * s * .4 + math.sin(j * .9) * s * .10, y - s * .2 - j * s * .11) for j in range(9)], col, s * .09)
def bee(c, x, y, s):
    c.ell(x - s * .9, y - s * .95, x - s * .05, y - s * .1, '#e9efe9'); c.ell(x, y - s * .95, x + s * .8, y - s * .1, '#dfe8e4'); c.ell(x - s, y - s * .4, x + s * .7, y + s * .5, '#e6a21c')
    for q in range(3): c.line([(x - s * .55 + q * s * .42, y - s * .34), (x - s * .5 + q * s * .42, y + s * .42)], '#2a1c0e', s * .16)
    c.ell(x + s * .5, y - s * .28, x + s * 1.05, y + s * .28, '#2a1c0e')
def flower(c, x, y, r, col, mid='#f3c63a', n=5):
    for i in range(n): a = i * 2 * math.pi / n - 1.57; q, e = x + math.cos(a) * r * .58, y + math.sin(a) * r * .58; c.ell(q - r * .42, e - r * .42, q + r * .42, e + r * .42, mix(col, '#000000', .06 * (i % 2)))
    c.ell(x - r * .24, y - r * .24, x + r * .24, y + r * .24, mid)
def tribal(c, y, h, cols):
    """woven border"""
    n = max(4, round(c.w / h)); s = c.w / n
    for i in range(n): x = (i + .5) * s; c.poly([(x - s * .46, y + h / 2), (x, y + h * .06), (x + s * .46, y + h / 2), (x, y + h * .94)], cols[i % len(cols)]); c.poly([(x - s * .2, y + h / 2), (x, y + h * .28), (x + s * .2, y + h / 2), (x, y + h * .72)], cols[(i + 1) % len(cols)])
def kraft(c, a=.10):
    for _ in range(int(c.w * c.h / 26)): x, y, L, q = g.uniform(0, c.w), g.uniform(0, c.h), g.uniform(2, 8), g.uniform(0, 3.14); c.line([(x, y), (x + math.cos(q) * L, y + math.sin(q) * L)], mix(c.bg, g.choice(('#ffffff', '#4a3018')), g.uniform(.03, a * 2)), .5)
def heap(c, y0, y1, kind, n):
    """what one sees through a clear bag: pieces lying over each other, the lower ones darker"""
    for i in range(n):
        x, y = g.uniform(-4, c.w + 4), g.uniform(y0, y1); k = i / n; dk = .45 * (1 - k); a = g.uniform(0, 6.28); pk = lambda cs, d: mix(g.choice(cs), d, dk)
        if kind == 'mango':
            L, w = g.uniform(34, 58), g.uniform(12, 20); col = pk(('#f0a21e', '#e88f16', '#f5b233', '#d97d12'), '#3a1c04'); m = [(x + math.cos(a) * u * L / 2 - math.sin(a) * v * w / 2 * (1 - .35 * abs(u) ** 3) + math.sin(u * 3 + i) * 3, y + math.sin(a) * u * L / 2 + math.cos(a) * v * w / 2) for u, v in [(j / 6 - 1, -1) for j in range(13)] + [(1 - j / 6, 1) for j in range(13)]]; c.poly(m, mix(col, '#4a2404', .42)); c.poly([(x + (p - x) * .86, y + (q - y) * .80 - .8) for p, q in m], col); c.line([(x + (p - x) * .5, y + (q - y) * .5 - 1.5) for p, q in m[2:10]], mix(col, '#ffffff', .35), 1.2)
        elif kind == 'berry':
            r = g.uniform(9, 15); col = pk(('#b3161c', '#c9242a', '#8f1016', '#d43a34'), '#1c0204'); c.ell(x - r, y - r * .85, x + r, y + r * .85, mix(col, '#000000', .35)); c.ell(x - r * .88, y - r * .76, x + r * .86, y + r * .70, col); [c.ell(x + r * q * .6 - .7, y + r * e * .5 - .7, x + r * q * .6 + .7, y + r * e * .5 + .9, '#e8b45a') for q, e in ((-1, 0), (-.3, .8), (.5, .6), (.9, -.2), (.1, -.1), (-.5, -.8), (.4, -.9))]; c.ell(x - r * .5, y - r * .6, x - r * .1, y - r * .35, mix(col, '#ffffff', .5))
        elif kind == 'banana':
            r = g.uniform(12, 17); e = g.uniform(.55, 1.); col = pk(('#e9c777', '#dfb45e', '#f0d793'), '#3a2206'); c.ell(x - r, y - r * e, x + r, y + r * e, mix(col, '#6a3c0c', .45)); c.ell(x - r * .9, y - r * e * .9, x + r * .9, y + r * e * .86, col); c.ell(x - r * .34, y - r * e * .34, x + r * .34, y + r * e * .34, mix(col, '#a8702a', .45)); [c.line([(x, y), (x + math.cos(a + q * 2.1) * r * .5, y + math.sin(a + q * 2.1) * r * e * .5)], mix(col, '#7a4a18', .55), 1) for q in range(3)]
        elif kind == 'longan':
            r = g.uniform(9, 13); col = pk(('#5a2c12', '#6d3816', '#42200d'), '#0c0402'); c.ell(x - r, y - r, x + r, y + r * .9, mix(col, '#000000', .4)); c.ell(x - r * .85, y - r * .9, x + r * .8, y + r * .7, col); c.ell(x - r * .45, y - r * .62, x - r * .02, y - r * .28, mix(col, '#f3c58a', .55)); c.line([(x - r * .3, y + r * .3), (x + r * .4, y + r * .15)], mix(col, '#000000', .35), 1)
        elif kind == 'pine':
            r = g.uniform(17, 23); e = g.uniform(.6, 1); col = pk(('#e9b42c', '#f2c648', '#dca01e'), '#3a2404'); c.ell(x - r, y - r * e, x + r, y + r * e, mix(col, '#8a4a08', .5)); c.ell(x - r * .93, y - r * e * .93, x + r * .93, y + r * e * .88, col); [c.line([(x + math.cos(a + q * .45) * r * .3, y + math.sin(a + q * .45) * r * e * .3), (x + math.cos(a + q * .45) * r * .88, y + math.sin(a + q * .45) * r * e * .84)], mix(col, '#a8640c', .4), .9) for q in range(14)]; c.ell(x - r * .26, y - r * e * .26, x + r * .26, y + r * e * .26, mix(col, '#2a1402', .7))
        else:
            r = g.uniform(9, 14); col = pk(('#8a3a2a', '#a14c34', '#6d2a22'), '#140403'); c.ell(x - r, y - r * .8, x + r, y + r * .8, mix(col, '#000000', .4)); c.ell(x - r * .86, y - r * .74, x + r * .82, y + r * .62, col); [c.line([(x - r * .6, y + e * r * .3), (x + r * .55, y + e * r * .3 + 2)], mix(col, '#e6b8a0', .4), .9) for e in (-1, 0, 1)]
# ---- coffee bags 240 x 384: seal at the top, valve, label
c = Cell('coffee0', 0, 0, 240, 384, '#a98252', .82, .35); kraft(c); c.seal(8, 26, 3); hills(c, 96, 86, ('#8a673d', '#6d4d2b', '#4f361d', '#35230f')); c.ell(150, 84, 180, 114, '#e8c98f'); c.valve(120, 52); c.rect(22, 190, 218, 350, '#f3ead4', 4, .75); c.rect(27, 195, 213, 345, None, 3, out='#6d4d2b', wd=1); c.t(120, 222, 'หมอกคำ', 54, '#3a2410', w=170); c.t(120, 256, 'MOK KHAM COFFEE', 17, '#3a2410', SR, 170); c.line([(44, 270), (196, 270)], '#8a673d', 1); c.t(120, 287, 'กาแฟคั่วกลาง', 22, '#8a2f1c', w=150); c.t(120, 306, 'Medium Roast  Whole Bean', 12, '#3a2410', U, 170); [c.ell(66 + i * 24, 318, 78 + i * 24, 330, '#3a2410' if i < 3 else None, '#3a2410', 1) for i in range(5)]; c.t(120, 339, '250 g', 13, '#3a2410', B); c.t(120, 367, 'ปลูกใต้ร่มไม้ 1,100 เมตร', 14, '#2c1a0a', U, 190); c.done()
c = Cell('coffee1', 240, 0, 240, 384, '#22211f', .55, .55); c.seal(8, 26, 3); c.valve(120, 50); c.ell(40, 86, 200, 246, '#2f5d3c'); hills(c, 122, 52, ('#4c8058', '#3b6e48'), 66, 174); c.rect(52, 170, 188, 208, '#2f5d3c'); c.ell(47, 93, 193, 239, None, '#d9c48a', 2); c.t(120, 188, 'ดอยลมหนาว', 38, '#f6edcf', w=136); c.t(120, 216, 'DOI LOM NAO', 14, '#d9c48a', SR, 100); c.t(120, 272, 'ARABICA 100%', 22, '#f1ece0', SR, 180); c.t(120, 297, 'คั่วเข้ม  DARK ROAST', 17, '#d9c48a', U, 190); c.line([(40, 314), (200, 314)], '#d9c48a', 1); c.small(40, 322, 130, 5, '#a8a296'); c.bar(150, 322); c.t(66, 366, '200 g', 14, '#f1ece0'); c.gloss(.10, 5, 30); c.done()
c = Cell('coffee2', 480, 0, 240, 384, '#ebe6da', .55, .5); c.seal(8, 26, 3); c.valve(120, 48); branch(c, 24, 92, 200, .35, '#3f7a3a', '#c5241f', 6); branch(c, 214, 74, 120, 2.3, '#4c8a42', '#c5241f', 4); c.t(120, 214, 'สวนยายคำ', 48, '#7a1c1a', w=196); c.t(120, 246, "YAI KHAM'S GARDEN", 17, '#3d3a30', SR, 196); c.rect(48, 262, 192, 288, '#7a1c1a', 13); c.t(120, 275, 'กาแฟดริปบด', 18, '#fff6e6', w=130); c.t(120, 304, 'Ground for drip, 250 g', 13, '#3d3a30', U, 190); tribal(c, 326, 22, ('#7a1c1a', '#d79a2c', '#2f5d3c')); c.gloss(.22, 4, 30); c.done()
c = Cell('coffee3', 720, 0, 240, 384, '#1f4034', .45, .6); c.seal(8, 26, 3); c.valve(120, 50); [c.line([(20 + i * 10, 78 + 6 * math.sin(i * .9)), (26 + i * 10, 78 + 6 * math.sin(i * .9 + .6))], '#c9a24a', 2) for i in range(20)]; cupart(c, 114, 138, 32, '#d9b45c'); c.t(120, 214, 'ห้วยใส', 58, '#f0d893', w=190); c.t(120, 252, 'HUAI SAI ESTATE', 18, '#f0d893', SR, 190); c.t(120, 276, 'Single Origin, Washed', 13, '#cfe0d2', SRI, 180); c.rect(30, 296, 210, 350, '#17302a', 4); c.t(120, 310, 'หอมดอกไม้  ส้ม  น้ำผึ้ง', 16, '#e9e3cc', U, 170); c.t(120, 334, '250 g   ฿280', 17, '#f0d893', B, 170); c.gloss(.16, 6, 30); c.done()
c = Cell('coffee4', 960, 0, 240, 384, '#b3b3ae', .30, .8); c.seal(8, 26, 3); c.valve(120, 52); c.rect(28, 100, 212, 320, '#5c3420', 6, .6); c.rect(35, 107, 205, 313, None, 4, out='#e8c98f', wd=1)
for q, e in ((92, 142), (122, 136), (150, 144)): c.ell(q - 13, e - 17, q + 13, e + 17, '#a8703e'); c.line([(q - 3, e - 15), (q + 3, e), (q - 3, e + 15)], '#4a2814', 3)
c.t(120, 192, 'กาแฟคั่วมือ', 38, '#fbeccb', w=156); c.t(120, 222, 'HAND ROASTED', 17, '#e8c98f', SR, 150); c.line([(56, 238), (184, 238)], '#e8c98f', 1); c.t(120, 256, 'คั่วสดทุกวันเสาร์', 19, '#fbeccb', U, 150); c.t(76, 292, '฿150', 26, '#ffd45a', B, 70); c.t(164, 292, '200 g', 16, '#fbeccb', U, 50); c.gloss(.45, 9, 28); c.done()
# ---- tea in paper blocks 200 x 256
G3 = ('#d7c67a', '#8fb35a', '#254a22'); c = Cell('tea0', 1200, 0, 200, 256, '#3f6b36', .72, .25); tribal(c, 8, 16, G3); tribal(c, 232, 16, G3); c.rect(18, 40, 182, 216, '#f1efdc', 6); [leaf(c, 100, 112, L, a, col, .42) for L, a, col in ((52, -1.57, '#7fae46'), (56, -2.35, '#4d8a35'), (56, -.8, '#5c9a3c'))]; c.t(100, 142, 'ชาเขียวดอย', 34, '#254a22', w=146); c.t(100, 168, 'MOUNTAIN GREEN TEA', 14, '#254a22', SR, 146); c.t(100, 188, 'ยอดอ่อนเก็บมือ', 16, '#5a5a3a', U, 130); c.t(100, 206, '80 g', 13, '#254a22'); c.done()
c = Cell('tea1', 1400, 0, 200, 256, '#8e1f1c', .6, .25); c.rect(8, 8, 192, 248, None, 3, out='#d9a842', wd=2); c.rect(14, 14, 186, 242, None, 2, out='#d9a842', wd=1); c.ell(46, 34, 154, 142, '#d9a842'); c.ell(52, 40, 148, 136, '#7a1614'); flower(c, 100, 88, 30, '#f3dda0', '#d98a2a', 8); c.t(100, 170, 'ชาแดง', 46, '#f6dc9a', w=150); c.t(100, 202, 'RED TEA', 20, '#f6dc9a', SR, 140); c.t(100, 226, 'บ้านห้วยใส  100 g', 14, '#eec98a', U, 150); c.done()
c = Cell('tea2', 1600, 0, 200, 256, '#b8935f', .85, .35); kraft(c); c.rect(28, 58, 172, 196, None, 2, out='#5a2a1c', wd=3); c.t(100, 96, 'ชาป่า', 56, '#5a2a1c', w=126); c.t(100, 134, 'WILD TEA', 22, '#5a2a1c', SR, 126); c.t(100, 158, 'ต้นชาร้อยปี', 20, '#5a2a1c', U, 120); c.t(100, 181, '100 g', 15, '#5a2a1c'); c.line([(100, 0), (100, 52)], '#efe6cf', 3); c.line([(100, 200), (100, 256)], '#efe6cf', 3); c.line([(0, 30), (200, 34)], '#efe6cf', 3); c.ell(94, 25, 106, 38, '#efe6cf'); c.done()
# ---- labels of jars 248 x 128
for i, (a, e, bg, fg, w_) in enumerate((('น้ำผึ้งป่า', 'WILD HONEY', '#f4e3b0', '#6a3408', '500 g'), ('น้ำผึ้งดอกลำไย', 'LONGAN HONEY', '#ffffff', '#3f5a1c', '350 g'), ('แยมสตรอว์เบอร์รี', 'STRAWBERRY JAM', '#fdf0ec', '#a0181c', '200 g'))):
    c = Cell(f'jar{i}', 1800, i * 128, 248, 128, bg, .6, .1); c.rect(4, 4, 244, 124, None, 4, out=fg, wd=2)
    if i < 2: [c.d.regular_polygon((K * (20 + 17.4 * j + 8.7 * (q % 2)), K * (26 + q * 15), K * 9.4), 6, 0, hx(('#e9b13a', '#d99518', '#f2c85e')[(j + q) % 3]), hx('#fff3cf')) for j in range(2) for q in range(6)]; bee(c, 214, 34, 13)
    else:
        for j in range(3): x, y = 12 + 22 * (j % 2), 22 + 28 * j; c.ell(x, y, x + 24, y + 28, '#c9242a'); [leaf(c, x + 12, y + 4, 12, q, '#3f7a3a') for q in (-1.9, -1.)]
    c.t(138, 46, a, 34, fg, w=126); c.t(138, 78, e, 17, fg, SR, 126); c.t(138, 98, 'สวนยายคำ', 14, mix(fg, '#000000', .3), U, 120); c.t(214, 108, w_, 13, fg, U, 50); c.done()
# ---- hand-written price cards 150 x 128
for i, (a, b, bg, col) in enumerate((('50.-', 'ถุงละ', '#ffe14a', '#c4161c'), ('3 ถุง 100', 'คละได้', '#ffffff', '#1b3f9a'), ('120.-', 'กาแฟสดคั่วบด', '#ff9a3c', '#1c1c1c'), ('ชิมได้', 'ฟรี  try me', '#c9f07a', '#0f5a2a'))): c = Cell(f'price{i}', 1200 + i * 150, 256, 150, 128, bg, .6, .1); c.t(75, 36, b, 30, '#222222', TH, 130, 2); c.t(75, 82, a, 58, col, TH, 134, 3); c.line([(16, 112), (134, 107)], col, 3); c.done()
# ---- dried fruit in clear bags with a sticker 256 x 352
FR = (('mango', 'มะม่วงอบแห้ง', 'DRIED MANGO', '#f7a81c', '#7a3a04', 95), ('berry', 'สตรอว์เบอร์รีอบแห้ง', 'DRIED STRAWBERRY', '#c9242a', '#ffffff', 210), ('banana', 'กล้วยกรอบ', 'BANANA CHIPS', '#f4d24a', '#5a3208', 170), ('longan', 'ลำไยอบแห้ง', 'DRIED LONGAN', '#6d3816', '#fbe9c4', 260), ('pine', 'สับปะรดอบแห้ง', 'DRIED PINEAPPLE', '#3f8a3a', '#fff3b0', 95), ('plum', 'บ๊วยหวาน', 'SWEET PLUM', '#7a2f4c', '#ffe3dc', 250))
for i, (kd, a, e, bg, fg, n) in enumerate(FR):
    c = Cell(f'fruit{i}', i * 256, 384, 256, 352, '#cfcabd', .16, .85); heap(c, 84, 350, kd, n); q = Image.new('L', c.im.size, 0); ImageDraw.Draw(q).rectangle(c.p(0, 0, 256, 90), 255); q = q.filter(ImageFilter.GaussianBlur(9 * K)); q = q.point(lambda v: int(v * .55)); c.im.paste((214, 211, 202), (0, 0), q); c.gloss(.42, 11, 40); c.shade(.30)
    c.rect(0, 0, 256, 46, bg, 0, .6); c.t(128, 22, a, 30, fg, w=226); c.rect(106, 39, 150, 42, '#c9c9c4')
    if i % 2: c.ell(66, 150, 190, 274, '#fbf6ea', bg, 3); c.t(128, 190, 'ดอยลมหนาว', 23, '#3a2a18', w=98); c.t(128, 214, e, 12, '#3a2a18', SR, 98); c.t(128, 238, '150 g', 13, '#3a2a18', U)
    else: c.rect(48, 176, 208, 262, '#fbf6ea', 6, .6, bg, 3); c.t(128, 200, a, 24, '#3a2a18', w=142); c.t(128, 224, e, 14, '#3a2a18', SR, 142); c.t(128, 246, 'หมอกคำ  200 g', 13, '#3a2a18', U, 140)
    c.done()
# ---- tea tins, once round 512 x 176
G4 = ('#d9b45c', '#f0d893', '#123c3e'); c = Cell('tin0', 1536, 384, 512, 176, '#1f5a5c', .38, .05); tribal(c, 6, 20, G4); tribal(c, 150, 20, G4); [flower(c, x, 88, 26, '#d9b45c', '#f3ead0', 6) for x in (0, 256, 512)]
for x in (128, 384): c.ell(x - 78, 30, x + 78, 146, '#f3ead0', '#d9b45c', 3); hills(c, 48, 30, ('#8fb0a4', '#4f8070'), x - 44, x + 44); c.t(x, 98, 'ชาอู่หลง', 34, '#1f5a5c', w=118); c.t(x, 124, 'OOLONG TEA', 14, '#7a4a1c', SR, 100)
c.done(); c = Cell('tin1', 1536, 560, 512, 176, '#a5241f', .38, .05); [flower(c, x + 18 * (j % 2), 32 + 24 * j, 10, '#d8574c', '#e2b550', 5) for x in range(10, 512, 40) for j in range(6)]; [c.d.rectangle(c.p(0, y, 512, y + 12), hx('#e2b550')) for y in (0, 164)]
for x in (128, 384): c.rect(x - 70, 24, x + 70, 152, '#f7efd8', 10, None, '#e2b550', 3); flower(c, x, 58, 20, '#ffffff', '#f3c63a', 7); [leaf(c, x + s * 18, 62, 26, a, '#4d8a35') for s, a in ((-1, 3.0), (1, .15))]; c.t(x, 102, 'ชามะลิ', 34, '#a5241f', w=116); c.t(x, 130, 'JASMINE TEA', 14, '#5a3a1c', SR, 116)
c.done()
# ---- snack bags 224 x 320
SN = (('สาหร่ายกรอบ', 'CRISPY SEAWEED', '#17603a', '#f7f0c8', '#8fd04a'), ('มันม่วงแผ่น', 'PURPLE SWEET POTATO', '#6a2f86', '#ffe9ff', '#c98ae0'), ('ข้าวแต๋นน้ำแตงโม', 'KHAO TAEN RICE CRACKER', '#d8342a', '#fff0c0', '#f0c04a'), ('กรอบกรุบ', 'KROB KRUB CORN PUFFS', '#f3b51c', '#8a1410', '#ffe88a'), ('แคบหมู', 'CRISPY PORK RIND', '#2b4f9a', '#ffffff', '#e8b86a'), ('ถั่วลายเสือ', 'TIGER PEANUTS', '#c96a1a', '#fff3d0', '#7a3a12'), ('เผือกทอด', 'TARO STICKS', '#ece4d2', '#5a2f6a', '#b08ac0'), ('กล้วยเบรกแตก', 'SWEET BANANA CRISPS', '#4f9a3a', '#fff8b0', '#f0d050'))
for i, (a, e, bg, fg, ac) in enumerate(SN):
    c = Cell(f'snack{i}', i * 224, 768, 224, 320, bg, .24, 1.); c.grad(0, 320, mix(bg, '#ffffff', .12), mix(bg, '#000000', .22)); cx = 112
    for q in range(16): r0 = q * math.pi / 8; c.poly([(cx, 218), (cx + 300 * math.cos(r0), 218 + 300 * math.sin(r0)), (cx + 300 * math.cos(r0 + .2), 218 + 300 * math.sin(r0 + .2))], mix(bg, ac, .30))
    c.ell(28, 146, 196, 292, mix(ac, '#ffffff', .18)); c.ell(36, 154, 188, 284, mix(ac, bg, .35))
    for q in range(26):
        x, y, r, w0 = cx + g.uniform(-58, 58), 220 + g.uniform(-44, 46), g.uniform(12, 19), g.uniform(0, 6)
        if i == 0: c.rect(x - 20, y - 9, x + 20, y + 9, mix('#1d3a1c', '#5a8a3a', g.random() * .5), 3); c.line([(x - 17, y - 5), (x + 15, y - 6)], '#7fa85a', 1)
        elif i in (1, 7): col = mix(*(('#8a4aa8', '#2a0a3a') if i == 1 else ('#f0cf6a', '#a8701c')), g.random() * .4); c.ell(x - r, y - r * .8, x + r, y + r * .8, mix(col, '#000000', .3)); c.ell(x - r * .92, y - r * .74, x + r * .9, y + r * .66, col); c.line([(x - r * .5, y - r * .3), (x + r * .5, y - r * .35)], mix(col, '#ffffff', .4), 1.2)
        elif i == 2: c.ell(x - r, y - r * .8, x + r, y + r * .8, '#c98a3a'); [c.ell(x + q1 * r - 3, y + q2 * r - 2, x + q1 * r + 3, y + q2 * r + 2, '#f6e6bc') for q1, q2 in ((-.5, 0), (.4, .3), (0, -.45), (.5, -.3), (-.2, .45), (0, 0))]; c.line([(x - r * .7, y - r * .3), (x, y + r * .2), (x + r * .7, y - r * .2)], '#7a3a10', 1.8)
        elif i == 3: c.ell(x - r * .8, y - r * .6, x + r * .5, y + r * .5, '#f7cf3a'); c.ell(x - r * .2, y - r * .7, x + r * .9, y + r * .3, '#ffdf6a'); c.ell(x - r * .4, y - r * .2, x + r * .7, y + r * .7, '#eab51e')
        elif i == 4: s0 = int(w0 * 57); c.d.arc(c.p(x - r, y - r, x + r, y + r), s0, s0 + 230, hx(mix('#f0cf94', '#b8782a', g.random() * .5)), 8 * K); c.d.arc(c.p(x - r + 2, y - r + 2, x + r - 2, y + r - 2), s0, s0 + 230, hx('#fbe9c4'), 2 * K)
        elif i == 5: c.ell(x - 13, y - 9, x + 13, y + 9, '#6a3010'); c.ell(x - 12, y - 8, x + 11, y + 6, '#b8642a'); [c.line([(x + q1, y - 7), (x + q1 + 2, y + 5)], '#4a200a', 1.6) for q1 in (-7, -1, 5)]
        else: u, v = 22 * math.cos(w0), 22 * math.sin(w0); c.line([(x - u, y - v), (x + u, y + v)], '#b08a78', 7); c.line([(x - u, y - v - 1), (x + u, y + v - 1)], '#e6d3cc', 4.5)
    lt = i in (3, 6); c.poly([(8, 68), (216, 52), (216, 122), (8, 134)], fg if lt else mix(bg, '#000000', .45)); c.t(112, 92, a, 52, '#ffffff' if lt else fg, w=190, ang=3); c.t(112, 138, e, 15, fg, B, 190, 3); c.t(112, 40, 'ลมหนาว', 20, fg, B, 80); c.rect(170, 262, 216, 284, '#ffffff', 4); c.t(193, 273, '฿20', 17, '#c4161c', B, 40); c.t(30, 280, '45 g', 12, fg, U, 40); c.gloss(.34, 12, 24, 296); c.shade(.34); c.seal(0, 20, 2.6); c.seal(300, 320, 2.6); c.done()
# ---- soap and balm 256 x 160
for i, (a, e, bg, fg, ac) in enumerate((('สบู่ขมิ้นน้ำผึ้ง', 'TURMERIC HONEY SOAP', '#f0dfae', '#6a3a08', '#d98a1c'), ('ยาหม่องไพล', 'HERBAL BALM', '#e2ecd8', '#1f4a2c', '#5a9a4a'))): c = Cell(f'soap{i}', 1792, 768 + 160 * i, 256, 160, bg, .7, .15); [leaf(c, 24 + q * 8, 150 - q * 14, 40, -.9 + (q % 2) * 1.2 - .5, ac) for q in range(6)]; [leaf(c, 236 - q * 8, 14 + q * 12, 36, 2.2 + (q % 2) * 1.1, ac) for q in range(5)]; c.rect(46, 30, 210, 130, '#fffaf0', 4, None, fg, 1); c.t(128, 62, a, 30, fg, w=146); c.t(128, 92, e, 14, fg, SR, 146); c.t(128, 114, 'ทำมือ  handmade', 13, fg, U, 140); c.done()
# ---- postcards 204 x 144
CT = ('แม่กำปอง', 'น้ำตกแม่กำปอง', 'บ้านบนดอย', 'ช้างไทย', 'ม่อนแจ่มยามเช้า', 'สวนดอกไม้', 'ยี่เป็ง', 'เชียงใหม่', '', 'ดอกกาแฟ')
for i in range(10):
    c = Cell(f'card{i}', i * 204, 1088, 204, 144, '#f6f3ea', .45, .05); q = Cell('_c', 0, 0, 188, 128, '#9ec6e0'); R.pop('_c')
    if i in (0, 4, 7): k = (0, 4, 7).index(i); q.grad(0, 80, ('#5a8fc4', '#f0a05a', '#c0586a')[k], ('#dfe9ee', '#fbe3a8', '#f6c98a')[k]); q.ell(130, 24, 152, 46, '#fff3cf'); hills(q, 54, 80, (('#8fb0c4', '#5f8a8a', '#3f6a4c', '#274a2c'), ('#c98a6a', '#8a5a5c', '#57404c', '#2c2430'), ('#a87a8a', '#6d5a78', '#3f4060', '#20283c'))[k])
    elif i == 1:
        q.grad(0, 128, '#4a7a4a', '#1f3a24')
        for _ in range(60): x, y, r = g.uniform(0, 188), g.uniform(-10, 100), g.uniform(8, 26); q.ell(x - r, y - r * .7, x + r, y + r * .7, mix('#2f6a34', '#8fc05a', g.random() * .6))
        q.poly([(82, 14), (106, 14), (116, 96), (70, 96)], '#eef4f4'); [q.line([(84 + j * 4, 14), (76 + j * 7, 96)], '#c3d4d6', 1.2) for j in range(6)]; q.ell(40, 86, 150, 122, '#cfdfe0'); [q.ell(x, 96 + (x % 3) * 6, x + 24, 114 + (x % 3) * 6, '#5a5a50') for x in (26, 50, 134, 156, 8, 172)]
    elif i in (2, 5): q.grad(0, 128, '#a8cfe0', '#e6ecd8'); hills(q, 40, 50, ('#7fa88a', '#4f8056')); w0 = 30 if i == 2 else 60; q.poly([(w0, 66), (w0 + 40, 30), (w0 + 90, 30), (w0 + 106, 66)], '#6d4a38'); q.poly([(w0 - 6, 68), (w0 + 40, 30), (w0 + 46, 30), (w0 + 4, 70)], '#4a3024'); q.rect(w0 + 8, 66, w0 + 98, 104, '#8a5a34'); [q.rect(w0 + 16 + 24 * j, 74, w0 + 32 + 24 * j, 94, '#3a2214') for j in range(3)]; [q.line([(w0 + 12 + j * 27, 104), (w0 + 12 + j * 27, 122)], '#4a3024', 4) for j in range(4)]; q.d.rectangle(q.p(0, 120, 188, 128), hx('#3f6a34')); [flower(q, g.uniform(4, 184), g.uniform(108, 124), 5, ('#e85a7a', '#f3b03a')[i == 5]) for _ in range(16)]
    elif i == 3: q.grad(0, 128, '#f6e2b0', '#e8b86a'); [q.rect(x, 84, x + 15, 118, '#5f5f64', 5) for x in (66, 84, 106, 122)]; q.ell(60, 44, 142, 102, '#6a6a6e'); q.ell(112, 30, 158, 80, '#77777c'); q.ell(102, 36, 130, 78, '#5c5c62'); [q.line([(150 + math.sin(j * .4) * 5, 64 + j * 6), (150 + math.sin((j + 1) * .4) * 5, 71 + j * 6)], '#6d6d72', 9 - j * .7) for j in range(8)]; q.ell(140, 48, 144, 52, '#111111'); q.line([(62, 66), (52, 92)], '#55555a', 3); q.d.rectangle(q.p(0, 116, 188, 128), hx('#8a6a34'))
    elif i == 6:
        q.grad(0, 128, '#2a2f5a', '#7a3f5a')
        for _ in range(15): x, y = g.uniform(6, 170), g.uniform(4, 88); q.poly([(x, y), (x + 14, y), (x + 17, y + 14), (x + 11, y + 22), (x + 3, y + 22), (x - 3, y + 14)], g.choice(('#f6b04a', '#f08a3a', '#ffd27a'))); q.line([(x + 7, y + 22), (x + 7, y + 34)], '#f0d0a0', 1)
        hills(q, 96, 32, ('#241c34', '#120e1c'))
    elif i == 8: q.d.rectangle(q.p(0, 0, 188, 128), hx('#1f5a5c')); [flower(q, 24 + 36 * (j % 5) + 18 * (j // 5 % 2), 20 + 30 * (j // 5), 14, ('#f3b0c0', '#f6e6b0', '#e87a5a')[j % 3], '#d9a842', 6) for j in range(20)]
    else: q.d.rectangle(q.p(0, 0, 188, 128), hx('#f3ead4')); branch(q, 20, 100, 150, -.45, '#3f7a3a', '#c5241f', 6)
    c.im.paste(q.im, (8 * K, 8 * K)); c.t(102, 122, CT[i], 22, '#ffffff' if i not in (3, 9) else '#5a2a1c', B, 150) if CT[i] else None; c.done()
# ---- herb sachets 200 x 240
for i, (a, e, ac) in enumerate((('ตะไคร้ใบเตย', 'LEMONGRASS & PANDAN', '#5a8a3a'), ('ขิงผง', 'GINGER', '#c98a2a'), ('เก๊กฮวย', 'CHRYSANTHEMUM', '#e0b020'), ('มะตูมแห้ง', 'BAEL FRUIT', '#b05a20'), ('โกโก้ดอย', 'HILL COCOA', '#5a2f1c'), ('กระเจี๊ยบ', 'ROSELLE', '#9a1f3a'))):
    c = Cell(f'herb{i}', i * 200, 1232, 200, 240, ('#c3a272', '#ece6d8')[i % 2], .8, .4); kraft(c, .06) if i % 2 == 0 else None; c.seal(4, 18, 3); c.ell(56, 34, 144, 122, ac); c.ell(61, 39, 139, 117, mix(ac, '#ffffff', .82))
    if i == 0: [leaf(c, 100, 112, 66, -1.57 + q * .32, mix(ac, '#ffffff', .1 * abs(q)), .13) for q in (-2, -1, 0, 1, 2)]
    elif i == 1: [c.ell(x - r, y - r, x + r, y + r, col) for x, y, r, col in ((84, 82, 14, '#c99a5a'), (104, 76, 16, '#d6aa6a'), (120, 88, 11, '#c99a5a'), (98, 94, 12, '#b98848'), (78, 66, 8, '#d6aa6a'), (118, 64, 8, '#c99a5a'))]
    elif i == 2: [flower(c, x, y, r, '#f6d84a', '#d98a1c', 9) for x, y, r in ((88, 70, 17), (112, 86, 18), (90, 98, 12))]
    elif i == 3: c.ell(72, 50, 128, 106, '#8a4a18'); c.ell(77, 55, 123, 101, '#d98a3a'); [c.ell(100 + math.cos(q * .785) * 13 - 3, 78 + math.sin(q * .785) * 13 - 3, 100 + math.cos(q * .785) * 13 + 3, 78 + math.sin(q * .785) * 13 + 3, '#6a3010') for q in range(8)]
    elif i == 4: leaf(c, 74, 90, 58, -.5, '#8a4a24', .5); [c.ell(84 + q * 9, 82 - q * 5, 94 + q * 9, 92 - q * 5, '#e8c9a0') for q in range(4)]
    else: [leaf(c, 100, 104, 50, -1.57 + q * .42, mix(ac, '#ff6a7a', .15 * abs(q))) for q in (-2, 2, -1, 1, 0)]
    c.t(100, 148, a, 34, mix(ac, '#000000', .45), w=166); c.t(100, 174, e, 14, '#3a2a18', SR, 166); c.t(100, 196, 'ชงน้ำร้อน 5 นาที', 14, '#3a2a18', U, 150); c.rect(30, 210, 170, 230, mix(ac, '#000000', .2), 10); c.t(100, 220, 'หมอกคำ  50 g', 14, '#ffffff', U, 130); c.done()
# ---- chalk board menu 640 x 576 and the map of the village 384 x 576
c = Cell('menu', 0, 1472, 640, 576, '#26282a', .85, .1)
for _ in range(30): x, y, r = g.uniform(0, 640), g.uniform(0, 576), g.uniform(20, 70); c.ell(x - r * 2, y - r, x + r * 2, y + r, mix('#26282a', '#ffffff', .03))
c.t(320, 54, 'เมนูเครื่องดื่ม', 74, '#f3ead0', TH, 420); cupart(c, 80, 60, 26, '#f3c86a'); c.line([(40, 98), (600, 94)], '#f3ead0', 2)
for i, (a, e, p1) in enumerate((('เอสเพรสโซ', 'Espresso', '50'), ('อเมริกาโน่', 'Americano', '55'), ('คาปูชิโน', 'Cappuccino', '60'), ('ลาเต้', 'Latte', '60'), ('ชาเขียวนม', 'Green Tea Latte', '60'), ('โกโก้เย็น', 'Iced Cocoa', '60'), ('ชาตะไคร้', 'Lemongrass Tea', '40'), ('น้ำผึ้งมะนาว', 'Honey Lime', '45'))): y = 134 + i * 48; c.t(140, y, a, 48, '#ffffff', TH, 190); c.t(370, y, e, 24, '#c9dfe0', HW, 220); c.t(566, y, p1, 46, '#f3c86a', TH, 70); c.line([(480, y + 8), (530, y + 8)], '#8a8a84', 1.5)
c.line([(40, 518), (600, 522)], '#f3ead0', 2); c.t(320, 546, 'ร้อน  /  เย็น +10    WiFi ถามได้เลย', 36, '#f0a0a0', TH, 520); c.done()
c = Cell('map', 640, 1472, 384, 576, '#efe6cc', .7, .15); c.rect(8, 8, 376, 568, None, 4, out='#5a3a20', wd=3); c.t(192, 48, 'แผนที่หมู่บ้าน', 46, '#5a2a1c', B, 330); c.t(192, 84, 'VILLAGE WALKING MAP', 20, '#5a2a1c', SR, 330); [c.poly([(x - 26, y + 22), (x, y - 26), (x + 26, y + 22)], col) for x, y, col in ((60, 150, '#7fa86a'), (100, 138, '#8fb87a'), (320, 150, '#7fa86a'), (280, 168, '#9ac48a'), (340, 470, '#8fb87a'), (52, 500, '#7fa86a'))]
P = [(270 - 90 * math.sin(j * .30) - j * 3, 130 + j * 14) for j in range(29)]; W = [(x + 26, y) for x, y in P]; c.line(P, '#7fb4c9', 9); c.line(W, '#fff8e6', 13); c.line(W, '#c98a4a', 2)
for j, col in enumerate(('#c4161c', '#1b5f9a', '#2f7a3a', '#c4161c', '#8a4a9a')): x, y = W[2 + j * 6]; c.ell(x - 13, y - 13, x + 13, y + 13, col); c.t(x, y, str(j + 1), 18, '#ffffff', B)
[c.t(x, y, a, 22, '#3a2a18', U, 130) for a, x, y in (('น้ำตก', 90, 206), ('วิหารไม้', 300, 262), ('ร้านกาแฟ', 80, 330), ('สะพานไม้', 310, 390), ('ที่จอดรถ', 290, 530))]; c.done()
# ---- plain colours for the sides and backs, 64 x 64 each
i = 0
for k, v in list(R.items()):
    if k[:4] in ('menu', 'card', 'pric'): continue
    x, y, w, h = (int(a * N) for a in v); col = IMG.crop((x + 2, y + int(h * .30), x + 7, y + int(h * .94))).resize((1, 1), Image.BOX).getpixel((0, 0)); m = MAP.getpixel((x + 6, y + h // 2)); q = (1024 + i % 16 * 64, 1472 + i // 16 * 64, 64, 64); IMG.paste(col, (q[0], q[1], q[0] + 64, q[1] + 64)); MAP.paste((m[0], m[1], 128), (q[0], q[1], q[0] + 64, q[1] + 64)); R['_' + k] = tuple(a / N for a in q); i += 1
q = (1024 + i % 16 * 64, 1472 + i // 16 * 64); IMG.paste((240, 238, 230), (q[0], q[1], q[0] + 64, q[1] + 64)); R['_white'] = (q[0] / N, q[1] / N, 64 / N, 64 / N)
IMG.save(HERE + '/vilr_goods.png', optimize=True); MAP.save(HERE + '/vilr_goods_m.png', optimize=True); json.dump(R, open(HERE + '/vilr_goods.json', 'w')); print(len(R), os.path.getsize(HERE + '/vilr_goods.png'))
