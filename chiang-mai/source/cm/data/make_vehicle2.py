"""draws the printed faces of cm/t_vehicle2.py. System Python with Pillow: python cm/data/make_vehicle2.py
All letters and numbers are invented. vehicle2_P.png: colours + mask (2048), vehicle2_E.png: stamped height, vehicle2_W.png: letters of a tyre wall, vehicle2.json: rects (u, v from the top, w, h)"""
import sys, os, math, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thaitext import put, size_of
from PIL import Image, ImageDraw, ImageFilter
D = os.path.dirname(os.path.abspath(__file__)); N = 2048; S = 2
im, ma, em, R = Image.new('RGB', (N, N), '#808080'), Image.new('L', (N, N), 0), Image.new('L', (N, N), 0), {}
SH = []; Y = [6]
def add(key, w, h, fn, round_=0, mask=None):
    """fn(rgb draw, height draw, W, H) draws at double size"""
    a, e = Image.new('RGB', (w * S, h * S), 'white'), Image.new('L', (w * S, h * S), 0); m = Image.new('L', (w * S, h * S), 0)
    if mask is None: ImageDraw.Draw(m).rounded_rectangle((0, 0, w * S - 1, h * S - 1), round_ * S, 255)
    r = fn(ImageDraw.Draw(a), ImageDraw.Draw(e), w * S, h * S, a, m); m = r if r is not None else m
    q = [k for k in SH if k[2] + w + 8 <= N and h <= k[1]]
    if q: k = min(q, key=lambda k: k[1] - h)
    else: k = [Y[0], h, 6]; SH.append(k); Y[0] += h + 8; assert Y[0] < N, ('full', key)
    x, y = k[2], k[0]; k[2] += w + 8
    for dst, src in ((im, a), (ma, m), (em, e)): dst.paste(src.resize((w, h), Image.LANCZOS), (x, y))
    R[key] = (x / N, y / N, w / N, h / N)
def carplate(no, prov='เชียงใหม่', bg='#e8e7e1', fg='#17171a'):
    def f(d, e, W, H, a, m):
        d.rectangle((0, 0, W, H), bg); d.rounded_rectangle((12, 12, W - 13, H - 13), 34, None, fg, 9); e.rounded_rectangle((12, 12, W - 13, H - 13), 34, None, 150, 12)
        for g, c in ((d, fg), (e, 255)): put(g, W / 2, H * .40, no, 'tah', H * .50, c, .02, maxw=W * .86, stroke=3, sfill=c); put(g, W / 2, H * .80, prov, 'tah', H * .20, c, maxw=W * .80)
        for x in (W * .22, W * .78):
            for y in (H * .11, H * .89): d.ellipse((x - 13, y - 13, x + 13, y + 13), '#8f8e88')
    return f
def bikeplate(top, no, prov='เชียงใหม่', bg='#e8e7e1', fg='#17171a'):
    def f(d, e, W, H, a, m):
        d.rectangle((0, 0, W, H), bg); d.rounded_rectangle((10, 10, W - 11, H - 11), 30, None, fg, 8); e.rounded_rectangle((10, 10, W - 11, H - 11), 30, None, 150, 10)
        for g, c in ((d, fg), (e, 255)): put(g, W / 2, H * .22, top, 'tah', H * .25, c, .03, stroke=2, sfill=c); put(g, W / 2, H * .46, prov, 'tah', H * .13, c); put(g, W / 2, H * .74, no, 'arb', H * .36, c, .02, stroke=1, sfill=c)
    return f
add('car_a', 680, 300, carplate('กง 4821'), 14); add('car_b', 680, 300, carplate('บฉ 7350', fg='#12603a'), 14); add('car_c', 680, 300, carplate('ขจ 1694'), 14)
add('bike_a', 400, 314, bikeplate('1กง', '2764'), 12); add('bike_b', 400, 314, bikeplate('1กฎ', '5873'), 12); add('bike_c', 400, 314, bikeplate('2กท', '408'), 12); add('sam', 400, 200, carplate('ล.ชม. 087', 'เทศบาลนครเชียงใหม่', '#d9b13a', '#1c1712'), 10)
def cluster(d, e, W, H, a, m):
    d.rectangle((0, 0, W, H), '#0b0c0e')
    for cx, big, t in ((W * .24, 1, [0, 20, 40, 60, 80, 100, 120, 140, 160, 180]), (W * .76, 0, list(range(0, 7)))):
        cy, r = H * .52, H * .42; d.ellipse((cx - r, cy - r, cx + r, cy + r), '#111316', '#8d9196', 5); d.ellipse((cx - r * .55, cy - r * .55, cx + r * .55, cy + r * .55), '#0d0e10', '#30343a', 3)
        for i, n in enumerate(t):
            b = math.radians(135 + 270 * i / (len(t) - 1)); d.line((cx + r * .86 * math.cos(b), cy + r * .86 * math.sin(b), cx + r * .97 * math.cos(b), cy + r * .97 * math.sin(b)), '#f0f0ec', 5); put(d, cx + r * .71 * math.cos(b), cy + r * .71 * math.sin(b), str(n), 'arb', r * .13, '#e8e8e2')
        b = math.radians(135); d.line((cx, cy, cx + r * .8 * math.cos(b), cy + r * .8 * math.sin(b)), '#e2472a', 7); d.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), '#1b1d20')
    d.rounded_rectangle((W * .42, H * .24, W * .58, H * .80), 10, '#17201f', '#3a3f42', 3); put(d, W * .5, H * .42, '84213', 'arb', H * .10, '#9fb0aa'); put(d, W * .5, H * .62, 'km', 'arb', H * .07, '#9fb0aa')
add('cluster', 480, 190, cluster, 10)
def radio(d, e, W, H, a, m):
    d.rectangle((0, 0, W, H), '#0c0d0f'); d.rounded_rectangle((W * .16, H * .07, W * .84, H * .93), 12, '#101a24', '#2b2f34', 4); put(d, W * .5, H * .40, '98.5', 'arb', H * .26, '#86b9d8'); put(d, W * .5, H * .72, 'FM', 'arb', H * .12, '#54788e')
    for i in range(4):
        for x in (W * .08, W * .92): y = H * (.18 + .21 * i); d.rounded_rectangle((x - 22, y - 14, x + 22, y + 14), 6, '#1c1f23', '#3a3f45', 2)
add('radio', 340, 190, radio, 6)
def aircon(d, e, W, H, a, m):
    d.rectangle((0, 0, W, H), '#121315')
    for i in range(3):
        cx, cy, r = W * (.2 + .3 * i), H * .5, H * .34; d.ellipse((cx - r, cy - r, cx + r, cy + r), '#1d1f22', '#70757a', 4); d.line((cx, cy, cx, cy - r * .9), '#dcdcd6', 5)
        for k in range(9): b = math.radians(150 + 240 * k / 8); d.ellipse((cx + r * 1.22 * math.cos(b) - 4, cy + r * 1.22 * math.sin(b) - 4, cx + r * 1.22 * math.cos(b) + 4, cy + r * 1.22 * math.sin(b) + 4), '#c9c9c2')
add('aircon', 340, 120, aircon, 6)
def tax(col, t):
    def f(d, e, W, H, a, m): d.rectangle((0, 0, W, H), col); d.rectangle((10, 10, W - 11, H - 11), None, '#f2f2ec', 5); put(d, W / 2, H * .40, t, 'arb', H * .42, '#f6f6f0'); put(d, W / 2, H * .80, 'ภาษีรถ', 'tah', H * .15, '#f6f6f0')
    return f
add('tax_a', 130, 130, tax('#2f6d9a', '70'), 4); add('tax_b', 130, 130, tax('#9a4a7a', '69'), 4); add('tax_c', 130, 130, tax('#4a8a4a', '70'), 4)
def words(L, maxw=.96):
    """white letters on see-through ground"""
    def f(d, e, W, H, a, m):
        q = Image.new('L', (W, H), 0); g = ImageDraw.Draw(q)
        for t, font, y, s, tr in L: put(g, W / 2, H * y, t, font, H * s, 255, tr, maxw=W * maxw)
        return q
    return f
add('w_farm', 620, 210, words([('สวนส้มลุงคำ', 'bro', .34, .62, 0), ('อ.ฝาง จ.เชียงใหม่', 'tah', .80, .20, 0)]), mask=1); add('w_tel', 420, 70, words([('โทร. 0-5300-0000', 'tah', .5, .62, 0)]), mask=1); add('w_load', 420, 150, words([('น้ำหนักรถ 1350 กก.', 'tah', .28, .34, 0), ('น้ำหนักบรรทุก 1000 กก.', 'tah', .74, .34, 0)]), mask=1)
add('w_110', 360, 80, words([('ดาวเหนือ', 'cor', .5, .95, .04)]), mask=1); add('w_125', 300, 80, words([('VIANG 125', 'geo', .5, .62, .06)]), mask=1); add('w_auto', 360, 70, words([('NAKORN 150', 'imp', .5, .72, .10)]), mask=1); add('w_diesel', 360, 60, words([('เฉพาะน้ำมันดีเซล', 'tah', .5, .60, 0)]), mask=1)
# more numbers of the same kinds, so that no two cars in a street are twins (cm/vary.py picks them)
for i, (a, b, c) in enumerate((('2กข', '518', None), ('งต', '3062', None), ('ผน', '945', None), ('จท', '8127', '#12603a'), ('1กร', '7403', None))): add('car_%d' % (i + 1), 499, 220, carplate(a + ' ' + b, **(dict(fg=c) if c else {})), 11)
for i, (a, b) in enumerate((('3กจ', '1950'), ('1กย', '633'), ('2กบ', '8216'), ('ขฉล', '427'), ('1กฮ', '9071'))): add('bike_%d' % (i + 1), 300, 236, bikeplate(a, b), 9)
def busplate(no, prov='เชียงใหม่', bg='#e2a91c', fg='#17130c', top='THAILAND 52'):
    def f(d, e, W, H, a, m):
        d.rectangle((0, 0, W, H), bg); d.rounded_rectangle((8, 8, W - 9, H - 9), 22, None, fg, 7); e.rounded_rectangle((8, 8, W - 9, H - 9), 22, None, 150, 9)
        for g, c in ((d, fg), (e, 255)):
            if top: put(g, W / 2, H * .15, top, 'arb', H * .13, c, .12)
            put(g, W / 2, H * (.47 if top else .42), no, 'arb' if top else 'tah', H * .44, c, .02, maxw=W * .86); put(g, W / 2, H * .83, prov, 'tah', H * .17, c)
    return f
for i, n in enumerate(('30-0412', '30-1187', '30-0835', '30-2054')): add('song_%d' % (i + 1), 330, 146, busplate(n), 8)
for i, n in enumerate(('ก 0592', 'ก 1046', 'ข 0318')): add('tuk_%d' % (i + 1), 330, 146, busplate(n, top=None), 8)
for i, n in enumerate(('52014-073', '52014-245', '52014-309', '52014-186')): add('fleet_%d' % (i + 1), 286, 44, words([(n, 'tah', .5, .80, 0)]), mask=1)
bg = im.copy(); out = im.copy(); out.putalpha(ma); out.save(os.path.join(D, 'vehicle2_P.png')); em.filter(ImageFilter.GaussianBlur(1.2)).save(os.path.join(D, 'vehicle2_E.png')); json.dump(R, open(os.path.join(D, 'vehicle2.json'), 'w'), indent=0)
# tyre wall: one picture is half a turn; v from the rim (bottom) to the shoulder (top), drawn in true proportion 1070 x 140 mm and stretched to 2048 x 2048
k = 3; W, H = 1070 * k, 140 * k; t = Image.new('L', (W, H), 0); d = ImageDraw.Draw(t)
put(d, W * .27, H * .52, 'WIANGKAM', 'imp', H * .30, 255, .10); put(d, W * .60, H * .52, '265/65 R17  112H', 'arb', H * .16, 255, .02); put(d, W * .86, H * .56, 'TUBELESS  RADIAL', 'arb', H * .09, 200, .04); put(d, W * .86, H * .44, 'MADE IN THAILAND', 'arb', H * .08, 200, .04)
t.resize((N, N), Image.LANCZOS).save(os.path.join(D, 'vehicle2_W.png')); print('filled to', Y[0], 'of', N)
if len(sys.argv) > 1: q = Image.new('RGB', (N, Y[0]), '#58605a'); q.paste(im.crop((0, 0, N, Y[0])), (0, 0), ma.crop((0, 0, N, Y[0]))); q.resize((N // 2, Y[0] // 2)).save(sys.argv[1], quality=90)
