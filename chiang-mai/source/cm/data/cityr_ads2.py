"""Second sheet of printed boards for cm/b_city2.py: cloth banners of the old wood shops (plain goods words that are true in every quarter), invented film posters, price board and lane board of the petrol station.
python cm/data/cityr_ads2.py  (system Python with Pillow) -> cm/data/cityr_ads2.png. CELLS (pixels x, y, w, h of 2048) is read by cm/b_city2.py too"""
import os, sys, math, random
CELLS = dict(carving=(0, 0, 1040, 400), soup=(1040, 0, 680, 400), drop=(1720, 0, 328, 400), cotton=(0, 400, 1240, 400), sausage=(1240, 400, 808, 400), umbrella=(0, 800, 880, 400), silver=(880, 800, 880, 400), service=(1760, 800, 288, 400), rooms=(0, 1200, 880, 190), word_a=(0, 1390, 440, 110), word_b=(440, 1390, 440, 110), prices=(880, 1200, 400, 848), film_a=(1280, 1200, 384, 576), film_b=(1664, 1200, 384, 576), film_c=(0, 1500, 880, 440), double=(1280, 1776, 768, 272), lanes=(0, 1940, 880, 108))
def draw():
    from PIL import Image, ImageDraw, ImageFilter
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from thaitext import put, size_of
    im = Image.new('RGB', (2048, 2048), '#777'); d = ImageDraw.Draw(im); g = random.Random(12)
    def t(cx, cy, s, font, h, col, w=9999, **k):
        """words centred on cx, cy, not wider than w"""
        while h > 8:
            b = size_of(s, font, int(h))
            if b[2] - b[0] <= w: break
            h *= .95
        put(d, cx, cy, s, font, int(h), col, **k)
    def grad(x, y, w, h, *cs):
        q = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in cs]
        for j in range(h): f = j / max(1, h - 1) * (len(q) - 1); i = min(int(f), len(q) - 2); f -= i; d.line((x, y + j, x + w - 1, y + j), tuple(int(a + (b - a) * f) for a, b in zip(q[i], q[i + 1])))
    def ell(x, y, rx, ry, c, **k): d.ellipse((x - rx, y - ry, x + rx, y + ry), c, **k)
    # --- cloth banners
    x, y, w, h = CELLS['carving']; d.rectangle((x, y, x + w, y + h), '#3a2417'); d.rectangle((x + 14, y + 14, x + w - 14, y + h - 14), None, '#c99b52', 5)
    for s in (0, 1):                                                           # two carved scrolls
        cx = x + 120 if not s else x + w - 120; e = 1 if not s else -1
        for k in range(26): a = k * .42; r = 74 - k * 2.6; ell(cx + e * r * math.cos(a), y + 200 + r * math.sin(a), 10 - k * .25, 10 - k * .25, '#c99b52')
        for k in range(5): ell(cx + e * (-60 + 26 * k), y + 312 + 8 * (k % 2), 17, 8, '#a97a3a')
    t(x + w / 2, y + 160, 'งานไม้แกะสลัก', 'bro', 230, '#f4dfa8', 640); t(x + w / 2, y + 318, 'WOOD CARVING   รับสั่งทำ', 'ui', 54, '#e8c27a', 620)
    x, y, w, h = CELLS['soup']; grad(x, y, w, h, '#f1e2bd', '#e3cb97'); cx, cy = x + 170, y + 215; ell(cx, cy, 128, 128, '#2f5f8f'); ell(cx, cy, 116, 116, '#f4efe2'); ell(cx, cy, 98, 98, '#d9922f'); [d.arc((cx - 74 + 11 * k, cy - 60 + 7 * (k % 3), cx + 6 + 11 * k, cy + 20 + 9 * (k % 4)), 20, 300, '#f3dc9a', 6) for k in range(6)]; [ell(cx + 60 * math.cos(k), cy + 55 * math.sin(k * 1.7), 9, 6, ('#4d7d36', '#a3301e')[k % 2]) for k in range(9)]
    t(x + 478, y + 140, 'ข้าวซอย', 'bro', 200, '#7a2414', 340); t(x + 478, y + 270, 'ขนมจีนน้ำเงี้ยว', 'ui', 62, '#8d3b2a', 340); t(x + 478, y + 345, 'น้ำพริกอ่อง  น้ำพริกหนุ่ม', 'ui', 40, '#3f5f34', 350)
    x, y, w, h = CELLS['cotton']; grad(x, y, w, h, '#22386b', '#182a55')
    for k in range(31): a = x + 20 + k * 40; [d.polygon([(a, q), (a + 20, q - 22), (a + 40, q), (a + 20, q + 22)], c) for q, c in ((y + 34, ('#e9dfc4', '#c94f35')[k % 2]), (y + h - 34, ('#c94f35', '#e9dfc4')[k % 2]))]
    d.rectangle((x, y + 62, x + w, y + 68), '#e9dfc4'); d.rectangle((x, y + h - 68, x + w, y + h - 62), '#e9dfc4'); t(x + w / 2, y + 170, 'ผ้าฝ้ายทอมือ  ย้อมคราม', 'bro', 190, '#f6efd9', 1120); t(x + w / 2, y + 288, 'HAND-WOVEN COTTON', 'geo', 54, '#e6b95c', 900)
    x, y, w, h = CELLS['sausage']; d.rectangle((x, y, x + w, y + h), '#8d1f1a'); d.rectangle((x, y + 292, x + w, y + h), '#f1c84a'); t(x + w / 2, y + 145, 'ไส้อั่ว  แคบหมู', 'bro', 230, '#fff2c8', 720); t(x + w / 2, y + 345, 'น้ำพริกหนุ่ม  ของฝากเมืองเหนือ', 'ui', 62, '#7a1712', 740)
    x, y, w, h = CELLS['umbrella']; grad(x, y, w, h, '#e9e2cf', '#ddd2b4')
    for k, c in enumerate(('#c8432f', '#e3a93a', '#3f7f86')):
        cx, cy, r = x + 105 + k * 92, y + 150 + 62 * (k % 2), 78
        for i in range(12): d.pieslice((cx - r, cy - r, cx + r, cy + r), i * 30, i * 30 + 30, c, '#5a3a22', 2)
        d.ellipse((cx - r * .55, cy - r * .55, cx + r * .55, cy + r * .55), None, '#f6ecd0', 4); ell(cx, cy, 9, 9, '#3a2417')
    t(x + 620, y + 150, 'ร่มกระดาษสา', 'bro', 170, '#7a2f1d', 460); t(x + 620, y + 262, 'โคมล้านนา  กล่องไม้', 'ui', 62, '#35556a', 460); t(x + 620, y + 340, 'ปลีก - ส่ง', 'ui', 50, '#7a2f1d', 400)
    x, y, w, h = CELLS['silver']; d.rectangle((x, y, x + w, y + h), '#2d4a3f'); d.rectangle((x + 12, y + 12, x + w - 12, y + h - 12), None, '#cfd4d2', 4)
    for k in range(9): a = k * math.pi * 2 / 9; cx, cy = x + 140, y + 200; d.line((cx, cy, cx + 92 * math.cos(a), cy + 92 * math.sin(a)), '#cfd4d2', 5); ell(cx + 84 * math.cos(a), cy + 84 * math.sin(a), 17, 17, '#cfd4d2'); ell(cx + 84 * math.cos(a), cy + 84 * math.sin(a), 9, 9, '#2d4a3f')
    ell(x + 140, y + 200, 36, 36, '#cfd4d2'); ell(x + 140, y + 200, 22, 22, '#2d4a3f'); t(x + 555, y + 160, 'เครื่องเงิน เครื่องเขิน', 'bro', 190, '#eef0ee', 580); t(x + 555, y + 300, 'SILVER  &  LACQUER', 'geo', 52, '#d9b45c', 560)
    x, y, w, h = CELLS['rooms']; d.rectangle((x, y, x + w, y + h), '#e9e4d6'); d.rectangle((x, y, x + w, y + 18), '#2f5f8f'); t(x + w / 2, y + 84, 'ชั้นบน  ห้องว่างให้เช่า', 'ui', 84, '#2b4a72', 800); t(x + w / 2, y + 158, 'ROOM FOR RENT', 'arb', 42, '#b8332c', 700)
    for k, s in (('word_a', 'ปั๊มน้ำมัน'), ('word_b', 'SELF SERVICE')): x, y, w, h = CELLS[k]; d.rectangle((x, y, x + w, y + h), '#0f6f58'); t(x + w / 2, y + h / 2, s, 'lw' if k == 'word_a' else 'arb', 84 if k == 'word_a' else 52, '#f4f2ea', w - 24)
    # --- petrol station: drop, services, five prices, lanes
    def drop(cx, cy, r, c, c2):
        d.polygon([(cx + r * .92 * math.sin(a) * math.sin(a / 2) ** 1.7, cy - r * 1.1 * math.cos(a)) for a in [i * math.pi * 2 / 60 for i in range(60)]], c); d.arc((cx - r * .48, cy - r * .10, cx + r * .48, cy + r * .84), 95, 175, c2, max(4, int(r * .13)))
    x, y, w, h = CELLS['drop']; d.rectangle((x, y, x + w, y + h), '#0c5a49'); d.rectangle((x, y + 330, x + w, y + 344), '#e98a1f'); drop(x + w / 2, y + 165, 128, '#e98a1f', '#fff4dc'); t(x + w / 2, y + 372, 'น้ำมัน', 'ui', 40, '#f4f2ea', 300)
    x, y, w, h = CELLS['service']; d.rectangle((x, y, x + w, y + h), '#f2f1ea'); d.rectangle((x, y, x + w, y + 84), '#e98a1f'); t(x + w / 2, y + 42, 'เปิด 5.00 - 22.00 น.', 'ui', 36, '#ffffff', 270); [t(x + w / 2, y + 130 + 66 * i, s, 'ui', 44, c, 260) for i, (s, c) in enumerate((('ห้องน้ำ', '#0c5a49'), ('เติมลมฟรี', '#0c5a49'), ('น้ำดื่ม กาแฟ', '#0c5a49'), ('ล้างรถ', '#0c5a49')))]
    x, y, w, h = CELLS['prices']; d.rectangle((x, y, x + w, y + h), '#e8e8e2'); seg = dict(zip('0123456789', ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgedc', 'abc', 'abcdefg', 'abcdfg')))
    def digit(c, cx, cy, s, col, off):
        a, b, k = s * .52, s, s * .15; P = dict(a=((0, 0), (a, 0)), b=((a, 0), (a, b / 2)), c=((a, b / 2), (a, b)), d=((0, b), (a, b)), e=((0, b / 2), (0, b)), f=((0, 0), (0, b / 2)), g=((0, b / 2), (a, b / 2)))
        for n, ((x0, y0), (x1, y1)) in P.items(): e = k * .18; hz = y0 == y1; d.line((cx + x0 + (e if hz else 0) - (y0 - b / 2) * .08, cy + y0 + (0 if hz else e), cx + x1 - (e if hz else 0) - (y1 - b / 2) * .08, cy + y1 - (0 if hz else e)), col if n in seg[c] else off, int(k))
    for i, (n, p, c) in enumerate((('เบนซิน', '43.44', '#b8860f'), ('โซฮอล์ 95', '35.05', '#d9691c'), ('โซฮอล์ 91', '34.68', '#1e7a3c'), ('E20', '32.84', '#6fa52b'), ('ดีเซล B7', '31.94', '#1f4f94'))):
        u = y + 8 + i * 168; d.rounded_rectangle((x + 8, u, x + w - 8, u + 158), 10, c); t(x + w / 2, u + 30, n, 'ui', 42, '#ffffff', 340); d.rectangle((x + 34, u + 58, x + w - 34, u + 148), '#14171a'); cx = x + 62
        for q in p:
            if q == '.': ell(cx - 6, u + 134, 6, 6, '#ffb347'); cx += 12
            else: digit(q, cx, u + 68, 68, '#ffb347', '#2a2622'); cx += 66
    x, y, w, h = CELLS['lanes']; d.rectangle((x, y, x + w, y + h), '#f4f3ee')
    for i, (n, c) in enumerate((('E20', '#6fa52b'), ('91', '#1e7a3c'), ('95', '#d9691c'), ('ดีเซล', '#1f4f94'))): d.rounded_rectangle((x + 12 + 216 * i, y + 12, x + 212 + 216 * i, y + h - 12), 12, c); t(x + 112 + 216 * i, y + h / 2, n, 'ui', 62, '#ffffff', 190)
    # --- painted film posters, titles invented, no faces
    def hills(x, y, w, h, c, a, s):
        r = random.Random(s); f = [(r.uniform(.6, 3.4), r.uniform(0, 6), r.uniform(.3, 1.)) for _ in range(4)]; d.polygon([(x + i, y - a * sum(z * math.sin(i / w * p * 3.1 + q) for p, q, z in f) / 2) for i in range(0, w + 1, 4)] + [(x + w, y + h), (x, y + h)], c)
    x, y, w, h = CELLS['film_a']; q = Image.new('RGB', (2048, 2048)); grad(x, y, w, h, '#f0b04a', '#d8553a', '#5a2440'); ell(x + 250, y + 190, 78, 78, '#ffe7a8'); [hills(x, y + 250 + 58 * i, w, h - 250 - 58 * i, c, 40 - 4 * i, 20 + i) for i, c in enumerate(('#a3465a', '#73365a', '#4a2750', '#2c1a3a'))]
    [d.polygon([(x + 40 + 34 * k, y + 520), (x + 52 + 34 * k, y + 420 - 13 * (k % 3)), (x + 64 + 34 * k, y + 520)], '#1a1228') for k in range(9)]; t(x + w / 2, y + 76, 'ลมหนาว', 'bro', 150, '#fff3c4', 340, stroke=3, sfill='#7a1d2a'); t(x + w / 2, y + 455, 'ดอยหมอก', 'bro', 130, '#ffd25a', 330, stroke=3, sfill='#3a0f2a'); t(x + w / 2, y + 548, 'สีธรรมชาติทั้งเรื่อง', 'ui', 34, '#f6e3c0', 340)
    x, y, w, h = CELLS['film_b']; grad(x, y, w, h, '#0f2a2c', '#1c4a3a', '#0a1614'); ell(x + 90, y + 120, 50, 50, '#e9ecd0'); ell(x + 72, y + 110, 46, 46, '#123230')
    for k in range(13): a = x + g.randrange(0, w); d.line((a, y + 150, a + g.randrange(-30, 30), y + h), '#071110', g.randrange(8, 26))
    for s in (-1, 1): ell(x + w / 2 + s * 70, y + 300, 44, 26, '#f2b52a'); ell(x + w / 2 + s * 70, y + 300, 9, 24, '#120a05'); [d.line((x + w / 2 + s * (120 + 12 * k), y + 230 + 26 * k, x + w / 2 + s * (166 - 6 * k), y + 262 + 26 * k), '#d9862a', 12) for k in range(5)]
    [d.line((x + w / 2 + s * 14, y + 215 + 18 * k, x + w / 2 + s * (44 - 8 * k), y + 205 + 18 * k), '#d9862a', 9) for s in (-1, 1) for k in range(3)]; t(x + w / 2, y + 430, 'คืนเสือคำราม', 'bro', 140, '#e8402a', 350, stroke=3, sfill='#f6e3c0'); t(x + w / 2, y + 530, 'ฉายแล้ววันนี้', 'ui', 46, '#f6e3c0', 330); d.rectangle((x, y, x + 5, y + h), '#d8cfae')
    x, y, w, h = CELLS['film_c']; grad(x, y, w, h - 130, '#3a4a86', '#e07a4a', '#f6c45a'); d.rectangle((x, y + 300, x + w, y + h), '#2a3a5a'); ell(x + 620, y + 290, 84, 84, '#ffeaa8'); d.rectangle((x, y + 300, x + w, y + h), '#35406a'); [d.line((x + 620 - 80 + 3 * k + g.randrange(20), y + 306 + 9 * k, x + 700 - 3 * k - g.randrange(20), y + 306 + 9 * k), '#f3b566', 4) for k in range(13)]; hills(x, y + 270, w, 32, '#4a3a5f', 34, 5); d.rectangle((x, y + 300, x + w, y + 304), '#1f2747')
    d.polygon([(x + 330, y + 332), (x + 470, y + 372), (x + 700, y + 372), (x + 800, y + 300), (x + 822, y + 204), (x + 836, y + 206), (x + 830, y + 316), (x + 730, y + 400), (x + 450, y + 402)], '#150f1c'); d.polygon([(x + 520, y + 372), (x + 520, y + 318), (x + 585, y + 292), (x + 668, y + 318), (x + 668, y + 372)], '#150f1c')
    t(x + 300, y + 120, 'เรือหางแมงป่อง', 'bro', 170, '#fff0c0', 540, stroke=3, sfill='#5a1d2a'); t(x + 170, y + 398, 'เร็ว ๆ นี้', 'ui', 56, '#ffd25a', 260)
    x, y, w, h = CELLS['double']; d.rectangle((x, y, x + w, y + h), '#f3e9cf'); d.rectangle((x + 10, y + 10, x + w - 10, y + h - 10), None, '#a8261f', 8); t(x + w / 2, y + 105, 'ควบ ๒ เรื่อง', 'bro', 170, '#a8261f', 660); t(x + w / 2, y + 215, 'รอบ 13.00  19.30  21.30', 'ui', 54, '#2a4f86', 680)
    im.save(os.path.join(HERE, 'cityr_ads2.png'), optimize=True); im.resize((1300, 1300)).save(os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work', 'bc_ads2.jpg'))
if __name__ == '__main__': draw()
