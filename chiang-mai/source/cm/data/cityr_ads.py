"""Invented posters and boards for cm/b_city.py (no real companies). python cm/data/cityr_ads.py  (system Python with Pillow) -> cm/data/cityr_ads.npy via PNG: writes cityr_ads.png"""
import sys, os, math, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import city_text as Q
from PIL import Image, ImageDraw, ImageFont, ImageFilter
B, U, SR = 'C:/Windows/Fonts/leelawdb.ttf', 'C:/Windows/Fonts/LeelawUI.ttf', 'C:/Windows/Fonts/georgiab.ttf'
im = Image.new('RGB', (2048, 2048), '#888'); d = ImageDraw.Draw(im)
def t(cx, cy, s, h, col, font=B, w=9999):
    """text centred on cx, cy, about h high, not wider than w"""
    while h > 8:
        f = ImageFont.truetype(font, int(h)); l, tp, r, b = Q.box_(s, f)
        if r - l <= w: break
        h *= .94
    Q.put(d, (cx - (l + r) / 2, cy - (tp + b) / 2), s, col, f)
def grad(x, y, w, h, a, b):
    ca, cb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b)]
    for j in range(h): k = j / h; d.line((x, y + j, x + w - 1, y + j), tuple(int(p + (q - p) * k) for p, q in zip(ca, cb)))
def flower(cx, cy, r, col, mid, n=8):
    for i in range(n): a = i * 2 * math.pi / n; x, y = cx + math.cos(a) * r * .6, cy + math.sin(a) * r * .6; d.ellipse((x - r * .34, y - r * .34, x + r * .34, y + r * .34), col)
    d.ellipse((cx - r * .3, cy - r * .3, cx + r * .3, cy + r * .3), mid)
g = random.Random(4)
# --- four upright posters 512 x 768
grad(0, 0, 512, 768, '#2b3377', '#c02a4d'); [flower(g.randrange(40, 470), g.randrange(170, 420), g.randrange(24, 60), g.choice(['#f06a8a', '#f7b04a', '#7cc7c0', '#f3e3c0']), '#fff3d0') for _ in range(16)]; t(256, 70, 'สีสันล้านนา', 78, '#f6e9c8', w=440); t(256, 140, 'LANNA COLOURS', 30, '#f3b24a', U); [d.rectangle((40 + i * 150, 470, 172 + i * 150, 600), '#f3e9d6') for i in range(3)]; [t(106 + i * 150, 525, s, 64, '#c02a4d', w=120) for i, s in enumerate(('30%', '10%', '30%'))]; t(256, 660, 'ลดทั้งห้าง ตลอดเดือน', 42, '#fff', w=440); t(256, 720, '3 ก.พ. - 20 ก.พ.', 30, '#f6d9a0', U)
grad(512, 0, 512, 768, '#c3203f', '#a5183a'); t(768, 90, 'SALE', 170, '#fff', w=430); t(768, 215, 'ลดล้างสต๊อก', 76, '#ffd9c0', w=430); t(768, 380, '70%', 260, '#fff', w=430); t(768, 540, 'สินค้าที่ร่วมรายการ', 44, '#ffd9c0', U, 430); d.rectangle((560, 590, 976, 596), '#fff'); t(768, 650, 'ผ้าพื้นเมือง รองเท้า กระเป๋า', 40, '#fff', w=430); t(768, 715, '1 ม.ค. - 31 ธ.ค.', 34, '#ffd9c0', U)
grad(1024, 0, 512, 768, '#16264f', '#3a2f6b'); [d.ellipse((x - 14, y - 20, x + 14, y + 20), '#f2a93f') for x, y in [(1024 + g.randrange(30, 480), g.randrange(180, 330)) for _ in range(26)]]; [d.polygon([(1060 + i * 88, 400 + (i % 2) * 24), (1124 + i * 88, 400 + (i % 2) * 24), (1112 + i * 88, 470), (1100 + i * 88, 490), (1118 + i * 88, 540), (1066 + i * 88, 540), (1084 + i * 88, 490), (1072 + i * 88, 470)], ('#a8482a', '#7a2f3a', '#8a6a2e')[i % 3]) or d.ellipse((1056 + i * 88, 390 + (i % 2) * 24, 1128 + i * 88, 412 + (i % 2) * 24), '#efe2c0') or [d.line((1064 + i * 88 + k * 11, 412 + (i % 2) * 24, 1072 + i * 88 + k * 8, 468), '#e2b45a', 3) for k in range(6)] for i in range(5)]; t(1280, 70, 'ดนตรีในสวน', 80, '#fff', w=440); t(1280, 138, 'MUSIC IN THE GARDEN', 30, '#f2a93f', U); t(1280, 610, 'ทุกเย็นวันศุกร์ 18.00 น.', 42, '#fff', w=440); t(1280, 690, 'เข้าชมฟรี ชั้นดาดฟ้า', 46, '#f2a93f', w=440)
grad(1536, 0, 512, 768, '#e9dcc0', '#d8c39a'); d.ellipse((1626, 210, 1960, 544), '#8d3b2a'); d.ellipse((1650, 234, 1936, 520), '#e8b85a'); d.ellipse((1690, 274, 1896, 480), '#a5542f'); [d.arc((1700 + i * 26, 300 + (i % 3) * 30, 1770 + i * 26, 360 + (i % 3) * 30), 0, 300, '#f3dc9a', 9) for i in range(5)]; t(1792, 80, 'ข้าวซอย', 110, '#6b2c1c', w=430); t(1792, 165, 'ขนมจีนน้ำเงี้ยว', 52, '#8d3b2a', w=430); t(1792, 610, 'ศูนย์อาหาร ชั้น 2', 56, '#6b2c1c', w=430); t(1792, 690, 'FOOD CENTER', 46, '#2f6b4c', w=430)
# --- two wide boards 1024 x 512
grad(0, 768, 1024, 512, '#2c9bd0', '#1d7fb4'); d.rounded_rectangle((60, 830, 430, 1080), 14, '#f4f4f0'); t(245, 920, 'ให้เช่า', 150, '#d0232b', w=330); t(245, 1035, 'อาคารพร้อมที่ดิน', 44, '#1d3f6b', w=330); [d.rounded_rectangle((480, 840 + i * 86, 980, 906 + i * 86), 8, '#f4f4f0') for i in range(3)]; [t(730, 873 + i * 86, s, 44, '#1d2f45', w=470) for i, s in enumerate(('โฉนด 0000-0', '10-0-00 ไร่', 'ติดต่อสำนักงาน'))]; t(512, 1180, 'โทร 053-000-000', 90, '#fff', w=900)
# old-style banner of the market: sepia print with the market front, a samlor and hand-drawn letters, no people
grad(1024, 768, 1024, 512, '#5a4028', '#2c1d14')
def front(x, y, w, h, c, k):
    """old market front: flat gable, rows of windows, awnings"""
    d.rectangle((x, y, x + w, y + h), c); d.polygon([(x + w * .30, y), (x + w * .5, y - h * .34), (x + w * .70, y)], c); d.rectangle((x + w * .33, y - h * .10, x + w * .67, y), c); d.ellipse((x + w * .5 - h * .08, y - h * .19, x + w * .5 + h * .08, y - h * .03), k); n = 13
    for i in range(n):
        a = x + w * (i + .22) / n; b = x + w * (i + .78) / n
        for r in (0, 1): u = y + h * (.10 + .26 * r); d.rectangle((a, u, b, u + h * .17), k); d.line(((a + b) / 2, u, (a + b) / 2, u + h * .17), c, 2)
        d.polygon([(x + w * i / n + 2, y + h * .64), (x + w * (i + 1) / n - 2, y + h * .64), (x + w * (i + 1) / n + 4, y + h * .74), (x + w * i / n - 4, y + h * .74)], ('#a5673a', '#cdb083')[i % 2]); d.rectangle((a - 4, y + h * .76, b + 4, y + h), k)
front(1090, 1010, 892, 170, '#b8935e', '#3b2617')
def samlor(x, y, s, c, c2):
    """three-wheeled bicycle cab seen from the side; x, y = ground under the front wheel"""
    W = max(2, int(s * .022)); wl = lambda a, r: (d.ellipse((a - r, y - 2 * r, a + r, y), None, c, W + 1), [d.line((a, y - r, a + r * math.cos(q * .524), y - r + r * math.sin(q * .524)), c, 1) for q in range(12)]); wl(x, s * .19); wl(x + s * .82, s * .20)
    d.line((x, y - s * .19, x + s * .06, y - s * .62, x - s * .04, y - s * .66), c, W + 1); d.line((x + s * .05, y - s * .52, x + s * .30, y - s * .22, x + s * .26, y - s * .56), c, W + 1); d.rectangle((x + s * .20, y - s * .60, x + s * .33, y - s * .56), c); d.line((x + s * .30, y - s * .22, x + s * .82, y - s * .20), c, W + 1)
    d.polygon([(x + s * .48, y - s * .24), (x + s * .52, y - s * .46), (x + s * .92, y - s * .46), (x + s * 1.04, y - s * .70), (x + s * 1.10, y - s * .68), (x + s * 1.02, y - s * .24)], c2); d.pieslice((x + s * .42, y - s * 1.12, x + s * 1.14, y - s * .42), 180, 345, c2, c); d.arc((x + s * .42, y - s * 1.12, x + s * 1.14, y - s * .42), 180, 345, c, W + 1)
    for q in (.60, .78, .96): d.line((x + s * q, y - s * (1.08 - abs(q - .78) * .5), x + s * .80, y - s * .50), c, 2)
samlor(1130, 1252, 170, '#1d120b', '#9c3b26'); samlor(1660, 1258, 190, '#1d120b', '#2f6a62')
d.rectangle((1024, 1254, 2048, 1280), '#1d120b')
for o_, c in (((7, 7), '#1a0f08'), ((0, 0), '#d8442a')): t(1536 + o_[0], 868 + o_[1], 'กาดหลวง', 176, c, w=640)
for o_, c in (((4, 4), '#1a0f08'), ((0, 0), '#f0d9a0')): t(1536 + o_[0], 962 + o_[1], 'ของดีเมืองเหนือ คู่เมืองเชียงใหม่', 50, c, w=760)
for x in (1070, 1890):
    for k in range(3): d.ellipse((x + k * 12, 800 + k * 12, x + 90 - k * 12, 890 - k * 12), ('#c9a25c', '#5a4028', '#c9a25c')[k])
d.rectangle((1034, 778, 2038, 1270), None, '#c9a25c', 5); d.rectangle((1046, 790, 2026, 1258), None, '#c9a25c', 2)
g2 = random.Random(8); [d.line((x, y, x + g2.randrange(-20, 20), y + g2.randrange(-4, 5)), ('#7a5a3a', '#3a271a')[g2.randrange(2)], 1) for x, y in [(g2.randrange(1030, 2040), g2.randrange(772, 1276)) for _ in range(700)]]
# --- three boards 682 x 384
d.rectangle((0, 1280, 682, 1664), '#1f4a37'); d.rectangle((0, 1330, 682, 1352), '#b8332c'); t(341, 1470, 'บ้านสวนสเต็ก', 110, '#f3ead2', w=600); t(341, 1585, 'STEAK & SALAD', 54, '#e2b65a', w=560)
d.rectangle((682, 1280, 1365, 1664), '#d98a2b'); d.rectangle((706, 1304, 1341, 1640), None, '#fff2d0', 6); t(1023, 1430, 'ศูนย์อาหาร', 130, '#fff8e6', w=580); t(1023, 1560, 'FOOD CENTER', 66, '#6b2c1c', w=560)
d.rectangle((1365, 1280, 2048, 1664), '#e9e5d8'); d.rectangle((1365, 1280, 1420, 1664), '#28517a'); t(1735, 1425, 'ร้านหนังสือ', 120, '#28517a', w=560); t(1735, 1560, 'BOOKS & TOYS', 60, '#b8332c', w=540)
# --- four boards 512 x 384
d.rectangle((0, 1664, 512, 2048), '#7c1d1a'); d.rectangle((16, 1680, 496, 2032), None, '#e2b65a', 5); t(256, 1800, 'กาดหลวง', 120, '#f3d98a', w=430); t(256, 1930, 'ของฝากเมืองเหนือ', 54, '#fff4d8', w=430)
d.rectangle((512, 1664, 1024, 2048), '#1c56a0'); t(650, 1856, 'P', 300, '#fff'); t(860, 1800, 'ที่จอดรถ', 80, '#fff', w=270); t(860, 1920, 'PARKING', 54, '#f0c83c', w=270)
d.rectangle((1024, 1664, 1536, 2048), '#f2efe4'); d.rectangle((1024, 1664, 1536, 1730), '#a8231d'); t(1280, 1697, 'ราคาวันนี้ / ลิตร', 40, '#fff', w=460); [t(1140, 1790 + i * 80, s, 46, '#222', w=200) or t(1410, 1790 + i * 80, p, 62, '#a8231d', w=200) for i, (s, p) in enumerate((('เบนซิน', '38.44'), ('ดีเซล', '29.94'), ('แก๊ส', '24.60')))]
d.rectangle((1536, 1664, 2048, 2048), '#e4dfd0'); d.rectangle((1536, 1664, 2048, 2048), None, '#5b3a24', 14); t(1792, 1790, 'ปิดปรับปรุง', 100, '#5b3a24', w=430); t(1792, 1900, 'ขออภัยในความไม่สะดวก', 44, '#5b3a24', w=440); t(1792, 1975, 'CLOSED', 60, '#a8231d')
im.save(os.path.join(HERE, 'cityr_ads.png'), optimize=True); im.resize((1000, 1000)).save(os.path.join(Q.WORK, 'bc_ads.jpg'))
