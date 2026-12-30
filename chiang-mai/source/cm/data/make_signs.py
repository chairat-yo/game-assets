"""draws the words, symbols and painted umbrellas used by cm/t_props.py. Needs Pillow: python cm/data/make_signs.py
All words are plain generic Thai or English. signs.npz: masks (3 inks), names, rects; umbrella.npz: four painted papers."""
from PIL import Image, ImageDraw, ImageFont
import math, random, zipfile, struct, os
D = os.path.dirname(os.path.abspath(__file__)); F = 'C:/Windows/Fonts/'; TH, TB, EB = F + 'LeelawUI.ttf', F + 'leelawdb.ttf', F + 'segoeuib.ttf'; Q = 256; SS = 2
def npz(path, d):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for k, (dt, sh, raw) in d.items():
            h = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (dt, repr(tuple(sh))); n = 10 + len(h) + 1; h += ' ' * (-n % 64) + '\n'; z.writestr(k + '.npy', b'\x93NUMPY\x01\x00' + struct.pack('<H', len(h)) + h.encode() + raw)
W = [Image.new('L', (2048, 2048), 0) for _ in range(3)]; CELL = {}
class Cell:
    """drawing surface of one cell, in units of 1/256 cell; three inks"""
    def __init__(s, name, c, r, w, h): s.n, s.c, s.r, s.w, s.h = name, c, r, w, h; s.im = [Image.new('L', (w * Q * SS, h * Q * SS), 0) for _ in range(3)]; s.d = [ImageDraw.Draw(i) for i in s.im]; s.W, s.H = w * Q, h * Q; CELL[name] = (c / 8, r / 8, w / 8, h / 8)
    def text(s, t, size, x=.5, y=.5, ink=0, font=TB, maxw=.9):
        """Thai marks are placed by hand (this Pillow has no shaping): a tone above a vowel mark goes one step up, marks on tall letters go left"""
        def lay(f):
            u = f.size; pen = 0; o = []; up = 'ิีึืัํ็'; tone = '่้๊๋์'; low = 'ุู'
            for i, c in enumerate(t):
                if c in up or c in tone:
                    j = i - 1
                    while t[j] in up + tone: j -= 1
                    two = c in tone and (t[i - 1] in up or t[i + 1:i + 2] == 'ำ'); o.append((c, pen - (.09 * u if t[j] in 'ปฝฟ' else 0) - (.03 * u if two else 0), -(.215 * u if two else 0)))
                elif c in low: o.append((c, pen, 0))
                else: o.append((c, pen, 0)); pen += f.getlength(c)
            B = [s.d[ink].textbbox((a, b), c, font=f, anchor='ls') for c, a, b in o]; return o, (min(q[0] for q in B), min(q[1] for q in B), max(q[2] for q in B), max(q[3] for q in B))
        f = ImageFont.truetype(font, int(size * SS)); o, b = lay(f)
        if b[2] - b[0] > s.W * SS * maxw: f = ImageFont.truetype(font, int(size * SS * s.W * SS * maxw / (b[2] - b[0]))); o, b = lay(f)
        X, Y = s.W * SS * x - (b[0] + b[2]) / 2, s.H * SS * y - (b[1] + b[3]) / 2
        for c, a, e in o: s.d[ink].text((X + a, Y + e), c, 255, font=f, anchor='ls')
    def poly(s, p, ink=1, v=255): s.d[ink].polygon([(x * SS, y * SS) for x, y in p], v)
    def line(s, p, w, ink=1, v=255):
        q = [(x * SS, y * SS) for x, y in p]; s.d[ink].line(q, v, int(w * SS), joint='curve')
        for x, y in (q[0], q[-1]): r = w * SS / 2; s.d[ink].ellipse((x - r, y - r, x + r, y + r), v)
    def oval(s, x, y, rx, ry=None, ink=1, v=255): ry = ry or rx; s.d[ink].ellipse(((x - rx) * SS, (y - ry) * SS, (x + rx) * SS, (y + ry) * SS), v)
    def rect(s, a, b, c, d, ink=1, v=255, r=0): s.d[ink].rounded_rectangle((a * SS, b * SS, c * SS, d * SS), r * SS, v)
    def frame(s, m, w, ink=1, r=14): s.rect(m, m, s.W - m, s.H - m, ink, 255, r); s.rect(m + w, m + w, s.W - m - w, s.H - m - w, ink, 0, max(0, r - w))
    def done(s):
        for k in range(3): W[k].paste(s.im[k].resize((s.W, s.H), Image.LANCZOS), (s.c * Q, s.r * Q))
def board(name, c, r, w, h, t, size=150, style=0, y=.5):
    q = Cell(name, c, r, w, h)
    if style == 0: q.frame(12, 7)
    if style == 1: q.rect(0, s_ := q.H - 34, q.W, q.H, 1); q.rect(0, 0, q.W, 26, 1)
    if style == 2:
        q.frame(12, 5)
        for x in (44, q.W - 44):
            for k in range(8): a = k * math.pi / 4; q.oval(x + 13 * math.cos(a), q.H / 2 + 13 * math.sin(a), 7, ink=2)
            q.oval(x, q.H / 2, 7, ink=1)
    q.text(t, size, .5, y, 0, maxw=.72 if style == 2 else .84); q.done()
board('taxi', 0, 0, 4, 1, 'รถแดง', 170, 0); board('chiangmai', 4, 0, 4, 1, 'เชียงใหม่', 160, 1, .47); board('market', 0, 1, 4, 1, 'ตลาด', 170, 2); board('khaosoi', 4, 1, 4, 1, 'ข้าวซอย', 165, 2)
board('coffee', 0, 2, 2, 1, 'กาแฟ', 130, 0); board('fruit', 2, 2, 2, 1, 'ผลไม้', 130, 0); board('flower', 4, 2, 2, 1, 'ดอกไม้', 130, 0); board('lantern', 6, 2, 2, 1, 'โคมไฟ', 130, 0)
board('water', 0, 3, 2, 1, 'น้ำดื่ม', 130, 1, .48); board('post', 2, 3, 2, 1, 'ไปรษณีย์', 110, 1, .48); board('phone', 4, 3, 2, 1, 'โทรศัพท์', 110, 1, .48); board('bus', 6, 3, 2, 1, 'รถเมล์', 130, 1, .48)
board('saiua', 0, 4, 2, 1, 'ไส้อั่ว', 120, 0, .5)
q = Cell('dist', 2, 4, 4, 1); q.frame(10, 7); q.text('ดอยสุเทพ', 104, .36, .5, 0, maxw=.5); q.text('12', 110, .70, .5, 0); q.poly([(925, 60), (985, 128), (925, 196), (925, 158), (860, 158), (860, 98), (925, 98)], 0); q.done()
board('bin', 6, 4, 2, 1, 'ทิ้งขยะ', 120, 1, .48)
q = Cell('plate', 0, 5, 2, 1); q.frame(8, 7); q.text('กข 1955', 118, .5, .38); q.text('เชียงใหม่', 58, .5, .80, font=TB); q.done()
q = Cell('cluster', 2, 5, 2, 1)
for cx, R in ((150, 104), (362, 104)):
    q.oval(cx, 128, R, ink=1); q.oval(cx, 128, R - 6, ink=1, v=0)
    for i in range(41): a = math.radians(135 + 270 * i / 40); r0 = R - (22 if i % 4 else 32); q.line([(cx + r0 * math.cos(a), 128 + r0 * math.sin(a)), (cx + (R - 12) * math.cos(a), 128 + (R - 12) * math.sin(a))], 3 if i % 4 else 5, 0)
    a = math.radians(205 if cx < 200 else 160); q.line([(cx, 128), (cx + 74 * math.cos(a), 128 + 74 * math.sin(a))], 7, 2); q.oval(cx, 128, 13, ink=0)
q.text('km/h', 26, 150 / 512, .72, font=EB); q.done()
q = Cell('tea', 4, 5, 1, 1); q.oval(128, 128, 116); q.oval(128, 128, 104, v=0); q.text('ชา', 130); q.done()
q = Cell('umbrella', 5, 5, 1, 1); q.oval(128, 128, 116); q.oval(128, 128, 104, v=0); q.text('ร่ม', 130); q.done()
q = Cell('danger', 6, 5, 1, 1); q.poly([(128, 14), (246, 206), (10, 206)], 1); q.poly([(128, 44), (220, 194), (36, 194)], 2); q.poly([(140, 74), (98, 142), (126, 142), (112, 188), (162, 118), (134, 118), (152, 74)], 0); q.text('อันตราย', 40, .5, .905); q.done()
q = Cell('meter', 7, 5, 1, 1); q.oval(128, 128, 118, ink=1); q.rect(64, 62, 192, 104, 0, 255, 4)
for i in range(5): q.text(str((3, 1, 9, 5, 2)[i]), 36, (78 + i * 25) / 256, .322, 2, EB)
for i in range(21): x = 60 + i * 6.8; q.line([(x, 150), (x, 160 if i % 5 else 168)], 2, 0)
q.text('kWh', 30, .5, .76, 0, EB); q.done()
q = Cell('stop', 0, 6, 1, 1); o = lambda R: [(128 + R * math.cos(math.radians(22.5 + 45 * k)), 128 + R * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]; q.poly(o(136), 1); q.poly(o(124), 2); q.text('หยุด', 88, .5, .5, 0); q.done()
q = Cell('noentry', 1, 6, 1, 1); q.oval(128, 128, 126, ink=1); q.oval(128, 128, 118, ink=2); q.rect(34, 104, 222, 152, 0, 255, 6); q.done()
q = Cell('speed', 2, 6, 1, 1); q.oval(128, 128, 126, ink=1); q.oval(128, 128, 94, ink=2); q.text('40', 118, .5, .5, 0, EB); q.done()
q = Cell('curve', 3, 6, 1, 1); q.rect(0, 0, 256, 256, 1); q.rect(12, 12, 244, 244, 0, 255, 10); q.rect(20, 20, 236, 236, 0, 0, 8); S = [(128 + (x * .707 - y * .707), 128 + (x * .707 + y * .707)) for x, y in [(8, 76), (8, 20), (0, -4), (-22, -24), (-30, -40), (-30, -58)]]; q.line(S, 20, 0); q.poly([(128 + (x * .707 - y * .707), 128 + (x * .707 + y * .707)) for x, y in [(-30, -92), (-58, -54), (-2, -54)]], 0); q.done()
q = Cell('buttons', 4, 6, 1, 1); q.frame(8, 5)
for j in range(4):
    for i in range(3): q.rect(34 + i * 66, 30 + j * 52, 88 + i * 66, 68 + j * 52, 1, 255, 8); q.text('123456789*0#'[j * 3 + i], 32, (61 + i * 66) / 256, (49 + j * 52) / 256, 0, EB)
q.done()
q = Cell('tv', 5, 6, 1, 1); q.done()
R = random.Random(5)
for n, c in (('talismanA', 6), ('talismanB', 7)):                             # invented scribbles: loops, knots and boxes, no letters of any script
    q = Cell(n, c, 6, 1, 2); q.frame(12, 5, 0, 4); q.frame(22, 2, 0, 2); y = 52
    for k in range(9):
        x = 128 + R.uniform(-8, 8); w = R.uniform(40, 76); P = [(x + w * math.sin(t * .55 + k) * (.55 + .45 * math.sin(t * .21)), y + 34 * t / 30 + 13 * math.cos(t * (1.1 if k % 2 else .7))) for t in range(31)]; q.line(P, R.uniform(5, 9), 0); y += 45
        if k % 3 == 1: q.oval(x, y - 6, 13, ink=0); q.oval(x, y - 6, 7, ink=0, v=0)
    q.line([(128 + R.uniform(-3, 3), a) for a in range(44, 470, 14)], 5, 0); q.rect(92, 420, 164, 484, 2, 255, 5); q.rect(100, 428, 156, 476, 2, 0); q.line([(112, 440), (146, 440), (112, 464), (146, 464)], 6, 2); q.done()
for i, t in enumerate(('20', '40')): q = Cell('price' + t, i, 7, 1, 1); q.frame(10, 6, 1); q.text(t, 140, .5, .42, 0, EB); q.text('บาท', 52, .5, .82, 0); q.done()
for i, n in enumerate(('labelA', 'labelB')):                                   # bottle labels: a fruit or a wave between two bands
    q = Cell(n, 2 + i, 7, 1, 1); q.rect(0, 0, 256, 60, 1); q.rect(0, 200, 256, 256, 1)
    if i: [q.line([(x, 130 + 16 * math.sin(x / 20 + k)) for x in range(0, 257, 8)], 12, 0) for k in range(0, 5, 2)]
    else: [q.oval(x, 130, 42, ink=2) for x in (64, 192)]; [q.oval(x + 12, 92, 18, 9, 0) for x in (64, 192)]
    q.done()
q = Cell('open', 4, 7, 1, 1); q.frame(12, 6, 1); q.text('เปิด', 110, .5, .5, 0); q.done()
q = Cell('ghosttv', 5, 7, 1, 1); q.oval(128, 118, 24, 32, 0); q.poly([(92, 256), (100, 166), (116, 146), (140, 146), (156, 166), (164, 256)], 0); q.done()
os.makedirs(D, exist_ok=True); m = Image.merge('RGB', W); nm = list(CELL); npz(D + '/signs.npz', dict(masks=('|u1', (2048, 2048, 3), m.tobytes()), rects=('<f8', (len(nm), 4), b''.join(struct.pack('<4d', *CELL[n]) for n in nm)), names=('<U12', (len(nm),), b''.join(n.ljust(12, '\0')[:12].encode('utf-32-le') for n in nm)))); m.save(D + '/../../work/pr_signs.png')
# ------------------------------------------------------------------ painted umbrellas, seen from above
def hexa(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
def mixc(a, b, t): return tuple(int(x + (y - x) * t) for x, y in zip(a, b))
def shape(d, pts, c): d.polygon(pts, c)
def petal(cx, cy, a, L, w, notch=.12, n=14):
    R1 = [(t / n, math.sin(math.pi * (t / n) ** .8) ** .75) for t in range(n + 1)]; P = [(u * L * (1 - (notch if u > .97 else 0)), v * w / 2) for u, v in R1] + [(u * L, -v * w / 2) for u, v in R1[::-1]]; c, s = math.cos(a), math.sin(a); return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in P]
def bloom(d, x, y, r, c0, c1, g, n=9, rings=4):
    for k in range(rings):
        q = r * (1 - k / rings * .72); o = g.random() * 6
        for i in range(n - k): a = o + i * 2 * math.pi / (n - k); L = q * g.uniform(.9, 1.08); d.polygon(petal(x, y, a, L * 1.03, L * .92), mixc(c0, (40, 10, 20), .28)); d.polygon(petal(x, y, a, L, L * .84), mixc(c0, c1, k / rings * .8 + g.uniform(0, .15))); d.line([(x + math.cos(a) * L * .3, y + math.sin(a) * L * .3), (x + math.cos(a) * L * .86, y + math.sin(a) * L * .86)], mixc(c0, c1, .9), max(2, int(r * .02)))
    for i in range(16): a = g.random() * 6.3; q = g.random() * r * .16; e = r * .035; d.ellipse((x + q * math.cos(a) - e, y + q * math.sin(a) - e, x + q * math.cos(a) + e, y + q * math.sin(a) + e), (246, 200, 70))
def leafp(d, x, y, a, L, c, g):
    d.polygon(petal(x, y, a, L * 1.04, L * .40, 0), mixc(c, (0, 0, 0), .45)); d.polygon(petal(x, y, a, L, L * .34, 0), mixc(c, (230, 240, 150), g.uniform(0, .3))); d.line([(x, y), (x + math.cos(a) * L * .92, y + math.sin(a) * L * .92)], mixc(c, (240, 250, 190), .55), 3)
U = Image.new('RGB', (2048, 2048)); C = 1024
for i, (bg, rim, f0, f1, lf, mode) in enumerate((('#b3231d', '#e3b04a', '#f3b6c4', '#fff4ec', '#2f6a3c', 0), ('#1f6d86', '#f0e2b8', '#f7f1e6', '#ffd4dc', '#2f7a4a', 1), ('#e0a624', '#8f2018', '#c8322c', '#f7a08a', '#3b6b2c', 0), ('#efe2cb', '#3c2a5a', '#7d4aa0', '#d9b6ea', '#40794a', 2))):
    g = random.Random(40 + i); im = Image.new('RGB', (C * 2, C * 2), hexa(bg)); d = ImageDraw.Draw(im); c = C; R0 = C
    for r, w in ((.985, 26), (.93, 9), (.30, 8), (.25, 18)): d.ellipse((c - R0 * r, c - R0 * r, c + R0 * r, c + R0 * r), outline=hexa(rim), width=w)
    for k in range(48): a = k * math.pi / 24; x, y = c + R0 * .957 * math.cos(a), c + R0 * .957 * math.sin(a); d.ellipse((x - 9, y - 9, x + 9, y + 9), hexa(rim))
    for s in range(2 if mode == 0 else 1 if mode == 2 else 3):                 # sprays of flowers on the open ring between .33 and .90
        a0 = s * 2 * math.pi / (2 if mode == 0 else 1 if mode == 2 else 3) + .4; span = (1.15, .85, 2.1)[mode]
        st = [(c + R0 * (.60 + .13 * math.sin(t * 3 + s)) * math.cos(a0 - span + 2 * span * t), c + R0 * (.60 + .13 * math.sin(t * 3 + s)) * math.sin(a0 - span + 2 * span * t)) for t in [j / 40 for j in range(41)]]; d.line(st, (74, 48, 30), 16, joint='curve')
        for j in range(2, 40, 2): x, y = st[j]; b = math.atan2(st[j][1] - st[j - 1][1], st[j][0] - st[j - 1][0]); leafp(d, x, y, b + (1 if j % 4 else -1) * g.uniform(.6, 1.2), R0 * g.uniform(.13, .20), hexa(lf), g)
        for t, r in ((.5, .20), (.22, .15), (.78, .15), (.05, .085), (.95, .085)): x, y = st[int(t * 40)]; bloom(d, x + g.uniform(-20, 20), y + g.uniform(-20, 20), R0 * r, hexa(f0), hexa(f1), g)
    if mode:                                                                  # butterflies
        for k in range(2):
            a = 2.5 + k * 1.5 if mode == 1 else 3.3 + k * .9; x, y = c + R0 * .60 * math.cos(a), c + R0 * .60 * math.sin(a); b = g.random() * 6
            for q, L in ((.6, .12), (-.6, .12), (2.2, .08), (-2.2, .08)): d.polygon(petal(x, y, b + q, R0 * L, R0 * L * .9, 0), hexa('#2a2230')); d.polygon(petal(x, y, b + q, R0 * L * .82, R0 * L * .62, 0), hexa(('#f3a13b', '#e4684a')[k]))
            d.line([(x - math.cos(b) * R0 * .05, y - math.sin(b) * R0 * .05), (x + math.cos(b) * R0 * .06, y + math.sin(b) * R0 * .06)], (30, 22, 30), 12)
    U.paste(im.resize((C, C), Image.LANCZOS), (i % 2 * C, i // 2 * C))
npz(D + '/umbrella.npz', dict(rgb=('|u1', (2048, 2048, 3), U.tobytes()))); U.resize((1024, 1024)).save(D + '/../../work/pr_umb.png')
print(len(CELL), 'cells'); print({f: os.path.getsize(D + '/' + f) for f in os.listdir(D)})
