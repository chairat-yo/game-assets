"""Letters and shop signs of the city module. Two steps, because Pillow and numpy live in different Pythons:
  python cm/data/city_text.py draw          (system Python with Pillow)  -> work/city_t_*.pgm, work/city_signs_*.pgm
  ./py.sh cm/data/city_text.py trace        (Blender Python with numpy)  -> cm/data/city_text.npz, cm/data/city_signs.npz
city_text.npz: outlines of large words, cut into triangles, for raised letters. city_signs.npz: sheet of sign faces, two masks (writing, border)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work'); B, U = 'C:/Windows/Fonts/leelawdb.ttf', 'C:/Windows/Fonts/LeelawUI.ttf'
WORDS = dict(warorot='ตลาดวโรรส', sanpakhoi='ตลาดสันป่าข่อย', cmu='มหาวิทยาลัยเชียงใหม่', cmuen='CHIANG MAI UNIVERSITY', ksk='กาดสวนแก้ว', kskback='KAD SUAN KAEW', hosp='โรงพยาบาล', er='EMERGENCY', erth='ฉุกเฉิน', opd='ผู้ป่วยนอก', station='สถานีรถไฟเชียงใหม่', cinema='โรงภาพยนตร์', cinen='CINEMA', cafe='กาแฟ', cafeen='COFFEE', bazaar='ไนท์บาซาร์', bazen='NIGHT BAZAAR', lamyai='ตลาดต้นลำไย', arts='หอศิลปวัฒนธรรมเมืองเชียงใหม่', fuel='ปั๊มน้ำมัน', year='๒๔๖๗', open='เปิด', hotel='HOTEL', gate='ประตูระบายน้ำ', bridge='สะพานนวรัฐ')
WIDE = '''ร้านขายยา|เฮือนทอง|กาแฟสด|ข้าวซอย|ผ้าไหม ผ้าฝ้าย|ของฝากเมืองเหนือ|ไส้อั่ว แคบหมู|น้ำพริกหนุ่ม|ช่างตัดผม|เครื่องเขียน|ซ่อมนาฬิกา|แว่นตา|ก๋วยเตี๋ยวเรือ|อาหารตามสั่ง|ขนมจีนน้ำเงี้ยว|ผลไม้สด|เสื้อผ้าพื้นเมือง|รองเท้า กระเป๋า|เครื่องเงิน|งานไม้แกะสลัก|ดอกไม้สด|ซัก อบ รีด|ให้เช่า|ขายอาคาร|นวดแผนไทย|COFFEE|THAI SILK|TAILOR|GUEST HOUSE|ATM|เปิด OPEN|ปิดกิจการ|ห้องตรวจ 4|ทางออก EXIT|หอผู้ป่วย 7|ฉุกเฉิน|จ่ายยา|ห้องน้ำ|ลิฟต์ LIFT|ห้ามสูบบุหรี่|ชำระเงิน|เครื่องเทศ|อาหารแห้ง|ชั้น 2|ขบวนรถออก|วันนี้ 19.30|เร็วๆ นี้|ดีเซล'''.split('|')
TALL = '''ร้าน/ยา|เฮือน/ทอง|กา/แฟ|โรง/แรม|ผ้า/ไหม|ซ่อม/รถ|ตัด/ผม|นวด/ไทย|อา/หาร|หมอ/ฟัน|HOTEL|KTV|เช่า/รถ|ชา/นม|SPA|เฮือน/พัก'''.split('|')
TONE, UPV, TALLC = '\u0e48\u0e49\u0e4a\u0e4b\u0e4c', '\u0e31\u0e34\u0e35\u0e36\u0e37\u0e47\u0e4d', '\u0e1b\u0e1d\u0e1f'
def put(d, xy, t, fill, f):
    """draws Thai with the marks in the right place (Pillow without raqm does not shape): tone above an upper vowel moves up, marks on tall letters move left"""
    x, y = xy; s = f.size
    for i, c in enumerate(t):
        dx = dy = 0; b = i
        while b > 0 and t[b] in TONE + UPV + '\u0e38\u0e39': b -= 1
        if c in TONE and (t[i - 1] in UPV or t[i + 1:i + 2] == '\u0e33'): dy = -.20 * s
        if c in TONE + UPV and t[b] in TALLC: dx = -.13 * s
        d.text((x + f.getlength(t[:i]) + dx, y + dy), c, fill, f, anchor='ls')
def box_(t, f):
    from PIL import Image, ImageDraw
    im = Image.new('L', (int(f.getlength(t)) + 200, f.size * 3)); put(ImageDraw.Draw(im), (100, f.size * 2), t, 255, f); l, tp, r, b = im.getbbox(); return l - 100, tp - f.size * 2, r - 100, b - f.size * 2
def draw():
    from PIL import Image, ImageDraw, ImageFont
    for k, t in WORDS.items():
        f = ImageFont.truetype(B, 220); l, tp, r, b = box_(t, f); im = Image.new('L', (r - l + 24, 420)); put(ImageDraw.Draw(im), (12 - l, 290), t, 255, f); im.save(f'{WORK}/city_t_{k}.pgm')
    A, E = Image.new('L', (2048, 2048)), Image.new('L', (2048, 2048)); da, de = ImageDraw.Draw(A), ImageDraw.Draw(E)
    def fit(t, w, h, font):
        s = 110
        while s > 10:
            f = ImageFont.truetype(font, s); l, tp, r, b = box_(t, f)
            if r - l <= w and b - tp <= h: return f, l, tp, r, b
            s -= 3
    for i, t in enumerate(WIDE):
        x, y = i % 4 * 512, i // 4 * 128; f, l, tp, r, b = fit(t, 452, 92 if i % 3 else 74, U if i % 5 == 3 else B); cy = 64 if i % 3 else 54; put(da, (x + 256 - (l + r) / 2, y + cy - (tp + b) / 2), t, 255, f)
        if i % 3 == 0: de.rectangle((x + 60, y + 100, x + 452, y + 104), 255); [da.rectangle((x + 130 + q * 42, y + 109, x + 158 + q * 42, y + 115), 200) for q in range(6)]
        if i % 4 == 1: de.rectangle((x + 7, y + 7, x + 504, y + 120), None, 255, 4)
        if i % 4 == 2: de.rectangle((x, y, x + 24, y + 127), 255); de.rectangle((x + 487, y, x + 511, y + 127), 255)
        if i % 4 == 3: de.rectangle((x, y + 116, x + 511, y + 127), 255)
    for i, t in enumerate(TALL):
        x, y = i % 16 * 128, 1536; q = t.split('/') if '/' in t else list(t) if t.isascii() else [t]; n = len(q); h = 460 // max(n, 2)
        for j, s in enumerate(q): f, l, tp, r, b = fit(s, 104, min(h - 14, 120), B); put(da, (x + 64 - (l + r) / 2, y + 256 + (j - (n - 1) / 2) * h - (tp + b) / 2), s, 255, f)
        de.rectangle((x + 5, y + 5, x + 122, y + 506), None, 255, 5) if i % 2 else de.rectangle((x, y, x + 127, y + 22), 255)
    A.save(f'{WORK}/city_signs_a.pgm'); E.save(f'{WORK}/city_signs_e.pgm')
def pgm(p):
    import numpy as np
    d = open(p, 'rb').read(); h = d.split(None, 4)[:4]; w, y = int(h[1]), int(h[2]); return np.frombuffer(d[-w * y:], np.uint8).reshape(y, w)
def loops(a):
    """outlines at half coverage, as closed lists of points (x right, y down), by walking the cells of the picture"""
    import numpy as np
    a = np.pad(a.astype(float), 1) - 127.5; s = a > 0; c = s[:-1, :-1] * 1 + s[:-1, 1:] * 2 + s[1:, 1:] * 4 + s[1:, :-1] * 8; seg = {}
    E = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 5: [(3, 0), (1, 2)], 6: [(0, 2)], 7: [(3, 2)], 8: [(2, 3)], 9: [(2, 0)], 10: [(0, 1), (2, 3)], 11: [(2, 1)], 12: [(1, 3)], 13: [(1, 0)], 14: [(0, 3)]}
    def key(y, x, e): return ('h', y, x) if e == 0 else ('v', y, x + 1) if e == 1 else ('h', y + 1, x) if e == 2 else ('v', y, x)
    def pt(k): t, y, x = k; p, q = (a[y, x], a[y, x + 1]) if t == 'h' else (a[y, x], a[y + 1, x]); f = p / (p - q); return (x + f, y) if t == 'h' else (x, y + f)
    for y, x in zip(*np.nonzero((c > 0) & (c < 15))):
        for i, j in E[int(c[y, x])]: seg[key(y, x, i)] = key(y, x, j)
    o = []
    while seg:
        k0, k = seg.popitem(); L = [k0, k]
        while k in seg: k = seg.pop(k); L.append(k)
        o.append(np.array([pt(q) for q in L[:-1]]))
    return o
def simp(P, tol):
    import numpy as np
    def dp(a, b):
        if b - a < 2: return []
        d = P[b] - P[a]; n = np.hypot(*d) + 1e-9; q = P[a + 1:b] - P[a]; e = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / n; i = int(e.argmax())
        return dp(a, a + 1 + i) + [a + 1 + i] + dp(a + 1 + i, b) if e[i] > tol else []
    m = int(np.linalg.norm(P - P[0], axis=1).argmax()); P = np.r_[P, P[:1]]; k = [0] + dp(0, m) + [m] + dp(m, len(P) - 1); return P[k]
def fill(L):
    """even-odd area as triangles: slabs between the corner heights, joined while they keep the same two edges"""
    import numpy as np
    E = [(tuple(p), tuple(q)) if p[1] < q[1] else (tuple(q), tuple(p)) for P in L for p, q in zip(P, np.roll(P, -1, 0)) if abs(p[1] - q[1]) > 1e-9]; ys = sorted({q[1] for e in E for q in e}); X = lambda e, y: e[0][0] + (e[1][0] - e[0][0]) * (y - e[0][1]) / (e[1][1] - e[0][1]); live, done = {}, []
    for a, b in zip(ys[:-1], ys[1:]):
        m = (a + b) / 2; A = sorted((X(e, m), i) for i, e in enumerate(E) if e[0][1] <= a + 1e-9 and e[1][1] >= b - 1e-9); now = {}
        for (_, i), (_, j) in zip(A[::2], A[1::2]): now[(i, j)] = live.pop((i, j), a)
        done += [(k, y0, a) for k, y0 in live.items()]; live = now
    done += [(k, y0, ys[-1]) for k, y0 in live.items()]; T = []
    for (i, j), a, b in done:
        q = [(X(E[i], a), a), (X(E[j], a), a), (X(E[j], b), b), (X(E[i], b), b)]
        if q[1][0] - q[0][0] > 1e-6: T.append((q[0], q[1], q[2]))
        if q[2][0] - q[3][0] > 1e-6: T.append((q[0], q[2], q[3]))
    return np.array(T)
def trace():
    import numpy as np
    d = {}; ref = None
    for k in WORDS:
        a = pgm(f'{WORK}/city_t_{k}.pgm'); L = [simp(P, 1.1) for P in loops(a) if len(P) > 6]; T = fill(L); H = 128.; w = a.shape[1] / 2; f = lambda P: (P - [w, 291]) * [1, -1] / H; d[k + '_t'] = f(T).astype(np.float32); n = [len(P) for P in L]; d[k + '_n'] = np.array(n); d[k + '_l'] = f(np.concatenate(L)).astype(np.float32); print(k, len(T), sum(n), d[k + '_l'].min(0).round(2), d[k + '_l'].max(0).round(2))
    np.savez_compressed(f'{HERE}/city_text.npz', **d); np.savez_compressed(f'{HERE}/city_signs.npz', a=pgm(f'{WORK}/city_signs_a.pgm'), e=pgm(f'{WORK}/city_signs_e.pgm'))
if __name__ == '__main__': dict(draw=draw, trace=trace)[sys.argv[1]]()
