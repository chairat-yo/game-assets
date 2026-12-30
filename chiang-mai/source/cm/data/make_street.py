"""draws the words and printed faces used by cm/t_streetr.py. System Python with Pillow: python cm/data/make_street.py
All shop names, numbers and emblems are invented; place names are the public ones. street.npz: A letters (2048 x 2048), P printed faces (rgb), M their mask, names and rects of both"""
import sys, os, math, random, json, struct, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thaitext import put, size_of, FONT, F
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D = os.path.dirname(os.path.abspath(__file__)); N = 2048
class Sheet:
    """packs pictures on shelves: each goes on the lowest waste shelf that still has room"""
    def __init__(s, mode): s.im = Image.new(mode, (N, N), 0); s.S = []; s.y = 6; s.R = {}
    def add(s, key, im, mask=None):
        w, h = im.size; q = [k for k in s.S if k[2] + w + 6 <= N and h <= k[1]]
        if q: k = min(q, key=lambda k: k[1] - h)
        else: k = [s.y, h, 6]; s.S.append(k); s.y += h + 7; assert s.y < N, ('sheet is full', key)
        x, y = k[2], k[0]; k[2] += w + 7; s.im.paste(im, (x, y))
        if mask is not None: s.mk.paste(mask, (x, y))
        s.R[key] = (x / N, y / N, w / N, h / N)
A = Sheet('L')
def word(key, t, font, size, track=0., lines=None, gap=1.18, bold=0):
    L = lines or [(t, font, size, track)]; B = [size_of(a, b, c * 2, e) for a, b, c, e in L]; w = max(b[2] - b[0] for b in B); H = []; y = 0
    for (a, b, c, e), q in zip(L, B): H.append(y); y += (q[3] - q[1]) + c * 2 * (gap - 1)
    y -= L[-1][2] * 2 * (gap - 1); im = Image.new('L', (int(w) + 8, int(y) + 8), 0); d = ImageDraw.Draw(im)
    for (a, b, c, e), q, h in zip(L, B, H): put(d, 4 + w / 2, 4 + h + (q[3] - q[1]) / 2, a, b, c * 2, 255, e, stroke=bold, sfill=255 if bold else None)
    A_LIST.append((key, im.resize((im.width // 2, im.height // 2), Image.LANCZOS)))
A_LIST = []
word('lpn', 'ลำพูน', 'ui', 110); word('LPN', 'LAMPHUN', 'arb', 50, .05); word('CMAI', 'CHIANG MAI', 'arb', 50, .05); word('busno', '1231 - 8', 'arb', 50, .04); word('seats', 'ที่นั่ง 30  ยืน 10', 'tah', 40); word('bike', 'WIANG 110', 'imp', 60, .03); word('roofno', 'ก 0137', 'bro', 112); word('route', 'รถโดยสารไม่ประจำทางภายในเขตวงแหวนรอบ 2 เชียงใหม่', 'tah', 56, bold=3); word('fare', 'อัตราค่าโดยสารไม่เกิน 30 บาท/คน   30 BAHT/PERSON', 'tah', 50, bold=3); word('hotline', 'ร้องเรียนรถสาธารณะ โทร.1584', 'tah', 52, bold=3); word('fleet', '52014-118', 'tah', 52, bold=3)
word('service', '', '', 0, lines=[('TAXI SERVICE', 'geo', 50, .02), ('TO DOI SUTHEP - PUI', 'arb', 34, 0), ('TO BO SANG - SAN KAMPHAENG', 'arb', 27, 0), ('TO MAE RIM - HOT SPRINGS', 'arb', 27, 0)], gap=1.30)
word('screen', 'ดอยสุเทพ  *  เชียงใหม่  *  ช้างเผือก', 'ui', 74); word('cm', 'เชียงใหม่', 'ui', 110); word('CM', 'CHIANG MAI', 'arb', 80, .03); word('tuktuk', 'ตุ๊กตุ๊ก', 'ui', 110); word('TUKTUK', 'TUK TUK', 'imp', 90, .04); word('TAXI', 'TAXI', 'arb', 100, .04)
word('lamphun', 'เชียงใหม่ - ลำพูน', 'ui', 100); word('stops', 'หนองหอย  สารภี  อุโมงค์  ลำพูน', 'tah', 56); word('line3', '3', 'arb', 130)
word('fish', 'ลูกชิ้นปิ้ง', 'bro', 150); word('roti', 'โรตี', 'ui', 120); word('pork', 'หมูปิ้ง ข้าวเหนียว', 'bro', 140); word('b10', '10 บาท', 'ui', 80); word('b20', '20 บาท', 'ui', 80); word('saiua', 'ไส้อั่ว', 'ui', 110); word('boat', 'แม่ปิง', 'ang', 150)
word('post', 'ไปรษณีย์', 'ui', 100); word('POST', 'POSTAGE', 'arb', 56, .05); word('phone', 'โทรศัพท์สาธารณะ', 'ui', 86); word('PHONE', 'PUBLIC TELEPHONE', 'arb', 48, .02); word('local', 'ในเมือง', 'ui', 60); word('other', 'ต่างจังหวัด', 'ui', 60)
for k, t, f, s in (('s_sriwiang', 'ศรีเวียงพานิชย์', 'ang', 190), ('s_gold', 'ห้างทองบุญเรือง', 'ang', 190), ('s_barber', 'ตัดผมลุงแก้ว', 'bro', 160), ('s_khaosoi', 'ข้าวซอยป้าจันทร์', 'bro', 170), ('s_noodle', 'ก๋วยเตี๋ยวน้ำใส', 'bro', 165), ('s_electric', 'เวียงพิงค์การไฟฟ้า', 'ui', 112), ('s_beauty', 'นวลจันทร์ เสริมสวย', 'angr', 165), ('s_massage', 'นวดแผนไทย', 'ui', 112), ('s_cloth', 'ผ้าเมืองคำปัน', 'ang', 180), ('s_pharm', 'ร้านขายยา', 'ui', 118), ('s_coffee', 'กาแฟสด', 'bro', 160), ('s_rent', 'ให้เช่า', 'ui', 130), ('s_copy', 'ถ่ายเอกสาร เข้าเล่ม', 'tah', 84), ('s_glasses', 'แว่นตาสายชล', 'ui', 112), ('s_parts', 'อะไหล่ยนต์ช้างม่อย', 'tah', 96), ('s_watch', 'ซ่อมนาฬิกา', 'cor', 150), ('s_shoes', 'รองเท้า กระเป๋า', 'bro', 140), ('s_guest', 'เกสต์เฮ้าส์', 'ui', 100), ('s_books', 'เครื่องเขียน แบบเรียน', 'tah', 84), ('s_umbrella', 'ร่มบ่อสร้าง ผ้าทอ', 'bro', 140), ('s_tailor', 'ตัดเสื้อสูท', 'cor', 150)): word(k, t, f, s)
for k, t, f, s in (('e_sriwiang', 'SRI WIANG PANICH', 'geo', 58), ('e_massage', 'THAI MASSAGE', 'arb', 60), ('e_rent', 'FOR RENT', 'arb', 70), ('e_coffee', 'COFFEE', 'geo', 72), ('e_guest', 'GUEST HOUSE', 'arb', 62), ('e_tailor', 'TAILOR', 'geo', 66), ('e_laundry', 'LAUNDRY', 'arb', 62), ('tel', 'โทร. 0-5300-0000', 'tah', 50), ('open', 'เปิด 8.00 - 20.00 น.', 'tah', 46), ('no', '124', 'arb', 60), ('no2', '87/3', 'arb', 60)): word(k, t, f, s)
for k, t in (('c_taian', '泰安行'), ('c_yong', '永成發')): word(k, t, 'cjk', 130)
# street furniture
word('r_thaphae', 'ถนนท่าแพ', 'ui', 96); word('R_THAPHAE', 'THA PHAE ROAD', 'arb', 50, .02); word('in_only', 'ทางเข้า', 'ui', 100); word('no_out', 'ห้ามออก', 'ui', 100); word('n30', '30', 'arb', 150); word('donor', 'อุทิศโดย ครอบครัวใจดี', 'tah', 50); word('donor2', 'พ.ศ. ๒๕๓๑', 'tah', 44); word('pick', 'เวลาไขโดยประมาณ', 'tah', 44); word('pick2', '14.30 น.', 'tah', 50); word('zip', 'รหัสไปรษณีย์', 'tah', 44); word('zip2', '50200', 'arb', 60); word('city', 'เทศบาลนครเชียงใหม่', 'ui', 56); word('nr', 'ชม. 0417', 'tah', 40)
# round emblem of the red cars: a paper lantern between two rings of words, own drawing
def emblem():
    k = 440; im = Image.new('L', (k, k), 0); d = ImageDraw.Draw(im); c = k / 2; d.ellipse((4, 4, k - 4, k - 4), 255); d.ellipse((18, 18, k - 18, k - 18), 0); d.ellipse((92, 92, k - 92, k - 92), 255); d.ellipse((102, 102, k - 102, k - 102), 0)
    def ring(t, r, a0, a1, font, size, out=True):
        from thaitext import lay
        ft, o = lay(t, font, size); W = ft.getlength(o[-1][0]) + o[-1][1]
        for ch, x, dy in o:
            a = math.radians(a0 + (a1 - a0) * x / W); g = Image.new('L', (size * 3, size * 3), 0); ImageDraw.Draw(g).text((size * 1.2, size * 2 + dy), ch, 255, font=ft, anchor='ls'); g = g.rotate(-math.degrees(a) - (90 if out else -90), Image.BICUBIC, center=(size * 1.2, size * 2)); im.paste(255, (int(c + r * math.cos(a) - size * 1.2), int(c + r * math.sin(a) - size * 2)), g)
    ring('รถแดง นครเชียงใหม่', c - 78, -168, -10, 'tah', 48); ring('CHIANG MAI', c - 38, 142, 40, 'arb', 40, False)
    L = [(0, -100), (44, -52), (44, 26), (0, 66), (-44, 26), (-44, -52)]; d.polygon([(c + x, c + y) for x, y in L], 255); d.line([(c, c - 118), (c, c - 100)], 255, 6)
    for x in (-15, 15): d.line([(c, c - 100), (c + x, c - 52), (c + x, c + 26), (c, c + 66)], 0, 6)
    d.line([(c - 44, c - 52), (c + 44, c - 52)], 0, 6); d.line([(c - 44, c + 26), (c + 44, c + 26)], 0, 6)
    for x in (-24, 0, 24): d.line([(c + x, c + 60 - abs(x) * .7), (c + x, c + 104)], 255, 9)
    return im.resize((k // 2 + 40, k // 2 + 40), Image.LANCZOS)
A_LIST.append(('emblem', emblem()))
for k, im in sorted(A_LIST, key=lambda q: -q[1].height): A.add(k, im)
print('letters filled to', A.y, 'of', N)
# ------------------------------------------------------------------ printed faces
P = Sheet('RGB'); P.mk = Image.new('L', (N, N), 0); P_LIST = []
def face(key, w, h, fn, round_=0, mask=None):
    S = 2; im = Image.new('RGB', (w * S, h * S), 'white'); d = ImageDraw.Draw(im); fn(im, d, w * S, h * S); m = Image.new('L', (w * S, h * S), 0); q = ImageDraw.Draw(m); q.rounded_rectangle((0, 0, w * S - 1, h * S - 1), round_ * S, 255) if mask is None else mask(q, w * S, h * S); P_LIST.append((key, im.resize((w, h), Image.LANCZOS), m.resize((w, h), Image.LANCZOS)))
def plate(no, prov, bg, fg, top=None):
    def f(im, d, W, H):
        d.rectangle((0, 0, W, H), bg); d.rounded_rectangle((8, 8, W - 9, H - 9), 22, None, fg, 7)
        if top: put(d, W / 2, H * .15, top, 'arb', H * .13, fg, .12)
        put(d, W / 2, H * (.47 if top else .42), no, 'arb' if top else 'tah', H * .44, fg, .02, maxw=W * .86); put(d, W / 2, H * .83, prov, 'tah', H * .17, fg)
    return f
face('plate_y', 330, 146, plate('30-0296', 'เชียงใหม่', '#e2a91c', '#17130c', 'THAILAND 52'), 8); face('plate_t', 330, 146, plate('ก 0137', 'เชียงใหม่', '#e2a91c', '#17130c'), 8); face('plate_b', 330, 146, plate('10-0052', 'เชียงใหม่', '#e2a91c', '#17130c', 'THAILAND 52'), 8)
def mplate(im, d, W, H): d.rectangle((0, 0, W, H), '#e9e7df'); d.rounded_rectangle((8, 8, W - 9, H - 9), 22, None, '#1a1a1a', 7); put(d, W / 2, H * .22, 'กขค', 'tah', H * .22, '#1a1a1a'); put(d, W / 2, H * .46, 'เชียงใหม่', 'tah', H * .13, '#1a1a1a'); put(d, W / 2, H * .74, '196', 'arb', H * .36, '#1a1a1a')
face('plate_m', 220, 172, mplate, 8)
RED, BLU, WHT, BLK, YEL, GRN = '#b3161c', '#123f8c', '#eeece4', '#141414', '#e9b91e', '#0f5a3a'
def circ_mask(q, W, H): q.ellipse((1, 1, W - 2, H - 2), 255)
def ring(d, W, c, w, fill=WHT): d.ellipse((0, 0, W, W), c); d.ellipse((w, w, W - w, W - w), fill)
def noentry(im, d, W, H): ring(d, W, WHT, 0); d.ellipse((10, 10, W - 10, W - 10), RED); d.rectangle((W * .16, W * .41, W * .84, W * .59), WHT)
def nopark(im, d, W, H): ring(d, W, RED, W * .10, BLU); a = W * .19; d.line((a, a, W - a, W - a), RED, int(W * .10))
def speed(im, d, W, H): ring(d, W, RED, W * .115); put(d, W / 2, W / 2, '30', 'arb', W * .52, BLK)
def nouturn(im, d, W, H):
    ring(d, W, RED, W * .10); w = int(W * .085); d.arc((W * .33, W * .24, W * .67, W * .58), 180, 360, BLK, w); d.line((W * .63, W * .40, W * .63, W * .74), BLK, w); d.line((W * .372, W * .40, W * .372, W * .58), BLK, w); d.polygon([(W * .25, W * .56), (W * .50, W * .56), (W * .372, W * .72)], BLK); a = W * .19; d.line((W - a, a, a, W - a), RED, int(W * .08))
def blue_arrow(im, d, W, H): ring(d, W, WHT, W * .03, BLU); w = W * .07; d.polygon([(W * .47 - w, W * .82), (W * .47 + w * 1.1, W * .82), (W * .47 + w * 1.1, W * .46), (W * .66, W * .46), (W * .66, W * .60), (W * .88, W * .38), (W * .66, W * .16), (W * .66, W * .30), (W * .47 - w, W * .30)], WHT)
for k, f in (('noentry', noentry), ('nopark', nopark), ('speed', speed), ('nouturn', nouturn), ('keepleft', blue_arrow)): face(k, 220, 220, f, 0, circ_mask)
def octm(q, W, H): r = W / 2 / math.cos(math.pi / 8) - 1; q.polygon([(W / 2 + r * math.cos(math.radians(22.5 + 45 * k)), W / 2 + r * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)], 255)
def stop(im, d, W, H): d.rectangle((0, 0, W, W), WHT); r = W / 2 / math.cos(math.pi / 8) - 10; d.polygon([(W / 2 + r * math.cos(math.radians(22.5 + 45 * k)), W / 2 + r * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)], RED); put(d, W / 2, W / 2, 'หยุด', 'ui', W * .34, WHT)
face('stop', 240, 240, stop, 0, octm)
def dia(sym):
    def f(im, d, W, H):
        d.rectangle((0, 0, W, W), YEL); d.rounded_rectangle((12, 12, W - 13, W - 13), 26, None, BLK, 10); sym(im, d, W)
    return f
def rot45(fn):
    def f(im, d, W):
        g = Image.new('L', (W, W), 0); fn(ImageDraw.Draw(g), W); g = g.rotate(45, Image.BICUBIC); im.paste(BLK, (0, 0), g)
    return f
def ped(d, W): c = W / 2; d.ellipse((c - .03 * W, .17 * W, c + .09 * W, .29 * W), 255); w = int(.075 * W); d.line([(c + .02 * W, .32 * W), (c - .01 * W, .53 * W)], 255, int(.11 * W)); d.line([(c - .01 * W, .52 * W), (c + .08 * W, .65 * W), (c + .07 * W, .81 * W)], 255, w); d.line([(c - .01 * W, .52 * W), (c - .06 * W, .67 * W), (c - .15 * W, .79 * W)], 255, w); d.line([(c + .02 * W, .34 * W), (c + .13 * W, .43 * W), (c + .19 * W, .41 * W)], 255, int(.05 * W)); d.line([(c + .01 * W, .34 * W), (c - .11 * W, .43 * W), (c - .13 * W, .51 * W)], 255, int(.05 * W))
def light(d, W): c = W / 2; d.rounded_rectangle((c - .10 * W, .18 * W, c + .10 * W, .82 * W), 18, 255); [d.ellipse((c - .062 * W, y * W - .062 * W, c + .062 * W, y * W + .062 * W), 0) for y in (.31, .5, .69)]
def curve(d, W): c = W / 2; w = int(.09 * W); d.line([(c - .04 * W, .84 * W), (c - .04 * W, .55 * W), (c + .02 * W, .44 * W), (c + .10 * W, .36 * W)], 255, w, joint='curve'); d.polygon([(c + .03 * W, .27 * W), (c + .21 * W, .23 * W), (c + .18 * W, .43 * W)], 255)
for k, f in (('w_ped', ped), ('w_light', light), ('w_curve', curve)): face(k, 220, 220, dia(rot45(f)), 12)
def street(th, en):
    def f(im, d, W, H): d.rectangle((0, 0, W, H), '#123c86'); d.rounded_rectangle((9, 9, W - 10, H - 10), 18, None, WHT, 6); put(d, W / 2, H * .36, th, 'ui', H * .40, WHT, maxw=W * .84); put(d, W / 2, H * .78, en, 'arb', H * .19, WHT, .03, maxw=W * .8)
    return f
face('st_thaphae', 420, 128, street('ถนนท่าแพ', 'THA PHAE RD.'), 8); face('st_changmoi', 420, 128, street('ถนนช้างม่อย', 'CHANG MOI RD.'), 8)
def direct(im, d, W, H):
    d.rectangle((0, 0, W, H), '#125a3c'); d.rounded_rectangle((12, 12, W - 13, H - 13), 26, None, WHT, 7)
    def ar(x, y, a, r): c, s = math.cos(a), math.sin(a); d.polygon([(x + (u * c - v * s) * r, y + (u * s + v * c) * r) for u, v in ((1, 0), (.15, -.75), (.15, -.25), (-1, -.25), (-1, .25), (.15, .25), (.15, .75))], WHT)
    for i, (t, e, a) in enumerate((('ดอยสุเทพ', 'Doi Suthep', -math.pi / 2), ('ลำพูน', 'Lamphun', 0), ('กาดหลวง', 'Kad Luang', math.pi))):
        y = H * (.19 + .31 * i); x = W * (.13 if i != 1 else .87); ar(x, y, a, H * .085); put(d, W * (.25 if i != 1 else .75), y - H * .045, t, 'ui', H * .15, WHT, anchor='lm' if i != 1 else 'rm'); put(d, W * (.25 if i != 1 else .75), y + H * .085, e, 'arb', H * .075, WHT, anchor='lm' if i != 1 else 'rm')
        if i < 2: d.line((12, H * (.345 + .31 * i), W - 12, H * (.345 + .31 * i)), WHT, 5)
face('direct', 460, 330, direct, 10)
def danger(im, d, W, H):
    d.rectangle((0, 0, W, H), YEL); d.rectangle((7, 7, W - 8, H - 8), None, BLK, 5); d.polygon([(W * .56, H * .10), (W * .30, H * .40), (W * .48, H * .40), (W * .38, H * .66), (W * .70, H * .30), (W * .52, H * .30)], RED); put(d, W / 2, H * .76, 'อันตราย', 'ui', H * .13, RED); put(d, W / 2, H * .89, 'ไฟฟ้าแรงสูง', 'ui', H * .085, BLK)
face('danger', 150, 200, danger, 4)
def meter(im, d, W, H):
    d.ellipse((0, 0, W, H), '#d8d6cc'); d.ellipse((10, 10, W - 11, H - 11), '#f0eee6', '#55534c', 4); d.rectangle((W * .24, H * .26, W * .76, H * .40), BLK)
    for i, c in enumerate('04817'): d.rectangle((W * (.255 + i * .1), H * .275, W * (.335 + i * .1), H * .385), '#e8e6dc' if i < 4 else RED); put(d, W * (.295 + i * .1), H * .33, c, 'arb', H * .10, BLK if i < 4 else WHT)
    d.line((W * .2, H * .60, W * .8, H * .60), '#3a3a38', 4); [d.line((W * (.2 + .06 * i), H * .60, W * (.2 + .06 * i), H * .635), '#3a3a38', 3) for i in range(11)]; put(d, W / 2, H * .50, 'kWh', 'arb', H * .07, BLK); put(d, W / 2, H * .74, '15(45) A  220 V  50 Hz', 'arb', H * .042, BLK)
face('meter', 150, 150, meter, 0, circ_mask)
def cluster(im, d, W, H):
    d.rectangle((0, 0, W, H), '#101113')
    for cx, R, n, v in ((W * .30, H * .43, 13, 160), (W * .70, H * .36, 9, 215)):
        d.ellipse((cx - R, H / 2 - R, cx + R, H / 2 + R), '#17191c', '#8c8f92', 4)
        for i in range(n * 2 - 1): a = math.radians(135 + 270 * i / (n * 2 - 2)); r0 = R * (.78 if i % 2 == 0 else .86); d.line([(cx + r0 * math.cos(a), H / 2 + r0 * math.sin(a)), (cx + R * .93 * math.cos(a), H / 2 + R * .93 * math.sin(a))], WHT, 4)
        for i in range(0, n, 2): a = math.radians(135 + 270 * i / (n - 1)); put(d, cx + R * .62 * math.cos(a), H / 2 + R * .62 * math.sin(a), str(i * 10), 'arb', R * .17, WHT)
        a = math.radians(v); d.line([(cx, H / 2), (cx + R * .7 * math.cos(a), H / 2 + R * .7 * math.sin(a))], '#e2541e', 6); d.ellipse((cx - 12, H / 2 - 12, cx + 12, H / 2 + 12), '#2a2c2e')
face('cluster', 260, 130, cluster, 6)
def keypad(im, d, W, H):
    d.rectangle((0, 0, W, H), '#9a9d9f')
    for j in range(4):
        for i in range(3): x, y = W * (.20 + .30 * i), H * (.14 + .24 * j); d.rounded_rectangle((x - W * .115, y - H * .09, x + W * .115, y + H * .09), 10, '#d6d8d8', '#4a4c4e', 4); put(d, x, y, '123456789*0#'[j * 3 + i], 'arb', H * .13, BLK)
face('keypad', 130, 160, keypad, 4)
def posters(i):
    def f(im, d, W, H):
        g = random.Random(i); bg, c1, c2 = (('#c23a2a', '#f2d24a', WHT), ('#1d5f8a', '#f2e6c0', '#f0b83a'), ('#e8c33a', '#a01f1c', '#1a1a1a'), ('#f0ece0', '#b0261f', '#24407a'), ('#2c6a48', '#f4e8b0', WHT), ('#e6e2d6', '#1a1a1a', '#b0261f'))[i]; d.rectangle((0, 0, W, H), bg)
        if i == 0: d.ellipse((W * .14, H * .30, W * .86, H * .82), c1); [d.polygon([(W * .5, H * .56), (W * .5 + W * .7 * math.cos(a), H * .56 + W * .7 * math.sin(a)), (W * .5 + W * .7 * math.cos(a + .12), H * .56 + W * .7 * math.sin(a + .12))], c2) for a in [k * .524 for k in range(12)]]; d.ellipse((W * .28, H * .40, W * .72, H * .72), bg); put(d, W / 2, H * .13, 'งานฤดูหนาว', 'ui', H * .10, c1, maxw=W * .86); put(d, W / 2, H * .22, 'เชียงใหม่', 'ui', H * .07, c2); put(d, W / 2, H * .56, '2567', 'imp', H * .11, c1); put(d, W / 2, H * .92, '31 ธ.ค. - 9 ม.ค.', 'tah', H * .05, c2)
        if i == 1: [d.polygon([(0, H * y), (W * .3, H * (y - .16)), (W * .55, H * (y - .04)), (W * .8, H * (y - .2)), (W, H * (y - .05)), (W, H), (0, H)], c) for y, c in ((.62, '#2f7a86'), (.76, '#2a5f4c'), (.90, '#163c30'))]; d.ellipse((W * .62, H * .20, W * .82, H * .20 + W * .2), c2); put(d, W / 2, H * .12, 'ดอยอินทนนท์', 'ui', H * .09, c1, maxw=W * .88); put(d, W / 2, H * .93, 'ทัวร์วันเดียว 900.-', 'tah', H * .055, c1, maxw=W * .88)
        if i == 2: put(d, W / 2, H * .18, 'ลดราคา', 'ui', H * .16, c1, maxw=W * .88); put(d, W / 2, H * .50, '50%', 'imp', H * .30, c1, maxw=W * .88); put(d, W / 2, H * .80, 'สินค้าล้างสต็อก', 'ui', H * .08, c2, maxw=W * .88)
        if i == 3: put(d, W / 2, H * .16, 'มวยไทย', 'ui', H * .15, c1, maxw=W * .88); [d.rectangle((W * .08, H * (.30 + k * .13), W * .92, H * (.40 + k * .13)), c2 if k % 2 else c1) for k in range(4)]; [put(d, W / 2, H * (.35 + k * .13), t, 'tah', H * .052, WHT, maxw=W * .78) for k, t in enumerate(('เพชรเวียงพิงค์', 'สิงห์ดอยคำ', 'ขวัญล้านนา', 'แสนเมือง'))]; put(d, W / 2, H * .91, 'ทุกคืนวันศุกร์', 'ui', H * .065, c2)
        if i == 4: put(d, W / 2, H * .14, 'เมนูวันนี้', 'ui', H * .11, c1); [(put(d, W * .08, H * (.28 + k * .1), t, 'bro', H * .10, c2, anchor='lm'), put(d, W * .92, H * (.28 + k * .1), p, 'arb', H * .06, c1, anchor='rm')) for k, (t, p) in enumerate((('ข้าวซอยไก่', '50'), ('ข้าวซอยเนื้อ', '60'), ('ขนมจีนน้ำเงี้ยว', '45'), ('ไส้อั่ว', '60'), ('แกงฮังเล', '60'), ('น้ำลำไย', '20'), ('ชาเย็น', '25')))]
        if i == 5: put(d, W / 2, H * .14, 'รับสมัครงาน', 'ui', H * .12, c1, maxw=W * .88); [d.line((W * .1, H * (.30 + .07 * k), W * (.88 - .2 * g.random()), H * (.30 + .07 * k)), '#55534c', 5) for k in range(6)]; put(d, W / 2, H * .85, 'ด่วน', 'ui', H * .15, c2)
        for _ in range(26): x, y = g.random() * W, g.random() * H; d.line((x, y, x + g.uniform(-60, 60), y + g.uniform(-60, 60)), tuple(int(v * .93) for v in im.getpixel((min(int(x), W - 1), min(int(y), H - 1)))), 2)
    return f
def faded(fn, k=.35, c=(196, 188, 170)):
    def f(im, d, W, H): fn(im, d, W, H); im.paste(Image.blend(im, Image.new('RGB', im.size, c), k))
    return f
def tax(im, d, W, H): d.rectangle((0, 0, W, H), '#c4dbea'); d.rectangle((5, 5, W - 6, H - 6), None, '#1c4b86', 6); put(d, W / 2, H * .24, 'ภาษีรถ', 'tah', H * .17, '#1c4b86'); put(d, W / 2, H * .56, '2569', 'arb', H * .34, '#b0261f', maxw=W * .82); [d.line((W * .16, H * y, W * .84, H * y), '#53708e', 3) for y in (.80, .88)]
def rondel(im, d, W, H): ring(d, W, '#e8b62a', W * .06, '#1b3f7c'); put(d, W / 2, H * .30, 'ชมรมสามล้อ', 'tah', H * .13, WHT, maxw=W * .66); put(d, W / 2, H * .55, 'เวียงพิงค์', 'ui', H * .20, '#ffd84a', maxw=W * .80); put(d, W / 2, H * .77, 'TUK TUK CLUB', 'arb', H * .08, WHT)
def telstrip(im, d, W, H): d.rectangle((0, 0, W, H), '#f2efe4'); d.rectangle((0, 0, W * .26, H), '#b0261f'); put(d, W * .13, H * .5, 'เรียกรถ', 'tah', H * .36, WHT, maxw=W * .22); put(d, W * .63, H * .5, '053-000-137', 'arb', H * .52, '#17171a', maxw=W * .68)
def doitour(im, d, W, H):
    d.rectangle((0, 0, W, H), '#f0c63a'); d.ellipse((W * .28, H * .20, W * .72, H * .20 + W * .44), '#c8321e'); [d.polygon([(0, H * y), (W * .28, H * (y - .17)), (W * .50, H * (y - .03)), (W * .76, H * (y - .21)), (W, H * (y - .04)), (W, H), (0, H)], c) for y, c in ((.66, '#2d6b58'), (.80, '#173f35'))]; put(d, W / 2, H * .115, 'ดอยทัวร์', 'ui', H * .13, '#17171a', maxw=W * .86); put(d, W / 2, H * .89, 'DOI TOUR', 'imp', H * .13, '#f0c63a', maxw=W * .86)
def silk(im, d, W, H): d.rectangle((0, 0, W, H), '#1a1a1c'); d.rectangle((8, 8, W - 9, H - 9), None, '#d8a628', 6); put(d, W / 2, H * .30, 'ผ้าไหมแม่บัวคำ', 'ui', H * .22, '#ffd84a', maxw=W * .84); put(d, W / 2, H * .60, 'SILK HOUSE', 'imp', H * .24, WHT, maxw=W * .84); put(d, W / 2, H * .84, 'OPEN DAILY', 'arb', H * .10, '#d8a628')
face('st_tax', 96, 96, faded(tax, .12), 4); face('st_round', 130, 130, faded(rondel, .10), 0, circ_mask); face('st_tel', 260, 60, faded(telstrip, .10), 4); face('st_doi', 150, 190, faded(doitour, .34), 6); face('st_silk', 220, 140, faded(silk, .30), 6)
# food cart: sign, end boards, strip on the glass case, standing flag
def dish(d, x, y, r, kind, g):
    d.rounded_rectangle((x - r * 1.25, y - r, x + r * 1.25, y + r), r * .3, '#f6f1e2', '#ffffff', 5); d.ellipse((x - r * 1.05, y - r * .8, x + r * 1.05, y + r * .85), '#fbfaf4', '#a9b8c4', 4)
    c = (('#e9d9b0', '#d8b981'), ('#b5682a', '#8c4417'), ('#efe6cf', '#e2c79a'), ('#c9803c', '#9b4f1d'), ('#e6d3a4', '#6e2a1c'))[kind]
    for i in range(16): a, q = g.random() * 6.283, g.random() ** .6 * r * .62; px, py = x + q * math.cos(a) * 1.15, y + q * math.sin(a) * .85; k = r * g.uniform(.12, .26); d.ellipse((px - k * 1.5, py - k * .7, px + k * 1.5, py + k * .7), c[i % 2], '#7a4a22', 1)
    for i in range(5): px, py = x + g.uniform(-.7, .7) * r, y + g.uniform(-.5, .5) * r; k = r * .13; d.ellipse((px - k, py - k, px + k, py + k), ('#4f8a35', '#7bb04a')[i % 2])
def cartsign(im, d, W, H):
    g = random.Random(4); d.rectangle((0, 0, W, H), '#ecc93a'); [d.line((0, H * i / 40, W, H * i / 40), tuple(int(v * (1.03 - .10 * abs(i / 40 - .5))) if v * (1.03 - .10 * abs(i / 40 - .5)) < 255 else 255 for v in (236, 201, 58)), int(H / 40) + 1) for i in range(40)]; t = 'ข้าวมันไก่ ป้าบัวคำ'
    for dx, dy, c in ((7, 8, '#6d5a1c'), (0, 0, '#c21f33')): put(d, W / 2 + dx, H * .29 + dy, t, 'ui', H * .36, c, .02, stroke=0 if dx else 7, sfill=None if dx else '#fff8ea', maxw=W * .84)
    n = 8; [(dish(d, W * (i + .5) / n, H * .69, H * .115, (2, 1, 0, 3, 4, 0, 1, 2)[i], g), put(d, W * (i + .5) / n, H * .895, ('ไก่ต้ม', 'ไก่ทอด', 'เนื้อหน้าอก', 'ไก่แซ่บ', 'เลือด ตับ', 'หมูกรอบ', 'พิเศษ', 'ข้าวเปล่า')[i], 'tah', H * .070, '#7a1a1a')) for i in range(n)]
def cartend(im, d, W, H):
    d.rectangle((0, 0, W, H), '#f3efe0'); d.rectangle((0, 0, W, H * .25), '#b3241f'); put(d, W / 2, H * .135, 'เมนู', 'ui', H * .15, '#fff4d8')
    for i, (t, p, c) in enumerate((('ข้าวมันไก่ต้ม', '45', '#1f3f8c'), ('ข้าวมันไก่ทอด', '45', '#a3221f'), ('รวมมิตร', '55', '#1c6a3a'), ('น้ำซุป เติมฟรี', '', '#3a3a3a'))): y = H * (.36 + .165 * i); put(d, W * .07, y, t, 'bro', H * .17, c, anchor='lm', maxw=W * .66); put(d, W * .93, y, p, 'arb', H * .11, c, anchor='rm') if p else None
def cartsafe(im, d, W, H): d.rectangle((0, 0, W, H), '#dfe9ee'); d.ellipse((W * .04, H * .12, W * .04 + H * .76, H * .88), '#2f7d3b'); d.ellipse((W * .96 - H * .76, H * .12, W * .96, H * .88), '#d06a28'); put(d, W * .04 + H * .38, H * .5, 'สด', 'ui', H * .34, WHT); put(d, W * .96 - H * .38, H * .5, 'ใหม่', 'ui', H * .30, WHT); put(d, W / 2, H * .30, 'ร้านนี้ใช้น้ำสะอาด', 'tah', H * .22, '#1d3f77', maxw=W * .56); put(d, W / 2, H * .68, 'ปลอดภัย', 'ui', H * .38, '#1d3f77', maxw=W * .5)
def cartflag(im, d, W, H):
    d.rectangle((0, 0, W, H), '#c9559b'); d.rectangle((0, H * .72, W, H), '#5b3f9b'); d.rounded_rectangle((8, 8, W - 9, H - 9), 14, None, '#f6e7f2', 6)
    for i, (t, c) in enumerate((('ไก่ทอด', '#ffe34a'), ('ร้อน ๆ', '#ffffff'), ('น้ำจิ้ม', '#ffffff'), ('เจ้าเก่า', '#ffe34a'))): put(d, W / 2, H * (.13 + .245 * i), t, 'ui', H * .11, c, stroke=4, sfill='#3a1f5c', maxw=W * .82)
face('ct_sign', 1000, 250, cartsign, 6); face('ct_end', 330, 250, faded(cartend, .12), 6); face('ct_safe', 300, 66, faded(cartsafe, .08), 2); face('ct_flag', 130, 420, faded(cartflag, .16), 4)
def tailcloth(im, d, W, H):
    """yellow cloth of the scorpion-tail boat: two columns of dark scroll work (after the photograph Scorpion boat, Commons)"""
    d.rectangle((0, 0, W, H), '#e8930f'); K = '#3a1c08'; n = 9; r0 = random.Random(5)
    for i in range(260): x, y = r0.random() * W, r0.random() * H; a = r0.randrange(30, 160); d.line((x, y, x + r0.uniform(-3, 3), y + a), ('#ee9c1c', '#dd8a0c', '#f2a62a')[i % 3], 2)
    def curl(cx, cy, r, a0, turns, sgn, w):
        P = [(cx + sgn * r * (1 - t) * math.cos(a0 + t * turns * 6.283), cy + r * (1 - t) * math.sin(a0 + t * turns * 6.283)) for t in [k / 30 * .86 for k in range(31)]]
        for k, (x, y) in enumerate(P): q = w * (1 - k / 44); d.ellipse((x - q, y - q, x + q, y + q), K)
    def leafp(x, y, a, L, w): c, s = math.cos(a), math.sin(a); d.polygon([(x + c * L * u - s * w * v, y + s * L * u + c * w * v) for u, v in ((0, 0), (.25, .9), (.6, .8), (1, 0), (.6, -.5), (.25, -.6))], K)
    for cx in (W * .325, W * .675):
        u = H * .88 / n
        for j in range(n):
            cy = H * .06 + u * (j + .5); b = u * .68
            d.polygon([(cx, cy - b * .42), (cx + b * .20, cy), (cx, cy + b * .42), (cx - b * .20, cy)], K); d.polygon([(cx, cy - b * .20), (cx + b * .08, cy), (cx, cy + b * .20), (cx - b * .08, cy)], '#e8930f')
            for s in (-1, 1): curl(cx + s * b * .56, cy - b * .30, b * .36, .4, 1.25, s, b * .085); curl(cx + s * b * .56, cy + b * .42, b * .30, 3.6, 1.15, s, b * .075); leafp(cx + s * b * .20, cy - b * .02, 0 if s > 0 else math.pi, b * .78, b * .13); leafp(cx, cy + b * .95, (-1.0 if s > 0 else -2.14), b * .55, b * .11); leafp(cx + s * b * .9, cy - b * .05, (.9 if s > 0 else 2.24), b * .34, b * .10)
    d.rectangle((0, 0, W, H * .012), '#7a4a10'); d.rectangle((0, H * .985, W, H), '#7a4a10')
face('tailcloth', 280, 720, tailcloth, 0)
for i in range(6): face(f'poster{i}', 170, 240, posters(i), 0)
for k, im, m in sorted(P_LIST, key=lambda q: -q[1].height): P.add(k, im, m)
print('prints filled to', P.y, 'of', N)
names = {}
for pre, s in (('A', A), ('P', P)):
    for k, r in s.R.items(): names[pre + ':' + k] = r
def npz(path, d):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for k, im in d.items():
            sh = (im.height, im.width) + ((3,) if im.mode == 'RGB' else ()); h = "{'descr': '|u1', 'fortran_order': False, 'shape': %s, }" % repr(sh); h += ' ' * (-(len(h) + 11) % 64) + '\n'; z.writestr(k + '.npy', b'\x93NUMPY\x01\x00' + struct.pack('<H', len(h)) + h.encode() + im.tobytes())
npz(D + '/street.npz', dict(A=A.im, P=P.im, M=P.mk)); json.dump(names, open(D + '/street.json', 'w', encoding='utf8')); A.im.save(D + '/../../work/st_letters.png'); P.im.save(D + '/../../work/st_prints.png')
if len(sys.argv) > 2:                                                          # python cm/data/make_street.py out.jpg key key ... : also shows these entries
    I = [(P if k[0] == 'P' else A).im.convert('RGB').crop(tuple(int(round(q * N)) for q in (lambda r: (r[0], r[1], r[0] + r[2], r[1] + r[3]))(names[k]))) for k in sys.argv[2:]]; C = Image.new('RGB', (1400, 1600), 'grey'); x = y = 4; r = 0
    for i in I:
        if x + i.width > 1400: x, y, r = 4, y + r + 6, 0
        C.paste(i, (x, y)); x += i.width + 6; r = max(r, i.height)
    C.crop((0, 0, 1400, min(1600, y + r + 6))).save(sys.argv[1], quality=88)
