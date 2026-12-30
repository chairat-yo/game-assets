"""draws the Thai and English sign words of the village set. System Python with Pillow: python cm/data/vil_letters.py
writes vil_letters.npy (alpha sheet 2048 x 2048), vil_letters.json (word -> u0 v0 u1 v1) and vil_big.npy (large word for the frame)"""
import json, os, struct
from PIL import Image, ImageDraw, ImageFont, ImageFilter, features
D = os.path.dirname(os.path.abspath(__file__)); F = 'C:/Windows/Fonts/'; N = 2048
def npy(path, im):
    h = "{'descr': '|u1', 'fortran_order': False, 'shape': (%d, %d), }" % (im.height, im.width); h += ' ' * (63 - (len(h) + 10) % 64) + '\n'
    open(path, 'wb').write(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(h)) + h.encode() + im.tobytes())
TONE, UP, TALL = '่้๊๋์', 'ิีึืั', 'ปฝฟ'
def thai(d, x, y, t, f, fill=255):
    """places tone marks above upper vowels and left of tall letters, which plain Pillow does not do"""
    pen, base = x, ''
    for i, c in enumerate(t):
        dx = dy = 0
        if c in TONE and (t[i - 1] in UP or t[i + 1:i + 2] == 'ำ'): dy = -.235 * f.size
        if (c in TONE + UP) and base in TALL: dx = -.17 * f.size
        if c not in TONE + UP + 'ูุ': base = c
        d.text((pen + dx, y + dy), c, fill, font=f); pen += f.getlength(c)
    return pen
def bbox(t, f):
    q = Image.new('L', (int(f.getlength(t)) + 200, f.size * 3), 0); thai(ImageDraw.Draw(q), 100, f.size, t, f); b = q.getbbox(); return b[0] - 100, b[1] - f.size, b[2] - 100, b[3] - f.size
W = [('กาแฟ', 'LeelaUIb.ttf', 190), ('แม่กำปอง', 'LeelaUIb.ttf', 190), ('ม่อนแจ่ม', 'LeelaUIb.ttf', 190), ('โฮมสเตย์', 'LeelaUIb.ttf', 150), ('ยินดีต้อนรับ', 'leelawdb.ttf', 150), ('ร้านค้า', 'leelawdb.ttf', 140), ('ใบชา', 'leelawdb.ttf', 140), ('เมี่ยง', 'leelawdb.ttf', 140), ('ใจสงบ', 'leelawdb.ttf', 170), ('หายใจ', 'leelawdb.ttf', 170), ('ปล่อยวาง', 'leelawdb.ttf', 170), ('เดินช้า ๆ', 'leelawdb.ttf', 150), ('ฟังเสียงป่า', 'leelawdb.ttf', 150), ('งานไม้แกะสลัก', 'LeelaUIb.ttf', 140), ('เปิด', 'leelawdb.ttf', 130), ('ไม้สัก', 'leelawdb.ttf', 130), ('บ้านไม้', 'leelawdb.ttf', 130), ('น้ำดื่ม', 'leelawdb.ttf', 120), ('COFFEE', 'LeelaUIb.ttf', 130), ('HOMESTAY', 'LeelaUIb.ttf', 130), ('MON JAM', 'LeelaUIb.ttf', 130), ('1,350 m', 'LeelaUIb.ttf', 120), ('1,300 m', 'LeelaUIb.ttf', 120)]
M = [('เมนู', ''), ('กาแฟดำ', '35'), ('ลาเต้', '45'), ('ชาเมี่ยง', '30'), ('โกโก้', '40'), ('ไข่ป่าม', '20'), ('ไส้อั่ว', '60')]
im = Image.new('L', (N, N), 0); d = ImageDraw.Draw(im); R = {}; x = y = 16; rh = 0
def put(key, w, h, fn):
    global x, y, rh
    if x + w + 32 > N: x = 16; y += rh + 20; rh = 0
    fn(x, y); R[key] = [x / N, 1 - (y + h) / N, (x + w) / N, 1 - y / N, w / h]; x += w + 28; rh = max(rh, h); assert y + h < N, key
for t, f, s in W:
    f = ImageFont.truetype(F + f, s); a = bbox(t, f); w, h = a[2] - a[0] + 12, a[3] - a[1] + 12; put(t, w, h, lambda X, Y: thai(d, X - a[0] + 6, Y - a[1] + 6, t, f))
def menu(X, Y):
    for i, (t, q) in enumerate(M): f = ImageFont.truetype(F + ('leelawdb.ttf' if i == 0 else 'leelawad.ttf'), 66 if i == 0 else 54); thai(d, X + (180 if i == 0 else 10), Y + (0 if i == 0 else 30) + i * 68, t, f); d.text((X + 380, Y + 30 + i * 68), q, 255, font=f)
    d.line((X + 10, Y + 92, X + 470, Y + 92), 200, 5)
put('menu', 480, 530, menu)
def cup(X, Y):
    d.rounded_rectangle((X + 60, Y + 130, X + 230, Y + 270), 46, 255); d.rectangle((X + 60, Y + 130, X + 230, Y + 170), 255); d.arc((X + 200, Y + 145, X + 280, Y + 225), -100, 110, 255, 20); d.rounded_rectangle((X + 30, Y + 285, X + 260, Y + 303), 9, 255)
    for k in range(3): q = X + 100 + k * 42; d.line([(q, Y + 110), (q + 12, Y + 85), (q - 6, Y + 58), (q + 8, Y + 30)], 255, 11, joint='curve')
put('cup', 300, 320, cup)
im = im.filter(ImageFilter.GaussianBlur(.8)); npy(D + '/vil_letters.npy', im); json.dump(R, open(D + '/vil_letters.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
f = ImageFont.truetype(F + 'LeelaUIb.ttf', 150); a = bbox('ม่อนแจ่ม', f); b = Image.new('L', (a[2] - a[0] + 40, a[3] - a[1] + 40), 0); thai(ImageDraw.Draw(b), 20 - a[0], 20 - a[1], 'ม่อนแจ่ม', f); npy(D + '/vil_big.npy', b)
im.save(os.path.join(D, '..', '..', 'work', 'vil_letters.png')); print(features.check('raqm'), im.size, b.size, y + rh)
