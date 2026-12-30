"""Third sheet of printed boards for the town: hospital signs, ice-box labels, words on shutters, paper notices, hand-written price cards of the cool season. Every name is a plain word, no brand.
python cm/data/cityr_ads3.py  (system Python with Pillow) -> cm/data/cityr_ads3.png. CELLS (pixels x, y, w, h of 2048) is read by the town models too"""
import os, sys, random
CELLS = dict(ward3=(0, 0, 1024, 256), records=(1024, 0, 1024, 256), er=(0, 256, 1024, 256), pharmacy=(1024, 256, 1024, 256), opd=(0, 512, 1024, 256), blood=(1024, 512, 1024, 256),
             ice=(0, 768, 512, 256), drinks=(512, 768, 512, 256), coconut=(1024, 768, 512, 256), water=(1536, 768, 512, 256), loading=(0, 1024, 1024, 256), noblock=(1024, 1024, 1024, 256))
NOTE = ('rent', 'sunday', 'newyear', 'staff', 'hours', 'nosmoke', 'moved', 'sale'); CARDS = ('p_straw', 'p_orange', 'p_longan', 'p_cabbage', 'p_tomato', 'p_cloth', 'p_all20', 'p_bag', 'p_shoe', 'p_open', 'p_tea', 'p_gift', 'p_banana', 'p_melon', 'p_pumpkin', 'p_lamp')
CELLS.update({k: (256 * i, 1280, 256, 384) for i, k in enumerate(NOTE)}); CELLS.update({k: (256 * (i % 8), 1664 + 192 * (i // 8), 256, 192) for i, k in enumerate(CARDS)})
def draw():
    from PIL import Image, ImageDraw
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from thaitext import put, size_of
    im = Image.new('RGB', (2048, 2048), '#777'); d = ImageDraw.Draw(im); g = random.Random(21)
    def t(cx, cy, s, font, h, col, w=9999, **k):
        while h > 8:
            b = size_of(s, font, int(h))
            if b[2] - b[0] <= w: break
            h *= .95
        put(d, cx, cy, s, font, int(h), col, **k)
    def box(k, c, line=None, m=10, lw=5): x, y, w, h = CELLS[k]; d.rectangle((x, y, x + w, y + h), c); d.rectangle((x + m, y + m, x + w - m, y + h - m), None, line, lw) if line else None; return x, y, w, h
    # --- hospital: white words on blue, green or red, a pictogram or an arrow at the left, English below
    def cross(cx, cy, r, c): d.rectangle((cx - r, cy - r * .36, cx + r, cy + r * .36), c); d.rectangle((cx - r * .36, cy - r, cx + r * .36, cy + r), c)
    def arrow(cx, cy, r, c, left=False): s = -1 if left else 1; d.rectangle((cx - r, cy - r * .2, cx + r * .3, cy + r * .2) if s > 0 else (cx - r * .3, cy - r * .2, cx + r, cy + r * .2), c); d.polygon([(cx + s * r * .1, cy - r * .72), (cx + s * r, cy), (cx + s * r * .1, cy + r * .72)], c)
    for k, c, th, en, pic in (('ward3', '#14527f', 'หอผู้ป่วย 3', 'WARD 3', 'bed'), ('records', '#14527f', 'เวชระเบียน', 'MEDICAL RECORDS', 'file'), ('er', '#b3211d', 'ห้องฉุกเฉิน', 'EMERGENCY', 'cross'), ('pharmacy', '#1c7350', 'ห้องจ่ายยา', 'PHARMACY', 'pill'), ('opd', '#14527f', 'ผู้ป่วยนอก', 'OUTPATIENTS', 'arrow'), ('blood', '#1c7350', 'ห้องเจาะเลือด', 'BLOOD TEST', 'drop')):
        x, y, w, h = box(k, c, '#f4f5f2', 9, 4); cx, cy, W = x + 128, y + 128, '#f6f7f4'
        if pic == 'bed': d.rectangle((cx - 74, cy - 54, cx - 60, cy + 54), W); d.rectangle((cx - 74, cy + 10, cx + 76, cy + 28), W); d.rectangle((cx + 62, cy - 6, cx + 76, cy + 54), W); d.ellipse((cx - 52, cy - 32, cx - 18, cy + 2), W); d.rounded_rectangle((cx - 12, cy - 20, cx + 58, cy + 4), 10, W)
        elif pic == 'file': d.rounded_rectangle((cx - 56, cy - 70, cx + 56, cy + 70), 8, W); [d.rectangle((cx - 36, cy - 42 + 26 * i, cx + (36 if i % 2 else 18), cy - 33 + 26 * i), c) for i in range(4)]
        elif pic == 'cross': d.ellipse((cx - 78, cy - 78, cx + 78, cy + 78), W); cross(cx, cy, 52, c)
        elif pic == 'pill': d.rounded_rectangle((cx - 78, cy - 30, cx + 78, cy + 30), 30, W); d.rectangle((cx - 4, cy - 30, cx + 4, cy + 30), c); d.ellipse((cx + 10, cy + 40, cx + 58, cy + 84), W); d.ellipse((cx - 62, cy - 84, cx - 14, cy - 40), W)
        elif pic == 'arrow': arrow(cx, cy, 74, W)
        else: d.ellipse((cx - 48, cy - 22, cx + 48, cy + 74), W); d.polygon([(cx - 43, cy + 4), (cx, cy - 80), (cx + 43, cy + 4)], W)
        t(x + 600, y + 98, th, 'ui', 148, W, 760); t(x + 600, y + 208, en, 'arb', 46, W, 740)
    # --- ice boxes
    x, y, w, h = box('ice', '#1c5fa8'); d.rectangle((x, y + 196, x + w, y + h), '#e9f1f6'); t(x + w / 2, y + 100, 'น้ำแข็ง', 'bro', 190, '#f4fafc', 460); t(x + w / 2, y + 227, 'หลอด  บด  ยูนิต', 'ui', 40, '#1c5fa8', 440)
    x, y, w, h = box('drinks', '#c4281f'); d.ellipse((x + 20, y + 40, x + 170, y + 190), '#f0c23a'); [d.rounded_rectangle((x + 52 + 34 * i, y + 78 - 10 * (i % 2), x + 76 + 34 * i, y + 170), 7, ('#2f7a4a', '#7a2f1d', '#e8782a')[i]) for i in range(3)]; t(x + 340, y + 100, 'เครื่องดื่ม', 'bro', 150, '#fff6e0', 310); t(x + 340, y + 200, 'เย็น ๆ  15 บาท', 'ui', 50, '#fff6e0', 310)
    x, y, w, h = box('coconut', '#f3ead0', '#2f7a4a'); t(x + w / 2, y + 98, 'ไอศกรีมกะทิ', 'bro', 160, '#2f6b3a', 440); t(x + w / 2, y + 200, 'ถ้วยละ 20 บาท', 'ui', 52, '#a8361f', 440)
    x, y, w, h = box('water', '#eef4f6', '#2c6f9c'); t(x + w / 2, y + 98, 'น้ำดื่มเย็น', 'bro', 165, '#1f5f92', 440); t(x + w / 2, y + 202, 'ขวดละ 10 บาท', 'ui', 54, '#b3261f', 440)
    # --- words painted on doors and shutters
    x, y, w, h = box('loading', '#e9e6da', '#2a3f55', 12, 7); t(x + w / 2, y + 96, 'ทางเข้ารับ - ส่งสินค้า', 'ui', 118, '#23384e', 920); t(x + w / 2, y + 205, 'LOADING  5.00 - 10.00 น.', 'arb' if False else 'ui', 54, '#a02a22', 900)
    x, y, w, h = box('noblock', '#f2e9cf', '#b3261f', 12, 9); t(x + w / 2, y + 100, 'ห้ามจอดขวางประตู', 'ui', 132, '#b3261f', 920); t(x + w / 2, y + 208, 'เข้า - ออก ตลอดเวลา', 'ui', 54, '#2b2b2b', 800)
    # --- paper notices
    for k, c, L in (('rent', '#f6d23c', (('ให้เช่า', 'bro', 150, '#b3211d'), ('อาคารพาณิชย์', 'ui', 36, '#222222'), ('3 ชั้นครึ่ง', 'ui', 40, '#222222'), ('ติดต่อร้านข้าง ๆ', 'ui', 34, '#222222'))), ('sunday', '#f4f1e6', (('หยุด', 'bro', 160, '#b3211d'), ('ทุกวันอาทิตย์', 'ui', 40, '#23384e'), ('ขออภัยค่ะ', 'ui', 36, '#23384e'))), ('newyear', '#f7e6e0', (('สวัสดีปีใหม่', 'bro', 92, '#b3211d'), ('ร้านหยุด', 'ui', 48, '#23384e'), ('31 ธ.ค. - 2 ม.ค.', 'ui', 36, '#23384e'), ('เปิด 3 ม.ค.', 'ui', 40, '#1c7350'))), ('staff', '#eef0ea', (('รับสมัคร', 'bro', 124, '#14527f'), ('พนักงานขาย', 'ui', 42, '#222222'), ('2 ตำแหน่ง', 'ui', 42, '#b3211d'), ('สอบถามในร้าน', 'ui', 34, '#222222'))), ('hours', '#1c4f3c', (('เปิด', 'bro', 140, '#f4e9c8'), ('8.00 - 18.00 น.', 'ui', 38, '#f4e9c8'), ('จันทร์ - เสาร์', 'ui', 38, '#f0c23a'))), ('nosmoke', '#f4f4f0', (('', 'ui', 10, '#222222'), ('', 'ui', 10, '#222222'), ('ห้ามสูบบุหรี่', 'ui', 40, '#b3211d'), ('NO SMOKING', 'arb', 26, '#b3211d'))), ('moved', '#e7eef4', (('ย้ายร้าน', 'bro', 120, '#14527f'), ('ไปซอยถัดไป', 'ui', 40, '#222222'), ('50 เมตร', 'ui', 50, '#b3211d'))), ('sale', '#d8382a', (('ลด', 'bro', 210, '#fff3b0'), ('ล้างสต็อก', 'ui', 52, '#ffffff'), ('ถึงสิ้นปีนี้', 'ui', 42, '#ffffff')))):
        x, y, w, h = box(k, c, None); d.rectangle((x, y, x + w, y + 5), '#ffffff'); n = len(L); [t(x + w / 2, y + 30 + (h - 60) * (i + .5) / n, s, f, z, q, 226) for i, (s, f, z, q) in enumerate(L) if s]
        if k == 'nosmoke': cx, cy = x + 128, y + 122; d.ellipse((cx - 88, cy - 88, cx + 88, cy + 88), None, '#b3211d', 16); d.rectangle((cx - 58, cy - 9, cx + 38, cy + 9), '#222222'); d.rectangle((cx + 42, cy - 9, cx + 58, cy + 9), '#d9691c'); d.line((cx - 60, cy - 60, cx + 60, cy + 60), '#b3211d', 16)
    # --- price cards, felt pen on board
    for k, c, a, b in (('p_straw', '#fdf6e4', 'สตรอว์เบอร์รี', 'กล่องละ 50'), ('p_orange', '#f7e04a', 'ส้มสายน้ำผึ้ง', 'กก.ละ 40'), ('p_longan', '#fdf6e4', 'ลำไย', 'กก.ละ 45'), ('p_cabbage', '#bfe39a', 'กะหล่ำปลี', 'กก.ละ 20'), ('p_tomato', '#fdf6e4', 'มะเขือเทศ', 'กก.ละ 25'), ('p_cloth', '#f6a9b8', 'ผ้าฝ้าย', '3 ผืน 100'), ('p_all20', '#f7e04a', 'ทุกอย่าง', '20 บาท'), ('p_bag', '#fdf6e4', 'ถุงผ้า', 'ใบละ 59'), ('p_shoe', '#f7e04a', 'รองเท้า', 'คู่ละ 99'), ('p_open', '#1c4f3c', 'เปิด', 'OPEN'), ('p_tea', '#fdf6e4', 'ชาดอย', 'ห่อละ 80'), ('p_gift', '#f6a9b8', 'ของฝาก', 'เชียงใหม่'), ('p_banana', '#f7e04a', 'กล้วยน้ำว้า', 'หวีละ 25'), ('p_melon', '#fdf6e4', 'แตงโม', 'ลูกละ 60'), ('p_pumpkin', '#bfe39a', 'ฟักทอง', 'กก.ละ 18'), ('p_lamp', '#fdf6e4', 'โคมล้านนา', 'ลูกละ 120')):
        x, y, w, h = box(k, c, None); dk = k == 'p_open'; t(x + w / 2, y + 62, a, 'bro', 96, '#f4e9c8' if dk else '#1f3f86', 226); t(x + w / 2, y + 140, b, 'ui' if not dk else 'arb', 56, '#f0c23a' if dk else '#c4221c', 226); d.rectangle((x + 5, y + 5, x + w - 5, y + h - 5), None, '#c4221c' if not dk else '#f4e9c8', 3)
    im.save(os.path.join(HERE, 'cityr_ads3.png'), optimize=True); im.resize((1400, 1400)).save(os.path.join(os.path.dirname(os.path.dirname(HERE)), 'work', 'city_ads3.jpg'))
if __name__ == '__main__': draw()
