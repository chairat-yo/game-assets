"""picture sheets for the README. python gallery.py moods|places|check <...>"""
import sys, os
from PIL import Image, ImageDraw, ImageFont
F = lambda s, b=True: ImageFont.truetype('C:/Windows/Fonts/' + ('LeelaUIb.ttf' if b else 'LeelawUI.ttf'), s); INK, PAPER = (38, 30, 26), (255, 251, 242)
TH = dict(thaphae=('ประตูท่าแพ', 'Tha Phae Gate'), chediluang=('วัดเจดีย์หลวง', 'Wat Chedi Luang'), maekampong=('แม่กำปอง', 'Mae Kampong'), umong=('วัดอุโมงค์', 'Wat Umong'), monjam=('ม่อนแจ่ม', 'Mon Jam'), kadsuankaew=('กาดสวนแก้ว', 'Kad Suan Kaew'), cmu=('มหาวิทยาลัยเชียงใหม่', 'Chiang Mai University'), hospital=('โรงพยาบาลสวนดอก', 'Suan Dok Hospital'), warorot=('กาดหลวง', 'Kad Luang'), sanpakhoi=('กาดสันป่าข่อย', 'San Pa Khoi'), yangna=('เส้นต้นยาง เชียงใหม่–ลำพูน', 'Yang-tree road'), oldtown=('ถนนคนเดินเมืองเก่า', 'Old town walking street'), goldchedi=('ลานพระธาตุดอยสุเทพ', 'Doi Suthep, the golden terrace'), doisuthep=('พระธาตุดอยสุเทพ', 'Doi Suthep'), ricefield=('ทุ่งนาล้านนา', 'Rice country'), ping=('แม่น้ำปิง', 'Ping river'))
def fit(p, w, h): im = Image.open(p).convert('RGB'); k = max(w / im.width, h / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); x, y = (im.width - w) // 2, (im.height - h) // 2; return im.crop((x, y, x + w, y + h))
def rows(src, names, out, w=640, h=360, g=8, lab=54, q=88):
    """one row per place: normal, horror, stylish"""
    S = Image.new('RGB', (3 * w + 4 * g, len(names) * (h + lab) + g), PAPER); d = ImageDraw.Draw(S)
    for i, n in enumerate(names):
        y = i * (h + lab) + g; a, b = TH[n]; d.text((g + 4, y + 6), a, INK, F(28)); d.text((g + 18 + d.textlength(a, F(28)), y + 14), b, (120, 100, 88), F(20, False))
        for j, k in enumerate('NHS'):
            p = src.replace('#', n).replace('@', k)
            if os.path.exists(p): S.paste(fit(p, w, h), (g + j * (w + g), y + lab - g))
    S.save(out, quality=q, optimize=True, progressive=True); print(out, S.size, os.path.getsize(out) // 1000, 'kB')
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'rows': rows(sys.argv[2], sys.argv[4].split(','), sys.argv[3], *map(int, sys.argv[5:7]))
