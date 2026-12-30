"""Thai text for Pillow without shaping: tone marks climb above upper vowels, marks move left on tall letters. Used by make_street.py"""
from PIL import Image, ImageDraw, ImageFont
F = 'C:/Windows/Fonts/'
FONT = dict(ui=('LeelaUIb.ttf', 0, .215, .15), lw=('leelawdb.ttf', 0, .215, .15), thin=('LeelUIsl.ttf', 0, .20, .15), tah=('tahomabd.ttf', 0, .20, .15), ang=('angsana.ttc', 1, .145, .10), angr=('angsana.ttc', 0, .145, .10), bro=('browalia.ttc', 1, .15, .10), cor=('cordia.ttc', 1, .15, .10), en=('segoeuib.ttf', 0, 0, 0), arb=('arialbd.ttf', 0, 0, 0), imp=('impact.ttf', 0, 0, 0), geo=('georgiab.ttf', 0, 0, 0), cjk=('msyhbd.ttc', 0, 0, 0))      # file, index, tone lift, shift on tall letters
TONE, UP, LOW, TALL = '่้๊๋์', 'ิีึืั็ํ', 'ุู', 'ปฝฟฬ'
def lay(t, font, size, track=0.):
    f, i, lift, left = FONT[font]; ft = ImageFont.truetype(F + f, int(size), index=i); pen = 0.; o = []; base = ''
    for k, c in enumerate(t):
        dx = dy = 0.
        if c in TONE:
            two = t[k - 1:k] in tuple(UP) and k > 0 or t[k + 1:k + 2] == 'ำ'
            if two: dy = -lift * size
        if c in TONE + UP and base in TALL and base: dx = -left * size
        if c not in TONE + UP + LOW: base = c
        o.append((c, pen + dx, dy)); pen += ft.getlength(c) + (track * size if c not in TONE + UP + LOW else 0)
    return ft, o
def size_of(t, font, size, track=0.):
    ft, o = lay(t, font, size, track); m = int(size); im = Image.new('L', (int(sum(ft.getlength(c) + abs(track) * size for c, _, _ in o)) + 4 * m, 5 * m), 0); d = ImageDraw.Draw(im)
    for c, x, y in o: d.text((2 * m + x, 3 * m + y), c, 255, font=ft, anchor='ls')
    b = im.getbbox(); return (b[0] - 2 * m, b[1] - 3 * m, b[2] - 2 * m, b[3] - 3 * m)
def put(d, x, y, t, font, size, fill=255, track=0., anchor='mm', maxw=None, stroke=0, sfill=None):
    """draws t with its ink box centred on (x, y) (anchor lm: left edge on x; ls: base line on y)"""
    b = size_of(t, font, size, track)
    if maxw and b[2] - b[0] > maxw: size = size * maxw / (b[2] - b[0]); b = size_of(t, font, size, track)
    ft, o = lay(t, font, size, track); X = x - (b[0] + b[2]) / 2 if anchor[0] == 'm' else x - b[0] if anchor[0] == 'l' else x - b[2]; Y = y - (b[1] + b[3]) / 2 if anchor[1] == 'm' else y
    if stroke:
        for c, a, e in o: d.text((X + a, Y + e), c, sfill, font=ft, anchor='ls', stroke_width=stroke, stroke_fill=sfill)
    for c, a, e in o: d.text((X + a, Y + e), c, fill, font=ft, anchor='ls')
    return size, b
if __name__ == '__main__':
    im = Image.new('L', (1500, 9 * 120), 255); d = ImageDraw.Draw(im)
    for i, f in enumerate(('ui', 'lw', 'thin', 'tah', 'ang', 'angr', 'bro', 'cor')): put(d, 10, i * 120 + 90, 'ที่นี่ น้ำ ป้า ฟื้น เชียงใหม่ ไปรษณีย์ กู้ ญี่ปุ่น ก๋วยเตี๋ยว', f, 72 if i < 4 else 100, 0, anchor='ls')
    im.save('work/st_font.png')
