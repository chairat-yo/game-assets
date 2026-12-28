"""python make_sheets.py games_png_dir kids_png_dir assets_png_dir -> renders/thumbs/*/<id>.webp and labelled overview sheets in renders/overview (needs Pillow and a Thai font)"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = json.load(open(R + '/catalog.json', encoding='utf8')); G, K, A = sys.argv[1:4]
F = lambda n, b=False: ImageFont.truetype('C:/Windows/Fonts/' + ('leelauib.ttf' if b else 'LeelawUI.ttf'), n, layout_engine=ImageFont.Layout.BASIC)
TONE, ABOVE, TALL = set('่้๊๋์'), set('ิีึืั็ํ'), set('ปฝฟฬ')
def width(d, s, f): return d.textlength(''.join(c for c in s if c not in TONE | ABOVE | set('ฺุู')), f)
def put(d, xy, s, f, fill):                                                  # Thai without a shaping engine: marks sit over their consonant, and tone marks rise above an upper vowel
    x, y = xy; base = ''; up = f.size * .185
    for k, c in enumerate(s):
        X = x + width(d, base, f); prev = s[k - 1] if k else ''; cons = next((q for q in reversed(s[:k]) if q not in TONE | ABOVE), '')
        if c in TONE | ABOVE: d.text((X - (f.size * .09 if cons in TALL else 0), y - (up if c in TONE and (prev in ABOVE or s[k + 1:k + 2] == 'ำ') else 0)), c, fill, f)
        else: d.text((X, y), c, fill, f)
        base += c
def fit(d, s, f, w):
    if width(d, s, f) <= w: return s
    while width(d, s + '…', f) > w: s = s[:-1]
    return s.rstrip() + '…'
def thumbs(src, sub, ids, size):
    os.makedirs(f'{R}/renders/thumbs/{sub}', exist_ok=True)
    for i in ids: Image.open(f'{src}/{i}.png').convert('RGB').resize(size, Image.LANCZOS).save(f'{R}/renders/thumbs/{sub}/{i}.webp', quality=84, method=6)
def sheet(out, items, src, cols, cw, ch, title, bar=58):
    rows = -(-len(items) // cols); W, H = cols * cw + (cols + 1) * 12, rows * (ch + bar + 12) + 12 + 92; im = Image.new('RGB', (W, H), '#fbf6e6'); d = ImageDraw.Draw(im); put(d, (24, 22), title, F(42, True), '#7a2a1e')
    for k, (i, th, en) in enumerate(items):
        x, y = 12 + (k % cols) * (cw + 12), 92 + 12 + (k // cols) * (ch + bar + 12); p = Image.open(f'{src}/{i}.png').convert('RGB'); s = max(cw / p.width, ch / p.height); p = p.resize((round(p.width * s), round(p.height * s)), Image.LANCZOS); a, b = (p.width - cw) // 2, (p.height - ch) // 2; im.paste(p.crop((a, b, a + cw, b + ch)), (x, y))
        d.rectangle((x, y + ch, x + cw - 1, y + ch + bar - 1), '#fffdf5'); f, g = F(max(15, cw // 15), True), F(max(12, cw // 21)); put(d, (x + 8, y + ch + 6), fit(d, th, f, cw - 14), f, '#3a1d14'); d.text((x + 8, y + ch + bar - 22), fit(d, en, g, cw - 14), '#7d6a55', g)
    os.makedirs(R + '/renders/overview', exist_ok=True); im.save(f'{R}/renders/overview/{out}.webp', quality=88, method=6); print(out, im.size)
thumbs(G, 'games', [g['id'] for g in D['games']], (480, 384)); thumbs(K, 'kids', [k['id'] for k in D['kids']], (400, 320)); thumbs(A, 'assets', [a['id'] for a in D['assets']], (400, 320))
L = [(g['id'], g['th'], g['en']) for g in D['games']]
for n in range(3): sheet(f'games_{n + 1}', L[n * 32:n * 32 + 32], G, 8, 320, 256, f'การละเล่นไทย · Thai traditional games  {n * 32 + 1}–{min(n * 32 + 32, len(L))} / {len(L)}')
sheet('kids', [(k['id'], k['th'], k['en']) for k in D['kids']], K, 9, 300, 240, 'เด็ก ๆ · The nine kids')
for g, t in (('props', 'ของเล่นและอุปกรณ์ · Toys and game pieces'), ('environment', 'ฉากและธรรมชาติ · Houses, plants and scenery'), ('bases', 'ฐานฉาก · Bases')):
    q = [(a['id'], a['th'], a['en']) for a in D['assets'] if a['group'] == g]; sheet(g, q, A, 14 if g == 'props' else 10, 176 if g == 'props' else 240, 141 if g == 'props' else 192, t, 50)
