"""finished pictures -> ../renders: places/<place>_<style>.jpg (2560 x 1440), places.jpg (all places, three moods side by side), moods.jpg (Tha Phae Gate): python pics.py"""
import os
from PIL import Image, ImageFile
ImageFile.MAXBLOCK = 1 << 26
from gallery import rows
PL = 'thaphae chediluang goldchedi doisuthep maekampong umong monjam kadsuankaew cmu hospital warorot sanpakhoi yangna oldtown ping ricefield'.split()
SD = dict(N='normal', H='horror', S='stylish'); D = '../renders/places'; os.makedirs(D, exist_ok=True); miss = []
def pic(p, k):
    f = f'work/sc/{p}_{k}.png'
    if not os.path.exists(f): miss.append(f'{k} {p}: none'); return None
    i = Image.open(f).convert('RGB')
    if i.width < 2560: miss.append(f'{k} {p}: only {i.width}')
    return i
T = []
for p in PL:
    for k in 'NHS':
        i = pic(p, k)
        if i is None: continue
        o = f'{D}/{p}_{SD[k]}.jpg'; s = f'work/sc/{p}_{k}.png'
        if i.width >= 2560 and (not os.path.exists(o) or os.path.getmtime(o) < os.path.getmtime(s)): i.save(o, quality=90, subsampling=0, optimize=True)
        if p == 'thaphae': T.append(i)
rows('work/sc/#_@.png', PL, '../renders/places.jpg')
if len(T) == 3:                                                 # one gate, three moods: three slices of the same view
    w, h = 2400, 1000; m = Image.new('RGB', (w, h))
    for c, i in enumerate(T): j = i.resize((int(1000 * i.width / i.height), 1000), Image.LANCZOS); x = (j.width - 796) // 2; m.paste(j.crop((x, 0, x + 796, h)), (c * 802, 0))
    m.save('../renders/moods.jpg', quality=90, optimize=True)
print('missing or small:', miss or 'none')
