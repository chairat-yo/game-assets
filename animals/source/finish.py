"""Grades the path traced pictures of hero.py and writes them to ../renders. Run: python finish.py (needs Pillow; reads work/hero/<shot>.png)."""
import os
from PIL import Image, ImageEnhance

HERO, OUT = 'work/hero/', '../renders/'
SHOTS = 'elephant buffalo elephant_face buffalo_face trumpet graze pair'.split()


def curve(x, gain=1.8, contrast=.2):
    """Exposure in linear light with a soft shoulder, then a gentle S curve."""
    light = (x / 255) ** 2.2 * gain
    y = min(1, light / (1 + max(0, light - .35) * .55)) ** (1 / 2.2)
    return round(255 * min(1, max(0, y + contrast * (y - .42) * y * (1 - y) * 4)))


def grade(im):
    return ImageEnhance.Color(im.convert('RGB').point([curve(x) for x in range(256)] * 3)).enhance(1.08)


done = {}
for shot in SHOTS:
    if os.path.exists(f'{HERO}{shot}.png'):
        done[shot] = grade(Image.open(f'{HERO}{shot}.png'))
        done[shot].save(f'{OUT}{shot}.jpg', quality=93, subsampling=0)
        print(shot, done[shot].size, os.path.getsize(f'{OUT}{shot}.jpg') // 1024, 'KB')

if 'pair' in done and os.path.exists(OUT + 'cartoon_pair.jpg'):   # the four animals in one picture
    w, gap = 2400, 12
    real, toon = done['pair'], Image.open(OUT + 'cartoon_pair.jpg')
    real = real.resize((w, round(w * real.height / real.width)), Image.LANCZOS)
    real = real.crop((0, int(real.height * .08), w, int(real.height * .93)))
    toon = toon.resize((w, round(w * toon.height / toon.width)), Image.LANCZOS)
    both = Image.new('RGB', (w, real.height + gap + toon.height), 'white')
    both.paste(real, (0, 0))
    both.paste(toon, (0, real.height + gap))
    both.save(OUT + 'lineup.jpg', quality=92)
    print('lineup', both.size)
