"""small copies of the texture sets for the web viewer and the GLB files: 1024 px at most, green channel of the normals turned over (glTF reads them the OpenGL way). python webtex.py [N|H|S ...]"""
import sys, os, glob, time
from PIL import Image, ImageFile; ImageFile.MAXBLOCK = 1 << 24
from concurrent.futures import ThreadPoolExecutor
R = '../textures'
def one(a):
    src, dst = a; im = Image.open(src); al = im.mode == 'RGBA'; px = 1024 if '_BC' in src else 512 if '_ORM' in src else 1024
    if al: px = 1024
    im = im if im.width <= px else im.resize((px, px), Image.LANCZOS)
    if '_N.' in src: r, g, b = im.convert('RGB').split(); im = Image.merge('RGB', (r, g.point(lambda v: 255 - v), b))
    im.save(dst, optimize=True) if al else im.convert('RGB').save(dst, quality=80 if '_N.' in src else 82, optimize=True, subsampling=0 if '_N.' in src else 2)
for k in (sys.argv[1:] or 'NHS'):
    d = dict(N='normal', H='horror', S='stylish')[k]; os.makedirs(f'{R}/web/{d}', exist_ok=True); L = [(s, f'{R}/web/{d}/{os.path.basename(s)}') for s in glob.glob(f'{R}/{d}/T_CM_{k}_*')]
    todo = [a for a in L if (not os.path.exists(a[1]) or os.path.getmtime(a[1]) < os.path.getmtime(a[0])) and time.time() - os.path.getmtime(a[0]) > 60]        # only what has changed
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, todo))
    print(d, len(todo), 'new of', len(L), round(sum(os.path.getsize(b) for _, b in L if os.path.exists(b)) / 1e6, 1), 'MB', flush=True)
