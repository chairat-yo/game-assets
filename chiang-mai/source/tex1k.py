"""half-size copies of the full texture sets for the final pictures (a scene uses about 150 of them): python tex1k.py -> work/tex1k/<N|H|S>; use with CM_TEX=work/tex1k"""
import os, glob, time
from PIL import Image, ImageFile
ImageFile.MAXBLOCK = 1 << 25; t = time.time(); n = 0
for k, d in dict(N='normal', H='horror', S='stylish').items():
    o = f'work/tex1k/{k}'; os.makedirs(o, exist_ok=True)
    for f in glob.glob(f'../textures/{d}/T_CM_*'):
        q = f'{o}/{os.path.basename(f)}'
        if os.path.exists(q) and os.path.getmtime(q) >= os.path.getmtime(f) or time.time() - os.path.getmtime(f) < 60: continue
        i = Image.open(f); i = i.reduce(max(1, max(i.size) // 1024)); i.save(q, **(dict(quality=94) if f.endswith('.jpg') else {})); n += 1
print(n, 'files', round(time.time() - t), 's')
