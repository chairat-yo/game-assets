"""final texture sets, each made again only when its recipe has changed:  py.sh finaltex.py <N|H|S> <part>/<parts> [all]   (all = every material with a preview, else only those in data/usefin.json)"""
import sys, os, json, time, glob, re, inspect, hashlib, ctypes, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # let other work go first
from cm import tex as T
T.load(); k, pt = sys.argv[1:3]; i, n = map(int, pt.split('/')); T.C.st = k; dst = f'../textures/{dict(N="normal", H="horror", S="stylish")[k]}'; os.makedirs(dst, exist_ok=True); os.makedirs('work/texhash', exist_ok=True)
use = set(json.load(open('data/usefin.json'))[k]) | ({re.sub(r'T_CM_._(.*)_BC\..*', r'\1', os.path.basename(f)) for f in glob.glob(f'work/tex/{k}/*_BC.*')} if 'all' in sys.argv else set()); use = sorted(m for m in use if m in T.MK)
def size(m): tile, f, _ = T.MK[m]; return 2048 if tile >= 2 or f < 1 or (m in T.MASK and (m.startswith('spray') or tile >= 1)) else 1024
def key(m): tile, f, fn = T.MK[m]; return hashlib.md5(f'{size(m)}|{tile}|{f}|{inspect.getsource(fn)}'.encode()).hexdigest()
bad = 0
for m in use[i::n][::-1 if 'rev' in sys.argv else 1]:
    t = time.time(); al = m in T.MASK; p = f'{dst}/T_CM_{k}_{m}_'; bc = p + ('BC.png' if al else 'BC.jpg'); hf = f'work/texhash/{k}_{m}'; h = key(m); px = size(m)
    if os.path.exists(bc) and os.path.exists(p + 'ORM.jpg') and os.path.exists(hf) and open(hf).read() == h and 'force' not in sys.argv: continue
    try: c, nn, orm = T.make(m, px)
    except Exception as e: print('FAILED', k, m, repr(e)[:200], flush=True); bad += 1; continue
    T.save(bc, c, 91); T.save(p + 'N.jpg', nn, 94 if px == 1024 else 90); T.save(p + 'ORM.jpg', orm, 86); open(hf, 'w').write(h); print(k, m, c.shape[0], f'{time.time()-t:.0f}s', round(sum(os.path.getsize(q) for q in (bc, p + 'N.jpg', p + 'ORM.jpg')) / 1e6, 2), 'MB', flush=True)
print('finished', k, pt, len(use[i::n]), 'materials,', bad, 'failed', flush=True)
