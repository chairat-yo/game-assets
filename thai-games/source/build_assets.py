"""run.py build_assets.py module [ids]  -> build/lib_<module>[_part].blend : every asset as ready objects (solid + leaves + outlines)"""
import bpy, sys, os, time
from tg import assemble, core
mod = sys.argv[1]; part = sys.argv[3] if len(sys.argv) > 3 else ''; R = {k: v for k, v in assemble.reg().items() if v['mod'] == mod}; ids = [i for i in R if len(sys.argv) < 3 or sys.argv[2] == 'all' or i in sys.argv[2].split(',')]
if part: a, b = map(int, part.split('/')); ids = ids[a::b]
t0 = time.time()
for i in ids:
    t = time.time(); g = assemble.make(i); S = set(g)
    for o in g: S |= set(o.children)
    for o in S: o['tg_asset'] = i
    p = os.path.join(core.ROOT, 'build', 'lib'); os.makedirs(p, exist_ok=True); bpy.data.libraries.write(os.path.join(p, i + '.blend'), S, fake_user=False)
    for o in S: bpy.data.objects.remove(o)
    if time.time() - t > 3: print(i, round(time.time() - t, 1))
print(mod, len(ids), 'assets', round(time.time() - t0, 1), 's')
