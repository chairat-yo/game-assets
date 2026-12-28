"""run.py build_kids.py [names] -> build/kid_<name>.blend (sculpted, skinned, cached)"""
import bpy, sys, os, time
from tg import kid, core
for n in (sys.argv[1].split(',') if len(sys.argv) > 1 else kid.CAST):
    t = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); r, o, f, h = kid.make(n, **kid.CAST[n]); p = os.path.join(core.ROOT, 'build', f'kid_{n}.blend')
    bpy.data.libraries.write(p, {r, o, f, h}, fake_user=True); print(n, round(time.time() - t, 1), os.path.getsize(p) // 1024, 'KB')
