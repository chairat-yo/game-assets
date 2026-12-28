"""run.py check_glb.py out.png files.. -> re-imports GLBs with Blender's stock importer and renders them, to prove the files work outside this project"""
import bpy, sys, os, numpy as np
from tg.core import *
from tg import core
out = sys.argv[1]; x = 0
stage(('#d3e9ee', '#f4f1dd'), res=(1500, 640), samples=8)
for f in sys.argv[2:]:
    have = set(bpy.data.objects); acts = len(bpy.data.actions); bpy.ops.import_scene.gltf(filepath=os.path.join(core.ROOT, 'glb', f)); new = [o for o in bpy.data.objects if o not in have]; root = [o for o in new if o.parent is None]; w = 5.4 if 'sets' in f else 1.6
    for o in root: o.location.x += x + w / 2
    x += w; print(f, len(new), 'objects', len(bpy.data.actions) - acts, 'actions', [m.name for m in bpy.data.materials if m.users][:0]); core.canon([o for o in new if o.type == 'MESH']) if '--toon' in sys.argv else None
bpy.context.scene.frame_set(18); camera((x / 2 + 1.5, -x * 1.05, x * .5), (x / 2, 0, .55), 40); render(out)
