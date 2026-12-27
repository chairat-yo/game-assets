"""blender -b --factory-startup -P build.py -- capy_adult
Builds one character: meshes, UVs, weights, face shapes, textures and control rig."""
import bpy, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import paint
from model import *

name = sys.argv[sys.argv.index("--") + 1]; C = CHARACTERS[name]
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for d in ("textures", "source/blend", "models"): os.makedirs(os.path.join(ROOT, d), exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
sc.unit_settings.system = "METRIC"; sc.render.fps = 30; t0 = time.time()
g = Cage(C); W = skin_weights(g); uv, tiles = uv_layout(); paint.TILE.update(tiles)
rig = build_rig(C, name); mat = bpy.data.materials.new("tmp"); obs = [make_mesh(f"{name}_LOD{i}", C, g, W, i, rig, mat) for i in range(3)]
fold = [folded(o.data) for o in obs]; print("FOLDED outer triangles", name, fold); print("MESH", name, round(time.time() - t0, 1), "s", [sum(len(p.vertices) - 2 for p in o.data.polygons) for o in obs], "tris")
*maps, use = paint.paint(C, name, obs[0].data, os.path.join(ROOT, "textures"))
m = paint.material(name, maps)
for o in obs: o.data.materials.clear(); o.data.materials.append(m)
assert not any(fold), "some outer triangles are inside out"
bpy.data.materials.remove(mat)
for o in obs[1:]: o.hide_viewport = o.hide_render = True
print("PAINT", name, round(time.time() - t0, 1), "s, texture use", round(use, 3))
out = os.path.join(ROOT, "source", "blend", name + ".blend"); bpy.ops.wm.save_as_mainfile(filepath=out, relative_remap=True)
