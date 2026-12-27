"""blender -b -P export.py -- capy_adult     Writes the game-ready GLB and FBX files."""
import bpy, sys, os
name = sys.argv[sys.argv.index("--") + 1]; here = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(here, "..", ".."))
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "source", "blend", name + ".blend")); rig = bpy.data.objects[name + "_rig"]
glb, fbx = os.path.join(ROOT, "models", "glb"), os.path.join(ROOT, "models", "fbx"); [os.makedirs(d, exist_ok=True) for d in (glb, fbx)]
for o in bpy.data.objects: o.hide_viewport = o.hide_render = False
def pick(*obs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs: o.hide_set(False); o.select_set(True)
    bpy.context.view_layer.objects.active = rig
first = rig.animation_data.action
import tempfile, shutil
import io_scene_fbx.export_fbx_bin as fb
_paths = fb._gen_vid_path; fb._gen_vid_path = lambda im, sd: (lambda q: (q.replace("\\", "/"),) * 2)(_paths(im, sd)[1])   # no absolute paths in the FBX
tmp = tempfile.mkdtemp(); nodes = [n for n in bpy.data.materials[name].node_tree.nodes if n.type == "TEX_IMAGE"]; full = [n.image for n in nodes]
def textures(px):
    """Swap in smaller copies of the maps (low LODs do not need the full set)."""
    for n, im in zip(nodes, full):
        n.image = im
        if px and px < im.size[0]:
            c = im.copy(); c.scale(px, px); c.filepath_raw = os.path.join(tmp, os.path.basename(im.filepath)); c.file_format = "PNG"; c.save()
            n.image = bpy.data.images.load(c.filepath_raw); n.image.colorspace_settings.name = im.colorspace_settings.name; bpy.data.images.remove(c); n.image.name = im.name + f"_{px}"
from contextlib import contextmanager
@contextmanager
def common_name(ob):
    """Every LOD file uses the same node name, so face tracks bind by name to all of them."""
    a, b = ob.name, ob.data.name; ob.name = ob.data.name = name + "_mesh"; yield; ob.name, ob.data.name = a, b
for lod in range(3):
    ob = bpy.data.objects[f"{name}_LOD{lod}"]; pick(rig, ob); anim = lod == 0; textures((None, 1024, 512)[lod])
    with common_name(ob): bpy.ops.export_scene.gltf(filepath=os.path.join(glb, name + ("" if lod == 0 else f"_LOD{lod}") + ".glb"), export_format="GLB", use_selection=True, export_def_bones=True, export_armature_object_remove=True,
        export_animations=anim, export_animation_mode="ACTIONS", export_force_sampling=True, export_optimize_animation_size=True, export_morph=True, export_morph_normal=False, export_tangents=False,
        export_image_format="AUTO", export_extras=False, export_yup=True, export_rest_position_armature=True, export_attributes=False, export_vertex_color="NONE")
textures(None); shutil.rmtree(tmp); rig.animation_data.action = first
for lod in range(3):
    ob = bpy.data.objects[f"{name}_LOD{lod}"]; pick(rig, ob)
    with common_name(ob): bpy.ops.export_scene.fbx(filepath=os.path.join(fbx, name + ("" if lod == 0 else f"_LOD{lod}") + ".fbx"), use_selection=True, object_types={"ARMATURE", "MESH"}, use_armature_deform_only=True, add_leaf_bones=False,
        bake_anim=lod == 0, bake_anim_use_all_actions=True, bake_anim_use_nla_strips=False, bake_anim_force_startend_keying=True, bake_anim_simplify_factor=.2, mesh_smooth_type="FACE", path_mode="RELATIVE", apply_scale_options="FBX_SCALE_UNITS", use_mesh_modifiers=False)
src, neat = bpy.data.filepath.encode(), f"{name}.blend".encode()
for lod in range(3):                                  # the exporter also notes where the .blend sat on this computer: blank it (same length)
    p = os.path.join(fbx, name + ("" if lod == 0 else f"_LOD{lod}") + ".fbx"); d = open(p, "rb").read(); assert d.count(src) == 1
    open(p, "wb").write(d.replace(src, neat.ljust(len(src))))
print("EXPORTED", name)
