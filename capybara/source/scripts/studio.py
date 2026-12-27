"""Shared lighting and camera helpers for review and preview renders."""
import bpy, os
from mathutils import Vector
import numpy as np


def studio(res=640, samples=24, bg=(.93, .84, .72), floor=True, scale=1.0):
    sc = bpy.context.scene; sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = samples
    sc.render.resolution_x = sc.render.resolution_y = res; sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"; sc.view_settings.look = "None"
    try: sc.eevee.use_raytracing = True
    except AttributeError: pass
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (.80, .88, 1, 1); b.inputs[1].default_value = .55
    for loc, e, sz, col in (((-2.2, -2.8, 3.2), 105, 1.8, (1, .95, .86)), ((3, -1.6, 1.6), 32, 3, (.85, .92, 1)), ((.8, 3, 2.6), 95, 1.6, (1, .90, .78))):
        l = bpy.data.lights.new("l", "AREA"); l.energy = e * scale ** 2; l.size = sz * scale; l.color = col; o = bpy.data.objects.new("l", l); o.location = Vector(loc) * scale
        o.rotation_euler = (Vector((0, 0, .35 * scale)) - o.location).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(o)
    if floor:
        n = 24; v = []; prof = [(-30, 0), (1.6, 0)] + [(1.6 + 1.2 * np.sin(a), 1.2 - 1.2 * np.cos(a)) for a in np.linspace(.1, np.pi / 2, 14)] + [(2.8, 20)]
        for y, z in prof: v += [(-30 * scale, y * scale, z * scale), (30 * scale, y * scale, z * scale)]
        me = bpy.data.meshes.new("floor"); me.from_pydata(v, [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)]); me.shade_smooth()
        m = bpy.data.materials.new("floor"); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]; p.inputs["Base Color"].default_value = (*[c ** 2.2 for c in bg], 1); p.inputs["Roughness"].default_value = .95
        me.materials.append(m); o = bpy.data.objects.new("floor", me); o.location.z = -.001; sc.collection.objects.link(o)
    piv = bpy.data.objects.new("studio", None); sc.collection.objects.link(piv)
    for o in list(sc.collection.objects):
        if o.type == "LIGHT" or o.name.startswith("floor"): o.parent = piv
    cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co; return co


def shoot(co, direction, target, size, path, lens=70):
    """Frame a subject of the given size from a direction and save a still."""
    d = Vector(direction).normalized(); bpy.data.objects["studio"].rotation_euler.z = np.arctan2(d.x, -d.y) * .85; cam = co.data; cam.lens = lens; dist = size * lens / 36
    co.location = Vector(target) + d * dist; co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); cam.clip_start = .01
    bpy.context.scene.render.filepath = path; bpy.ops.render.render(write_still=True)
