"""surroundings of the viewer: SCRIPT=pano.py ./scene.sh N|H|S court work/pano/@ [w=1400 spp=48]   six square views, 90 degrees each, as linear EXR; then ./py.sh pano_join.py"""
import sys, os, math, bpy
from mathutils import Matrix, Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as K; from cm import stage as Q
kw = dict(x.split('=', 1) for x in K.ARG if '=' in x); st, name, path = [x for x in K.ARG if '=' not in x][:3]
VIEW = dict(px=((1, 0, 0), (0, 0, 1)), nx=((-1, 0, 0), (0, 0, 1)), py=((0, 1, 0), (0, 0, 1)), ny=((0, -1, 0), (0, 0, 1)), up=((0, 0, 1), (0, -1, 0)), dn=((0, 0, -1), (0, 1, 0)))
for k in st:
    s, c = K.build(k, name, kw); c.data.sensor_width = 36; c.data.lens = 18; r = bpy.context.scene.render; at = c.location.copy()
    for q, (d, u) in VIEW.items():
        d, u = Vector(d), Vector(u); x = d.cross(u); c.matrix_world = Matrix.Translation(at) @ Matrix((x, u, -d)).transposed().to_4x4(); f = os.path.abspath(path.replace('@', k)) + f'_{q}'
        r.image_settings.file_format = 'OPEN_EXR'; _r = bpy.ops.render.render
        Q.render(f + '.png', int(kw.get('w', 1400)), int(kw.get('w', 1400)), 1, eng='BLENDER_EEVEE') if False else None
        r.engine = 'BLENDER_EEVEE'; r.resolution_x = r.resolution_y = int(kw.get('w', 1400)); r.resolution_percentage = 100; e = bpy.context.scene.eevee; e.taa_render_samples = int(kw.get('spp', 48)); e.use_raytracing = False; e.use_shadows = True; r.image_settings.color_depth = '16'; r.filepath = f + '.exr'; bpy.ops.render.render(write_still=True); print('done', q, flush=True)
