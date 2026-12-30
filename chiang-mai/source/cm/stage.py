"""light, camera and render settings of the three moods"""
import bpy, math, numpy as np
from mathutils import Vector
LOOK = 'AgX - Medium High Contrast'; VT = 'AgX'                                  # N uses the neutral product curve: paint, brick and stained walls keep their own colour in full sun
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.context.preferences.system.anisotropic_filter = 'FILTER_16'      # sharp ground textures at flat angles
    except Exception as e: print('no sharp filter', e)
def world(st, power=1.):
    global LOOK, VT; LOOK = 'None' if st == 'N' else 'AgX - Medium High Contrast'; VT = 'Khronos PBR Neutral' if st == 'N' else 'AgX'
    w = bpy.data.worlds.new('W'); bpy.context.scene.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; bg = next(n for n in N if n.type == 'BACKGROUND'); tc = N.new('ShaderNodeTexCoord'); sx = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], sx.inputs[0]); r = N.new('ShaderNodeValToRGB'); mr = N.new('ShaderNodeMapRange'); mr.inputs[1].default_value = -.1; mr.inputs[2].default_value = 1; L.new(sx.outputs[2], mr.inputs[0]); L.new(mr.outputs[0], r.inputs[0]); L.new(r.outputs[0], bg.inputs[0])
    # below the horizon and at it the sky has the colour of the air, so that the ground fades into it
    from .out import FOG; fc = {k: FOG[k][2] for k in FOG}; h_ = lambda c: tuple((int(c[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)); stops = dict(N=[(0, fc['N']), (.095, fc['N']), (.17, (.60, .77, .95)), (.36, (.22, .43, .76)), (1, (.05, .15, .43))], H=[(0, fc['H']), (.10, fc['H']), (.20, (.026, .037, .040)), (.45, (.012, .019, .024)), (1, (.004, .007, .012))], S=[(0, fc['S']), (.0915, fc['S']), (.104, h_('#c27672')), (.130, h_('#e58a6a')), (.205, h_('#8f4e7c')), (.372, h_('#5e3f82')), (.734, h_('#2a2c5e')), (1, h_('#161b40'))])[st]; e = r.color_ramp.elements
    while len(e) < len(stops): e.new(.5)
    for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c, 1)
    bg.inputs[1].default_value = dict(N=.9, H=1.7, S=.95)[st] * power
    if st == 'H':                                                               # the sky one sees is half a stop darker than the light it gives: blacks stay open and the warm lamp wins
        b2 = N.new('ShaderNodeBackground'); L.new(r.outputs[0], b2.inputs[0]); b2.inputs[1].default_value = 2.9 * power; bg.inputs[1].default_value = 1.22 * power; lp = N.new('ShaderNodeLightPath'); mx = N.new('ShaderNodeMixShader'); L.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); L.new(b2.outputs[0], mx.inputs[1]); L.new(bg.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], next(n for n in N if n.type == 'OUTPUT_WORLD').inputs[0])
    if st in 'NS':                                                              # N: a camera set for daylight shows shade nearly neutral, not blue. S: the sky is seen in full plum but lights the models with less violet, so that cream stays cream
        hs = N.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = dict(N=.40, S=.50)[st]; hs.inputs['Value'].default_value = dict(N=.98, S=.92)[st]; L.new(r.outputs[0], hs.inputs['Color']); b2 = N.new('ShaderNodeBackground'); L.new(hs.outputs[0], b2.inputs[0]); b2.inputs[1].default_value = bg.inputs[1].default_value; lp = N.new('ShaderNodeLightPath'); mx = N.new('ShaderNodeMixShader'); L.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); L.new(b2.outputs[0], mx.inputs[1]); L.new(bg.outputs[0], mx.inputs[2])
        L.new(mx.outputs[0], next(n for n in N if n.type == 'OUTPUT_WORLD').inputs[0])
    return w
def sun(st, az=None, el=None, power=1., fill=True):
    d = bpy.data.lights.new('Sun', 'SUN'); d.energy = dict(N=5.2, H=2.1, S=2.2)[st] * power; d.color = dict(N=(1, .92, .80), H=(.60, .74, .80), S=(1, .52, .33))[st]; d.angle = math.radians(dict(N=.6, H=6., S=2.0)[st]); o = bpy.data.objects.new('Sun', d); az = az if az is not None else dict(N=-52, H=118, S=-122)[st]; el = el if el is not None else dict(N=30, H=24, S=13)[st]; a, b = math.radians(az), math.radians(el); v = Vector((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b))); o.rotation_euler = v.to_track_quat('Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(o)
    if st == 'S' and fill: f = bpy.data.lights.new('Fill', 'SUN'); f.energy = .95 * power; f.color = (.62, .64, .84); f.angle = math.radians(70); q = bpy.data.objects.new('Fill', f); q.rotation_euler = Vector((.45, -.75, .60)).to_track_quat('Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(q)
    if st == 'H' and fill:                                                      # weak wide fill from the front, so that the dark side keeps its drawing
        f = bpy.data.lights.new('Fill', 'SUN'); f.energy = 2.5 * power; f.color = (.60, .79, .84); f.angle = math.radians(60); q = bpy.data.objects.new('Fill', f); q.rotation_euler = Vector((-.55, -.75, .45)).to_track_quat('Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(q)
    return o
def lamp(at, power=60., col=None, st='N', size=.08):
    """small warm lamp (watts)"""
    d = bpy.data.lights.new('Lamp', 'POINT'); d.energy = power; d.color = col or dict(N=(1, .66, .36), H=(1, .50, .20), S=(1, .60, .28))[st]; d.shadow_soft_size = size; o = bpy.data.objects.new('Lamp', d); o.location = at; bpy.context.scene.collection.objects.link(o); return o
def cam(at, to, lens=35, sensor=36):
    c = bpy.data.cameras.new('Cam'); c.lens = lens; c.clip_end = 6000; c.clip_start = .05; o = bpy.data.objects.new('Cam', c); o.location = at; o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera = o; return o
def alive(pid):
    import ctypes; k = ctypes.windll.kernel32; k.OpenProcess.restype = ctypes.c_void_p; h = k.OpenProcess(0x1000, 0, int(pid)); c = ctypes.c_ulong()
    if not h: return False
    k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(c)); k.CloseHandle(ctypes.c_void_p(h)); return c.value == 259
class turn:
    """one picture at a time on the graphics chip: two big ones together run out of its memory and end the program"""
    D = 'work/rlock'
    def __init__(s, on=True): s.on = on and __import__('os').path.isdir('work')
    def __enter__(s):
        import os, time; t = time.time()
        while s.on:
            try: os.mkdir(s.D); open(s.D + '/pid', 'w').write(str(os.getpid())); return
            except OSError: pass
            try: p = open(s.D + '/pid').read()
            except OSError: p = ''
            if (p and not alive(p)) or time.time() - t > 600: s.free(); continue
            time.sleep(.3)
    def free(s):
        import os
        for f in (os.remove, os.rmdir):
            try: f(s.D + '/pid' if f is os.remove else s.D)
            except OSError: pass
    def __exit__(s, *a): s.free() if s.on else None
def render(path, w=960, h=640, spp=24, expo=0., look=None, eng='CYCLES', threads=0):
    s = bpy.context.scene; r = s.render; r.engine = eng; r.resolution_x, r.resolution_y = w, h; r.resolution_percentage = 100; s.view_settings.view_transform = __import__('os').environ.get('CM_VT') or VT
    try: s.view_settings.look = look or LOOK
    except TypeError: pass
    s.view_settings.exposure = expo
    if threads: r.threads_mode = 'FIXED'; r.threads = threads
    if eng == 'CYCLES': c = s.cycles; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 5; c.diffuse_bounces = 3; c.glossy_bounces = 3; c.transparent_max_bounces = 12; c.caustics_reflective = c.caustics_refractive = False; r.use_persistent_data = False
    if 'EEVEE' in eng:                                                          # quick previews on the graphics chip
        e = s.eevee; e.taa_render_samples = spp; e.use_raytracing = True; e.use_shadows = True; e.shadow_ray_count = 2; e.shadow_step_count = 6; e.use_fast_gi = True; e.fast_gi_method = 'GLOBAL_ILLUMINATION'; e.fast_gi_distance = 0; e.fast_gi_ray_count = 2; e.fast_gi_step_count = 8; o_ = e.ray_tracing_options; e.use_overscan = True; e.shadow_pool_size = __import__('os').environ.get('CM_SHP', e.shadow_pool_size); e.overscan_size = 2.5; o_.resolution_scale = __import__('os').environ.get('CM_RTS', '2'); z_ = __import__('os').environ.get('CM_CROP'); z_ and (setattr(r, 'use_border', True), setattr(r, 'use_crop_to_border', True), [setattr(r, 'border_' + k, float(v)) for k, v in zip(('min_x', 'min_y', 'max_x', 'max_y'), z_.split(','))])
    r.image_settings.file_format = 'PNG' if path.endswith('.png') else 'JPEG'; r.image_settings.quality = 93; r.filepath = path
    with turn('EEVEE' in eng): bpy.ops.render.render(write_still=True)
def ground(st, size=200, m='paver', z=0.):
    from . import geo as G, out; n = 2; p = G.grid(np.array([[[a, b, z] for b in (-size, size)] for a in (-size, size)], float), m); p = p.flip() if G.normals(p)[0, 2] < 0 else p; return out.obj(p, 'ground', st)
