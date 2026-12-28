"""Toon material, outline shell, object build, GLB export, toon stage + camera."""
import bpy, numpy as np, math, os, random
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from . import geo
from .geo import M, col, nz
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); TEX = os.path.join(ROOT, 'textures')
INK = (.105, .055, .06)
# material name -> (texture, gloss, shadow tint, extras)
SH = (.63, .56, .77); SKIN = (.90, .69, .72); LEAF = (.40, .60, .66)
MAT = {'plain': (None, 0, SH), 'gloss': (None, 1, SH), 'skin': (None, 0, SKIN), 'face': (None, 0, (1, 1, 1)), 'water': (None, 0, (.62, .76, .86)), 'foam': (None, 0, (.78, .88, .96)), 'cloud': (None, 0, (.80, .86, .96)), 'far': (None, 0, (.955, .975, 1.)), 'snow': (None, 0, SH), 'rootbark': ('bark', 0, SH), 'decal': (None, 0, SH), 'rope': (None, 0, SH), 'glass': (None, 1, (.8, .85, .95)), 'metal': (None, 2, (.62, .62, .82)),
  'wood': ('wood', 0, SH), 'lacquer': ('wood', 1, SH), 'wood_end': ('wood_end', 0, SH), 'bamboo': ('bamboo', .6, SH), 'bark': ('bark', 0, SH), 'thatch': ('thatch', 0, SH), 'weave': ('weave', 0, SH), 'mat': ('mat', 0, SH),
  'leaf': ('leaf', 0, LEAF), 'leafplain': (None, 0, LEAF), 'leafcore': (None, 0, LEAF), 'glow': (None, 0, (1, 1, 1)), 'shell': ('shell', .6, SH), 'husk': ('husk', 0, SH), 'clay': ('clay', 0, SH), 'glaze': ('clay', 1, SH), 'stone': ('stone', 0, SH), 'cloth': ('cloth', 0, SH), 'paper': ('paper', 0, SH), 'chula': ('chula', 0, SH),
  'tiles': ('tiles', 0, SH), 'grass': ('grass', 0, LEAF), 'dirt': ('dirt', 0, (.66, .56, .74)), 'sack': ('sack', 0, SH), 'hair': ('hair', .5, (.62, .6, .85)), 'rattan': ('rattan', .6, SH), 'brick': ('brick', 0, SH),
  'red_check': ('phakhaoma_red', 0, SH), 'blue_check': ('phakhaoma_blue', 0, SH), 'green_check': ('phakhaoma_green', 0, SH), 'pikul': ('pikul', 0, SH), 'teenjok': ('teenjok', 0, SH), 'khit': ('khit', 0, SH), 'batik': ('batik', 0, SH), 'kanok': ('kanok', 0, SH)}
lin = lambda c: np.where(np.asarray(c) <= .04045, np.asarray(c) / 12.92, ((np.maximum(np.asarray(c), 0) + .055) / 1.055) ** 2.4)

def toon_group():
    g = bpy.data.node_groups.get('TG_Toon')
    if g: return g
    g = bpy.data.node_groups.new('TG_Toon', 'ShaderNodeTree'); I = g.interface
    for n, t, d in (('Color', 'NodeSocketColor', (1, 1, 1, 1)), ('Shadow', 'NodeSocketColor', (.6, .53, .8, 1)), ('Gloss', 'NodeSocketFloat', 0), ('Rim', 'NodeSocketFloat', 1), ('Spec', 'NodeSocketColor', (1, 1, .97, 1))):
        s = I.new_socket(n, in_out='INPUT', socket_type=t); s.default_value = d
    I.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    N = g.nodes; L = g.links; gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    def nd(t, **k):
        x = N.new(t)
        for a, b in k.items(): setattr(x, a, b)
        return x
    def math_(op, a, b=None, cl=False):
        x = nd('ShaderNodeMath', operation=op, use_clamp=cl)
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): x.inputs[i].default_value = v
            else: L.new(v, x.inputs[i])
        return x.outputs[0]
    def step(v, a, b): x = nd('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); L.new(v, x.inputs[0]); x.inputs[1].default_value = a; x.inputs[2].default_value = b; return x.outputs[0]
    def mixc(f, a, b, mode='MIX'):
        x = nd('ShaderNodeMix', data_type='RGBA', blend_type=mode); s = [q for q in x.inputs if q.enabled]
        for q, v in zip(s, (f, a, b)):
            if isinstance(v, (int, float)): q.default_value = v
            elif isinstance(v, tuple): q.default_value = v
            else: L.new(v, q)
        return [q for q in x.outputs if q.enabled][0]
    d = nd('ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (1, 1, 1, 1); r = nd('ShaderNodeShaderToRGB'); L.new(d.outputs[0], r.inputs[0])
    lit = nd('ShaderNodeRGBToBW'); L.new(r.outputs[0], lit.inputs[0]); lit = lit.outputs[0]
    s1 = step(lit, .13, .19); s2 = step(lit, .52, .60)
    half = mixc(.55, (1, 1, 1, 1), gi.outputs['Shadow'])               # soft mid band next to the terminator
    base = gi.outputs['Color']; dark = mixc(1., base, gi.outputs['Shadow'], 'MULTIPLY')
    midc = nd('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); q = [x for x in midc.inputs if x.enabled]; q[0].default_value = .22; L.new(base, q[1]); L.new(gi.outputs['Shadow'], q[2]); midc = [x for x in midc.outputs if x.enabled][0]
    colr = mixc(s2, midc, base); colr = mixc(s1, dark, colr)
    lw = nd('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; rim = step(lw.outputs['Facing'], .70, .76)
    rim = math_('MULTIPLY', math_('MULTIPLY', rim, s1), math_('MULTIPLY', gi.outputs['Rim'], .22)); colr = mixc(rim, colr, (1, .97, .86, 1))
    gl = nd('ShaderNodeBsdfAnisotropic'); gl.inputs['Roughness'].default_value = .32; gr = nd('ShaderNodeShaderToRGB'); L.new(gl.outputs[0], gr.inputs[0]); gb = nd('ShaderNodeRGBToBW'); L.new(gr.outputs[0], gb.inputs[0])
    sp = math_('MULTIPLY', step(gb.outputs[0], 1.6, 2.0), math_('MULTIPLY', gi.outputs['Gloss'], .62), True); colr = mixc(sp, colr, gi.outputs['Spec'])
    def rgb(n, c): x = nd('ShaderNodeRGB'); x.name = x.label = n; x.outputs[0].default_value = (*c, 1); return x.outputs[0]
    def val(n, v): x = nd('ShaderNodeValue'); x.name = x.label = n; x.outputs[0].default_value = v; return x.outputs[0]
    colr = mixc(1., colr, mixc(s1, rgb('TG_shade', (1, 1, 1)), rgb('TG_lit', (1, 1, 1))), 'MULTIPLY')                          # time-of-day tint
    cd = nd('ShaderNodeCameraData'); hz = nd('ShaderNodeMapRange'); L.new(cd.outputs['View Distance'], hz.inputs[0]); hz.name = 'TG_hazerange'; hz.inputs[1].default_value = 12; hz.inputs[2].default_value = 50; colr = mixc(math_('MULTIPLY', hz.outputs[0], val('TG_hazeamt', 0.)), colr, rgb('TG_haze', (.7, .85, .95)))
    e = nd('ShaderNodeEmission'); L.new(colr, e.inputs[0]); L.new(e.outputs[0], go.inputs[0]); return g
def set_light(lit='#ffffff', shade='#ffffff', haze='#cfe6ee', amt=0., near=12, far=50):
    """Scene-wide tint of lit and shaded areas plus distance haze (all toon materials share one node group)."""
    n = toon_group().nodes
    for k, c in (('TG_lit', lit), ('TG_shade', shade), ('TG_haze', haze)): n[k].outputs[0].default_value = (*lin(col(c)), 1)
    n['TG_hazeamt'].outputs[0].default_value = amt; n['TG_hazerange'].inputs[1].default_value = near; n['TG_hazerange'].inputs[2].default_value = far

WATER = dict(streak=(.70, .93, .93, 1), web=(.93, 1., .98, 1), dark=(.62, .80, .90, 1), shadow=(.36, .52, .70, 1))
def water_mat():
    """Painted water: colour from the mesh, drifting light web, soft dark patches, sparkles. Loops over TG_time 0..1."""
    m = bpy.data.materials.new('TG_water')
    try: m.use_nodes = True
    except Exception: pass
    t = m.node_tree; N, L = t.nodes, t.links; N.clear(); out = N.new('ShaderNodeOutputMaterial')
    def nd(ty, inp={}, **k):
        x = N.new(ty)
        for a, b in k.items(): setattr(x, a, b)
        for i, v in inp.items():
            if hasattr(v, 'links'): L.new(v, x.inputs[i])
            else: x.inputs[i].default_value = v
        return x
    M_ = lambda op, a, b=0., c=0.: nd('ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op).outputs[0]; st = lambda v, a, b: nd('ShaderNodeMapRange', {0: v, 1: a, 2: b}, interpolation_type='SMOOTHSTEP').outputs[0]
    pos = nd('ShaderNodeSeparateXYZ', {0: nd('ShaderNodeNewGeometry').outputs['Position']}); tm = nd('ShaderNodeValue'); tm.name = tm.label = 'TG_time'; ph = M_('MULTIPLY', tm.outputs[0], 6.283185); cs, sn = M_('COSINE', ph), M_('SINE', ph)
    def field(sx, sy, amp, off, wob):                                        # 4D lookup on a circle in time, so the pattern loops
        v = nd('ShaderNodeCombineXYZ', {0: M_('MULTIPLY_ADD', pos.outputs[0], sx, off), 1: M_('MULTIPLY', pos.outputs[1], sy), 2: M_('MULTIPLY', cs, amp)}); w = M_('MULTIPLY_ADD', sn, amp, off); n = nd('ShaderNodeTexNoise', {'Vector': v.outputs[0], 'W': w, 'Scale': 1.1, 'Detail': 1.}, noise_dimensions='4D'); x = nd('ShaderNodeVectorMath', {0: v.outputs[0], 1: nd('ShaderNodeVectorMath', {0: n.outputs['Color'], 1: (wob, wob, 0)}, operation='MULTIPLY').outputs[0]}, operation='ADD'); return x.outputs[0], w
    v, w = field(1.95, 4.3, .55, 0., 1.15); e = nd('ShaderNodeTexVoronoi', {'Vector': v, 'Scale': 1.}, voronoi_dimensions='2D', feature='DISTANCE_TO_EDGE'); v2, w2 = field(.45, .9, .25, 7.3, .5); pn = nd('ShaderNodeTexNoise', {'Vector': v2, 'W': w2, 'Scale': 1., 'Detail': 0.}, noise_dimensions='4D'); pt = st(pn.outputs[0], .47, .66)
    th = M_('MULTIPLY_ADD', pt, .034, .002); web = M_('SUBTRACT', 1., nd('ShaderNodeMapRange', {0: e.outputs['Distance'], 1: th, 2: M_('ADD', th, .014)}, interpolation_type='SMOOTHSTEP').outputs[0]); vb, wb = field(2.6, 5.2, .30, 11.7, .4); bk = nd('ShaderNodeTexNoise', {'Vector': vb, 'W': wb, 'Scale': 1., 'Detail': 0.}, noise_dimensions='4D'); web = M_('MULTIPLY', web, M_('MULTIPLY', M_('MULTIPLY', pt, .62), st(bk.outputs[0], .40, .56)))                      # the web gathers in patches and breaks up, never an even net
    v3, w3 = field(1.0, 2.6, .30, 3.1, .3); d = nd('ShaderNodeTexNoise', {'Vector': v3, 'W': w3, 'Scale': 1.2, 'Detail': 1.}, noise_dimensions='4D'); dk = M_('MULTIPLY', st(d.outputs[0], .56, .60), .55)
    c = N.new('ShaderNodeVertexColor'); c.layer_name = 'Col'
    def mx(f, a, b, mode='MIX'):
        x = nd('ShaderNodeMix', data_type='RGBA', blend_type=mode); q = [i for i in x.inputs if i.enabled]
        for s_, val in zip(q, (f, a, b)):
            if hasattr(val, 'links'): L.new(val, s_)
            else: s_.default_value = val
        return [i for i in x.outputs if i.enabled][0]
    vs, ws = field(.85, 15., .22, 5.9, .25); sk = nd('ShaderNodeTexNoise', {'Vector': vs, 'W': ws, 'Scale': 1., 'Detail': 0.}, noise_dimensions='4D'); colr = mx(M_('MULTIPLY', st(sk.outputs[0], .600, .625), .24), c.outputs[0], WATER['streak']); colr = mx(dk, colr, WATER['dark'], 'MULTIPLY'); colr = mx(web, colr, WATER['web']); g = nd('ShaderNodeGroup', node_tree=toon_group()); L.new(colr, g.inputs['Color']); g.inputs['Shadow'].default_value = WATER['shadow']; g.inputs['Rim'].default_value = 0; L.new(g.outputs[0], out.inputs[0]); return m
def halo(name, at, x, y, r, c, a):
    """Radial glow card (scene dressing only, not exported)."""
    m = bpy.data.materials.new('TG_' + name); m.use_nodes = True; t = m.node_tree; N, L = t.nodes, t.links; N.clear(); out = N.new('ShaderNodeOutputMaterial'); uv = N.new('ShaderNodeTexCoord'); g = N.new('ShaderNodeTexGradient'); g.gradient_type = 'SPHERICAL'; L.new(uv.outputs['Object'], g.inputs[0]); p = N.new('ShaderNodeMath'); p.operation = 'POWER'; p.inputs[1].default_value = 1.6; L.new(g.outputs[1], p.inputs[0]); k = N.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = a; L.new(p.outputs[0], k.inputs[0])
    e = N.new('ShaderNodeEmission'); e.inputs[0].default_value = (*lin(col(c)), 1); tr = N.new('ShaderNodeBsdfTransparent'); mx = N.new('ShaderNodeMixShader'); L.new(k.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(e.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs[0]); m.surface_render_method = 'BLENDED'
    d = bpy.data.meshes.new(name); d.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)]); d.materials.append(m); o = bpy.data.objects.new(name, d); bpy.context.scene.collection.objects.link(o); x, y = np.array(x, float), np.array(y, float); R_ = np.stack([x, y, np.cross(x, y)], 1) * r; M = np.eye(4); M[:3, :3] = R_; M[:3, 3] = at; o.matrix_world = Matrix(M.tolist()); o.visible_shadow = False; return o
def canon(obs):
    """Point materials that came in with a cached .blend at this session's own copies, so one toon group drives everything."""
    import re
    for o in obs:
        for s in getattr(o, 'material_slots', ()):
            m = s.material
            if m is None or not m.name.startswith('TG_'): continue
            n = re.sub(r'\.\d{3}$', '', m.name)[3:]
            if n.split(':')[-1] in MAT or n == 'outline':
                k = material(n)
                if k is not m: s.material = k
def set_time(t):
    for m in bpy.data.materials:
        if m.name.startswith('TG_water') and m.node_tree: m.node_tree.nodes['TG_time'].outputs[0].default_value = t
def material(n, export=False):
    k = ('X_' if export else 'TG_') + n; m = bpy.data.materials.get(k)
    if m: return m
    if n == 'water' and not export: return water_mat()
    m = bpy.data.materials.new(k)
    try: m.use_nodes = True
    except Exception: pass
    t = m.node_tree; N, L = t.nodes, t.links; N.clear(); out = N.new('ShaderNodeOutputMaterial')
    if n == 'outline':
        e = N.new('ShaderNodeEmission'); e.inputs[0].default_value = (*lin(INK), 1); L.new(e.outputs[0], out.inputs[0]); m.use_backface_culling = True
        for a in ('use_backface_culling_shadow', 'use_backface_culling_lightprobe_volume'):
            if hasattr(m, a): setattr(m, a, True)
        m.diffuse_color = (*lin(INK), 1); return m
    if n == 'glow' and not export:                                      # lit paper: shows its own colour whatever the time of day
        a = N.new('ShaderNodeVertexColor'); a.layer_name = 'Col'; e = N.new('ShaderNodeEmission'); e.inputs[1].default_value = 1.05; L.new(a.outputs[0], e.inputs[0]); L.new(e.outputs[0], out.inputs[0]); return m
    base = n[4:] if n.startswith('own:') else n; tx, gloss, sh = MAT[base][:3]
    a = N.new('ShaderNodeVertexColor'); a.layer_name = 'Col'; src = a.outputs[0]
    if tx:
        im = N.new('ShaderNodeTexImage'); im.image = bpy.data.images.load(os.path.join(TEX, tx + '.png'), check_existing=True); im.interpolation = 'Linear'
        x = N.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; q = [i for i in x.inputs if i.enabled]; q[0].default_value = 1
        if export: L.new(a.outputs[0], q[1]); L.new(im.outputs[0], q[2])
        else: L.new(a.outputs[0], q[1]); L.new(im.outputs[0], q[2])
        src = [i for i in x.outputs if i.enabled][0]
    if export:
        p = N.new('ShaderNodeBsdfPrincipled'); L.new(src, p.inputs['Base Color']); p.inputs['Roughness'].default_value = {0: .95, 1: .3, 2: .35}.get(gloss, .6); p.inputs['Metallic'].default_value = 0
        L.new(p.outputs[0], out.inputs[0]); m.use_backface_culling = True
    else:
        g = N.new('ShaderNodeGroup'); g.node_tree = toon_group(); L.new(src, g.inputs['Color']); g.inputs['Shadow'].default_value = (*lin(sh), 1); g.inputs['Gloss'].default_value = min(gloss, 1.2); g.inputs['Rim'].default_value = 0 if base in ('leafplain', 'leafcore', 'grass', 'dirt', 'face', 'decal', 'cloud', 'far', 'water', 'foam') else .35 if base == 'hair' else 1
        g.inputs['Spec'].default_value = (.23, .16, .33, 1) if base == 'hair' else (1, 1, .97, 1); g.inputs['Gloss'].default_value = 0 if base == 'hair' else g.inputs['Gloss'].default_value
        L.new(g.outputs[0], out.inputs[0])
        if base in ('face', 'decal'): m.use_backface_culling = True
    return m

def ao(v, f, n, dist, rays=20, seed=0):
    """Per-vertex ambient occlusion by ray casting."""
    q = np.random.default_rng(seed); t = BVHTree.FromPolygons(v.tolist(), [[int(i) for i in x if i >= 0] for x in f]); o = np.zeros(len(v))
    z = 1 - (np.arange(rays) + .5) / rays * .92; ph = np.arange(rays) * 2.39996; D = np.stack([np.sqrt(1 - z*z) * np.cos(ph), np.sqrt(1 - z*z) * np.sin(ph), z], 1)
    T = np.where(np.abs(n[:, 2:3]) < .9, np.array([[0, 0, 1.]]), np.array([[1., 0, 0]])); X = nz(np.cross(T, n)); Y = np.cross(n, X); e = dist * .012
    for i in range(len(v)):
        W = D[:, :1] * X[i] + D[:, 1:2] * Y[i] + D[:, 2:] * n[i]; p = Vector(v[i] + n[i] * e); s = 0.
        for w in W:
            h = t.ray_cast(p, Vector(w), dist)
            if h[0] is not None: s += 1 - h[3] / dist
        o[i] = s / rays
    return o
def vnormals(m):
    tri = np.where(m.f < 0, m.f[:, [2]], m.f); P = m.v[tri]; fn = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); q = m.f[:, 3] < 0; fn[q] = np.cross(P[q][:, 1] - P[q][:, 0], P[q][:, 2] - P[q][:, 0])
    n = np.zeros_like(m.v)
    for k in range(4): np.add.at(n, m.f[:, k][m.f[:, k] >= 0], fn[m.f[:, k] >= 0])
    return nz(n)
AOC = np.array([.52, .40, .56])
def bake_ao(m, k=.55, dist=None, rays=20):
    if k <= 0 or len(m.v) > 60000: return m
    lo, hi = m.bb(); dist = dist or np.linalg.norm(hi - lo) * .13; o = np.clip(ao(m.v, m.f, vnormals(m), dist, rays) * 1.25 - .12, 0, 1) * k
    r = m.copy(); I = np.where(r.f < 0, r.f[:, :1], r.f); r.c = r.c * (1 - o[I][..., None] * (1 - AOC)); return r
def clean(m):
    """Drop degenerate and duplicate faces so Blender's validate() never has to touch the mesh."""
    F = np.sort(np.where(m.f < 0, -1, m.f), 1); bad = (F[:, 1:] == F[:, :-1]).any(1) & ~((m.f[:, 3] < 0) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 3])); bad |= (m.f[:, 3] < 0) & ((F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 3])); _, i = np.unique(F, axis=0, return_index=True); k = np.zeros(len(F), bool); k[i] = True; k &= ~bad
    return m if k.all() else M(m.v, m.f[k], m.uv[k], m.c[k], m.m[k], m.a[k], m.n)
def build(name, m, outline=.004, aok=.55, coll=None, normals=None, aod=None, own_col=True):
    """M -> Blender object with toon materials and an inverted-hull outline modifier (outline = metres)."""
    m = geo.unify(clean(m)); m = bake_ao(m, aok, aod); me = bpy.data.meshes.new(name); F = m.f; tri = F[:, 3] < 0; cnt = np.where(tri, 3, 4); st = np.concatenate([[0], np.cumsum(cnt)[:-1]]); keep = np.ones((len(F), 4), bool); keep[tri, 3] = False
    me.vertices.add(len(m.v)); me.vertices.foreach_set('co', m.v.ravel()); me.loops.add(int(cnt.sum())); me.loops.foreach_set('vertex_index', F[keep]); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', st)
    used = np.unique(m.m); rm = np.zeros(max(len(geo.MATS), 1), int); rm[used] = np.arange(len(used)); me.polygons.foreach_set('material_index', rm[m.m])
    for i in used: me.materials.append(material(geo.MATS[i]))
    me.update(calc_edges=True); u = me.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', m.uv[keep].ravel())
    ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER'); cc = np.ones((int(cnt.sum()), 4)); cc[:, :3] = lin(np.clip(m.c[keep], 0, 1)); ca.data.foreach_set('color', cc.ravel()); me.color_attributes.active_color = ca
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); bad = me.validate(verbose=False)
    if bad: print('WARNING mesh repaired:', name)
    if not bad:
        P = m.v[np.where(F < 0, F[:, 2:3], F)]; fn = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); fn[tri] = np.cross(P[tri][:, 1] - P[tri][:, 0], P[tri][:, 2] - P[tri][:, 0]); fn = nz(fn)
        li = np.zeros(int(cnt.sum()), int); me.loops.foreach_get('edge_index', li); fi = np.repeat(np.arange(len(F)), cnt); od = np.argsort(li, kind='stable'); le, lf = li[od], fi[od]; same = np.nonzero(le[1:] == le[:-1])[0]
        ang = np.degrees(np.arccos(np.clip((fn[lf[same]] * fn[lf[same + 1]]).sum(1), -1, 1))); lim = np.minimum(m.a[lf[same]], m.a[lf[same + 1]]); sharp = np.zeros(len(me.edges), bool); sharp[le[same][ang > lim]] = True
        at = me.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE'); at.data.foreach_set('value', sharp)
    if normals is None and np.abs(m.n).sum() > 0: normals = m.n
    if normals is not None:                                              # per corner: given normals where set, Blender's own (with sharp edges) elsewhere
        lv = np.zeros(len(me.loops), int); me.loops.foreach_get('vertex_index', lv); cn = np.zeros(len(me.loops) * 3); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3); nn = np.asarray(normals)[lv]; k = np.abs(nn).sum(1) > 1e-6; cn[k] = nn[k]; me.normals_split_custom_set(cn)
    ob = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(ob)
    if outline: add_outline(ob, outline)
    return ob
def add_outline(ob, w):
    """Inverted hull as a child object: flipped copy pushed out along smooth normals; casts no shadow."""
    src = ob.data; me = bpy.data.meshes.new(ob.name + '_outline'); n = len(src.vertices); co = np.zeros(n * 3); src.vertices.foreach_get('co', co)
    lv = np.zeros(len(src.loops), int); src.loops.foreach_get('vertex_index', lv); st = np.zeros(len(src.polygons), int); src.polygons.foreach_get('loop_start', st); ct = np.zeros(len(src.polygons), int); src.polygons.foreach_get('loop_total', ct)
    mi = np.zeros(len(st), int); src.polygons.foreach_get('material_index', mi); skip = [k for k, m in enumerate(src.materials) if m and m.name.split('_', 1)[-1] in ('decal', 'face', 'water', 'foam', 'leafcore')]; kp = ~np.isin(mi, skip); st, ct = st[kp], ct[kp]
    if not len(st): return None
    ix = np.concatenate([np.arange(a + c - 1, a - 1, -1) for a, c in zip(st, ct)]); newst = np.concatenate([[0], np.cumsum(ct)[:-1]]); me.vertices.add(n); me.vertices.foreach_set('co', co); me.loops.add(len(ix)); me.loops.foreach_set('vertex_index', lv[ix]); me.polygons.add(len(st)); me.polygons.foreach_set('loop_start', newst)
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(st), bool)); me.materials.append(material('outline')); h = bpy.data.objects.new(ob.name + '_outline', me)
    for c in ob.users_collection: c.objects.link(h)
    h.parent = ob; h.visible_shadow = False; d = h.modifiers.new('Outline', 'DISPLACE'); d.direction = 'NORMAL'; d.mid_level = 0; d.strength = -w; return h
def hull(ob): return next((c for c in ob.children if c.name.startswith(ob.name + '_outline')), None)
def tris(ob): d = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); return sum(len(p.vertices) - 2 for p in d.data.polygons)

def stage(bg=('#cfe8ee', '#f7f1dc'), sun=(46, -34), strength=1., res=(960, 640), samples=24, engine='BLENDER_EEVEE'):
    """Sun-lit toon stage with a vertical gradient backdrop. sun=(tilt from zenith, heading)."""
    set_light(); [material(n) for n in (*MAT, 'outline')]                      # make ours first, so cached assets map onto them
    s = bpy.context.scene; s.render.engine = engine; s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100
    s.view_settings.view_transform = 'Standard'; s.view_settings.look = 'None'; s.display_settings.display_device = 'sRGB'
    e = s.eevee; e.taa_render_samples = samples
    for a, v in (('use_shadows', True), ('use_shadow_jitter_viewport', False), ('use_raytracing', False), ('shadow_ray_count', 1), ('shadow_step_count', 4), ('light_threshold', .001), ('use_gtao', False)):
        if hasattr(e, a):
            try: setattr(e, a, v)
            except Exception: pass
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = math.pi * strength; l.angle = 0
    for a, v in (('use_shadow_jitter', False), ('shadow_filter_radius', .6), ('shadow_maximum_resolution', .0005), ('use_absolute_resolution', False)):
        if hasattr(l, a): setattr(l, a, v)
    o = bpy.data.objects.new('Sun', l); s.collection.objects.link(o); t, h = math.radians(sun[0]), math.radians(sun[1]); d = Vector((math.sin(t) * math.sin(h), -math.sin(t) * math.cos(h), math.cos(t))); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = d.to_track_quat('Z', 'Y')
    w = bpy.data.worlds.new('W'); s.world = w
    try: w.use_nodes = True
    except Exception: pass
    N, L = w.node_tree.nodes, w.node_tree.links; N.clear(); out = N.new('ShaderNodeOutputWorld'); b = N.new('ShaderNodeBackground'); tc = N.new('ShaderNodeTexCoord'); sp = N.new('ShaderNodeSeparateXYZ'); r = N.new('ShaderNodeValToRGB')
    L.new(tc.outputs['Window'], sp.inputs[0]); L.new(sp.outputs[1], r.inputs[0]); r.color_ramp.elements[0].color = (*lin(col(bg[1])), 1); r.color_ramp.elements[0].position = bg[2] if len(bg) > 2 else 0; r.color_ramp.elements[1].color = (*lin(col(bg[0])), 1); L.new(r.outputs[0], b.inputs[0])
    lp = N.new('ShaderNodeLightPath'); L.new(lp.outputs['Is Camera Ray'], b.inputs[1]); L.new(b.outputs[0], out.inputs[0]); return o
def camera(loc, at, lens=50, ortho=None):
    c = bpy.data.cameras.new('Cam'); c.lens = lens; c.clip_end = 2000; c.clip_start = .02
    if ortho: c.type = 'ORTHO'; c.ortho_scale = ortho
    o = bpy.data.objects.new('Cam', c); bpy.context.scene.collection.objects.link(o); o.location = loc; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = (Vector(loc) - Vector(at)).to_track_quat('Z', 'Y'); bpy.context.scene.camera = o; return o
def render(path): bpy.context.scene.render.filepath = os.path.abspath(path); bpy.context.scene.render.image_settings.file_format = 'PNG'; bpy.ops.render.render(write_still=True)
def sheet(objs, path, cols=4, cell=1.25, res=(1500, None), view=(.42, -1, .55), ground=True, zoom=1., samples=16, bg=('#e9ead9', '#e9ead9')):
    """Lay objects on a grid (each scaled to one unit) and render an orthographic contact sheet."""
    n = len(objs); rows = -(-n // cols); d = Vector(view).normalized(); q = d.to_track_quat('Z', 'Y'); X, Y = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0))
    dg = bpy.context.evaluated_depsgraph_get()
    for i, o in enumerate(objs):
        g = o if isinstance(o, (list, tuple)) else [o]; pts = np.array([(x.matrix_world @ Vector(c))[:] for x in g for c in x.bound_box]); lo, hi = pts.min(0), pts.max(0); C = Vector((lo + hi) / 2)
        ex = max(max(abs((Vector(p) - C) @ X) for p in pts), max(abs((Vector(p) - C) @ Y) for p in pts)) * 2; k = zoom / ex; r, c_ = divmod(i, cols)
        T = Matrix.Translation(X * ((c_ - (cols - 1) / 2) * cell) - Y * ((r - (rows - 1) / 2) * cell)) @ Matrix.Scale(k, 4) @ Matrix.Translation(-C)
        for x in g:
            x.matrix_world = T @ x.matrix_world
            if hull(x): hull(x).modifiers['Outline'].strength = -.0085 / k
    W = res[0]; stage(bg, res=(W, int(W * rows / cols)), samples=samples); camera(d * 50, (0, 0, 0), ortho=max(cols, rows) * cell); render(path)
