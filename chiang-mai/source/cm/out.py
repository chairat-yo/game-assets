"""Part -> Blender object with the PBR materials of a style"""
import bpy, os, numpy as np
from . import geo as G, tex
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); SDIR = dict(N='normal', H='horror', S='stylish')
TEXDIR = os.environ.get('CM_TEX') or os.path.join(ROOT, 'textures')
tex.load(); TILE = {k: v[0] for k, v in tex.MK.items()}
MASONRY = {'brick', 'brickwall', 'plaster', 'limewash', 'stone', 'concrete', 'paint', 'cementwall', 'paver', 'silver'}                                  # get the damp band at the foot
FOG = dict(N=(.0011, 25., (.60, .77, 1.0)), H=(.0060, 10., (.017, .025, .027)), S=(.0030, 90., (.255, .105, .195)))  # density per metre, clear distance, colour (matches the sky at the horizon)
def finish(st, n, m, N, L):
    """the parts of the master material that do not come from textures: tone drift over metres, damp foot, air"""
    out = next(x for x in N if x.type == 'OUTPUT_MATERIAL'); b = next(x for x in N if x.type == 'BSDF_PRINCIPLED'); bc = b.inputs['Base Color']
    if n not in GLOW and bc.links:
        src = bc.links[0].from_socket; tc = N.new('ShaderNodeTexCoord'); geo = N.new('ShaderNodeNewGeometry'); nt = N.new('ShaderNodeTexNoise'); nt.inputs['Scale'].default_value = .33; nt.inputs['Detail'].default_value = 3; L.new(geo.outputs['Position'], nt.inputs['Vector']); mr = N.new('ShaderNodeMapRange'); nt.inputs['Scale'].default_value = .11 if n == 'grass' else .33; nt.inputs['Detail'].default_value = 5 if n == 'grass' else 3; a = dict(N=.30 if n == 'grass' else .17, H=.30, S=.025)[st] * (.35 if n in ('gilt', 'giltplate', 'lacquer', 'glass', 'water') else 1); [setattr(mr.inputs[i], 'default_value', v) for i, v in ((1, .28), (2, .72), (3, 1 - a), (4, 1 + a * .7))]; L.new(nt.outputs[0], mr.inputs[0]); f = mr.outputs[0]
        if n in MASONRY and st != 'S':
            sx = N.new('ShaderNodeSeparateXYZ'); L.new(geo.outputs['Position'], sx.inputs[0]); ad = N.new('ShaderNodeMath'); ad.operation = 'MULTIPLY_ADD'; ad.inputs[1].default_value = -.9; L.new(nt.outputs[0], ad.inputs[0]); L.new(sx.outputs[2], ad.inputs[2]); d = N.new('ShaderNodeMapRange'); d.interpolation_type = 'SMOOTHSTEP'; [setattr(d.inputs[i], 'default_value', v) for i, v in ((1, -.45), (2, .55), (3, dict(N=.62, H=.42)[st]), (4, 1.))]; L.new(ad.outputs[0], d.inputs[0]); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L.new(f, mu.inputs[0]); L.new(d.outputs[0], mu.inputs[1]); f = mu.outputs[0]
        vm = N.new('ShaderNodeVectorMath'); vm.operation = 'SCALE'; L.new(src, vm.inputs[0]); L.new(f, vm.inputs['Scale']); L.new(vm.outputs[0], bc)
    k, d0, c = FOG[st]; k *= FOGK[0]
    if k > 0:
        s0 = out.inputs[0].links[0].from_socket; cd = N.new('ShaderNodeCameraData'); e = N.new('ShaderNodeMath'); e.operation = 'SUBTRACT'; e.inputs[1].default_value = d0; L.new(cd.outputs['View Distance'], e.inputs[0]); q = N.new('ShaderNodeMath'); q.operation = 'MULTIPLY'; q.inputs[1].default_value = -k; mx0 = N.new('ShaderNodeMath'); mx0.operation = 'MAXIMUM'; mx0.inputs[1].default_value = 0; L.new(e.outputs[0], mx0.inputs[0]); L.new(mx0.outputs[0], q.inputs[0]); ex = N.new('ShaderNodeMath'); ex.operation = 'EXPONENT'; L.new(q.outputs[0], ex.inputs[0]); lowmist(N, L, q, ex); lp = N.new('ShaderNodeLightPath'); fz = N.new('ShaderNodeMath'); fz.operation = 'SUBTRACT'; fz.inputs[0].default_value = 1; L.new(ex.outputs[0], fz.inputs[1]); fc = N.new('ShaderNodeMath'); fc.operation = 'MULTIPLY'; L.new(fz.outputs[0], fc.inputs[0]); L.new(lp.outputs['Is Camera Ray'], fc.inputs[1]); cut = N.get('cut')
        if st == 'H':                                                           # ground mist: thinner high up, so far hills stand dark over their own mist
            ge = N.new('ShaderNodeNewGeometry'); zz = N.new('ShaderNodeSeparateXYZ'); L.new(ge.outputs['Position'], zz.inputs[0]); hh = N.new('ShaderNodeMapRange'); hh.interpolation_type = 'SMOOTHSTEP'; [setattr(hh.inputs[i], 'default_value', v) for i, v in ((1, 14.), (2, 125.), (3, 1.), (4, .56))]; L.new(zz.outputs[2], hh.inputs[0]); fh = N.new('ShaderNodeMath'); fh.operation = 'MULTIPLY'; L.new(fc.outputs[0], fh.inputs[0]); L.new(hh.outputs[0], fh.inputs[1]); fc = fh
        if cut is not None: f2 = N.new('ShaderNodeMath'); f2.operation = 'MULTIPLY'; L.new(fc.outputs[0], f2.inputs[0]); L.new(cut.inputs[0].links[0].from_socket if n in SOFT else cut.outputs[0], f2.inputs[1]); fc = f2        # no air in the holes of a leaf card
        em = N.new('ShaderNodeEmission'); em.inputs[0].default_value = (*c, 1); em.inputs[1].default_value = FOGP[st]; whitemist(N, L, em, c); mx = N.new('ShaderNodeMixShader'); L.new(fc.outputs[0], mx.inputs[0]); L.new(s0, mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs[0])
    return m
MIST = [None]                                                                # (level where the ground mist is full, level where it ends, how many times thicker, how white, colour if not white)
def _low(N, L):
    a, b = MIST[0][:2]; ge = N.new('ShaderNodeNewGeometry'); z = N.new('ShaderNodeSeparateXYZ'); L.new(ge.outputs['Position'], z.inputs[0]); m = N.new('ShaderNodeMapRange'); m.interpolation_type = 'SMOOTHSTEP'; [setattr(m.inputs[i], 'default_value', v) for i, v in ((1, a), (2, b), (3, 1.), (4, 0.))]; L.new(z.outputs[2], m.inputs[0]); return m.outputs[0]
def lowmist(N, L, q, ex):
    if MIST[0] is None: return
    k = N.new('ShaderNodeMath'); k.operation = 'MULTIPLY_ADD'; k.inputs[1].default_value = MIST[0][2] - 1; k.inputs[2].default_value = 1.; L.new(_low(N, L), k.inputs[0]); m = N.new('ShaderNodeMath'); m.operation = 'MULTIPLY'; L.new(q.outputs[0], m.inputs[0]); L.new(k.outputs[0], m.inputs[1]); L.new(m.outputs[0], ex.inputs[0])
def whitemist(N, L, em, c):
    if MIST[0] is None: return
    w = N.new('ShaderNodeMath'); w.operation = 'MULTIPLY'; w.inputs[1].default_value = MIST[0][3]; L.new(_low(N, L), w.inputs[0]); m = N.new('ShaderNodeMix'); m.data_type = 'RGBA'; q = [i for i in m.inputs if i.enabled]; L.new(w.outputs[0], q[0]); q[1].default_value = (*c, 1); q[2].default_value = (*(MIST[0][4] if len(MIST[0]) > 4 else (.95, .97, 1.)), 1); L.new([o for o in m.outputs if o.enabled][0], em.inputs[0])
FOGK = [1.]; FOGP = dict(N=.9, H=1.22, S=.80)                                    # overall amount; brightness = world strength
GLOW = {'glow': (1., .55, .18), 'glowcold': (.55, .9, .75), 'glowred': (1., .12, .06), 'glowwhite': (1, .92, .8)}  # lamps: colour, no texture
both = __import__('cm.geo', fromlist=['both']).both                                  # thin cloth, leaves and glowing shells are seen from both sides
SOFT = tex.SOFT                                                                # spray and foam: the alpha is blended, not cut
MASK = tex.MASK                                                                # alpha-tested sheets, uv 0..1
def tilesize(n): return TILE.get(n, 1.)
def material(st, n):
    k = f'MI_CM_{st}_{n}'; m = bpy.data.materials.get(k)
    if m: return m
    m = bpy.data.materials.new(k); m.use_nodes = True; T = m.node_tree; N, L = T.nodes, T.links; b = next(x for x in N if x.type == 'BSDF_PRINCIPLED'); vc = N.new('ShaderNodeVertexColor'); vc.layer_name = 'Col'
    if n in GLOW: b.inputs['Base Color'].default_value = (*GLOW[n], 1); b.inputs['Emission Color'].default_value = (*GLOW[n], 1); b.inputs['Emission Strength'].default_value = dict(N=3., H=2.6, S=4.)[st]; return finish(st, n, m, N, L)
    d = os.path.join(TEXDIR, SDIR[st] if os.path.isdir(os.path.join(TEXDIR, SDIR[st])) else st); base = os.path.join(d, f'T_CM_{st}_{n}_')
    def img(s, cs):
        p = base + s; p = next((p + e for e in ('.png', '.jpg') if os.path.exists(p + e)), None)
        if not p: raise FileNotFoundError(base + s)
        i = bpy.data.images.load(p, check_existing=True); i.colorspace_settings.name = cs; x = N.new('ShaderNodeTexImage'); x.image = i; return x
    c, nn, o = img('BC', 'sRGB'), img('N', 'Non-Color'), img('ORM', 'Non-Color'); mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; s = [q for q in mx.inputs if q.enabled]; s[0].default_value = 1; L.new(c.outputs[0], s[1]); L.new(vc.outputs[0], s[2]); L.new([q for q in mx.outputs if q.enabled][0], b.inputs['Base Color'])
    sp = N.new('ShaderNodeSeparateColor'); L.new(o.outputs[0], sp.inputs[0]); L.new(sp.outputs[1], b.inputs['Roughness']); L.new(sp.outputs[2], b.inputs['Metallic']); f = N.new('ShaderNodeSeparateColor'); L.new(nn.outputs[0], f.inputs[0]); iv = N.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1; L.new(f.outputs[1], iv.inputs[1]); cb = N.new('ShaderNodeCombineColor'); L.new(f.outputs[0], cb.inputs[0]); L.new(iv.outputs[0], cb.inputs[1]); L.new(f.outputs[2], cb.inputs[2]); nm = N.new('ShaderNodeNormalMap'); L.new(cb.outputs[0], nm.inputs['Color']); L.new(nm.outputs[0], b.inputs['Normal'])
    if n in MASK: L.new(c.outputs[1], b.inputs['Alpha']); b.inputs['Subsurface Weight'].default_value = .0; 
    if n in ('glaze', 'celadon', 'crackle'): b.inputs['Coat Weight'].default_value = .6; b.inputs['Coat Roughness'].default_value = .10
    if n == 'crystal': b.inputs['Alpha'].default_value = .26; b.inputs['IOR'].default_value = 1.5; b.inputs['Coat Weight'].default_value = 1; b.inputs['Coat Roughness'].default_value = .02; m.surface_render_method = 'BLENDED'
    if n == 'silk': b.inputs['Sheen Weight'].default_value = .3
    if n == 'lumen': L.new([q for q in mx.outputs if q.enabled][0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = dict(N=1.2, H=1., S=1.9)[st]
    if n in MASK or n in ('paper', 'cloth', 'silk'):
        try: b.inputs['Transmission Weight'].default_value = 0; tr = N.new('ShaderNodeBsdfTranslucent'); L.new([q for q in mx.outputs if q.enabled][0], tr.inputs[0]); ms = N.new('ShaderNodeMixShader'); ms.inputs[0].default_value = .17 if n.startswith('spray') and n != 'spray' else .35; out = next(x for x in N if x.type == 'OUTPUT_MATERIAL'); L.new(b.outputs[0], ms.inputs[1]); L.new(tr.outputs[0], ms.inputs[2]); L.new(ms.outputs[0], out.inputs[0])
        except Exception as e: print('leaf shader', e)
        if n in MASK:
            tp = N.new('ShaderNodeBsdfTransparent'); m2 = N.new('ShaderNodeMixShader'); cut = N.new('ShaderNodeMapRange'); cut.name = 'cut'; cut.interpolation_type = 'SMOOTHSTEP'; cut.inputs[1].default_value = .14; cut.inputs[2].default_value = .72; L.new(c.outputs[1], cut.inputs[0]); L.new(c.outputs[1] if n in SOFT else cut.outputs[0], m2.inputs[0]); L.new(tp.outputs[0], m2.inputs[1]); L.new(ms.outputs[0], m2.inputs[2]); b.inputs['Alpha'].default_value = 1; [L.remove(l) for l in list(L) if l.to_socket == b.inputs['Alpha']]; L.new(m2.outputs[0], out.inputs[0])
    return finish(st, n, m, N, L)
def mesh(p, name, st, col=None, ao=None):
    """Blender mesh with uv in texture units, vertex tint and custom normals"""
    me = bpy.data.meshes.new(name); tri = p.f[:, 3] < 0; cnt = np.where(tri, 3, 4); keep = p.f.ravel() >= 0; lp = p.f.ravel()[keep]; me.vertices.add(len(p.v)); me.vertices.foreach_set('co', p.v.astype(np.float32).ravel()); me.loops.add(len(lp)); me.loops.foreach_set('vertex_index', lp.astype(np.int32)); me.polygons.add(len(p.f)); me.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(cnt)[:-1]].astype(np.int32)); used, mi = np.unique(p.m, return_inverse=True); me.polygons.foreach_set('material_index', mi.astype(np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(p.f), bool))
    ts = np.array([tilesize(G.MATS[i]) for i in range(len(G.MATS))]); uv = p.uv / ts[p.m][:, None, None]; me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.reshape(-1, 2)[keep].astype(np.float32).ravel()); c = p.c if col is None else col; a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[c, np.ones(len(c)) if ao is None else ao].astype(np.float32).ravel())
    for i in used: me.materials.append(material(st, G.MATS[i]))
    me.update(calc_edges=True); me.normals_split_custom_set_from_vertices(G.normals(p).astype(np.float32)); return me
def obj(p, name, st, at=(0, 0, 0), rz=0, sc=1.): o = bpy.data.objects.new(name, p if isinstance(p, bpy.types.Mesh) else mesh(p, name, st)); o.location = at; o.rotation_euler = (0, 0, np.radians(rz)); o.scale = (sc,) * 3 if np.ndim(sc) == 0 else sc; bpy.context.scene.collection.objects.link(o); return o

def back(me, st):
    """Blender mesh -> Part (after the decimate step)"""
    n = len(me.loops); lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt); ls = np.empty(len(lt), np.int32); me.polygons.foreach_get('loop_start', ls); li = np.empty(n, np.int32); me.loops.foreach_get('vertex_index', li); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); uv = np.empty(n * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); mi = np.empty(len(lt), np.int32); me.polygons.foreach_get('material_index', mi); c = np.empty(len(me.vertices) * 4, np.float32); me.color_attributes['Col'].data.foreach_get('color', c); k = ls[:, None] + np.minimum(np.arange(4)[None], lt[:, None] - 1); f = li[k]; f[lt == 3, 3] = -1; ids = np.array([G.mid(m.name.split('_', 3)[3]) for m in me.materials]); m = ids[mi]; ts = np.array([tilesize(x) for x in G.MATS]); return G.Part(v.reshape(-1, 3), f, uv[k] * ts[m][:, None, None], m, c.reshape(-1, 4)[:, :3])
def alpha(me): c = np.empty(len(me.vertices) * 4, np.float32); me.color_attributes['Col'].data.foreach_get('color', c); return c.reshape(-1, 4)[:, 3]
