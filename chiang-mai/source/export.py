"""builds the shipped files. blender.sh export.py <styles> <asset,asset|all> [fbx=1] [glb=1] [out=dir]
FBX: LOD0..2 in one LodGroup plus UCX_ boxes, centimetres, Z up. GLB: the LOD1 mesh for viewers and small devices."""
import fbxtint
import sys, os, json, time, numpy as np, bpy
a = sys.argv[sys.argv.index('--') + 1:]; kw = dict(x.split('=', 1) for x in a if '=' in x); sty, names = [x for x in a if '=' not in x][:2]
from cm import assets as A, geo as G, out as O, bake, glb, stage, tex
from cm import fbxsmall
A.load(); ROOT = kw.get('out') or O.ROOT; names = list(A.REG) if names == 'all' else names.split(',')
def mats(k, up):
    def f(n):
        b = dict(name=f'MI_CM_{k}_{n}', pbrMetallicRoughness=dict(metallicFactor=1, roughnessFactor=1))
        if n in O.GLOW: c = O.GLOW[n]; return dict(name=b['name'], pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=0, roughnessFactor=.6), emissiveFactor=list(c), extensions=dict(KHR_materials_emissive_strength=dict(emissiveStrength=3.)))
        t = f'{up}textures/web/{O.SDIR[k]}/T_CM_{k}_{n}_'; b.update(BC=t + ('BC.png' if n in O.MASK else 'BC.jpg'), ORM=t + 'ORM.jpg', NN=t + 'N.jpg')
        if n in O.MASK: b.update(alphaMode='MASK', alphaCutoff=.4, doubleSided=True)
        if n in O.SOFT: b.pop('alphaCutoff'); b.update(alphaMode='BLEND')
        if n == 'glass': b.update(alphaMode='BLEND'); b['pbrMetallicRoughness']['baseColorFactor'] = [1, 1, 1, .55]
        if k == 'S' or O.both(n): b['doubleSided'] = True                          # the lantern shells of the stylish set are thin
        x = {}
        if n == 'crystal': b.update(alphaMode='BLEND', doubleSided=True); b['pbrMetallicRoughness']['baseColorFactor'] = [1, 1, 1, .30]
        if n in ('glaze', 'celadon', 'crackle', 'crystal'): x['KHR_materials_clearcoat'] = dict(clearcoatFactor=1. if n == 'crystal' else .6, clearcoatRoughnessFactor=.08)
        if n == 'silk': x['KHR_materials_sheen'] = dict(sheenColorFactor=[.3, .3, .3], sheenRoughnessFactor=.5)
        if n == 'lumen': b.update(emissiveFactor=[1, .78, .52], EM=t + 'BC.jpg'); x['KHR_materials_emissive_strength'] = dict(emissiveStrength=dict(N=1., H=.8, S=1.5)[k])
        if x: b['extensions'] = x
        return b
    return f
def plain(st, n):
    k = f'MI_CM_{st}_{n}'; return bpy.data.materials.get(k) or bpy.data.materials.new(k)
def snap(x, b): return np.round(x * 2 ** b) / 2 ** b
def mesh(p, name, st, ao):
    p = p.cp(v=snap(p.v, 13), uv=snap(p.uv, 12)); O.material = plain; return O.mesh(p, name, st, snap(np.clip(p.c, 0, 2), 8), ao)
def decimate(me, ratio):
    o = bpy.data.objects.new('t', me); bpy.context.scene.collection.objects.link(o); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = ratio; m.use_collapse_triangulate = True; dg = bpy.context.evaluated_depsgraph_get(); r = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); r.name = me.name; bpy.data.objects.remove(o); return r
def tri(me): return sum(len(x.vertices) - 2 for x in me.polygons) if len(me.polygons) < 3000 else int(np.sum(np.array([0]) + np.frombuffer(_cnt(me), np.int32) - 2))
def _cnt(me): c = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', c); return c.tobytes()
CLEAR = ('crystal', 'glass', 'mistveil')                                                    # blended: Nanite cannot hold it, so it ships as its own mesh
def split(p, names):
    ids = [i for i, x in enumerate(G.MATS) if x in names]; w = np.isin(p.m, ids); return (p, None) if not w.any() else (sub(p, ~w), sub(p, w))
def sub(p, w):
    f, m, uv = p.f[w], p.m[w], p.uv[w]; u, i = np.unique(f[f >= 0], return_inverse=True); g = np.full(f.shape, -1); g[f >= 0] = i; q = p.cp(v=p.v[u], f=g, uv=uv); q.m = m; q.c = p.c[u]; return q
def notrim(p, size):
    """drops thin gold lines (rims, ribs, wires) as whole parts before the smallest level, so that the thinning keeps the big shapes"""
    from inward import comps
    ids = [i for i, x in enumerate(G.MATS) if x in ('aurum', 'gilt')]; w = np.isin(p.m, ids)
    if not w.any(): return p
    q = sub(p, w); c, _ = comps(q); u, c = np.unique(c, return_inverse=True); F = np.where(q.f < 0, q.f[:, [2]], q.f); a, b, d, e = (q.v[F[:, i]] for i in range(4)); n1, n2 = np.cross(b - a, d - a), np.cross(d - a, e - a); ar = np.bincount(c, (np.linalg.norm(n1, axis=1) + np.linalg.norm(n2, axis=1)) / 2); vo = np.abs(np.bincount(c, ((a * n1).sum(1) + (a * n2).sum(1)) / 6)); thin = 2 * vo / np.maximum(ar, 1e-9) < .0045 * size; k = np.ones(len(p.f), bool); k[np.flatnonzero(w)[thin[c]]] = False
    return sub(p, k) if k.sum() > 50 else p
THIN = lambda k, t: 1. if k != 'S' or t < 12000 else max(.42, (12000 + (t - 12000) * .42) / t)       # the smooth stylish shells keep their look with fewer triangles
def sig(P):
    """fingerprint of a model in all its levels: new=1 skips what has not changed since the last export"""
    import hashlib; h = hashlib.md5()
    for p in P: u, m = np.unique(p.m, return_inverse=True); nm = np.array([G.MATS[i] for i in u]); o = np.argsort(nm); m = np.argsort(o)[m]; h.update('|'.join(nm[o]).encode()); [h.update(np.ascontiguousarray(np.round(np.asarray(x, np.float32), 4) + 0.).tobytes()) for x in (p.v, p.uv, p.c)]; h.update(np.asarray(p.f, np.int32).tobytes()); h.update(np.asarray(m, np.int16).tobytes())
    return h.hexdigest()
info = {}
os.makedirs('work/exhash', exist_ok=True)
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # let other work go first
for n in names:
    for k in sty:
        t = time.time(); stage.clear(); r = A.REG[n]; grp = r['group'].replace(' ', '-').lower() or 'misc'; nm = f'SM_CM_{n}_{k}'; P = [G.weld(A.build(n, k, l)) for l in (0, 1, 2)]; own = k == 'S'; clear = None
        hf = f'work/exhash/{nm}'; h = sig(P)
        if kw.get('new') == '1' and os.path.exists(hf) and open(hf).read() == h and os.path.exists(f'{ROOT}/fbx/{O.SDIR[k]}/{nm}.fbx') and os.path.exists(f'{ROOT}/glb/{O.SDIR[k]}/{nm}.glb'): print(k, n, 'unchanged', f'{time.time()-t:.0f}s', flush=True); continue
        if own: P = [P[0], P[0], notrim(P[0], float(np.linalg.norm(np.ptp(P[0].v, axis=0))))]
        P = [split(p, CLEAR) for p in P]; clear = P[0][1]; P = [p[0] for p in P]; T = [p.tris() for p in P]; T0 = T[0] * THIN(k, T[0]); ao = [bake.ao(P[0])]; ao += [ao[0], bake.ao(P[2])] if own else [bake.ao(p) for p in P[1:]]; d = f'{ROOT}/fbx/{O.SDIR[k]}'; d2 = f'{ROOT}/glb/{O.SDIR[k]}'; os.makedirs(d, exist_ok=True); os.makedirs(d2, exist_ok=True); want = [T0 / T[0], min(1, max(.22 * T0, 300) / T[1]), min(1, max(.05 * T0, 120) / T[2])]; rec = dict(size=np.round(np.ptp(P[0].v, axis=0), 2).tolist(), group=r['group'], thai=r['thai'], lods=[])
        if n in ('CMU_Gate',) and k != 'S': want[2] = 1.                                    # small raised letters would fall apart
        sc = bpy.context.scene; sc.unit_settings.system = 'METRIC'; sc.unit_settings.scale_length = 1.0; root = bpy.data.objects.new(nm, None); root['fbx_type'] = 'LodGroup'; sc.collection.objects.link(root)
        for l, p in enumerate(P):
            if l and T[l] > .8 * rec['lods'][-1] and rec['lods'][-1] < 400: break
            me = mesh(p, nm if l == 0 else f'{nm}_LOD{l}', k, ao[l]); me = decimate(me, want[l]) if want[l] < .97 else me; rec['lods'].append(tri(me)); o = bpy.data.objects.new(nm + f'_LOD{l}', me); o.parent = root; sc.collection.objects.link(o)
        col = r.get('col'); bx = col(k) if col else None; bx = bake.boxes(P[0], nmax=r.get('nbox', 40)) if bx is None else bx; rec['boxes'] = len(bx)
        for i, (lo, hi) in enumerate(bx): q = G.box(*(hi - lo), 0.0, 'concrete').mv((lo + hi) / 2); m = bpy.data.meshes.new(f'UCX_{nm}_{i+1:02d}'); m.from_pydata([[x * (hi - lo)[j] / 2 + ((lo + hi) / 2)[j] for j, x in enumerate(c)] for c in ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))], [], [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]); sc.collection.objects.link(bpy.data.objects.new(m.name, m))
        if kw.get('fbx', '1') == '1': bpy.ops.export_scene.fbx(filepath=f'{d}/{nm}.fbx', object_types={'EMPTY', 'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_NONE', axis_forward='-Z', axis_up='Y', mesh_smooth_type='OFF', use_custom_props=False, colors_type='LINEAR', path_mode='STRIP', bake_anim=False, use_mesh_modifiers=False); fbxtint.encode(f'{d}/{nm}.fbx'); rec['fbx'] = os.path.getsize(f'{d}/{nm}.fbx')
        if kw.get('glb', '1') == '1':
            ts = np.array([O.tilesize(x) for x in G.MATS]); lv = 0 if T0 <= 45000 else 1; q = P[lv]; me = None                       # small things go to the web in full
            if want[lv] < .97: me = bpy.data.objects[f'{nm}_LOD{lv}'].data; q = O.back(me, k)
            av = ao[lv] if me is None else O.alpha(me); rec['web'] = tri(me) if me is not None else T[lv]
            if clear is not None: q = G.join([q, clear]); av = np.r_[av, np.ones(len(clear.v))]
            glb.write(f'{d2}/{nm}.glb', q, nm, mats(k, '../../'), ts, col=q.c, ao=av); rec['glb'] = os.path.getsize(f'{d2}/{nm}.glb')
        if clear is not None and kw.get('fbx', '1') == '1':
            for o in list(bpy.data.objects): o.select_set(False)
            o = bpy.data.objects.new(nm + '_Clear', mesh(clear, nm + '_Clear', k, np.ones(len(clear.v)))); sc.collection.objects.link(o); o.select_set(True); bpy.ops.export_scene.fbx(filepath=f'{d}/{nm}_Clear.fbx', use_selection=True, object_types={'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_NONE', axis_forward='-Z', axis_up='Y', mesh_smooth_type='OFF', use_custom_props=False, colors_type='LINEAR', path_mode='STRIP', bake_anim=False, use_mesh_modifiers=False); fbxtint.encode(f'{d}/{nm}_Clear.fbx'); rec['clear'] = os.path.getsize(f'{d}/{nm}_Clear.fbx')
        info[nm] = rec; print(k, n, 'LOD', rec['lods'], 'boxes', rec['boxes'], 'fbx %.1f MB' % (rec.get('fbx', 0) / 1e6), 'glb %.1f MB' % (rec.get('glb', 0) / 1e6), f'{time.time()-t:.0f}s', flush=True)
        os.makedirs(f'{ROOT}/source/work/info', exist_ok=True); json.dump(rec, open(f'{ROOT}/source/work/info/{nm}.json', 'w')); open(hf, 'w').write(h)
