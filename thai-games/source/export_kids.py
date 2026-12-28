"""run.py export_kids.py names [ratio] -> glb/kids/<name>.glb (full) and glb/kids_lite/<name>.glb (~10k triangles), each with every clip"""
import sys, os, time, math, bpy, numpy as np, json
from mathutils.kdtree import KDTree
from tg import core, assemble, glb, pose
from tg.clips import CLIPS
names = sys.argv[1].split(','); ratio = float(sys.argv[2]) if len(sys.argv) > 2 else .20; T0 = time.time(); KEYS = ['blink', 'happy', 'wide', 'squint', 'mouth_open', 'mouth_o', 'grit', 'sad']
TH = {'Juk': 'จุก', 'Klae': 'แกละ', 'Ko': 'โก๊ะ', 'Pia': 'เปีย', 'Mali': 'มะลิ', 'Kaew': 'แก้ว', 'Thong': 'ทอง', 'Suda': 'สุดา', 'Aisha': 'ไอชา'}
def weights(o, vid):
    J = np.zeros((len(o.data.vertices), 4), int); W = np.zeros((len(o.data.vertices), 4)); idx = [pose.NM.index(g.name) for g in o.vertex_groups]
    for i, v in enumerate(o.data.vertices):
        g = sorted(((x.weight, idx[x.group]) for x in v.groups if x.weight > 1e-3), reverse=True)[:4]
        for k, (w, j) in enumerate(g): J[i, k], W[i, k] = j, w
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9); return J[vid], W[vid]
def lite(o, r):
    """Collapse-decimated copy; shading normals, colours and weights are re-read from the full mesh."""
    q = o.copy(); q.data = o.data.copy(); bpy.context.scene.collection.objects.link(q); q.modifiers.clear(); m = q.modifiers.new('d', 'DECIMATE'); m.ratio = r; m.use_collapse_triangulate = True; dg = bpy.context.evaluated_depsgraph_get(); dg.update(); me = bpy.data.meshes.new_from_object(q.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); q.modifiers.clear(); q.data = me; return q
def frames(c):
    n = max(8, round(c['sec'] * 15)); return n
def dur(c): return c['sec']
for nm in names:
    k = assemble.kid(nm); parent = {b.name: (b.parent.name if b.parent else None) for b in k.rig.data.bones}; H0 = {b: np.array(k.rig.data.bones[b].head_local) for b in pose.NM}
    for tag, r in (('kids', 1.), ('kids_lite', ratio)):
        G = glb.Glb(); root = G.node(nm); jn = {}
        for b in pose.NM: pa = parent[b]; jn[b] = G.node(b, jn[pa] if pa else root, translation=[float(x) for x in glb.yup(H0[b] - (H0[pa] if pa else 0))])
        ib = np.zeros((len(pose.NM), 16), 'f4')
        for i, b in enumerate(pose.NM): m = np.eye(4); m[:3, 3] = -glb.yup(H0[b]); ib[i] = m.T.ravel()
        G.j['skins'] = [dict(joints=[jn[b] for b in pose.NM], inverseBindMatrices=G.acc(ib, 'MAT4'), skeleton=jn['root'])]; info = {}; fnode = None
        for part, o in (('body', k.body), ('face', k.face), ('outline', k.hull)):
            q = lite(o, r) if r < 1 and part != 'face' else o; P = glb.grab(q, 'raw'); info[part] = sum(len(p['I']) for p in P)
            if r < 1 and part == 'body':
                kd = KDTree(len(o.data.loops)); N = np.zeros(len(o.data.loops) * 3, 'f4'); o.data.corner_normals.foreach_get('vector', N); N = N.reshape(-1, 3); V = np.zeros(len(o.data.vertices) * 3, 'f4'); o.data.vertices.foreach_get('co', V); V = V.reshape(-1, 3); li = np.zeros(len(o.data.loops), 'i4'); o.data.loops.foreach_get('vertex_index', li)
                for i, v in enumerate(li): kd.insert(V[v], i)
                kd.balance()
                for p in P:
                    Z = p['P'] @ glb.C3; Q = p['N'] @ glb.C3
                    for i in range(len(Z)):
                        c = [j for _, j, d in kd.find_n(Z[i], 6)]; d = N[c] @ Q[i]; p['N'][i] = glb.yup(N[c[int(d.argmax())]])
            for p in P:
                p['J'], p['W'] = weights(q, p['vid'])
                if part == 'face':
                    kb = o.data.shape_keys.key_blocks; b0 = np.zeros(len(o.data.vertices) * 3, 'f4'); kb['Basis'].data.foreach_get('co', b0); p['T'] = []
                    for a in KEYS: x = np.zeros_like(b0); kb[a].data.foreach_get('co', x); p['T'].append((a, glb.yup((x - b0).reshape(-1, 3)[p['vid']])))
            i = G.node(f'{nm}_{part}', root, mesh=G.mesh(f'{nm}_{part}', P), skin=0); fnode = i if part == 'face' else fnode
        for c, d in CLIPS.items():
            n = frames(d); S_ = [pose.solve(d['fn'](j / n % 1)) for j in range(n)]; S_.append(S_[0]); ch = []
            for b in pose.NM:
                if b == 'root': continue
                ch.append((jn[b], 'rotation', glb.quat(np.array([glb.rot_yup(s['L'][b]) for s in S_]))))
            ch.append((jn['hips'], 'translation', np.array([glb.yup(H0['hips'] + s['hip']) - glb.yup(H0['root']) for s in S_]))); ch.append((fnode, 'weights', np.array([[s['face'].get(a, 0) if s.get('face') else 0 for a in KEYS] for s in S_]))); G.anim(c, dur(d), ch)
        b = G.save(os.path.join(core.ROOT, 'glb', tag, nm + '.glb'), dict(id=nm, th=TH[nm])); print(nm, tag, info, f'{b / 1e6:.2f} MB', f'{time.time() - T0:.1f}s', flush=True)
