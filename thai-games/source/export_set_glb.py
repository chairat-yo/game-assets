"""run.py export_set_glb.py ids -> glb/sets/<id>.glb : one self-contained animated file per game (light kids, props, base, one looping clip)"""
import sys, os, json, struct, time, numpy as np
from tg import core, stage as st, games, games2, glb, pose
from tg.glb import Glb, yup, quat, rot_yup
import importlib, export_sets as xs
def read(p): b = open(p, 'rb').read(); n = struct.unpack_from('<I', b, 12)[0]; return json.loads(b[20:20 + n]), b[28 + n:]
def merge(G, p):
    """Copies materials, textures and meshes of another GLB into G -> (its json, mesh index map, accessor importer)."""
    j, b = read(p); am = {}
    def acc(i):
        if i not in am: a = dict(j['accessors'][i]); v = j['bufferViews'][a['bufferView']]; a['bufferView'] = G.view(b[v['byteOffset']:v['byteOffset'] + v['byteLength']], v.get('target')); G.j['accessors'].append(a); am[i] = len(G.j['accessors']) - 1
        return am[i]
    mm = {}
    for k, m in enumerate(j['meshes']):
        m = json.loads(json.dumps(m))
        for q in m['primitives']:
            q['attributes'] = {a: acc(i) for a, i in q['attributes'].items()}; q['indices'] = acc(q['indices']); q['material'] = G.material(j['materials'][q['material']]['name'][3:])
            if 'targets' in q: q['targets'] = [{a: acc(i) for a, i in t.items()} for t in q['targets']]
        G.j['meshes'].append(m); mm[k] = len(G.j['meshes']) - 1
    return j, mm, acc
TR = lambda p, q, s: dict(translation=[float(x) for x in p], rotation=[float(x) for x in q], scale=[float(x) for x in s]); A = json.load(open(os.path.join(core.ROOT, 'catalog.json'), encoding='utf8')); GRP = {a['id']: a['group'] for a in A['assets']}
for gid in sys.argv[1].split(','):
    T0 = time.time(); g = games.G[gid]; n, F = xs.bake(g, 15); G = Glb(); root = G.node(gid); lib = {}; ch = []; F.append(F[0]); cnt = {}
    for a, it in enumerate(F[0]):
        M = np.array([f[a][2] for f in F]); p, q, s = xs.trs(M); mv = np.ptp(M, axis=0).max() > 1e-5; cnt[it[1]] = cnt.get(it[1], 0) + 1; nm = f'{it[1]}.{cnt[it[1]]:02d}'
        if it[0] == 'p':
            if it[1] not in lib: lib[it[1]] = merge(G, os.path.join(core.ROOT, 'glb', GRP[it[1]], it[1] + '.glb'))
            j, mm, _ = lib[it[1]]; nd = G.node(nm, root, **TR(p[0], q[0], s[0])); [G.node(f"{nm}_{x['name'].split('_')[-1]}", nd, mesh=mm[x['mesh']]) for x in j['nodes'] if 'mesh' in x]
        else:
            if it[1] not in lib: lib[it[1]] = merge(G, os.path.join(core.ROOT, 'glb', 'kids_lite', it[1] + '.glb'))
            j, mm, acc = lib[it[1]]; nd = G.node(nm, root, **TR(p[0], q[0], s[0])); mp = {}; J = j['skins'][0]['joints']
            def walk(i, pa):
                x = j['nodes'][i]; mp[i] = G.node(f"{x['name']}", pa, translation=x['translation'], **({'scale': [v] * 3} if (v := {'arm': it[3].get('arm', 1.), 'han': 1 / it[3].get('arm', 1.)}.get(x['name'][:3], 1.)) != 1 else {})); [walk(c, mp[i]) for c in x.get('children', [])]
            walk(J[0], nd); G.j.setdefault('skins', []).append(dict(joints=[mp[i] for i in J], inverseBindMatrices=acc(j['skins'][0]['inverseBindMatrices']), skeleton=mp[J[0]])); sk = len(G.j['skins']) - 1; face = None
            for x in j['nodes']:
                if 'mesh' in x: i = G.node(f"{nm}_{x['name'].split('_')[-1]}", nd, mesh=mm[x['mesh']], skin=sk); face = i if x['name'].endswith('face') else face
            h, L, fw = xs.kid(F, a); by = {j['nodes'][i]['name']: mp[i] for i in J}; r0 = np.array(j['nodes'][next(i for i in J if j['nodes'][i]['name'] == 'hips')]['translation']); ch.append((by['hips'], 'translation', h + r0)); ch += [(by[b], 'rotation', L[:, k]) for k, b in enumerate(xs.BN)]; ch.append((face, 'weights', fw))
        if mv: ch += [(nd, 'translation', p), (nd, 'rotation', q), (nd, 'scale', s)]
    G.anim(gid, g['sec'], ch); b = G.save(os.path.join(core.ROOT, 'glb', 'sets', gid + '.glb'), dict(id=gid, th=g['th'], en=g['en'])); print(gid, len(F[0]), 'items', f'{b / 1e6:.1f} MB', f'{time.time() - T0:.1f}s', flush=True)
