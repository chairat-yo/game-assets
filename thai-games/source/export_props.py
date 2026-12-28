"""run.py export_props.py k/n [ids] -> glb/<group>/<id>.glb for every prop and environment piece; prints totals"""
import sys, os, time, json, bpy
from tg import core, assemble, stage as st, glb
k, n = map(int, sys.argv[1].split('/')); R = assemble.reg(); ids = sys.argv[2].split(',') if len(sys.argv) > 2 else list(R)[k::n]; T0 = time.time(); tot = 0; out = {}
grp = lambda i: 'bases' if i.startswith('base_') else 'environment' if R[i]['mod'].startswith('env') else 'props'
for i in ids:
    r = st.inst(i); bpy.context.view_layer.update(); obs = [r, *r.children_recursive]; dg = bpy.context.evaluated_depsgraph_get(); G = glb.Glb(); solid, hull = [], []
    leaves = []
    for o in obs:
        for p in glb.grab(o, dg): (hull if p['mat'] == 'outline' else leaves if 'leaves' in o.name else solid).append(p)
    def bym(L):
        M = {}
        for p in L: M.setdefault(p['mat'], []).append(p)
        return M.values()
    def cat(L):
        off = 0; I = []
        for p in L: I.append(p['I'] + off); off += len(p['P'])
        return {**{a: glb.np.concatenate([p[a] for p in L]) for a in ('P', 'N', 'UV', 'C') if a in L[0]}, 'I': glb.np.concatenate(I), 'mat': L[0]['mat']}
    root = G.node(i); [G.node(f'{i}_{t}', root, mesh=G.mesh(f'{i}_{t}', [cat(v) for v in bym(L)])) for t, L in (('mesh', solid), ('leaves', leaves)) if L]
    if hull: G.node(i + '_outline', root, mesh=G.mesh(i + '_outline', [cat(hull)]))
    meta = R[i]; b = G.save(os.path.join(core.ROOT, 'glb', grp(i), i + '.glb'), dict(id=i, th=meta['th'], en=meta['en'])); tot += b; tri = sum(len(p['I']) for p in solid + leaves); out[i] = dict(th=meta['th'], en=meta['en'], group=grp(i), kind=meta.get('kind', meta.get('cat', '')), tris=int(tri), outline_tris=int(sum(len(p['I']) for p in hull)), kb=round(b / 1024))
    for o in obs: bpy.data.objects.remove(o)
sel = len(sys.argv) > 2; f = os.path.join(core.ROOT, 'build', f'cat_{"sel" if sel else k}.json')                       # a few named pieces go in cat_sel.json, which make_catalog.py reads last
if sel and os.path.exists(f): out = {**json.load(open(f, encoding='utf8')), **out}
json.dump(out, open(f, 'w', encoding='utf8'), ensure_ascii=False); print(len(ids), 'files', round(tot / 1e6, 1), 'MB', f'{time.time() - T0:.1f}s')
