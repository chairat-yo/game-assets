import bpy, os, json, numpy as np
from tg import core
D = os.path.join(core.ROOT, 'build', 'lib'); out = {}
for f in sorted(os.listdir(D)):
    if not f.endswith('.blend'): continue
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    with bpy.data.libraries.load(os.path.join(D, f)) as (a, b): b.objects = list(a.objects)
    P = []; n = 0
    for o in b.objects:
        if 'outline' in o.name: continue
        v = np.zeros(len(o.data.vertices) * 3); o.data.vertices.foreach_get('co', v); P.append(v.reshape(-1, 3)); n += sum(len(p.vertices) - 2 for p in o.data.polygons)
    P = np.concatenate(P); out[f[:-6]] = [*np.round(P.min(0), 3).tolist(), *np.round(P.max(0), 3).tolist(), n]
json.dump(out, open(os.path.join(core.ROOT, 'build', 'bounds.json'), 'w')); print(len(out), 'max tris', sorted(((v[6], k) for k, v in out.items()), reverse=True)[:14])
from tg import env_a, env_b
print(' '.join(f"{k}:{out[k][3]-out[k][0]:.1f}x{out[k][4]-out[k][1]:.1f}x{out[k][5]:.1f}" for m in (env_a, env_b) for k in m.REG))
