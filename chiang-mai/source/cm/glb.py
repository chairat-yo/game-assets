"""small glTF writer for a Part: quantised, one primitive per material, textures as shared files next to it"""
import numpy as np, json, struct
from . import geo as G
def corners(p, ts, col=None, ao=None):
    """unique render vertices: position, normal, uv in texture units, colour, and triangles per material"""
    N = G.normals(p); t = p.f[:, 3] < 0; A = p.f[:, [0, 1, 2]]; B = p.f[~t][:, [0, 2, 3]]; ua, ub = p.uv[:, [0, 1, 2]], p.uv[~t][:, [0, 2, 3]]; F = np.concatenate([A, B]); U = np.concatenate([ua, ub]); M = np.concatenate([p.m, p.m[~t]]); U = U / ts[M][:, None, None]; U = U - np.floor(U.mean(1, keepdims=True)); q = np.round(U * 4096).astype(np.int64).reshape(-1, 2); i = F.reshape(-1); m = np.repeat(M, 3)
    key = ((i.astype(np.int64) * 64 + m) << 26) ^ ((q[:, 0] + 2 ** 20) * 7919) ^ ((q[:, 1] + 2 ** 20) * 104729 << 3); _, first, inv = np.unique(key, return_index=True, return_inverse=True); c = p.c if col is None else col; a = np.ones(len(p.v)) if ao is None else ao
    return dict(v=p.v[i[first]], n=N[i[first]], uv=U.reshape(-1, 2)[first], c=c[i[first]], a=a[i[first]], m=m[first], f=inv.reshape(-1, 3), fm=M)
def write(path, p, name, mats, ts, extra=None, col=None, ao=None):
    """mats: list of glTF material dicts for the names in G.MATS order used"""
    d = corners(p, ts, col, ao); used = np.unique(d['fm']); v = np.stack([d['v'][:, 0], d['v'][:, 2], -d['v'][:, 1]], 1); n = np.stack([d['n'][:, 0], d['n'][:, 2], -d['n'][:, 1]], 1); lo, hi = v.min(0), v.max(0); s = max(float((hi - lo).max()), 1e-4) / 65535; bins, views, acc, prims = [], [], [], []
    def add(a, target, ct, ty, norm=False, mm=None, stride=None):
        off = sum(len(b) for b in bins); b = a.tobytes(); b += b'\0' * (-len(b) % 4); bins.append(b); vw = dict(buffer=0, byteOffset=off, byteLength=a.nbytes, target=target); views.append(vw if stride is None else {**vw, 'byteStride': stride}); x = dict(bufferView=len(views) - 1, componentType=ct, count=len(a) if ty != 'SCALAR' else a.size, type=ty); x.update({'normalized': True} if norm else {}); x.update(mm or {}); acc.append(x); return len(acc) - 1
    for k in used:
        F = d['f'][d['fm'] == k]; u, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 3); q = np.round((v[u] - lo) / s).astype(np.uint16); P = np.c_[q, np.zeros(len(q), np.uint16)].astype(np.uint16); mm = dict(min=[int(a) for a in q.min(0)], max=[int(a) for a in q.max(0)]); nn = np.c_[np.round(n[u] * 32767), np.zeros(len(u))].astype(np.int16); c = d['c'][u] * d['a'][u][:, None]; c = np.where(c <= 1, c, 1); c = np.c_[np.round(np.clip(c, 0, 1) * 255), np.full(len(u), 255)].astype(np.uint8)
        a = dict(POSITION=add(P, 34962, 5123, 'VEC3', mm=mm, stride=8), NORMAL=add(nn, 34962, 5122, 'VEC3', True, stride=8), TEXCOORD_0=add((d['uv'][u] * (1, -1) + (0, 1)).astype(np.float32), 34962, 5126, 'VEC2'), COLOR_0=add(c, 34962, 5121, 'VEC4', True)); I = F.astype(np.uint16 if len(u) < 65535 else np.uint32).reshape(-1); prims.append(dict(attributes=a, indices=add(I, 34963, 5123 if I.dtype == np.uint16 else 5125, 'SCALAR'), material=int(np.where(used == k)[0][0])))
    M, tex, img = [], [], []
    for k in used:
        q = dict(mats(G.MATS[k]))
        def tx(u):
            if u not in img: img.append(u); tex.append(dict(source=len(img) - 1, sampler=0))
            return dict(index=img.index(u))
        for a, b in (('BC', 'baseColorTexture'), ('ORM', 'metallicRoughnessTexture')):
            if a in q: q['pbrMetallicRoughness'][b] = tx(q.pop(a))
        if 'NN' in q: q['normalTexture'] = tx(q.pop('NN'))
        if 'EM' in q: q['emissiveTexture'] = tx(q.pop('EM'))
        M.append(q)
    J = dict(asset=dict(version='2.0', generator='chaidev chiang-mai kit 2'                # 2: v runs down, as glTF wants it
        ), extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'], scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name=name, mesh=0, translation=[float(a) for a in lo], scale=[s] * 3)], meshes=[dict(name=name, primitives=prims)], accessors=acc, bufferViews=views, materials=M, buffers=[dict(byteLength=sum(len(b) for b in bins))])
    if img: J.update(textures=tex, images=[dict(uri=u) for u in img], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
    J['extensionsUsed'] += sorted({x for m in M for x in m.get('extensions', {})})
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); B = b''.join(bins); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(B)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(B), 0x004E4942) + B); return len(d['f'])
