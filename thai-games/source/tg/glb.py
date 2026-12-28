"""Small glTF-binary writer: vertex-coloured, textured, skinned, morphing and animated meshes, plus an unlit outline shell."""
import json, struct, os, math, numpy as np
from . import core
C3 = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])                              # Blender Z-up -> glTF Y-up
def yup(P): return np.asarray(P, float) @ C3.T
def rot_yup(R3): return C3 @ np.asarray(R3) @ C3.T
def quat(R3):
    """Rotation matrices (n,3,3) -> xyzw quaternions."""
    R3 = np.asarray(R3, float).reshape(-1, 3, 3); m = R3; t = np.einsum('nii->n', m); q = np.zeros((len(m), 4))
    c = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], t], 1); k = c.argmax(1)
    for i, (a, b, c_) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))):
        s = k == i; x = m[s]; q[s, a] = 1 - t[s] + 2 * x[:, a, a]; q[s, b] = x[:, b, a] + x[:, a, b]; q[s, c_] = x[:, c_, a] + x[:, a, c_]; q[s, 3] = x[:, c_, b] - x[:, b, c_]
    s = k == 3; x = m[s]; q[s, 0] = x[:, 2, 1] - x[:, 1, 2]; q[s, 1] = x[:, 0, 2] - x[:, 2, 0]; q[s, 2] = x[:, 1, 0] - x[:, 0, 1]; q[s, 3] = 1 + t[s]
    return q / np.linalg.norm(q, axis=1, keepdims=True)
def cont(q):                                                                 # keep neighbouring keys in one hemisphere
    q = q.copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] *= -1
    return q
class Glb:
    def __init__(s): s.b = bytearray(); s.j = dict(asset=dict(version='2.0', generator='thai-games toon exporter'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[]); s.mat = {}; s.img = {}; s.ext = set()
    def view(s, raw, target=None):
        while len(s.b) % 4: s.b.append(0)
        v = dict(buffer=0, byteOffset=len(s.b), byteLength=len(raw)); s.b += raw
        if target: v['target'] = target
        s.j['bufferViews'].append(v); return len(s.j['bufferViews']) - 1
    def acc(s, a, type_, target=None, norm=False, mm=False):
        a = np.ascontiguousarray(a); ct = {'float32': 5126, 'uint16': 5123, 'uint32': 5125, 'uint8': 5121, 'int16': 5122}[a.dtype.name]; n = len(a); d = dict(bufferView=s.view(a.tobytes(), target), componentType=ct, count=n, type=type_)
        if norm: d['normalized'] = True
        if mm: q = a.reshape(n, -1); d['min'] = [float(x) for x in q.min(0)]; d['max'] = [float(x) for x in q.max(0)]
        s.j['accessors'].append(d); return len(s.j['accessors']) - 1
    def material(s, n):
        if n in s.mat: return s.mat[n]
        d = dict(name='TG_' + n)
        if n == 'outline': d.update(pbrMetallicRoughness=dict(baseColorFactor=[*[float(x) for x in core.lin(core.INK)], 1], metallicFactor=0, roughnessFactor=1), extensions=dict(KHR_materials_unlit={})); s.ext.add('KHR_materials_unlit')
        else:
            tx, gloss, sh = core.MAT[n.split(':')[-1]][:3]; p = dict(metallicFactor=0, roughnessFactor={0: .95, 1: .35, 2: .3}.get(gloss, .6))
            if tx: p['baseColorTexture'] = dict(index=s.texture(tx))
            d.update(pbrMetallicRoughness=p, extras=dict(toon=dict(shadow=[round(float(x), 3) for x in sh], gloss=gloss)))
            if n == 'glow': d['extensions'] = dict(KHR_materials_unlit={}); s.ext.add('KHR_materials_unlit')
        s.j['materials'].append(d); s.mat[n] = len(s.j['materials']) - 1; return s.mat[n]
    def texture(s, tx):
        if tx in s.img: return s.img[tx]
        j = s.j; j.setdefault('samplers', [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]); j.setdefault('images', []).append(dict(name=tx, mimeType='image/png', bufferView=s.view(open(os.path.join(core.TEX, tx + '.png'), 'rb').read()))); j.setdefault('textures', []).append(dict(sampler=0, source=len(j['images']) - 1)); s.img[tx] = len(j['textures']) - 1; return s.img[tx]
    def mesh(s, name, prims):
        """prims: dicts with P, N, UV, C, I, mat and optional J, W, T (list of (name, dP))."""
        out = []; keys = None
        for p in prims:
            A = dict(POSITION=s.acc(p['P'].astype('f4'), 'VEC3', 34962, mm=True)); tx = p['mat'] != 'outline' and core.MAT[p['mat'].split(':')[-1]][0]
            if p.get('N') is not None: A['NORMAL'] = s.acc(p['N'].astype('f4'), 'VEC3', 34962)
            if tx: A['TEXCOORD_0'] = s.acc(p['UV'].astype('f4'), 'VEC2', 34962)
            if p.get('C') is not None: A['COLOR_0'] = s.acc(np.round(np.clip(np.c_[p['C'][:, :3], np.ones(len(p['C']))], 0, 1) * 65535).astype('u2'), 'VEC4', 34962, True)
            if p.get('J') is not None: A['JOINTS_0'] = s.acc(p['J'].astype('u1'), 'VEC4', 34962); A['WEIGHTS_0'] = s.acc(p['W'].astype('f4'), 'VEC4', 34962)
            I = p['I'].ravel(); d = dict(attributes=A, indices=s.acc(I.astype('u2' if len(p['P']) < 65535 else 'u4'), 'SCALAR', 34963), material=s.material(p['mat']))
            if p.get('T'): keys = [n for n, _ in p['T']]; d['targets'] = [dict(POSITION=s.acc(x.astype('f4'), 'VEC3', 34962, mm=True)) for _, x in p['T']]
            out.append(d)
        m = dict(name=name, primitives=out)
        if keys: m['weights'] = [0.] * len(keys); m['extras'] = dict(targetNames=keys)
        s.j['meshes'].append(m); return len(s.j['meshes']) - 1
    def node(s, name, parent=None, **k):
        s.j['nodes'].append(dict(name=name, **k)); i = len(s.j['nodes']) - 1
        if parent is None: s.j['scenes'][0]['nodes'].append(i)
        else: s.j['nodes'][parent].setdefault('children', []).append(i)
        return i
    def anim(s, name, dur, chans, n=None):
        """chans: (node, path, values (n, k)); keys are evenly spaced over dur. Constant tracks collapse to one key."""
        A = dict(name=name, channels=[], samplers=[]); T = {}
        for nd, path, v in chans:
            v = np.asarray(v, float)
            if np.ptp(v, axis=0).max() < 1e-5: v = v[:1]
            n = len(v)
            if n not in T: T[n] = s.acc(np.linspace(0, dur, n).astype('f4') if n > 1 else np.zeros(1, 'f4'), 'SCALAR', mm=True)
            if path == 'rotation': o = s.acc(np.round(np.clip(cont(v), -1, 1) * 32767).astype('i2'), 'VEC4', norm=True)
            elif path == 'weights': o = s.acc(v.astype('f4').ravel(), 'SCALAR')
            else: o = s.acc(v.astype('f4'), 'VEC3')
            A['samplers'].append(dict(input=T[n], output=o, interpolation='LINEAR')); A['channels'].append(dict(sampler=len(A['samplers']) - 1, target=dict(node=nd, path=path)))
        s.j.setdefault('animations', []).append(A)
    def save(s, path, extras=None):
        while len(s.b) % 4: s.b.append(0)
        s.j['buffers'] = [dict(byteLength=len(s.b))]
        if s.ext: s.j['extensionsUsed'] = sorted(s.ext)
        if extras: s.j['asset']['extras'] = extras
        for k in [k for k, v in s.j.items() if v == []]: del s.j[k]
        J = json.dumps(s.j, separators=(',', ':'), ensure_ascii=False).encode(); J += b' ' * (-len(J) % 4); os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(J) + 8 + len(s.b)) + struct.pack('<I4s', len(J), b'JSON') + J + struct.pack('<I4s', len(s.b), b'BIN\0') + s.b)
        return 28 + len(J) + len(s.b)

def split(P, N, UV, C, tri, extra=()):
    """Per-corner data -> unique vertices + indices."""
    K = np.c_[np.round(P * 1e5), np.round(N * 127), np.round(UV * 4096), np.round(C[:, :3] * 1023)].astype(np.int32); v = K.view(np.dtype((np.void, K.dtype.itemsize * K.shape[1]))).ravel(); _, i, inv = np.unique(v, return_index=True, return_inverse=True)
    o = np.argsort(i); r = np.empty(len(o), int); r[o] = np.arange(len(o)); i = i[o]; I = r[inv.ravel()][tri]; I = I[(I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])]
    return i, I
def grab(o, dg=None, mw=True):
    """Evaluated Blender object -> list of primitives (one per material), in glTF axes."""
    import bpy, re
    dg = dg or bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg) if dg != 'raw' else o; me = e.to_mesh() if dg != 'raw' else o.data; me.calc_loop_triangles(); nl, nv, nt = len(me.loops), len(me.vertices), len(me.loop_triangles); g = lambda c, a, n, t='f4': (lambda x: (c.foreach_get(a, x), x)[1])(np.zeros(n, t))
    P = g(me.vertices, 'co', nv * 3).reshape(-1, 3); LV = g(me.loops, 'vertex_index', nl, 'i4'); T = g(me.loop_triangles, 'loops', nt * 3, 'i4').reshape(-1, 3); MI = g(me.loop_triangles, 'material_index', nt, 'i4'); N = g(me.corner_normals, 'vector', nl * 3).reshape(-1, 3); W = np.array(o.matrix_world) if mw else np.eye(4)
    P = P @ W[:3, :3].T + W[:3, 3]; N = N @ np.linalg.inv(W[:3, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); names = [re.sub(r'\.\d{3}$', '', s.material.name)[3:] for s in o.material_slots]; out = []
    uv = g(me.uv_layers[0].data, 'uv', nl * 2).reshape(-1, 2) if me.uv_layers else np.zeros((nl, 2)); uv = np.c_[uv[:, 0], 1 - uv[:, 1]]; c = me.color_attributes.get('Col'); c = g(c.data, 'color', nl * 4).reshape(-1, 4) if c else np.ones((nl, 4))
    for m, n in enumerate(names):
        t = T[MI == m] if len(names) > 1 else T
        if not len(t): continue
        if n == 'outline': u, I = np.unique(LV[t], return_inverse=True); out.append(dict(P=yup(P[u]), I=I.reshape(-1, 3), mat=n, vid=u))
        else: L = t.ravel(); tx = core.MAT[n.split(':')[-1]][0]; i, I = split(P[LV[L]], N[L], uv[L] if tx else uv[L] * 0, c[L], np.arange(len(L)).reshape(-1, 3)); q = L[i]; out.append(dict(P=yup(P[LV[q]]), N=yup(N[q]), UV=uv[q], C=c[q], I=I, mat=n, vid=LV[q]))
    if dg != 'raw': e.to_mesh_clear()
    return out
