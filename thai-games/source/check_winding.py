"""python check_winding.py [glob] -> finds inside-out parts in the exported GLBs: every closed island must have positive volume (outline hulls negative)"""
import sys, glob, os, json, struct, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; K = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); B = b[28 + n:]
    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(T[a['componentType']]); k = K[a['type']]; s = v.get('byteStride', t.itemsize * k); o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.ndarray((a['count'], k), t, B, o, (s, t.itemsize)).astype(np.float64 if t.kind == 'f' or a['type'] != 'SCALAR' else np.int64)
    return J, acc
def islands(E, n):                                                            # label = smallest vertex id reachable (min hooking + pointer jumping)
    L = np.arange(n)
    while True:
        a, b = L[E[:, 0]], L[E[:, 1]]; lo, hi = np.minimum(a, b), np.maximum(a, b); k = lo != hi
        if not k.any(): return np.unique(L, return_inverse=True)[1].ravel()
        np.minimum.at(L, hi[k], lo[k])
        while True:
            M = L[L]
            if (M == L).all(): break
            L = M
bad = tot = 0
for f in sorted(glob.glob(os.path.join(R, 'glb', sys.argv[1] if len(sys.argv) > 1 else '**/*.glb'), recursive=True)):
    J, acc = load(f); out = []
    for m in J['meshes']:
        for p in m['primitives']:
            name = J['materials'][p['material']]['name'] if 'material' in p else '?'; P = acc(p['attributes']['POSITION']); I = acc(p['indices']).astype(int).reshape(-1, 3); line = 'outline' in name
            e = np.ptp(P, axis=0).max() or 1; _, w = np.unique(np.round(P / e * 2e5).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); F = w[I]; F_ = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); I, F = I[F_], F[F_]
            if not len(F): continue
            E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); L = islands(E, w.max() + 1); n = L.max() + 1; q = L[F[:, 0]]
            a, b, c = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]; cr = np.cross(b - a, c - a); ar = np.bincount(q, np.linalg.norm(cr, axis=1) / 2, n); o = np.stack([np.bincount(q, a[:, k], n) / np.maximum(np.bincount(q, minlength=n), 1) for k in range(3)], 1); vol = np.bincount(q, np.einsum('ij,ij->i', a - o[q], cr) / 6, n)
            s = np.sort(E, 1); u, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True); opened = np.bincount(np.repeat(q[None], 3, 0).ravel(), cnt[inv.ravel()] == 1, n)
            nf = np.bincount(q, minlength=n); flip = (vol < 0) if not line else (vol > 0); k = flip & (opened == 0) & (nf >= 4) & (np.abs(vol) > 1e-5 * ar ** 1.5); tot += n
            D = E[:, 0] * (w.max() + 1) + E[:, 1]; ud, ci = np.unique(D, return_counts=True); dup = np.isin(D, ud[ci > 1]) & (cnt[inv.ravel()] == 2); inc = np.bincount(np.tile(q, 3), dup, n) > 0      # two neighbours running the same way along their shared edge
            if inc.any(): out.append(f'{name}: {inc.sum()} islands with mixed winding, {dup.sum() // 2} edges')
            up = np.bincount(q, cr[:, 1] / 2, n); k2 = (opened > 0) & (nf >= 12) & (ar > .02 * ar.sum()) & ((vol / np.maximum(ar, 1e-12) ** 1.5 * (-1 if line else 1) < -2e-3) | ((np.abs(up) > .8 * ar) & (up * (-1 if line else 1) < 0)))   # open shells: judged by bulge, or by a flat sheet looking down
            if k2.any(): out.append(f'{name}: {k2.sum()} open shells look inward or down, {100 * ar[k2].sum() / ar.sum():.0f}% area')
            if k.any(): out.append(f'{name}: {k.sum()}/{(nf > 0).sum()} islands, {100 * ar[k].sum() / ar.sum():.0f}% area')
    if out: bad += 1; print(os.path.relpath(f, R), '|', '; '.join(out))
print('files with inverted parts:', bad, 'islands checked:', tot)
