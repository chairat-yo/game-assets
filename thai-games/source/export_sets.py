"""run.py export_sets.py k/n [ids] -> sets/<id>.json + .bin (layouts and baked motion that reference the shared GLB files)"""
import sys, os, json, time, numpy as np
from tg import core, stage as st, games, games2, pose, glb
from tg.glb import yup, rot_yup, quat, cont
KEYS = ['blink', 'happy', 'wide', 'squint', 'mouth_open', 'mouth_o', 'grit', 'sad']; BN = [b for b in pose.NM if b != 'root']
def trs(Ms):
    """(n,4,4) Blender matrices -> positions, quaternions, scales in glTF axes."""
    Ms = np.asarray(Ms); A = Ms[:, :3, :3]; s = np.linalg.norm(A, axis=1); return Ms[:, :3, 3] @ glb.C3.T, cont(quat(np.array([rot_yup(a / k) for a, k in zip(A, s)]))), s[:, [0, 2, 1]]
def bake(g, fps=20):
    n = max(16, round(g['sec'] * fps)); F = [st.evaluate(g, j / n) for j in range(n)]; assert len({len(f) for f in F}) == 1; return n, F
def kid(F, a): L = np.array([[rot_yup(f[a][3]['L'][b]) for b in BN] for f in F]); q = np.stack([cont(quat(L[:, i])) for i in range(len(BN))], 1); return np.array([yup(f[a][3]['hip']) for f in F]), q, np.array([[(f[a][3].get('face') or {}).get(k, 0) for k in KEYS] for f in F])
if __name__ == '__main__' or __name__ != 'export_sets':
    k, m = map(int, sys.argv[1].split('/')); ids = sys.argv[2].split(',') if len(sys.argv) > 2 else list(games.G)[k::m]; T0 = time.time(); out = os.path.join(core.ROOT, 'sets'); os.makedirs(out, exist_ok=True)
    for gid in ids:
        g = games.G[gid]; n, F = bake(g); buf = bytearray(); I = []
        def put(a):
            while len(buf) % 4: buf.append(0)
            o = len(buf); buf.extend(np.ascontiguousarray(a).tobytes()); return o
        for a, it in enumerate(F[0]):
            M = np.array([f[a][2] for f in F]); p, q, s = trs(M); r = lambda x: [round(float(v), 5) for v in x]; e = dict(k=it[1]) if it[0] == 'k' else dict(p=it[1])
            if np.ptp(M, axis=0).max() < 1e-5: e['m'] = [*r(p[0]), *r(q[0]), *r(s[0])]
            else: e['a'] = put(np.c_[p, q, s].astype('f4'))
            if it[0] == 'k' and it[3].get('arm', 1) != 1: e['arm'] = it[3]['arm']
            if it[0] == 'k': h, L, f_ = kid(F, a); e['hip'] = put(h.astype('f4')); e['rot'] = put(np.round(np.clip(L, -1, 1) * 32767).astype('i2')); e['face'] = put(np.round(np.clip(f_, 0, 1) * 255).astype('u1'))
            I.append(e)
        tb = st.best_t(g); loc, at = st.frame_cam(np.concatenate([st.cloud(st.evaluate(g, x)) for x in (tb, .4, .7)])); d = dict(id=gid, th=g['th'], en=g['en'], how=g['how'], cat=g['cat'], region=g['region'], sec=g['sec'], frames=n, t=round(tb, 3), cam=dict(loc=[round(float(x), 3) for x in yup(loc)], at=[round(float(x), 3) for x in yup(at)], fov=round(2 * np.degrees(np.arctan(18 / 62 / 1.25)), 2)), bones=BN, items=I)
        json.dump(d, open(f'{out}/{gid}.json', 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':')); open(f'{out}/{gid}.bin', 'wb').write(buf)
    print(len(ids), 'sets', f'{time.time() - T0:.1f}s')
