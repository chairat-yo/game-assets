"""Pose solver for the kid rig. Rotations are given as (pitch, roll, yaw) degrees in body axes: +pitch leans forward, +roll leans to the
   character's left, +yaw turns to the left. Hands and feet are IK targets in the kid's own space (faces -Y, left is +X, 1 unit = 1 m)."""
import numpy as np, math
from .geo import R, nz
from .kid import J, _L
NM = list(J); E = {k: J[k][0] for k in J}; T = {k: J[k][1] for k in J}; dA = nz(T['arm.L'] - E['arm.L']); I3 = np.eye(3)
UA, FA = np.linalg.norm(T['arm.L'] - E['arm.L']), np.linalg.norm(T['fore.L'] - E['fore.L']); TH, SH_ = np.linalg.norm(T['thigh.L'] - E['thigh.L']), np.linalg.norm(T['shin.L'] - E['shin.L'])
def rot(e): return I3 if e is None else R('z', e[2]) @ R('y', e[1]) @ R('x', e[0])
def fr(d, n): d = nz(np.array(d, float)); n = np.array(n, float); n = n - (n @ d) * d; n = nz(n) if np.linalg.norm(n) > 1e-6 else nz(np.cross(d, [.3, .5, .8])); return np.stack([d, n, np.cross(d, n)], 1)
def two(a, tgt, l1, l2, pole):
    v = tgt - a; L = np.linalg.norm(v); m = (l1 + l2) * .9985; L2 = np.clip(L, abs(l1 - l2) * 1.05 + .02, m); d = nz(v) if L > 1e-6 else np.array([0, 0, -1.]); c = np.clip((l1 * l1 + L2 * L2 - l2 * l2) / (2 * l1 * L2), -1, 1); p = pole - (pole @ d) * d; p = nz(p) if np.linalg.norm(p) > 1e-4 else nz(np.cross(d, [.2, .9, .1])); k = a + (d * c + p * math.sqrt(1 - c * c)) * l1; return k, a + d * L2, d, p
PALM0 = {s: -nz(np.cross(dA * [q, 1, 1], [0, q, 0])) for s, q in (('L', 1), ('R', -1))}          # rest palm normal, towards the body
def solve(P, legs=True):
    """P: hip=(dx,dy,dz) hipr spine chest neck head clavL/R; hL/hR wrist target (+ hsL='w'|'c' space), eL elbow pole, oL=(finger dir, palm dir), gL grip 0..1, tL thumb;
       arm: stretch factor of both arms (1 = normal; the hands keep their size);
       kL/kR ankle offset from rest, kLr foot (pitch,roll,yaw), nL knee pole, toeL; hair=(pitch,roll,yaw)."""
    G, H = {'root': I3}, {'root': np.zeros(3)}; g = lambda k, d=None: P.get(k, d)
    def put(b, L=None, G_=None, off=None): p = J[b][2]; G[b] = G_ if G_ is not None else G[p] @ (I3 if L is None else L); H[b] = H[p] + G[p] @ (E[b] - E[p]) + (0 if off is None else np.array(off, float))
    put('hips', rot(g('hipr')), off=g('hip')); put('spine', rot(g('spine'))); put('chest', rot(g('chest'))); put('neck', rot(g('neck'))); put('head', rot(g('head'))); put('hair', rot(g('hair')))
    for s, q in (('L', 1), ('R', -1)):
        b = lambda n: n + '.' + s; mx = np.array([q, 1, 1.]); h = g('h' + s); c = g('clav' + s)
        if c is None and h is not None: c = (0, 0, 0)
        cl = rot((c[0], -q * c[1], q * c[2])) if c is not None else I3; put(b('clav'), cl); put(b('arm')); a = H[b('arm')]; d0 = dA * mx
        if h is None: h = np.array([.150, -.010, .425]) * mx; sp = 'c'
        else: sp = g('hs' + s, 'w'); h = np.array(h, float)
        C = G['chest'] if sp == 'c' else G['head'] if sp == 'h' else None
        if C is not None: pv = 'chest' if sp == 'c' else 'head'; h = H[pv] + C @ (h - E[pv])
        e = np.array(g('e' + s, (.55 * q, .75, -.45)), float); e = G['chest'] @ e if g('es' + s, 'c') == 'c' else e; am = g('arm', 1.); k, w, d, p = two(a, h, UA * am, FA * am, e); n = np.cross(nz(k - a), nz(w - k)); n = n if np.linalg.norm(n) > 1e-3 else np.cross(d, p) * -1
        n0 = np.array([1., 0, 0]) if False else nz(np.cross(d0, [0, -1., 0]) * 1.); n1 = nz(np.cross(d, -p)); F0 = lambda dr: fr(dr, n0); G[b('arm')] = fr(k - a, n1) @ F0(d0).T; H[b('arm')] = a; far = lambda x, y: G[b(x)] @ (E[b(y)] - E[b(x)]) * (am - 1); put(b('fore'), G_=fr(w - k, n1) @ F0(nz(T[b('fore')] - E[b('fore')])).T, off=far('arm', 'fore'))
        o = g('o' + s); f0 = d0; p0 = PALM0[s]
        if o is None: put(b('hand'), off=far('fore', 'hand'))
        else: f = nz(np.array(o[0], float)); pm = np.array(o[1], float); Q = G['chest'] if g('os' + s, 'w') == 'c' else I3; put(b('hand'), G_=fr(Q @ f, Q @ pm) @ fr(f0, p0).T, off=far('fore', 'hand'))
        gr = g('g' + s, .18); ax = np.cross(f0, p0); put(b('fing'), R(ax, 88 * gr)); put(b('tip'), R(ax, 95 * gr)); th = g('t' + s, gr); put(b('thumb'), R(ax, 40 * th) @ R(f0, -30 * th * q))
        if not legs: continue
        # leg
        put(b('thigh')); a = H[b('thigh')]; kt = np.array(g('k' + s, (0, 0, 0)), float); fr_ = g('k' + s + 'r', (0, 0, 0)); Fg = rot((fr_[0], q * fr_[1], q * fr_[2])); tgt = E[b('foot')] + kt * mx
        if g('ks' + s) == 'hip': tgt = H['hips'] + G['hips'] @ (tgt - E['hips'])
        e = np.array(g('n' + s, (.12, -1, .05)), float) * mx; k, w, d, p = two(a, tgt, TH, SH_, e); n1 = nz(np.cross(d, p)); n0 = nz(np.cross([0, 0, -1.], [0, -1., 0])); G[b('thigh')] = fr(k - a, n1) @ fr(T[b('thigh')] - E[b('thigh')], n0).T; put(b('shin'), G_=fr(w - k, n1) @ fr(T[b('shin')] - E[b('shin')], n0).T)
        put(b('foot'), G_=(G['hips'] if g('ks' + s) == 'hip' else I3) @ Fg); put(b('toe'), R('x', -g('toe' + s, 0)))
    if not legs: return dict(G=G, H=H)
    L = {b: (G[J[b][2]].T @ G[b] if J[b][2] else I3) for b in G}; return dict(G=G, H=H, L=L, hip=np.array(g('hip', (0, 0, 0)), float), face=g('face', {}), arm=float(g('arm', 1.)))
def grip_frame(S, s='R'):
    """World position of the closed fist centre + finger/palm axes (for attaching props)."""
    b = 'hand.' + s; q = 1 if s == 'L' else -1; G = S['G'][b]; f = G @ (dA * [q, 1, 1]); p = G @ PALM0[s]; return S['H'][b] + f * .036 + p * .012, f, p
def rest_hand(s='R'): q = 1 if s == 'L' else -1; f = dA * [q, 1, 1]; return E['hand.' + s] + f * .036 + PALM0[s] * .012, f, PALM0[s]
# Blender side --------------------------------------------------------------------------------------------------------------------
_B = None
def basis(rig):
    global _B
    if _B is None: _B = {b.name: np.array(b.matrix_local.to_3x3()) for b in rig.data.bones}
    return _B
def apply(rig, S, frame=None, face=None):
    from mathutils import Matrix
    B = basis(rig)
    for b in NM:
        if b == 'root': continue
        pb = rig.pose.bones[b]; q = Matrix((B[b].T @ S['L'][b] @ B[b]).tolist()).to_quaternion()
        if frame is not None and pb.rotation_quaternion.dot(q) < 0: q.negate()
        pb.rotation_quaternion = q
        if b[:4] in ('arm.', 'hand'): am = S.get('arm', 1.); pb.scale = (am,) * 3 if b[0] == 'a' else (1 / am,) * 3
        if b == 'hips': pb.location = (B[b].T @ S['hip']).tolist()
        if frame is not None:
            pb.keyframe_insert('rotation_quaternion', frame=frame, group=b)
            if b == 'hips': pb.keyframe_insert('location', frame=frame, group=b)
    if face is not None and face.data.shape_keys:
        for k in face.data.shape_keys.key_blocks[1:]:
            k.value = S['face'].get(k.name, 0.)
            if frame is not None: k.keyframe_insert('value', frame=frame)
