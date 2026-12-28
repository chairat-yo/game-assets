"""Stages games: a set function fn(s, t) places kids and props for phase t in [0,1). The same call list is baked to stills, keyframes or JSON."""
import bpy, numpy as np, math, os, json, base64
from mathutils import Matrix
from . import pose, clips, assemble, core
from .geo import R, nz
from .clips import CLIPS, S as sin_, C as cos_, lerp, key, up, blink
def M4(R3, p, sc=1.): m = np.eye(4); m[:3, :3] = np.asarray(R3) * np.asarray(sc, float); m[:3, 3] = p; return m
def rotm(rz=0, R_=None):
    if R_ is None: return R('z', rz)
    if np.ndim(R_) == 2: return R('z', rz) @ np.asarray(R_)
    return R('z', rz) @ R('z', R_[2]) @ R('y', R_[1]) @ R('x', R_[0])
def head_to(p, q): return math.degrees(math.atan2(q[0] - p[0], -(q[1] - p[1])))
def aim(d, up_=(0, 0, 1)):
    from .geo import frame
    return frame(d, up_)
def norm(P):
    """Rewrite a pose with hands/feet in the kid's own space so any two poses can be mixed."""
    S_ = pose.solve(P); Q = dict(P)
    for q, sg in (('L', 1), ('R', -1)):
        _, f, p = pose.grip_frame(S_, q); Q['h' + q] = S_['H']['hand.' + q]; Q['hs' + q] = 'w'; Q['o' + q] = (f, p); Q['os' + q] = 'w'; e = np.array(P.get('e' + q, (.55 * sg, .75, -.45)), float); Q['e' + q] = e if P.get('es' + q, 'c') != 'c' else S_['G']['chest'] @ e; Q['es' + q] = 'w'; Q['k' + q] = (S_['H']['foot.' + q] - pose.E['foot.' + q]) * [sg, 1, 1]; Q['ks' + q] = 'w'; Q.setdefault('n' + q, (.12, -1, .05)); Q.setdefault('g' + q, .18); Q.setdefault('t' + q, Q['g' + q])
    return Q
def blend(A, B, w):
    """Mix two poses (dicts) by weight w of B."""
    if w <= 0: return A
    if w >= 1: return B
    w = w * w * (3 - 2 * w); A, B = norm(A), norm(B); O = {}
    for k in set(A) | set(B):
        if k.startswith(('hs', 'os', 'es', 'ks')): O[k] = 'w'; continue
        a, b = A.get(k), B.get(k)
        if k == 'face': a, b = a or {}, b or {}; O[k] = {n: (1 - w) * a.get(n, 0) + w * b.get(n, 0) for n in set(a) | set(b)}; continue
        if k in ('oL', 'oR'): O[k] = tuple(nz(np.array(x) * (1 - w) + np.array(y) * w + 1e-4) for x, y in zip(a, b)); continue
        z = np.zeros(3) if np.ndim(a if a is not None else b) else 0.; a = z if a is None else np.array(a, float); b = z if b is None else np.array(b, float); O[k] = a * (1 - w) + b * w
    return O
def clip_(n, t, **ov): d = dict(CLIPS[n]['fn'](t % 1)); d.update(ov); return d
def lean_in(P, T):
    """When an arm is too short for the point it must hold, lean and shift the body a little: damped least squares on spine and hips."""
    W = np.array([22., 16., 22., .055, .055, .030]); b_sp, b_hip = np.array(P.get('spine') if P.get('spine') is not None else (0, 0, 0), float), np.array(P.get('hip') if P.get('hip') is not None else (0, 0, 0), float); b_hd = np.array(P.get('head') if P.get('head') is not None else (0, 0, 0), float)
    def mk(x): q = dict(P); d = x * W; q['spine'] = b_sp + d[:3]; q['hip'] = b_hip + d[3:]; q['head'] = b_hd - [d[0] * .8, 0, d[2] * .8]; return q
    def res(x): S_ = pose.solve(mk(x), legs=False); return np.concatenate([pose.grip_frame(S_, sd)[0] - g for sd, g in T.items()])
    x = np.zeros(6); r = res(x)
    if np.abs(r).max() < .006: return P
    J = np.stack([(res(d) - r) / .05 for d in np.eye(6) * .05], 1)
    for _ in range(6):                                                         # Broyden steps reuse the first Jacobian
        d = np.clip(x - np.linalg.solve(J.T @ J + np.eye(6) * 6e-4, J.T @ r + 6e-4 * x), -1.6, 1.6) - x; n = d @ d
        if n < 1e-6: break
        x = x + d; q = res(x); J = J + np.outer(q - r - J @ d, d) / n; r = q
    return mk(x)
class KidRef:
    def __init__(k, name, M, S, sc): k.name, k.M, k.S, k.sc = name, M, S, sc
    def w(k, p): return (k.M @ np.r_[np.asarray(p, float), 1])[:3]
    def fist(k, s='R'): c, f, p = pose.grip_frame(k.S, s); r = k.M[:3, :3] / k.sc; z = np.cross(f, p) * (1 if s == 'R' else -1); return k.w(c), np.stack([r @ f, r @ np.cross(z, f), r @ z], 1)
    def bone(k, b): return k.w(k.S['H'][b]), k.M[:3, :3] / k.sc @ k.S['G'][b]
    def sole(k, s): return k.w(k.S['H']['foot.' + s] - k.S['G']['foot.' + s] @ np.array([0, 0, .052]))
class Set:
    def __init__(s, fit=None, dress=(), avoid=()): s.avoid = avoid; s.items = []; s.fit = fit or (0, 0, 1, 1); s.dress = dress; s.noise = []
    def p(s, id, pos=(0, 0, 0), rz=0, sc=1., R=None):
        if id.startswith('base_'):
            fx = s.fit; m = M4(rotm(0), (fx[0], fx[1], 0), (fx[2], fx[3], 1)); s.items.append(('p', id, m))
            for i, x, y, r, k in s.dress: s.p(i, (x, y, 0), r, k)
            s.nb = len(s.items); return m
        pos = np.r_[np.asarray(pos, float), 0, 0][:3] if len(pos) == 2 else np.asarray(pos, float); m = M4(rotm(rz, R), pos, sc); s.items.append(('p', id, m)); return m
    def seg(s, id, a, b, w=1., L=1.): a, b = np.array(a, float), np.array(b, float); d = np.linalg.norm(b - a); s.items.append(('p', id, M4(aim(b - a), a, [w, w, d / L])))
    def k(s, name, clip, t, pos=(0, 0), h=0, sc=1., reach=None, look=None, lk=.7, mat=None, **ov):
        P = CLIPS[clip]['fn'](t % 1) if isinstance(clip, str) else dict(clip); P.update(ov); pos = np.r_[np.asarray(pos, float), 0][:3]; Rz = R('z', h); M = M4(Rz, pos, sc); loc = lambda w: Rz.T @ (np.asarray(w, float) - pos) / sc
        if look is not None:
            acc = np.zeros(3)
            for b in ('hipr', 'spine', 'chest', 'neck'): acc = acc + np.array(P[b] if P.get(b) is not None else (0, 0, 0), float)
            hd = np.array([0, 0, .80]) + np.array(P.get('hip', (0, 0, 0))) + [0, -math.sin(math.radians(acc[0])) * .3, 0]; d = loc(look) - hd; yw = math.degrees(math.atan2(d[0], -d[1])); pt = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]) + 1e-6)); P['head'] = (np.clip(pt * lk - acc[0], -34, 30), (P['head'] if P.get('head') is not None else (0, 0, 0))[1], np.clip((yw - acc[2]) * lk, -58, 58))
        goal = {}
        if reach:
            for sd, w in reach.items():                                        # put the closed fist centre on a world point
                g = loc(w); goal[sd] = g; q = 1 if sd == 'L' else -1; o = P.get('o' + sd)
                if o is not None: f = nz(np.array(o[0], float)); p = np.array(o[1], float); p = nz(p - (p @ f) * f); g = g - f * .036 - p * .012
                else: sh = np.array([.08 * q, 0, .60]) + np.array(P.get('hip', (0, 0, 0))); g = g - nz(g - sh) * .036
                P['h' + sd] = g; P['hs' + sd] = 'w'
        P = lean_in(P, goal) if goal else P; S_ = pose.solve(P); M = M if mat is None else mat; s.items.append(('k', name, M, S_)); return KidRef(name, M, S_, sc)
    def hold(s, K, side, id, R=None, off=(0, 0, 0), sc=1.): c, F = K.fist(side); r = F @ rotm(0, R); s.items.append(('p', id, M4(r, c + r @ np.array(off, float), sc)))
    def wear(s, K, id, bone='head'): G, H = K.S['G'][bone], K.S['H'][bone]; m = M4(G, H - G @ pose.E[bone] + (G @ np.array([0, 0, 0]))); s.items.append(('p', id, K.M @ m))
    def deco(s, rx, ry, n=16, seed=1, inner=.80, ids=('grass_tuft_a', 'grass_tuft_b', 'grass_tuft_a', 'flowers_white', 'pebbles', 'grass_tuft_b', 'flowers_pink', 'grass_tuft_a', 'flowers_marigold'), skip=()):
        q = np.random.default_rng(seed); f = s.fit; n = max(8, int(n * (f[2] + f[3]) / 2)); skip = [(x, y, .30) for _, x, y, _, _ in s.dress] + list(s.avoid)
        for k in range(n):
            a = (k + .6 * q.random()) / n * 2 * np.pi; r = inner + (.91 - inner) * q.random(); x, y = f[0] + r * rx * f[2] * math.cos(a), f[1] + r * ry * f[3] * math.sin(a); i = ids[int(q.integers(len(ids)))]; low = math.sin(a) < -.15
            if low and 'flowers' in i: i = 'grass_tuft_c' if q.random() < .6 else 'flowers_white'                 # nothing tall in front of the players' feet
            if any(math.hypot(x - u, y - v) < w for u, v, w in skip): continue
            s.p(i, (x, y, 0), rz=q.random() * 360, sc=(.70 + .35 * q.random()) * (.72 if low else 1))
        s.nb = len(s.items)
def ring(n, r, a0=0., ry=None): return [(r * math.cos(a0 + 2 * math.pi * k / n), (ry or r) * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]
_T = {}
def track(u, rx, ry, cw=False):
    """Point + heading at arclength fraction u of an ellipse."""
    if (rx, ry) not in _T: a = np.linspace(0, 2 * np.pi, 721); X = np.c_[rx * np.cos(a), ry * np.sin(a)]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; _T[(rx, ry)] = (a, L)
    a, L = _T[(rx, ry)]; u = (-u if cw else u) % 1; th = np.interp(u * L[-1], L, a); q = -1 if cw else 1; d = q * np.array([-rx * math.sin(th), ry * math.cos(th)]); return np.array([rx * math.cos(th), ry * math.sin(th)]), math.degrees(math.atan2(d[0], -d[1])), L[-1]
def arc(a, b, u, h): a, b = np.array(a, float), np.array(b, float); return a * (1 - u) + b * u + np.array([0, 0, 4 * h * u * (1 - u)])
# Blender side ------------------------------------------------------------------------------------------------------------------------------
_lib = {}
def inst(id, coll=None):
    if id not in _lib or _lib[id][0].name not in bpy.data.objects:
        p = os.path.join(core.ROOT, 'build', 'lib', id + '.blend')
        if os.path.exists(p):
            with bpy.data.libraries.load(p) as (a, b): b.objects = list(a.objects)
            L = [o for o in b.objects if o is not None]; root = next(o for o in L if o.parent is None)
        else: g = assemble.make(id); root = g[0]; L = [root, *root.children_recursive]; [c.objects.unlink(o) for o in L for c in list(o.users_collection)]
        core.canon(L)
        for o in L: o.use_fake_user = True
        _lib[id] = (root, L)
    root, L = _lib[id]; mp = {}; coll = coll or bpy.context.scene.collection
    for o in L: n = o.copy(); mp[o] = n; coll.objects.link(n)
    for o, n in mp.items():
        if o.parent in mp: n.parent = mp[o.parent]; n.matrix_parent_inverse = o.matrix_parent_inverse
        if 'outline' in o.name or 'leaves' in o.name or id == 'string' or id.startswith(('hill', 'cloud')): n.visible_shadow = False
    r = mp[root]; r.rotation_mode = 'QUATERNION'; return r
def put(o, m, frame=None):
    M = Matrix(m.tolist()); l, q, sc = M.decompose()
    if frame is not None and o.rotation_quaternion.dot(q) < 0: q.negate()
    o.location, o.rotation_quaternion, o.scale = l, q, sc
    if frame is not None:
        for a in ('location', 'rotation_quaternion', 'scale'): o.keyframe_insert(a, frame=frame)
class Actor:
    """Blender objects for one evaluated item list; call .pose(items) for each new phase."""
    def __init__(s, items, coll=None, offset=None): s.coll = coll; s.obs = [assemble.kid(i[1], coll) if i[0] == 'k' else inst(i[1], coll) for i in items]; s.off = np.eye(4) if offset is None else offset
    def pose(s, items, frame=None):
        for o, i in zip(s.obs, items):
            m = s.off @ i[2]
            if i[0] == 'k':
                o.rig.rotation_mode = 'QUATERNION'; put(o.rig, m, frame); pose.apply(o.rig, i[3], frame, o.face)
            else: put(o, m, frame)
BASE = {'base_dirt_s': (1.25, 1.05), 'base_dirt_m': (1.85, 1.45), 'base_dirt_l': (2.6, 1.95), 'base_grass_s': (1.25, 1.05), 'base_grass_m': (1.85, 1.45), 'base_grass_l': (2.6, 1.95), 'base_path_l': (2.6, 1.75), 'base_sand_m': (1.95, 1.5), 'base_deck': (1.35, 1.05)}
TALL = [('small_tree', .95, .30), ('banana_clump', .60, .42), ('coconut_palm', .46, .30), ('areca_palm', .44, .30), ('frangipani', .66, .34), ('mango_tree', .46, .32), ('sugar_palm', .36, .30), ('sugar_cane', .62, .42), ('bamboo_clump', .40, .42)]
LOW = [('bush', .50, .46), ('hibiscus_bush', .58, .42), ('croton', .80, .32), ('water_jar', .66, .34), ('haystack', .40, .52), ('taro', .55, .34), ('clay_pot_stand', .72, .36), ('rock_a', .36, .38), ('chicken_coop', .85, .36), ('scarecrow', .62, .34), ('rice_mortar', .80, .34), ('ixora_hedge', .40, .46), ('sack', .95, .28), ('tung', .46, .26), ('bamboo_fence', .44, .46), ('ngob_hat', .95, .26), ('fish_trap', .95, .30), ('basket', 1., .26)]
DECK = [('water_jar', .55, .28), ('croton', .50, .26), ('basket', .70, .2), ('lantern_pole', .62, .2), ('croton', .55, .24), ('klong_yao', .60, .2), ('paper_umbrella', .52, .34), ('small_chair', .80, .24), ('toy_kitchen', .80, .26), ('fish_trap', .72, .28), ('ngob_hat', .85, .24)]
_fit = {}
WFIT = {'rua_yao': (0, 0, .88, .70), 'muay_thale': (0, 0, .76, .74), 'ruea_kap_kluai': (0, 0, .66, 1.), 'ai_khe': (0, 0, .74, 1.)}
def fit(g):
    """Size the base to what the loop really uses, and find free spots on the back rim for scenery."""
    id = g['id']
    if id in _fit: return _fit[id]
    from .assemble import info
    P = []; Q = []; b = None
    for t in np.arange(8) / 8:
        s = Set(); g['fn'](s, t)
        for n, i in enumerate(s.items):
            if n < getattr(s, 'nb', 1): b = i[1] if i[1].startswith('base_') else b; continue
            x = i[2][:3, 3]
            if i[0] == 'k': P.append((*x[:2], .27)); Q.append((*x[:2], .20)); P += [(*(i[2] @ np.r_[i[3]['H'][b], 1])[:2], .13) for b in ('foot.L', 'foot.R', 'head')]
            elif i[1] not in ('string', 'tug_line', 'mat') and not i[1].startswith(('kite', 'note', 'foam', 'dust', 'smoke')):
                HU = ('swing_frame', 'greasy_pole', 'takraw_ring_high', 'areca_palm', 'small_tree', 'banana_clump', 'coconut_palm', 'nipa_ring', 'rope_arc'); r = {'market_stall': .85, 'ti_court': 0, 'toey_court': 0}.get(i[1], .16); P.append((*x[:2], r)); Q.append((*x[:2], r)); b_ = bounds().get(i[1])
                if b_ and i[1] not in HU and x[2] < .4 and 'court' not in i[1]:
                    B_ = [(i[2] @ [b_[0] + (b_[3] - b_[0]) * u, b_[1] + (b_[4] - b_[1]) * v, 0, 1])[:2] for u in (0, .25, .5, .75, 1) for v in (0, .5, 1)]; Q += [(*z, .10) for z in B_]; P += [(*z, .03) for z in B_] if i[1] != 'creek' else []
            if i[1] in ('ring_s', 'ring_m', 'ring_l'): sc = np.linalg.norm(i[2][:3, 0]) * {'s': .47, 'm': .82, 'l': 1.27}[i[1][-1]]; A_ = [(x[0] + sc * math.cos(a), x[1] + sc * math.sin(a), .04) for a in np.arange(24) * .2618]; P += A_; Q += A_
            if i[1] == 'nipa_ring': P += [(1.62 * math.cos(a), 1.62 * math.sin(a), .04) for a in np.arange(12) * .5236]
            if i[1] == 'mat': P += [((i[2] @ [u * .84, v * .54, 0, 1])[0], (i[2] @ [u * .84, v * .54, 0, 1])[1], .02) for u in (1, -1) for v in (1, -1)]
            if i[1] in ('toey_court', 'ti_court'): sc = np.linalg.norm(i[2][:3, 0]); P += [(u * sc * 1.55, v * sc * 1.05, .1) for u in (1, -1) for v in (1, -1)]
    if b not in BASE: _fit[id] = (WFIT.get(id, (0, 0, 1, 1)), (), ()); return _fit[id]
    for t in (np.arange(24) * .618034 + .05) % 1:                                # extra uneven moments, so nobody runs through the scenery between the first eight
        s = Set(); g['fn'](s, t); Q += [(*(i[2] @ np.r_[i[3]['H'][b_], 1])[:2], .22 if b_ == 'head' else .15) for i in s.items if i[0] == 'k' for b_ in ('foot.L', 'foot.R', 'head')]
    P, Q = np.array(P), np.array(Q); rx, ry = BASE[b]; deck = b == 'base_deck'; lo, hi = (P[:, :2] - P[:, 2:]).min(0), (P[:, :2] + P[:, 2:]).max(0); c = (lo + hi) / 2; w = np.maximum((hi - lo) / 2, .3)
    if deck: kx, ky = max((w[0] + .12) / rx, .52), max((w[1] + .12) / ry, .58); c[1] += .06
    else:
        q = np.clip((w[0] / w[1]) / (rx / ry), .85, 1.18); ax, ay = rx * math.sqrt(q), ry / math.sqrt(q); d = (P[:, :2] - c); L = np.linalg.norm(d, axis=1) + 1e-9; k = (np.linalg.norm((d + d / L[:, None] * P[:, 2:]) / [ax, ay], axis=1)).max() / .86; k = max(k, .62 if 's' == b[-1] else .5); kx, ky = ax * k / rx, ay * k / ry
    TK = min(1., .50 + .32 * rx * kx); rng = np.random.default_rng(sum(map(ord, id))); used = {i[1] for i in s.items} | set(g.get('no', ())); T = [x for x in TALL if x[0] not in used]; L_ = [x for x in LOW if x[0] not in used]; D = []; free = lambda x, y: (np.hypot(Q[:, 0] - x, Q[:, 1] - y) - Q[:, 2]).min(); big = any(i in used for i in ('small_tree', 'banana_clump', 'areca_palm', 'swing_frame', 'market_stall', 'haystack', 'greasy_pole', 'pot_line_bare', 'takraw_ring_high'))
    if deck:
        for sx, ids in ((-1, DECK[:3] + DECK[7:]), (1, DECK[2:])):
            i, k, r = ids[int(rng.integers(len(ids)))]; x, y = c[0] + sx * (rx * kx - r - .05), c[1] + ry * ky - r - .05
            if free(x, y) > r * .75 and i not in used: D.append((i, x, y, float(rng.uniform(-30, 30)), k)); used.add(i)
    else:
        c[1] += .10; ky *= 1.04; A = np.radians(np.arange(22, 160, 8))
        for rr in (.84, .89):                                                    # second try: a little more lawn round the back when the play fills the whole island
            if rr > .85: c[1] += .13; kx *= 1.07; ky *= 1.12; D = []
            pts = [(c[0] + rr * rx * kx * math.cos(a), c[1] + rr * ry * ky * math.sin(a), a) for a in A]; F = np.array([free(x, y) for x, y, _ in pts]); n = 0
            for want in ([L_, L_] if big else [T, L_, L_]):
                w_ = [x for x in want if x[0] not in [d[0] for d in D]]; i, k, r = w_[int(rng.integers(len(w_)))]; ok = [j for j in range(len(pts)) if F[j] > r and all(math.hypot(pts[j][0] - x, pts[j][1] - y) > .75 for _, x, y, _, _ in D)]
                if not ok: continue
                j = max(ok, key=lambda j: min(F[j], .9) + (.35 * abs(math.cos(pts[j][2])) if want is T else 0) + .15 * rng.random()); D.append((i, pts[j][0], pts[j][1], float(rng.uniform(-35, 35)), k * (TK if want is T else .5 + .5 * TK))); T = [x for x in T if x[0] != i]; L_ = [x for x in L_ if x[0] != i]
            if len(D) > 1: break
    _fit[id] = ((float(c[0]), float(c[1]), float(kx), float(ky)), D, [(x, y, r + .06) for x, y, r in Q]); return _fit[id]
def evaluate(g, t):
    s = Set(*fit(g)); g['fn'](s, t); return s.items
def frame_cam(cloud, d=(.22, -1., .42), lens=62, asp=1.25, pad=1.08):
    """Fit a perspective camera to a point cloud. -> loc, at"""
    d = np.array(d, float); d /= np.linalg.norm(d); x = np.cross([0, 0, 1], d); x /= np.linalg.norm(x); y = np.cross(d, x); hx = 18 / lens; hy = hx / asp; at = cloud.mean(0); D = 8.
    for _ in range(14):
        q = cloud - at; z = D - q @ d; u, v = q @ x / z / hx, q @ y / z / hy; at = at + x * (u.max() + u.min()) / 2 * hx * D * .9 + y * (v.max() + v.min()) / 2 * hy * D * .9; m = max(np.ptp(u), np.ptp(v)) / 2 * pad; D *= 1 + (m - 1) * .85
    return tuple(at + d * D), tuple(at)
_bd = None
def bounds():
    global _bd
    if _bd is None: _bd = json.load(open(os.path.join(core.ROOT, 'build', 'bounds.json')))
    return _bd
def cloud(items, skip=('string', 'foam_ring')):
    global _bd
    if _bd is None: _bd = json.load(open(os.path.join(core.ROOT, 'build', 'bounds.json')))
    P = []
    for i in items:
        if i[0] == 'k': P += [(i[2] @ np.r_[p, 1])[:3] for p in ([i[3]['H']['head'] + i[3]['G']['head'] @ np.array(o) for o in ((0, 0, .36), (.2, 0, .15), (-.2, 0, .15))] + [i[3]['H'][b] for b in ('foot.L', 'foot.R', 'hand.L', 'hand.R')])]; continue
        if i[1] in skip or i[1] not in _bd: continue
        b = np.array(_bd[i[1]][:6]).reshape(2, 3)
        if i[1].startswith('base_') and 'deck' not in i[1]: a = np.linspace(0, 6.283, 24); h = b.mean(0); r = (b[1] - b[0]) / 2; C_ = np.concatenate([np.c_[h[0] + r[0] * np.cos(a), h[1] + r[1] * np.sin(a), 0 * a + z] for z in (b[0, 2], b[1, 2])])
        else: C_ = np.array([(b[x, 0], b[y, 1], b[z, 2]) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        P += list((C_ @ i[2][:3, :3].T) + i[2][:3, 3])
    return np.array(P)

def best_t(g, n=16):
    """Phase whose still shows the most faces with the least overlap (or the phase the game asks for)."""
    if g.get('still') is not None: return g['still']
    best = (-1e9, 0); d = np.array([.22, -1.]); d /= np.linalg.norm(d); sd = np.array([1., .22]) / np.linalg.norm([1., .22])
    for t in (np.arange(n) + .3) / n:
        F = []; X = []
        for i in evaluate(g, t):
            if i[0] == 'k': f = i[2][:3, :3] @ i[3]['G']['head'] @ np.array([0, -1., 0]); f /= np.linalg.norm(f); F.append(min(f[0] * d[0] + f[1] * d[1], .75)); p = (i[2] @ np.r_[i[3]['H']['head'] + [0, 0, .15], 1])[:3]; X.append((p[:2] @ sd, p[2] * .92 + p[:2] @ d * -.4))
        X = np.array(X); o = sum(max(0, .50 - math.hypot(*(X[a] - X[b]))) for a in range(len(X)) for b in range(a)); q = sum(F) - 5 * o; best = max(best, (q + .4 * (g['id'] == ''), t))
    return best[1]
