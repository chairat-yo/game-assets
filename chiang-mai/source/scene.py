"""whole places built from the kit. blender.sh scene.py <N|H|S> <scene> out.png [w=1920 h=1080 spp=48 cam=x,y,z to=x,y,z lens= t=0..1 frames=]"""
import sys, os, math, json, time, numpy as np, bpy
from cm import stage as Q, out as O, assets as A, geo as G
from cm.a_ground import per, face_up
from cm.geo import *
ARG = sys.argv[sys.argv.index('--') + 1:]; HERE = os.path.dirname(os.path.abspath(__file__))
from cm import geo as G_
def blendmat(st, a, b):
    """ground of two materials; the point attribute Blend is the share of the second one"""
    k = f'MI_CM_{st}_{a}_{b}'; m = bpy.data.materials.get(k)
    if m: return m
    m = O.material(st, a).copy(); m.name = k; q = O.material(st, b).node_tree.nodes; T = m.node_tree; N, L = T.nodes, T.links; new = N.new; kind = lambda x: x.image.name.rsplit('.', 1)[0].rsplit('_', 1)[1]; B = {kind(x): x.image for x in q if x.type == 'TEX_IMAGE'}
    at = new('ShaderNodeAttribute'); at.attribute_name = 'Blend'; geo = new('ShaderNodeNewGeometry'); sm = []
    for sc, am in ((1.7, .85), (9., .55), (38., .45)): z = new('ShaderNodeTexNoise'); z.inputs['Scale'].default_value = sc; z.inputs['Detail'].default_value = 5; L.new(geo.outputs['Position'], z.inputs['Vector']); y = new('ShaderNodeMath'); y.operation = 'MULTIPLY_ADD'; y.inputs[1].default_value = am; y.inputs[2].default_value = -am / 2; L.new(z.outputs[0], y.inputs[0]); sm.append(y.outputs[0])
    f = at.outputs['Fac']
    for q_ in sm: y = new('ShaderNodeMath'); y.operation = 'ADD'; L.new(f, y.inputs[0]); L.new(q_, y.inputs[1]); f = y.outputs[0]
    r = new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; r.inputs[1].default_value = .34; r.inputs[2].default_value = .66; L.new(f, r.inputs[0]); uv = new('ShaderNodeUVMap'); uv.uv_map = 'UVMap'; mp = new('ShaderNodeVectorMath'); mp.operation = 'SCALE'; mp.inputs['Scale'].default_value = O.tilesize(a) / O.tilesize(b); L.new(uv.outputs[0], mp.inputs[0])
    for x in [x for x in N if x.type == 'TEX_IMAGE']:
        y = new('ShaderNodeTexImage'); y.image = B[kind(x)]; L.new(mp.outputs[0], y.inputs[0]); mx = new('ShaderNodeMix'); mx.data_type = 'RGBA'; i_ = [q for q in mx.inputs if q.enabled]; o_ = [q for q in mx.outputs if q.enabled][0]; to = [l.to_socket for l in x.outputs[0].links]; L.new(r.outputs[0], i_[0]); L.new(x.outputs[0], i_[1]); L.new(y.outputs[0], i_[2]); [L.new(o_, t) for t in to]
    return m

GROUNDED = {'Songthaew', 'TukTuk', 'Samlor', 'OldBus', 'CityCar', 'PickupTruck', 'PickupTruck_B', 'Scooter', 'Scooter_B', 'Scooter_C', 'Bicycle', 'FoodCart', 'JarPlant', 'JarPlant_B', 'PotLarge', 'PotPlants', 'Bench', 'CrateStack', 'ClayPots', 'ProduceSet', 'BasketSet', 'PujaDrum', 'IncenseBurner', 'CelestialFlowerTree', 'Bollard', 'PlasticTable', 'PlasticStool', 'OilDrum', 'StallFood', 'StallFruit', 'StallTextile', 'StallFlowers', 'OxCart'}
VARY = {'CityCar', 'PickupTruck', 'PickupTruck_B', 'Songthaew', 'TukTuk', 'Scooter', 'Scooter_B', 'Scooter_C'}
COATS = dict(CityCar=((.56, .575, .59), (.07, .075, .08), None, (.42, .45, .48), (.34, .03, .035), (.10, .16, .28)), PickupTruck=((.60, .61, .615), (.40, .42, .44), (.055, .06, .065), (.11, .15, .21)))      # linear colours of private cars
SCOOT = [None, (.05, .05, .06), (.80, .82, .84), (.10, .22, .55), (.30, .33, .36), None, (.05, .06, .08), (.86, .86, .84), (.02, .30, .30)]                 # colours of parked scooters, None = the red of the model
FOOTED = {'StreetLampLanna', 'StreetLampPlain', 'TungPole', 'PowerPole', 'PowerPolePlain', 'SpiritHouse', 'TiltedSpiritHouse', 'RoadSignSet', 'Bollard', 'MonJam_SignFrame'}
SKIP = set(filter(None, os.environ.get('CM_SKIP', '').split(',')))                 # for tests: leave models or parts of a place out
def thin(p, keep=.42, grow=1.42, seed=3, wood=60):
    """a tree for a mountain far away: two fifths of its leaf cards, each larger, and only the thick part of the wood"""
    nm = np.array(G.MATS)[p.m]; lf = np.array([not n.startswith(('bark', 'bamboo')) for n in nm]); L = np.arange(len(p.v)); F = p.f[lf]; F = np.where(F < 0, F[:, :1], F)
    for _ in range(12):                                                         # vertices of one card get one number
        lo = L[F].min(1); L2 = L.copy(); np.minimum.at(L2, F.ravel(), np.repeat(lo, 4)); L2 = L2[L2]
        if (L2 == L).all(): break
        L = L2
    ids = np.unique(L[F[:, 0]]); g = np.random.default_rng(seed); ok = np.zeros(len(p.v), bool); ok[ids] = g.random(len(ids)) < keep; fk = lf.copy(); fk[lf] = ok[L[F[:, 0]]]; v = p.v.copy(); w = np.unique(F); n = np.bincount(L[w], minlength=len(v)); c = np.stack([np.bincount(L[w], p.v[w, i], minlength=len(v)) for i in range(3)], 1) / np.maximum(n, 1)[:, None]; v[w] = c[L[w]] + (p.v[w] - c[L[w]]) * grow
    bk = np.flatnonzero(~lf); e = p.v[np.maximum(p.f[bk], 0)]; sz = np.ptp(e, axis=1).max(1); fk[bk[sz > np.percentile(sz, wood)]] = True if len(bk) else False
    if len(bk):                                                                 # a leaf card without a branch near it would hang in the air
        from mathutils.kdtree import KDTree
        kv = np.unique(p.f[bk[sz > np.percentile(sz, wood)]]); kv = kv[kv >= 0]; kd = KDTree(len(kv)); [kd.insert(p.v[a], i) for i, a in enumerate(kv)]; kd.balance(); lone = np.zeros(len(p.v), bool)
        for a in ids[ok[ids]]: lone[a] = kd.find(c[a])[2] > .055 * np.ptp(p.v[:, 2]) + .35
        fk[np.flatnonzero(lf)[lone[L[F[:, 0]]]]] = False
    tc = p.c.copy(); tv = np.unique(p.f[~lf]); tc[tv[tv >= 0], :3] *= .55; q = p.cp(v=v, c=tc); u, inv = np.unique(q.f[fk][q.f[fk] >= 0], return_inverse=True); f = q.f[fk].copy(); f[f >= 0] = inv; return G.Part(v[u], f, p.uv[fk], p.m[fk], p.c[u])
def gate():
    """the place is built; the graphics chip may still be busy with another picture: say so and wait for the turn (scene2.sh)"""
    g = os.environ.pop('CM_GATE', '')
    if g:
        open(g + '.ready', 'w').close()
        while not os.path.exists(g + '.go'): time.sleep(.4)
def ballpart(r):
    t, h = np.meshgrid(np.linspace(0, 2 * np.pi, 13)[:-1], np.linspace(-np.pi / 2, np.pi / 2, 8), indexing='ij'); return grid(np.stack([r * np.cos(t) * np.cos(h), r * np.sin(t) * np.cos(h), 1.3 * r * np.sin(h)], -1), 'glow', wu=True)
class Scene:
    def __init__(s, st, cam):
        s.st, s.cam, s.M, s.n, s.tris, s.solid = st, np.array(cam, float), {}, 0, 0, []; s.cnt = {}; s.coat = {}; s.crown = []; s.D = {k: v[1] for k, v in json.load(open(f'{HERE}/data/dims{st}.json')).items() if not isinstance(v[1], str)}; s.g = np.random.default_rng(5); s.z = lambda x, y: 0.
    def pick(s, N, H, S): return dict(N=N, H=H, S=S)[s.st]
    def tryme(s, p, name):
        try: return O.mesh(p, name, s.st)
        except Exception as e: print('BAD MESH', name, repr(e), 'faces', len(p.f), 'uv', p.uv.shape, 'c', None if p.c is None else p.c.shape, flush=True); raise
    def mesh(s, name, q, paint=None):
        if (name, q, paint) != (name, q, None) and (name, q, paint) not in s.M:                 # the same vehicle in another colour: only strongly coloured car paint changes
            from cm import geo as G; p = A.build(name, s.st, q if s.st != 'S' else 0); i = [j for j, n in enumerate(G.MATS) if n in ('carpaint', 'stpaint', 'plastic')]; f = p.f[np.isin(p.m, i)]; v = np.unique(f[f >= 0]); c = p.c.copy(); r = c[v]; w = (r.max(1) - r.min(1)) > .30 * r.max(1); c[v[w]] = np.array(paint) * (r[w].max(1) / max(1e-6, np.percentile(r[w].max(1), 90) if w.any() else 1.))[:, None]
            f = p.f[np.isin(p.m, [j for j, n in enumerate(G.MATS) if n == 'carcoat'])]                 # cars, pickups and the grey scooter: the whole coat changes
            if len(f): c = p.c.copy(); v = np.unique(f[f >= 0]); r = c[v].max(1); r = np.clip(r / max(1e-6, np.percentile(r, 80)), 0, 1.15); h = p.v[v, 2]; d = np.clip((.62 - h) / .5, 0, 1) * (.42 if s.st == 'N' else .6) + (.08 if s.st == 'N' else .25) * (h > .62); c[v] = (np.array(paint) * (1 - d[:, None]) + np.array((.30, .25, .19)) * d[:, None]) * (r ** 1.7)[:, None]      # dust of the road on the sills, dark joints
            p.c = c; s.M[name, q, paint] = (s.tryme(p, name), p.tris())
        if paint: return s.M[name, q, paint]
        if (name, q) not in s.M:
            p = A.build(name, s.st, min(q, 2) if s.st != 'S' else 0); p = thin(p, .46, 1.36, wood=22) if q == 3 else thin(p, .24, 1.85) if q == 4 else p; me = s.tryme(p, name); t = p.tris()
            if s.st == 'S' and q and t > 6000:
                o = bpy.data.objects.new('t', me); bpy.context.scene.collection.objects.link(o); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = m_ = min((1, .40, .14)[q], (1, 20000, 6000)[q] / t if 'court' in ARG else (1, 80000, 10000)[q] / t); me2 = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); bpy.data.meshes.remove(me); me = me2; t *= m_
            s.M[name, q] = (me, t)
        return s.M[name, q]
    def put(s, name, x, y, rz=0., sc=1., z=None, lod=None, tilt=None, paint=None):
        if name not in A.REG: print('  not built yet:', name, flush=True); return type('No', (), {})()
        if name in SKIP: name, sc = 'Bollard', .001
        if z is None:                                                           # on a slope the foot goes down to the lowest ground under it, so nothing hangs in the air
            z = s.z(x, y); k_ = float(np.max(sc)); h_ = (s.D.get(name) or [0] * 6)[5]; rf = (.55 if h_ > 2.6 else .22) * k_ if A.REG[name]['group'] == 'Nature' else .32 * k_ if name in FOOTED else 0.; deep = (.70 if name.startswith('Banana') else .22) * k_ if s.st == 'S' and h_ > 2.6 and rf else 0.
            if rf: z = max(z - .55 * k_, min(z, *(s.z(x + rf * math.cos(a), y + rf * math.sin(a)) for a in (.4, 1.45, 2.5, 3.54, 4.6, 5.65)))) - deep
        d = s.D.get(name) or [-1, -1, 0, 1, 1, 1]; r = .5 * math.hypot(d[3] - d[0], d[4] - d[1], d[5] - d[2]) * np.max(sc); dist = max(1., np.linalg.norm([x - s.cam[0], y - s.cam[1]]) - r * .8); a = max(r, .5) / dist; q = lod if lod is not None else (0 if a > .16 or dist < 9 else 1 if a > .05 else 2)
        if lod is None and r > 3 and A.REG[name]['group'] == 'Nature' and s.st != 'S':        # trees: all leaves only close to the camera, else the shadows of a park are too much for one drawing job
            D_ = float(np.linalg.norm([x - s.cam[0], y - s.cam[1]])); q = 0 if D_ < r * .8 + 9 else 1 if D_ < 5 * r + 20 else 2
        if s.st == 'S' and d[5] > 2.6 and A.REG[name]['group'] == 'Nature': s.crown.append((x, y, .5 * max(d[3] - d[0], d[4] - d[1]) * float(np.max(sc))))
        if s.st == 'S' and lod is None and name == 'Ground_Grass': q = 0 if dist < 14 else 1 if dist < 50 else 2      # wide flat tiles with a third of a million blades
        if name in ('Scooter', 'Scooter_C') and paint is None and s.st != 'S': paint = SCOOT[int(abs(x * 13.7 + y * 7.3)) % len(SCOOT)]
        if name in COATS and paint is None and s.st != 'S': paint = COATS[name][s.coat.get(name, 0) % len(COATS[name])]; s.coat[name] = s.coat.get(name, 0) + 1; paint = paint if paint is None or s.st == 'N' else tuple(q_ * .55 for q_ in paint)
        if s.st == 'S' and name in GROUNDED and tilt is None and float(z) < .8:
            d_ = s.D[name]; k_ = float(np.max(sc)); a_ = math.radians(rz); mx_, my_ = (d_[0] + d_[3]) / 2 * k_, (d_[1] + d_[4]) / 2 * k_; s.contact(x + mx_ * math.cos(a_) - my_ * math.sin(a_), y + mx_ * math.sin(a_) + my_ * math.cos(a_), rz, (d_[3] - d_[0]) * k_ * 1.22 + .12, (d_[4] - d_[1]) * k_ * 1.16 + .12, max(float(z), .0) + .024)
        nv_ = name
        if s.st != 'S' and name in VARY and q < 2: s.vh = getattr(s, 'vh', 0) + 1; nv_ = f'{name}#{s.vh}'                                                   # every vehicle of a street has its own plates, side number and dust
        me, t = s.mesh(nv_, q, paint); s.cnt[name, q] = s.cnt.get((name, q), 0) + t; o = O.obj(me, name, s.st, (x, y, z), rz, sc); s.n += 1; s.tris += t
        if tilt: o.rotation_euler[0], o.rotation_euler[1] = math.radians(tilt[0]), math.radians(tilt[1])
        c, k = math.cos(math.radians(rz)), math.sin(math.radians(rz)); P = np.array([(u, v) for u in (d[0], d[3]) for v in (d[1], d[4])]) * (sc if np.ndim(sc) == 0 else 1); P = np.c_[P[:, 0] * c - P[:, 1] * k + x, P[:, 0] * k + P[:, 1] * c + y]; g = A.REG[name]['group']
        if g not in ('Nature', 'Ground', 'Festival and craft') and r > 1.2: s.solid.append((name, P.min(0), P.max(0), z))
        return o
    def weeds(s, n, x0, x1, y0, y1, seed=1, joint=1., names=('GrassTuft_A', 'GrassTuft_A', 'GrassTuft_B', 'MossPatch', 'LeafLitter', 'GrassTuft_A', 'FernCluster'), spots=9, sc=(.35, .95), z=.0, keep=None):
        """weeds in the joints of a pavement and leaves blown together: thick in a few spots, single ones between them"""
        g = np.random.default_rng(seed); C = np.c_[g.uniform(x0, x1, spots), g.uniform(y0, y1, spots), g.uniform(1.2, 3.8, spots)]
        for i in range(n):
            if i % 4: a, b, w = C[int(g.integers(spots))]; x, y = g.normal(a, w), g.normal(b, w * .7)
            else: x, y = g.uniform(x0, x1), g.uniform(y0, y1)
            if not (x0 < x < x1 and y0 < y < y1) or keep and keep(x, y): continue
            if joint and i % 3: x, y = (round(x / joint) * joint + g.normal(0, .03), y) if i % 2 else (x, round(y / joint) * joint + g.normal(0, .03))
            nm = names[int(g.integers(len(names)))]; s.put(nm, x, y, g.uniform(0, 360), g.uniform(*sc) * (1.3 if nm == 'LeafLitter' else 1.), z)
    def many(s, names, pts, sc=(.85, 1.15), z=None, lod=None):
        for i, p in enumerate(pts): s.put(names[int(s.g.integers(len(names)))] if not isinstance(names, str) else names, p[0], p[1], s.g.uniform(0, 360), s.g.uniform(*sc), z, lod)
    def row(s, names, x, y, side, gap=.0, z=None):
        """fronts in one line: L faces +x, R faces -x, B faces -y (runs to +x), F faces +y (runs to +x)"""
        for n in names:
            if isinstance(n, (int, float)):
                if side in 'LR': y += n
                else: x += n
                continue
            if s.st != 'S' and n in ('Shophouse_A', 'Shophouse_B', 'Shophouse_C', 'Shophouse_D'): V = s.houses(); s.hs = getattr(s, 'hs', -4) + 4; n = V[s.hs % len(V)]      # nine fronts take turns, no two alike stand near each other
            d = s.D[n]; w = d[3] - d[0]
            if side == 'L': s.put(n, x + d[1], y - d[0], 90, z=z); y += w + gap
            elif side == 'R': s.put(n, x - d[1], y + d[3], -90, z=z); y += w + gap
            elif side == 'B': s.put(n, x - d[0], y - d[1], 0, z=z); x += w + gap
            else: s.put(n, x + d[3], y + d[1], 180, z=z); x += w + gap
        return y if side in 'LR' else x
    def road(s, x, y0, y1, cross=(), pave=('Pavement_Straight', 'Pavement_Straight'), axis='y', skip=()):
        """road of 8 m modules along an axis with pavements on both sides"""
        P = (lambda a, b: (a, b)) if axis == 'y' else (lambda a, b: (b, a)); r0 = 0 if axis == 'y' else -90
        for i, y in enumerate(np.arange(y0 + 4, y1, 8)): s.put('Road_Crossing' if i in cross else 'Road_Straight', *P(x, y), r0)
        for i, y in enumerate(np.arange(y0 + 2, y1, 4)):
            for k, sd in ((0, -1), (1, 1)):
                if pave[k] and (k, i) not in skip: s.put(pave[k], *P(x + sd * 3.5, y), (90 if sd < 0 else -90) if axis == 'y' else (180 if sd < 0 else 0))
    def wires(s, fix, ps, rz, z=0., axis='x'):
        """a line of power poles 12 m apart with the low cables and, on the real sets, the three high wires; one pole in five carries a transformer"""
        P = (lambda q: (q, fix)) if axis == 'x' else (lambda q: (fix, q)); c = 0 if axis == 'x' else 90; ps = list(ps)
        for i, q in enumerate(ps):
            s.put('PowerPole' if s.st == 'S' or i % 5 == 1 else 'PowerPolePlain', *P(q), rz, z=z)
            if i == len(ps) - 1: break
            x, y = P(q + 6); K = [s.put('CableSpan', x, y, c, 1, 8.0 + z), s.put('CableSpan', x, y, c + 180, 1, 7.2 + z)]
            if s.st != 'S': K.append(s.put('CableSpanHigh', x, y, rz, 1, 11.082 + z))
            for o in K: o.visible_shadow = False                               # the sun is wider than a cable seen from the street: the real shadow is a faint blur, not a black line
    def rope(s, a, b, sag=.0, r=.007, n=18):
        """a thin dark cable from a to b"""
        a, b = np.array(a, float), np.array(b, float); t = np.linspace(0, 1, n)[:, None]; P = a + (b - a) * t - np.array([0, 0, 4 * sag]) * t * (1 - t); q = G.tube(P, r if s.st != 'S' else max(r, .010), 6, 'plastic' if s.st != 'S' else 'glaze'); q = q.tint((.035, .035, .04) if s.st != 'S' else tuple(np.array(hexcol('#4a1f45')) ** 2.2)); o = O.obj(q, 'rope', s.st); o.visible_shadow = False; return o
    def post(s, x, y, h, z=0., r=.032):
        """a bamboo post in a cement foot (S: a slim lacquered stem) that carries a festoon"""
        t = np.linspace(0, 1, 9); sw = np.c_[x + .02 * np.sin(t * 5 + x), y + .02 * np.cos(t * 4 + y), z + t * h]
        if s.st == 'S':
            from cm import neo as N; q = N.swell(list(sw), [r * 2.2, r * 1.6, r * 1.4, r * 1.3, r * 1.2, r * 1.1, r, r, r * .8], (N.PLUM, N.CORAL), n=40, k=12)
        else: q = G.tube(sw, r, 9, 'bamboo') + G.box(.34, .34, .24, .03, 'concrete', True).mv(x, y, z)
        o = O.obj(q, 'post', s.st); return o
    def festoon(s, x, y, z, sc=1., wall=6.7, up=.45, rz=0.):
        """a lantern string across a street; its cable goes on to hooks on the house fronts at +-wall"""
        s.fs = getattr(s, 'fs', 0) + 1; s.put(('LanternString', 'LanternString_C', 'LanternString_B', 'LanternString_D')[s.fs % 4] if s.st != 'S' else 'LanternString', x, y, rz + (180 if s.st != 'S' and s.fs % 2 else 0), sc, z); k = 3 * sc; c, d = math.cos(math.radians(rz)), math.sin(math.radians(rz))
        for e in (-1, 1):
            if wall: a = np.array((x + e * k * c, y + e * k * d, z)); b = np.array((x + e * wall * c, y + e * wall * d, z + up)); s.rope(a, b, .04); (s.st == 'S' or wall < 6.) and s.post(b[0], b[1], b[2] + .06, s.pick(.12, .12, 0.), s.pick(.035, .035, .045))
    def shut(s, r=150., h=6.5, seed=9, trees=True):
        """N and H: a closed belt of scrub and trees far behind everything, so that no bare horizon shows between houses"""
        if s.st == 'S': return
        g = np.random.default_rng(seed); a0 = math.atan2(s.aim[1], s.aim[0]); half = s.half + .14; a = np.linspace(a0 - half, a0 + half, 260); nv = 9; v = np.linspace(0, 1, nv); A_, V = np.meshgrid(a, v, indexing='ij'); n = lambda f, sd, o=4: vnoise(np.stack([A_ * r * f, V * h * f, 0 * V + sd], -1).reshape(-1, 3), 1., seed + sd, o).reshape(A_.shape)
        top = h * (.80 + .75 * n(.06, 1)[:, :1] + .35 * n(.35, 2)[:, :1]); R = r - 5 * np.sin(np.pi * V * .55) * (1 - V) - 2.2 * n(.16, 3) - .9 * n(.6, 4); X, Y = s.cam[0] + R * np.cos(A_), s.cam[1] + R * np.sin(A_); Z = -1. + (top + 1.) * V; c = np.array(s.pick((.42, .52, .34), (.34, .42, .30), 1)) * (.45 + .75 * V + .9 * n(.5, 5))[..., None]
        O.obj(face_up(grid(np.stack([X, Y, Z], -1), 'grass', uv=np.stack([A_ * r * .35, Z * .35], -1))).cp(c=np.clip(c, .08, 1.4).reshape(-1, 3)), 'belt', s.st)
        if not trees: return
        free = lambda x, y, m: not any(p[0] - m < x < q[0] + m and p[1] - m < y < q[1] + m for _, p, q, _ in s.solid)
        for j in range(int(2 * half * r / 7.5)):
            t = a0 - half + 2 * half * (j + .5 + g.uniform(-.4, .4)) / int(2 * half * r / 7.5); d = r - 9 + g.uniform(-7, 4); x, y = s.cam[0] + d * math.cos(t), s.cam[1] + d * math.sin(t)
            if free(x, y, 4): s.put(('RainTree', 'BodhiTree', 'TeakTree', 'BodhiTree', 'BambooClump')[int(g.integers(5))], x, y, g.uniform(0, 360), g.uniform(.55, 1.0), 0. if s.z(x, y) == 0 else s.z(x, y), lod=3)
    def tiles(s, name, x0, x1, y0, y1, z=-.12, step=16, skip=None):
        for x in np.arange(x0 + step / 2, x1, step):
            for y in np.arange(y0 + step / 2, y1, step):
                if skip is None or not skip(x, y): s.put(name, x, y, 0, z=z)
    def land(s, f, x0, x1, y0, y1, d, m, tint=None, name='land', fine=None, second=None, hill=False):
        """terrain from a height function"""
        X, Y = np.meshgrid(np.linspace(x0, x1, round((x1 - x0) / d) + 1), np.linspace(y0, y1, round((y1 - y0) / d) + 1), indexing='ij'); Z = f(X, Y); P = np.stack([X, Y, Z], -1); ar = lambda ax: np.concatenate([np.zeros_like(np.take(Z, [0], ax)), np.cumsum(np.hypot(d, np.diff(Z, axis=ax)) - d, ax)], ax); g = face_up(grid(P, m, uv=np.stack([X, Y + .85 * Z], -1) if hill else np.stack([X + ar(0), Y + ar(1)], -1)))                # the texture follows the slope, it is not stretched on steep banks
        if tint is not None: g = g.cp(c=np.asarray(tint(g.v[:, 0], g.v[:, 1], g.v[:, 2]), float) * np.ones(3))
        s.tris += g.tris(); o = O.obj(g, name, s.st)
        if second:                                                                  # grass grows into the soil along an uneven edge: share per point, noise per pixel
            v = g.v; e = second[2](v[:, 0], v[:, 1]) if len(second) > 2 else d * .8; w = np.mean([np.asarray(second[1](v[:, 0] + i * e, v[:, 1] + j * e, v[:, 2]), float) for i in (-1, -.5, 0, .5, 1) for j in (-1, -.5, 0, .5, 1)], 0); t = o.data.attributes.new('Blend', 'FLOAT', 'POINT'); t.data.foreach_set('value', w.astype(np.float32)); o.data.materials[0] = blendmat(s.st, m, second[0])
        return o
    def mixed(s, o, a, b, w):
        t = o.data.attributes.new('Blend', 'FLOAT', 'POINT'); t.data.foreach_set('value', np.asarray(w, np.float32)); o.data.materials[0] = blendmat(s.st, a, b)
    def scales(s, f, pts, R=1.5, L=2.6, lift=.20, cols=('#0f4f4a', '#1d7a6e', '#3f9a84', '#8fc7ae', '#d8e6c8'), gold=.45, seed=4, name='petalhill'):
        """S: a hillside or bank dressed in large ceramic petals that lie over each other like the scales of a fish; pts = (x, y, dx, dy) with the way downhill"""
        from cm.places import lin3
        g = np.random.default_rng(seed); O_ = []; u = np.linspace(-1, 1, 17); v = np.array([0, .20, .38, .5, .60, .69, .77, .84, .895, .935, .965, .985, .996, 1.])
        for x, y, dx, dy in pts:
            q = math.hypot(dx, dy) or 1.; d = np.array([dx, dy]) / q; e = np.array([-d[1], d[0]]); k = g.uniform(.86, 1.14); w = R * k * np.where(v < .5, .86 + .28 * v, np.clip(1 - np.clip((v - .5) / .5, 0, 1) ** (e_ := g.uniform(2.0, 3.0)), 0.0, 1) ** g.uniform(.46, .58)); sh = g.normal() * .10 * R
            U = u[None] * w[:, None]; U_ = U + sh * v[:, None] ** 2; X = x + d[0] * (v[:, None] * L * k) + e[0] * U_; Y = y + d[1] * (v[:, None] * L * k) + e[1] * U_; q_ = U / (R * k); h = lift * k * (.15 + .85 * v[:, None] ** 1.5) * (1 - .30 * q_ ** 2) + .035 * np.cos(q_ * 9) * v[:, None]; Z = f(X, Y) + h
            P = np.stack([X, Y, Z], -1); t = .10 + .62 * v[:, None] ** 1.3 + .16 * (1 - abs(u[None])) + .16 * g.normal() + .12 * math.sin(x * .23 + y * .31); c = lin3(cols, (t * np.ones_like(X)).ravel()); O_.append(face_up(grid(P, 'glaze', wv=False)).cp(c=c))
            E = np.concatenate([P[3:-1, 0], P[-1:, 8], P[-2:2:-1, -1]]); B = E.copy(); B[:, 2] = f(E[:, 0], E[:, 1]) - .06; sk = grid(np.stack([E, B]), 'glaze'); O_ += [sk.cp(c=np.repeat(lin3(cols, np.array([.12])), len(sk.v), 0)), sk.flip().cp(c=np.repeat(lin3(cols, np.array([.12])), len(sk.v), 0))]
            O_.append(tube(E, .017 * k, 5, 'aurum'))
        p = join(O_); s.tris += p.tris(); return O.obj(p, name, 'S')
    def court(s, x0, x1, y0, y1, d=.6):
        """polished marble slabs, each cut from another place of the block; every sixth row is darker"""
        if 'court' in SKIP: return
        if s.st == 'S': return [s.put('Plaza_Paver', x, y, z=0) for x in np.arange(x0 + 4, x1, 8) for y in np.arange(y0 + 4, y1, 8)]
        g = np.random.default_rng(12); i, j = [q.ravel() for q in np.meshgrid(np.arange(round((x1 - x0) / d)), np.arange(round((y1 - y0) / d)), indexing='ij')]; n = len(i); e = .0022; sq = np.array([(0, 0), (1, 0), (1, 1), (0, 1)]); c = sq * (d - 2 * e) + e; V = np.zeros((n, 4, 3)); V[:, :, 0] = x0 + i[:, None] * d + c[:, 0]; V[:, :, 1] = y0 + j[:, None] * d + c[:, 1]; V[:, :, 2] = g.normal(size=(n, 1)) * .0006
        dark = (i % 6 == 0) | (j % 6 == 0); col = np.where(dark[:, None], np.array(s.pick((.34, .36, .34), (.26, .30, .27), 0)), np.array(s.pick((.80, .79, .75), (.46, .50, .44), 0))) * (1 + .10 * g.normal(size=(n, 1)))
        p = G.Part(V.reshape(-1, 3), np.arange(4 * n).reshape(n, 4), (c / d)[None] * .5 + g.random((n, 1, 2)), G.mid('kingmarble'), np.repeat(np.clip(col, .05, 1), 4, 0))
        O.obj(p, 'court', s.st); q = face_up(G.grid(np.stack([*np.meshgrid([x0, x1], [y0, y1], indexing='ij'), np.full((2, 2), -.004)], -1), 'kingmarble')); O.obj(q.tint((.12, .12, .11)), 'joints', s.st); s.tris += p.tris()
    def paved(s, *boxes, z=-.012):
        """S: the painted paving goes on behind the pavements, right up to every house"""
        if s.st != 'S': return
        for x0, x1, y0, y1 in boxes: [s.put('Plaza_Paver', x, y, (int(x * 7 + y * 3) % 4) * 90, z=z, lod=1 if math.hypot(x - s.cam[0], y - s.cam[1]) < 40 else 2) for x in np.arange(x0 + 4, x1, 8) for y in np.arange(y0 + 4, y1, 8)]
    def calyx(s, x, y, z, r):
        """S: the green cup from which a pod house grows, so that no deck hangs over the slope"""
        from cm import neo as N_; p = N_.revolve([(r * .16, -r * 1.25), (r * .34, -r * .95), (r * .70, -r * .50), (r * .96, -r * .12), (r * .93, 0)], 72, 12, .07, .25, 'celadon', cap=False); O.obj(N_.paint(p, N_.DEEP, N_.TEAL, N_.CELADON), 'calyx', s.st, (x, y, z)); s.tris += p.tris()
    def contact(s, x, y, rz, w, l, z, k=.72):
        """S: the soft dark patch under a car, cart or jar; the evening sun is too wide to draw it by itself"""
        me = bpy.data.meshes.get('contact')
        if me is None:
            n = 15; q = np.linspace(-1, 1, n); X, Y = np.meshgrid(q, q, indexing='ij'); d = (np.abs(X) ** 3.2 + np.abs(Y) ** 3.2) ** (1 / 3.2); a = np.clip((1 - d) / .62, 0, 1); a = a * a * (3 - 2 * a); i = np.arange(n * n).reshape(n, n); F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
            me = bpy.data.meshes.new('contact'); me.from_pydata(np.stack([X, Y, 0 * X], -1).reshape(-1, 3).tolist(), [], F.tolist()); c = me.color_attributes.new('A', 'FLOAT_COLOR', 'POINT'); c.data.foreach_set('color', np.repeat(a.reshape(-1, 1), 4, 1).astype(np.float32).ravel())
            m = bpy.data.materials.new('contact'); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; N.clear(); o = N.new('ShaderNodeOutputMaterial'); vc = N.new('ShaderNodeVertexColor'); vc.layer_name = 'A'; f = N.new('ShaderNodeMath'); f.operation = 'MULTIPLY'; f.inputs[1].default_value = k; t = N.new('ShaderNodeBsdfTransparent'); b = N.new('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value = (.010, .005, .014, 1); mx = N.new('ShaderNodeMixShader'); L.new(vc.outputs[0], f.inputs[0]); L.new(f.outputs[0], mx.inputs[0]); L.new(t.outputs[0], mx.inputs[1]); L.new(b.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], o.inputs[0]); m.surface_render_method = 'BLENDED'; me.materials.append(m)
        o = bpy.data.objects.new('contact', me); o.location = (x, y, z); o.rotation_euler = (0, 0, math.radians(rz)); o.scale = (w / 2, l / 2, 1); o.visible_shadow = False; bpy.context.scene.collection.objects.link(o)
    def floor(s, m=None, size=700, z=-.35, tint=None):
        """the far ground under everything"""
        m = m or s.pick('ground', 'ground', 'celadon'); n = 81; q = np.linspace(-1, 1, n); q = np.sign(q) * np.abs(q) ** 2.2 * size; X, Y = np.meshgrid(q + s.cam[0], q + s.cam[1], indexing='ij'); nz_ = vnoise(np.stack([X * .02, Y * .02, 0 * X], -1).reshape(-1, 3), 1., 3, 4); p = face_up(grid(np.stack([X, Y, np.full_like(X, z)], -1), m, uv=np.stack([X, Y], -1))); c = np.array(tint if tint is not None else s.pick((1, 1, 1), (1, 1, 1), tuple(np.array(hexcol('#4fa58c')) ** 2.2))); O.obj(p.cp(c=c * (1 + .25 * nz_)[:, None]), 'floor', s.st)
    def ridge(s, y, h, seed, x0=-900, x1=900, base=0., col=None, dep=260, k=1., fields=0., pine=0., gap=None):
        """a mountain range far away: spurs, gullies and a closed forest of single crowns; the stylish one is a folded ribbon with a gold crest"""
        if 'ridge' in SKIP: return
        x = np.linspace(x0, x1, 241); n = lambda f, sd: vnoise(np.stack([x * f, 0 * x + sd, 0 * x], 1), 1., seed + sd, 4); top = base + h * np.clip(.62 + .55 * n(.0032 * k, 1) + .16 * n(.012 * k, 2) - .32 * np.abs(x / 900) ** 2, .08, 2)
        if s.st == 'S':
            from cm import neo as N_; far = float(np.clip((y - 150) / 800, 0, 1)) ** .8; hx = lambda a, b, f: np.array(hexcol(a)) * (1 - f) + np.array(hexcol(b)) * f; lin_ = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
            for i_, (off, kh, sd) in enumerate(((0., 1., 0), (-.40, .66, 11), (-.74, .38, 23))):      # three folded silks one before the other, each rises out of its own mist
                f_ = float(np.clip(far - .30 * i_, 0, 1)); x = np.linspace(x0, x1, 721); m = lambda f, q: vnoise(np.stack([x * f, 0 * x + q, 0 * x], 1), 1., seed + sd + q, 2); top = base + h * kh * np.clip(.62 + .58 * m(.0032 * k * (1 + .35 * i_), 1) + .10 * m(.0085 * k, 2) - (.32 if i_ == 0 else .18) * np.abs(x / 900) ** 2, .08, 2); top = np.convolve(np.pad(top, 6, 'edge'), np.hanning(15)[1:-1] / np.hanning(15).sum(), 'valid')
                t = np.linspace(0, 1, 27); X, T_ = np.meshgrid(x, t, indexing='ij'); ph = X * .019 * k ** .5 + seed + sd + 2.2 * T_ + 1.6 * np.sin(X * .0041 + sd); pl = np.abs(np.sin(ph)) ** 1.6; Y = y + off * dep - (1 - T_) ** 1.5 * dep * .30 - 22 * pl * np.sin(np.pi * np.clip(T_ * .92 + .06, 0, 1)); Z = base - 4 + (top[:, None] - base + 4) * T_ ** .85
                mist, body, tip = lin_(hx('#e0a092', '#f6d0b4', f_)), lin_(hx('#382868', '#71457f', f_)), lin_(hx('#7a55a0', '#d79aa9', f_)); a_ = np.clip(T_ / .42, 0, 1)[..., None] ** .8; b_ = np.clip((T_ - .5) / .5, 0, 1)[..., None] ** 1.4; C_ = (mist * (1 - a_) + body * a_) * (1 - b_) + tip * b_; C_ = C_ * (1 + .85 * (pl[..., None] - .45) * np.sin(np.pi * T_)[..., None] ** .6); P = np.stack([X, Y, Z], -1)
                q = grid(P, 'sapaper', uv=np.stack([X * .012, Z * .012], -1)).cp(c=np.clip(C_, .002, 1.6).reshape(-1, 3)); q = q if (normals(q)[:, 1] < 0).mean() > .5 else q.flip(); cr_ = P[:, -1]; q = q + sweep(cr_[::2], [(.95 * math.cos(a), .95 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)], 'aurum', up=(0, 0, 1)); O.obj(q, 'ridge', 'S'); s.tris += q.tris()
            return
        nv = 57; x = np.linspace(x0, x1, 361); top = base + h * np.clip(.62 + .55 * n(.0032 * k, 1) + .16 * n(.012 * k, 2) + .045 * n(.03 * k, 3) - .32 * np.abs(x / 900) ** 2, .08, 2)
        v = np.linspace(0, 1, nv); X = np.repeat(x[:, None], nv, 1); V = np.repeat(v[None], len(x), 0); N3 = lambda u, w, sd, o=3: vnoise(np.stack([u, w, 0 * u], -1).reshape(-1, 3), 1., seed + sd, o).reshape(X.shape)
        wx = X + 45 * N3(X * .006, V * 1.3, 21); sp = 1 - 2.6 * np.abs(N3(wx * .0095 * k ** .5, V * .75, 22, 2)); s2 = 1 - 2.6 * np.abs(N3(wx * .026 * k ** .5, V * 1.8, 23, 2)); f = (.75 * sp + .30 * s2 - .35) * np.sin(np.pi * np.clip(V, .02, .97)) ** .7      # spurs and gullies run down the slope
        H_ = top[:, None] - base + 4; Z = base - 4 + H_ * V ** (.80 + .10 * f) + .15 * H_ * f; Y = y - dep * (1 - V) - .20 * dep * np.clip(f, -.6, 1.2); P = np.stack([X, Y, Z], -1)
        fld = sstep(.18, .34, N3(X * .011 * k ** .5, Y * .011, 31, 2)) * fields * (V < .93); g_ = np.random.default_rng(seed + 50); col = np.array(col or s.pick((1., 1., 1.), (.62, .66, .74), 1))
        lo, hi = np.array((.30, .46, .42)) * col, np.array((1.05, 1.12, .92)) * col; g2 = np.random.default_rng(seed + 51); under = s.pick(.62, .34, 1) * np.clip(1 + .55 * N3(X * .045, Y * .045 + Z * .03, 33, 3) + g2.normal(size=X.shape) * .30, .25, 1.9) * (.80 + .35 * np.clip(f, -.6, 1.)); c = (lo * under[..., None]) * (1 - fld[..., None]) + hi * fld[..., None]; O.obj(face_up(grid(P, 'grass', uv=np.stack([X * .06, (Y + Z) * .06], -1))).cp(c=(c * (1 + .25 * N3(X * .05, Y * .05, 32))[..., None]).reshape(-1, 3)), 'ridge', s.st); s.tris += 2 * 360 * (nv - 1)
        sp_ = gap or float(np.clip(y / 66., 5.4, 9.5)); nu = int(np.ceil((x1 - x0) / sp_)); nw = int(np.ceil(np.hypot(dep, h * .7) / (sp_ * .9))); u, w = [q.ravel() for q in np.meshgrid(np.arange(nu), np.arange(nw + 1), indexing='ij')]; u = np.clip((u + .5 * (w % 2) + g_.uniform(-.38, .38, len(u))) / nu, 0, 1); w = np.clip((w + g_.uniform(-.38, .38, len(w))) / nw, .02, 1)
        def smp(A): i, j = u * 360, w * (nv - 1); a, b = np.minimum(i.astype(int), 359), np.minimum(j.astype(int), nv - 2); i, j = [(q - r).reshape(-1, *[1] * (A.ndim - 2)) for q, r in ((i, a), (j, b))]; return (A[a, b] * (1 - i) + A[a + 1, b] * i) * (1 - j) + (A[a, b + 1] * (1 - i) + A[a + 1, b + 1] * i) * j
        q = smp(P); keep = g_.random(len(q)) > .92 * smp(fld)
        if getattr(s, 'aim', None) is not None: d = q[:, :2] - np.array(s.cam[:2]); keep &= (d @ s.aim) / np.maximum(np.linalg.norm(d, axis=1), 1e-6) > math.cos(s.half)       # trees only where the camera can see them
        q = q[keep]; W_ = dict(RainTree=.30, BodhiTree=.25, TeakTree=.14 if s.st == 'N' else .0, YangNa_A=.08, BanyanTree=.15, BambooClump=.08); pine = pine * (.08 if s.st == 'H' else .25); W_['YangNa_A'] *= .4 * (s.st == 'N'); W_ = {**{k_: v_ * (1 - pine) for k_, v_ in W_.items()}, 'KhasiPine': pine}; nm = g_.choice(list(W_), len(q), p=np.array(list(W_.values())) / sum(W_.values()))
        for (a, b, c), n_ in zip(q, nm):                                        # the real trees of the kit in their lightest version, trunks sunk into the canopy of the row in front
            d = s.D[n_]; wd = .5 * (d[3] - d[0] + d[4] - d[1]); f = sp_ * g_.uniform(1.25, 2.0) / wd * (1.25 if n_ in ('YangNa_A', 'TeakTree', 'KhasiPine') else 1); s.put(n_, a, b, g_.uniform(0, 360), (f, f, f * g_.uniform(.8, 1.1)), c - dict(KhasiPine=.50, YangNa_A=.55, TeakTree=.42, BambooClump=.30).get(n_, .33) * (d[5] - d[2]) * f, lod=4 if y > 500 else 3 if y > 130 else 2).visible_shadow = y < 130
    def mount(s, r, h, seed, dep=None, base=0., crown=11., k=1., lean=0., bald=0., rows=520, rel=.34, var=.26, col=None):
        """N and H: a real mountain kilometres away. One skin of tree crowns, sampled as finely as the picture can show, over long spurs and gullies; r = distance of the crest, crown = width of one tree"""
        if 'ridge' in SKIP or s.st == 'S': return
        dep = dep or r * .5; g = np.random.default_rng(seed); a0 = math.atan2(s.aim[1], s.aim[0]); half = s.half - .10; nu = 1500; a = np.linspace(a0 + half, a0 - half, nu); v = np.linspace(0, 1, rows); A_, V = np.meshgrid(a, v, indexing='ij'); W = A_ * r
        n = lambda u, w, sd, o=3: vnoise(np.stack([u, w, 0 * u + .37 * sd], -1).reshape(-1, 3), 1., seed + sd, o).reshape(u.shape); q = np.linspace(-1, 1, nu); w1 = a * r / 1000. / k
        top = base + h * np.clip(.84 + var * n(w1 * .42, 0 * w1, 1, 2) + .055 * n(w1 * 1.5, 0 * w1, 2, 2) + lean * q, .12, 2)
        # rounded granite country: broad shoulders that run down and to the side, soft valleys between them, nothing sharp
        R = r - dep * (1 - V); X, Y = s.cam[0] + R * np.cos(A_), s.cam[1] + R * np.sin(A_); u, w = X / 1000. / k, Y / 1000. / k; qx, qy = u + .22 * n(u * 1.1, w * 1.1, 21, 2), w + .22 * n(u * 1.1, w * 1.1, 24, 2); rd = lambda x: 1 - 2.1 * np.sqrt(x * x + .012)
        t_ = np.array([math.cos(a0), math.sin(a0)]); al, ac = qx * t_[0] + qy * t_[1], -qx * t_[1] + qy * t_[0]; f = .62 * rd(n(ac * 1.5 + al * .35, al * .62, 22, 2)) + .26 * rd(n(ac * 3.6 - al * .8, al * 1.7, 23, 2)) + .10 * n(ac * 9., al * 6., 25, 2)
        Z = base + (top[:, None] - base) * (.90 * V ** 1.12 + .10 * V ** 3) + rel * h * (f - .30) * np.sin(np.pi * np.clip(V * .93 + .05, 0, 1)) ** .8
        # crowns: the nearest of nine jittered cells gives a dome, its own size and its own colour
        c = crown; X1, Y1 = X + .42 * c * n(X / c * 1.3, Y / c * 1.3, 51, 2), Y + .42 * c * n(X / c * 1.3, Y / c * 1.3, 52, 2); ix, iy = np.floor(X1 / c).astype(np.int64), np.floor(Y1 / c).astype(np.int64); best = np.full(X.shape, 9e9); who = np.zeros(X.shape, np.int64)
        def hsh(i, j, m): t = (i * 73856093 ^ j * 19349663 ^ (seed * 83492791 + m * 2654435)) & 0x7fffffff; t = (t ^ (t >> 13)) * 1274126177 & 0x7fffffff; return ((t ^ (t >> 16)) & 0xffff) / 65535.
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                i, j = ix + di, iy + dj; d2 = (((i + .1 + .8 * hsh(i, j, 1)) * c - X1) ** 2 + ((j + .1 + .8 * hsh(i, j, 2)) * c - Y1) ** 2) * (.72 + .75 * hsh(i, j, 6)); m = d2 < best; best = np.where(m, d2, best); who = np.where(m, i * 100003 + j, who)
        h1, h2, h3 = (hsh(who, who >> 7, m_) for m_ in (3, 4, 5)); dome = np.sqrt(np.clip(1 - best / (.74 * c) ** 2, 0, 1)); rag = n(X / c * 3.1, Y / c * 3.1, 53, 2); Z = Z + (dome * (.40 + .75 * h1 ** 1.6) + .22 * rag * dome) * c * np.clip(V * 30, 0, 1); lum = (.40 + .72 * dome + .22 * rag) * (.78 + .44 * h2) * (1 + g.normal(0, .10, X.shape))
        pal = np.array(s.pick(((.50, .74, .42), (.62, .84, .46), (.84, .92, .50), (1.05, .92, .50), (1.02, .74, .44)), ((.31, .37, .33), (.42, .47, .40), (.54, .55, .44), (.60, .56, .46), (.55, .47, .41)), 1)); m_ = np.clip(h3 + .22 * n(u * 5, w * 5, 31), 0, .999); i = np.searchsorted([.42, .74, .90, .97], m_); C = pal[i] * lum[..., None] * np.array(col or (1, 1, 1))
        if bald: b = sstep(.30, .42, n(u * 4.2, w * 4.2, 41, 2)) * bald * (V > .06) * (V < .92); C = C * (1 - b[..., None]) + np.array(s.pick((1.35, 1.10, .62), (.7, .62, .46), 1)) * b[..., None]; Z = Z - b * dome * c * .6
        p = face_up(grid(np.stack([X, Y, Z], -1), 'grass', uv=np.stack([X * .2, (Y + Z) * .2], -1))).cp(c=np.clip(C, .02, 2).reshape(-1, 3)); O.obj(p, 'mount', s.st); s.tris += p.tris()
    def cover(s, f, n, ys, xm, dx, houses, names, sc, seed, flat=.2, ring=0):
        """weeds on the slopes of a height function f, both sides of x = xm, and on the bank round every house pad (ring plants each); level ground gets only a fifth, houses stay free; plants lean out with the slope"""
        g = np.random.default_rng(seed); F = []; C = [(xm + (1 if g.random() < .5 else -1) * g.uniform(*dx), ys[0] + (ys[1] - ys[0]) * g.random() ** 1.3) for _ in range(n)]
        for m, a, b, r, R in houses:
            d = s.D.get(m) or [-3, -3, 0, 3, 3, 3]; F.append((a, b, math.cos(math.radians(r)), math.sin(math.radians(r)), d))
            for _ in range(ring): t, q = g.uniform(0, 6.283), R * g.uniform(.70, 1.06); C.append((a + q * math.cos(t), b + q * math.sin(t)))
        for x, y in C:
            q = g.random(3); m = .05
            if any(d[0] - m < (x - a) * c + (y - b) * k < d[3] + m and d[1] - m < -(x - a) * k + (y - b) * c < d[4] + m for a, b, c, k, d in F) or abs(x - xm) < dx[0]: continue
            h = f(np.array([x, x + .4, x]), np.array([y, y, y + .4])); gx, gy = (h[1] - h[0]) / .4, (h[2] - h[0]) / .4; t = math.hypot(gx, gy)
            if t < .17 and q[0] > flat: continue
            s.put(names[int(q[1] * len(names))], x, y, math.degrees(math.atan2(-gy, -gx)) if t > .17 else g.uniform(0, 360), g.uniform(*sc), float(h[0]) - .04, tilt=(0, math.degrees(math.atan(t)) * .7))
    def canopy(s, y0, y1, x0, x1, n, names, z=None, sc=(.9, 1.3), avoid=()):
        """a belt of trees that closes the view"""
        if 'canopy' in SKIP: return
        g = s.g; k = 0
        while k < n:
            x, y = g.uniform(x0, x1), g.uniform(y0, y1)
            if any(a < x < b and c < y < d for a, b, c, d in avoid): k += .2; continue
            nm = names[int(g.integers(len(names)))]; u = g.uniform(*sc)
            if s.st == 'S':                                                         # paper crowns: no trunk goes through the crown of another tree
                d = s.D[nm]; e = .5 * max(d[3] - d[0], d[4] - d[1]) * u
                if any(math.hypot(x - a, y - b) < .80 * max(e, c) + .25 * min(e, c) for a, b, c in s.crown): k += .04; continue
            s.put(nm, x, y, g.uniform(0, 360), u, z); k += 1
    def town(s, tall=False):
        """trees of the town. In the cool season neither golden shower nor flame tree is in flower: rain tree, bodhi and teak, now and then a flowering thong kwao"""
        if s.st == 'S': return ['RainTree', 'FlameTree', 'GoldenShower', 'BodhiTree']
        return ['RainTree', 'BodhiTree', 'RainTree', 'RainTree', 'BodhiTree', 'RainTree', 'TeakTree']
    def umbrow(s, y, z, i):
        """N: painted umbrellas on a cable across the street, tied to a bamboo post on either footpath"""
        a, b = np.array((-5.7, y, z + .5)), np.array((5.7, y, z + .5)); sag = .42; s.rope(a, b, sag, .011); [s.post(q[0], q[1], q[2] + .1, .12, .035) for q in (a, b)]
        for j in range(3): t = (.22, .5, .78)[j] + .05 * math.sin(i * 3 + j); q = a + (b - a) * t; q[2] -= 4 * sag * t * (1 - t); s.put('BoSangUmbrella_C', q[0], q[1], 0, (.9, .75, 1.)[(i + j) % 3], q[2], tilt=(0, -math.degrees(math.atan(4 * sag * (2 * t - 1) / 11.4))))
    def conc(s, *boxes, z=.128):
        """N and H: grey cement from the back of the footpath to the shop fronts, poured in bays, stained and patched"""
        if s.st == 'S': return
        for x0, x1, y0, y1 in boxes:
            def tint(x, y, z_): a, b = vnoise(np.stack([x * .35, y * .35, 0 * x], 1), 1., 5, 4), vnoise(np.stack([x * 1.6, y * 1.6, 0 * x + 4], 1), 1., 6, 3); j = np.minimum(np.abs((x + 1.5) % 3 - 1.5), np.abs((y + 1.5) % 3 - 1.5)) < .02; return (np.clip(.92 + .45 * a + .22 * b, .35, 1.3) * np.where(j, .45, 1.))[:, None] * np.array(s.pick((1., .98, .94), (.55, .55, .53), 1))
            s.land(lambda x, y: z + .006 * np.sin(x * .7) * np.cos(y * .9) + 0 * x, x0, x1, y0, y1, .25, 'concrete', tint, 'cement')
    def ditchwater(s, x0, x1, y0, y1, z):
        """N and H: a still strip of ditch water, cut to size"""
        X, Y = np.meshgrid(np.linspace(x0, x1, 12), np.linspace(y0, y1, 40), indexing='ij'); O.obj(face_up(grid(np.stack([X, Y, 0 * X + z], -1), 'water', uv=np.stack([X, Y], -1))).cp(c=np.ones((X.size, 3)) * np.array(s.pick((1.75, 1.48, 1.02), (.42, .45, .40), 1))), 'ditchwater', s.st)
    def treebed(s, x, y, r=1.):
        """N and H: a round brick edge with earth and fallen leaves, for a tree that stands in paving"""
        a = np.linspace(0, 2 * np.pi, 49); pr = np.array([(r, 0), (r, .30), (r + .03, .33), (r + .20, .33), (r + .23, .30), (r + .23, 0)]); X = x + pr[:, 0][None] * np.cos(a)[:, None]; Y = y + pr[:, 0][None] * np.sin(a)[:, None]; Z = np.broadcast_to(pr[:, 1], X.shape); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
        p = grid(np.stack([X, Y, Z], -1), 'brick', uv=np.stack([np.broadcast_to(a[:, None] * r, X.shape), np.broadcast_to(L_, X.shape)], -1)).cp(c=np.full((X.size, 3), s.pick(.82, .5, 1))); O.obj(p, 'treebed', s.st); O.obj(p.flip(), 'treebed', s.st) if False else None
        q = np.linspace(0, 1, 9); R_ = q[None] * (r + .02); P = np.stack([x + R_ * np.cos(a)[:, None], y + R_ * np.sin(a)[:, None], np.broadcast_to(.24 + .07 * (1 - q[None] ** 2), (49, 9)) + .02 * np.sin(5 * a)[:, None] * q[None]], -1); O.obj(face_up(grid(P, 'soil', uv=np.stack([P[..., 0], P[..., 1]], -1))), 'treebed', s.st); s.put('LeafLitter', x, y, 40 * x, .55 * r, .30)
    def post_lamp(s): return 'StreetLampLanna' if s.st == 'S' else 'StreetLamp_Lantern' if 'StreetLamp_Lantern' in A.REG else 'StreetLampPlain'      # the golden elephant lamps stand on a few avenues only
    def houses(s): V = [n for n in ('Shophouse_A', 'Shophouse_D', 'Shophouse_C', 'Shophouse_B', 'Shophouse_E', 'Shophouse_F', 'Shophouse_G', 'Shophouse_H', 'Shophouse_I') if n in A.REG]; return (V * 3)[:9]
    def tk(s, other): return other if s.st == 'S' else 'RainTree'
    def backdrop(s, kind='town', r=(66, 84, 104), avoid=(), seed=7, step=12.5, k=1.):
        """nobody looks past the last tree at an empty plain: rings of houses, bamboo, bananas and trees across the view, none on a road or inside another model"""
        if s.st == 'S': return
        g = np.random.default_rng(seed); a0 = math.atan2(s.aim[1], s.aim[0]); half = s.half + .10
        B2 = 'BananaPlant_B' if 'BananaPlant_B' in A.REG else 'BananaPlant'; HS = dict(town=('TeakHouse_City', 'Shophouse_B', 'WoodShop_OldTown', 'Shophouse_D', 'TeakHouse_City', 'Shophouse_C', 'Shophouse_A'), forest=(), field=('KalaeHouse', 'TeakHouse_City', 'RiceBarn', 'WoodShop_OldTown'))[kind]; SH = dict(town=('BananaPlant', 'ArecaPalm', 'Bougainvillea', 'ArecaPalm'), forest=('BambooClump', 'TreeFern', B2, 'BambooClump', 'ArecaPalm'), field=('BambooClump', 'BananaPlant', 'BambooClump', 'ArecaPalm'))[kind]; T = dict(town=s.town(), forest=['TeakTree', 'YangNa_A', 'RainTree'], field=['RainTree', 'TeakTree', 'BodhiTree'])[kind]; ph = dict(town=(.80, .55, .25), forest=(0, 0, 0), field=(.22, .12, .10))[kind]
        free = lambda x, y, m: not any(p[0] - m < x < q[0] + m and p[1] - m < y < q[1] + m for _, p, q, _ in s.solid) and not any(a - m * .5 < x < b + m * .5 and c - m * .5 < y < d + m * .5 for a, b, c, d in avoid)
        for i, d in enumerate(r):
            n = max(3, int(2 * half * d / step))
            for j in range(n):
                a = a0 - half + 2 * half * (j + .5 + g.uniform(-.22, .22)) / n; e = d + g.uniform(-4, 4); x, y = s.cam[0] + e * math.cos(a), s.cam[1] + e * math.sin(a)
                if g.random() < ph[i % 3] and free(x, y, 6.5): s.put(HS[int(g.integers(len(HS)))], x, y, round((math.degrees(a) - 90) / 90) * 90, 1., None if s.z(x, y) == 0 else s.z(x, y), lod=2)
                elif kind == 'town' and i % 3 == 2 and 'Backdrop_ShopRow' in A.REG and g.random() < .5 and free(x, y, 11): s.put('Backdrop_ShopRow', x, y, math.degrees(a) - 90, 1., None if s.z(x, y) == 0 else s.z(x, y), lod=1)
                elif kind != 'forest' and 'Backdrop_Wall' in A.REG and g.random() < .22 and free(x, y, 5): s.put('Backdrop_Wall', x, y, math.degrees(a) - 90, 1., None if s.z(x, y) == 0 else s.z(x, y), lod=1)
                elif g.random() < .55 and free(x, y, 3): s.put(T[int(g.integers(len(T)))], x, y, g.uniform(0, 360), g.uniform(.6, .95), lod=2 if d > 80 else 1)
                for q in range(3):
                    b = a + (q - 1) * step / 3.2 / d; e = d - 8 + g.uniform(-3, 3); x, y = s.cam[0] + e * math.cos(b), s.cam[1] + e * math.sin(b)
                    if free(x, y, 1.2): s.put(SH[int(g.integers(len(SH)))], x, y, g.uniform(0, 360), g.uniform(.8, 1.35) * k, lod=2)
    def lanterns(s, n, box_, seed=3):
        """sky lanterns on their way up"""
        g = np.random.default_rng(seed); lo, hi = np.array(box_[0], float), np.array(box_[1], float)
        for i in range(n): p = lo + (hi - lo) * g.random(3); o = s.put('SkyLantern', p[0], p[1], g.uniform(0, 360), g.uniform(.9, 2.1), p[2], lod=1 if s.st != 'S' else 1, tilt=(g.normal() * 9, g.normal() * 9)); setattr(o, 'visible_shadow', False) if o is not None else None
    def vigil(s, x, y, rz=0., w=120, z=None, sc=1., seed=5):
        """H: a candle rack on which somebody has just lit a row of candles; they are the light"""
        from cm import a_props as P_; g = np.random.default_rng(seed); z = s.z(x, y) if z is None else z; s.put('CandleRack', x, y, rz, sc, z); st = A.S('H', 0); L = 1.30; o = []
        for x_ in np.linspace(-L / 2 + .09, L / 2 - .09, 13):
            if g.random() < .2: continue
            h = g.uniform(.05, .13); q = .43 + .20 * (1 - (2 * x_ / L) ** 2); o += [P_.candle(st, .0062, h, G.np.array((.95, .55, .12)), False, int(g.integers(99))).mv(x_, 0, q), P_.flame(st, .0075, .036).mv(x_, 0, q + h + .006)]
        O.obj(join(o), 'vigil', 'H', (x, y, z), rz, sc); return Q.lamp((x, y, z + .84 * sc), w * 3.2, None, 'H', .16)
    def kept(s, x, y, z, sc=1., rz=0.):
        """H: the one lantern that somebody still looks after, whole and lit (its light is a lamp of its own)"""
        from cm import b_props as B; B.KEPT[0] = True
        try: p = A.build('LannaLantern_B', 'H', 0)
        finally: B.KEPT[0] = False
        me = s.tryme(p, 'LannaLantern_B'); o = O.obj(me, 'LannaLantern_B', 'H', (x, y, z), rz, sc); glowing(o); o.visible_shadow = False; return o
    def hung(s, x, y, w=320, sc=1.3, h=2.75, dx=-.6, dy=.25, g=0.):
        """H: the one lantern on an arm of a bamboo post that somebody has put up; the light starts in it"""
        z = g + h; s.post(x + dx, y + dy, h, g); s.rope((x + dx, y + dy, z - .03), (x, y, z - .09), 0, .014); s.rope((x, y, z - .09), (x, y, z - .73), 0, .005); s.kept(x, y, z - .67, sc, 20); return s.lamp(x, y, z - 1.0, w, bulb=False)
    def lamp(s, x, y, z, w=60, col=None, size=.12, bulb=True):
        if s.st == 'H' and w > 1: w *= 3.2; (s.kept(x, y, z + .85, .85, 25) if bulb and w < 1700 else None)            # the one cared-for light must win against the sky; it is a small paper lantern
        return Q.lamp((x, y, z), w, col, s.st, size)
    def check(s):
        for i, (a, l, h, z) in enumerate(s.solid):
            for b, l2, h2, z2 in s.solid[i + 1:]:
                q = np.minimum(h, h2) - np.maximum(l, l2)
                if q.min() > .35 and abs(z - z2) < 2 and q.prod() > .12 * min((h - l).prod(), (h2 - l2).prod()): print('  overlap', a, b, np.round(q, 1), 'at', np.round((l + h) / 2, 0), flush=True)
def glowing(o, amt=1.):
    """paper that is lit from inside: the warm light shines through it, strongest in the middle of the lantern"""
    me = o.data if o.data.users == 1 else o.data.copy(); o.data = me
    for i, m in enumerate(me.materials):
        if m is None or not any(w in m.name.lower() for w in ('paper', 'cloth', 'silk', 'lumen')): continue
        m = m.copy(); me.materials[i] = m; b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if b is None: continue
        c = b.inputs['Base Color']; e = b.inputs['Emission Color']
        if c.is_linked:
            L = m.node_tree.links; mx = m.node_tree.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; q = [k for k in mx.inputs if k.enabled]; q[0].default_value = 1.; L.new(c.links[0].from_socket, q[1]); q[2].default_value = (1., .50, .17, 1); L.new([k for k in mx.outputs if k.enabled][0], e)
        else: e.default_value = (1., .50, .17, 1)
        b.inputs['Emission Strength'].default_value = 1.6 * amt
def hexcol(x): return tuple(int(x[i:i + 2], 16) / 255 for i in (1, 3, 5))
def lid(seed, amt=1.):
    """H: a closed deck of stratocumulus seen from below: heaped cells, thick parts darker, the side towards the hidden sun a little lighter; no streaks"""
    w = Q.world('H'); T = w.node_tree; N, L = T.nodes, T.links; r = next(n for n in N if n.type == 'VALTORGB'); tc = next(n for n in N if n.type == 'TEX_COORD')
    def M(op, a, b=0., c=0.):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b, c)): L.new(v, n.inputs[i]) if hasattr(v, 'links') else setattr(n.inputs[i], 'default_value', v)
        return n.outputs[0]
    sx = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], sx.inputs[0]); z = M('ADD', M('MAXIMUM', sx.outputs[2], 0.), .20); X, Y = M('DIVIDE', sx.outputs[0], z), M('DIVIDE', sx.outputs[1], z)
    def noise(dx, dy, sc, det, ro):
        c = N.new('ShaderNodeCombineXYZ'); L.new(M('ADD', X, seed * 3.1 + dx), c.inputs[0]); L.new(M('ADD', Y, seed * 1.7 + dy), c.inputs[1]); n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = sc; n.inputs['Detail'].default_value = det; n.inputs['Roughness'].default_value = ro; n.inputs['Distortion'].default_value = 0.; L.new(c.outputs[0], n.inputs['Vector']); return n.outputs[0]
    w1, w2 = noise(3.3, 1.9, 1.1, 4, .55), noise(-2.1, 5.7, 1.1, 4, .55)
    def cells(dx, dy, sc, soft):                                                # heaped cells: distance to the middle of the next heap on the bent plane, with small lumps on it
        c = N.new('ShaderNodeCombineXYZ'); L.new(M('ADD', M('MULTIPLY', M('SUBTRACT', w1, .5), 1.0), M('ADD', X, seed * 2.3 + dx)), c.inputs[0]); L.new(M('MULTIPLY', M('ADD', M('MULTIPLY', M('SUBTRACT', w2, .5), 1.0), M('ADD', Y, seed * 1.3 + dy)), 1.45), c.inputs[1]); n = N.new('ShaderNodeTexVoronoi'); n.feature = 'SMOOTH_F1'; n.inputs['Scale'].default_value = sc; n.inputs['Smoothness'].default_value = soft; n.inputs['Randomness'].default_value = 1.; L.new(c.outputs[0], n.inputs['Vector']); return n.outputs['Distance']
    def ss(v, lo, hi): n = N.new('ShaderNodeMapRange'); n.interpolation_type = 'SMOOTHSTEP'; n.inputs[1].default_value = lo; n.inputs[2].default_value = hi; L.new(v, n.inputs[0]); return n.outputs[0]
    big, a = noise(0, 0, .42, 3, .5), noise(0, 0, 2.6, 9, .60)
    def deck(dx, dy): return M('ADD', M('ADD', M('MULTIPLY', cells(dx, dy, 1.15, .55), .62), M('MULTIPLY', cells(dx + 7, dy + 3, 2.9, .45), .30)), M('MULTIPLY', M('SUBTRACT', noise(dx, dy, 2.6, 9, .60), .5), .62))
    d0, d1 = deck(0, 0), deck(.09, .06); thin = ss(M('ADD', d0, M('MULTIPLY', M('SUBTRACT', big, .5), .9)), .36, .86)
    f = M('ADD', M('ADD', M('MULTIPLY', thin, 1.05), -.46), M('MULTIPLY', M('SUBTRACT', d1, d0), 1.7))        # thick bellies dark, thin seams light, the flanks towards the hidden sun a little lighter
    hz = N.new('ShaderNodeMapRange'); hz.interpolation_type = 'SMOOTHSTEP'; hz.inputs[1].default_value = .02; hz.inputs[2].default_value = .34; L.new(sx.outputs[2], hz.inputs[0]); f = M('MAXIMUM', M('ADD', M('MULTIPLY', M('MULTIPLY', f, hz.outputs[0]), amt), 1.), .35)
    mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'; q = [i for i in mix.inputs if i.enabled]; L.new(M('MULTIPLY', hz.outputs[0], .75), q[0]); q[2].default_value = (.030, .0405, .0445, 1); out = [l.to_socket for l in r.outputs[0].links]; [L.remove(l) for l in list(r.outputs[0].links)]; L.new(r.outputs[0], q[1]); vm = N.new('ShaderNodeVectorMath'); vm.operation = 'SCALE'; L.new([o for o in mix.outputs if o.enabled][0], vm.inputs[0]); L.new(f, vm.inputs['Scale']); [L.new(vm.outputs[0], o) for o in out]
def sky(st, seed=2, amt=1.):
    """clouds in the world: thin evening streaks (N), a low heavy lid (H), long bands like brushed silk (S)"""
    if st == 'H': return lid(seed, amt)
    w = Q.world(st); T = w.node_tree; N, L = T.nodes, T.links; r = next(n for n in N if n.type == 'VALTORGB'); tc = next(n for n in N if n.type == 'TEX_COORD'); sx = N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'], sx.inputs[0]); ad = N.new('ShaderNodeMath'); ad.operation = 'ADD'; ad.inputs[1].default_value = .10; mx = N.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'; mx.inputs[1].default_value = .02; L.new(sx.outputs[2], mx.inputs[0]); L.new(mx.outputs[0], ad.inputs[0]); d = N.new('ShaderNodeVectorMath'); d.operation = 'DIVIDE'; cb = N.new('ShaderNodeCombineXYZ'); [L.new(ad.outputs[0], cb.inputs[i]) for i in range(3)]; L.new(tc.outputs['Generated'], d.inputs[0]); L.new(cb.outputs[0], d.inputs[1]); mp = N.new('ShaderNodeMapping'); mp.inputs['Location'].default_value = (seed * 3.1, seed * 1.7, 0); mp.inputs['Rotation'].default_value = (0, 0, .5); mp.inputs['Scale'].default_value = dict(N=(.55, 1.5, 0), H=(.8, 1.2, 0), S=(1.5, 1.5, 11.))[st]; L.new(d.outputs[0] if st != 'S' else tc.outputs['Generated'], mp.inputs[0]); nt = N.new('ShaderNodeTexNoise'); nt.inputs['Scale'].default_value = dict(N=1.1, H=1.0, S=.8)[st]; nt.inputs['Detail'].default_value = dict(N=9, H=8, S=3.)[st]; nt.inputs['Roughness'].default_value = dict(N=.56, H=.55, S=.4)[st]; nt.inputs['Distortion'].default_value = dict(N=.35, H=.5, S=.25)[st]; L.new(mp.outputs[0], nt.inputs['Vector'])
    cr = N.new('ShaderNodeMapRange'); cr.interpolation_type = 'SMOOTHSTEP'; lo, hi, mxv = dict(N=(.50, .78, .80), H=(.36, .70, .85), S=(.52, .70, .62))[st]; cr.inputs[1].default_value = lo; cr.inputs[2].default_value = hi; cr.inputs[4].default_value = mxv * amt; L.new(nt.outputs[0], cr.inputs[0]); hz = N.new('ShaderNodeMapRange'); hz.interpolation_type = 'SMOOTHSTEP'; hz.inputs[1].default_value = .015; hz.inputs[2].default_value = .17; L.new(sx.outputs[2], hz.inputs[0]); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L.new(cr.outputs[0], mu.inputs[0]); L.new(hz.outputs[0], mu.inputs[1]); mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'; q = [i for i in mix.inputs if i.enabled]; L.new(mu.outputs[0], q[0]); q[2].default_value = (*dict(N=(.92, .91, .89), H=(.050, .066, .070), S=(.80, .34, .36))[st], 1); out = [l.to_socket for l in r.outputs[0].links]; [L.remove(l) for l in list(r.outputs[0].links)]; L.new(r.outputs[0], q[1]); m = [o for o in mix.outputs if o.enabled][0]; [L.new(m, o) for o in out]
SC = {}
def scene(name, cam, to, lens, fog=1., **k):
    def d(f): SC[name] = dict(fn=f, cam=cam, to=to, lens=lens, fog=fog, **k); return f
    return d
from cm import places                                                            # noqa: fills SC through the hook below
places.register(scene, SC)
def dark(st):
    """horror: nobody pays the electricity any more. Tubes, signs and white globes are off; only warm flames (glow) burn"""
    if st != 'H': return
    for n in ('glowcold', 'glowwhite', 'glowred'):
        m = bpy.data.materials.get(f'MI_CM_H_{n}')
        if m: b = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'); b.inputs['Emission Strength'].default_value = 0.; b.inputs['Base Color'].default_value = (.16, .17, .15, 1); b.inputs['Roughness'].default_value = .35
def build(st, name, kw):
    Q.clear(); t = time.time(); A.load(); d = SC[name]; v = lambda k, q: [float(x) for x in kw[k].split(',')] if k in kw else (q[st] if isinstance(q, dict) else q); cam, to = v('cam', d['cam']), v('to', d['to']); lens = float(kw.get('lens', d['lens'][st] if isinstance(d['lens'], dict) else d['lens'])); O.FOGK[0] = float(kw.get('fog', d['fog'][st] if isinstance(d['fog'], dict) else d['fog'])); O.MIST[0] = d.get('mist', {}).get(st); s = Scene(st, cam); s.aim = np.array([to[0] - cam[0], to[1] - cam[1]], float); s.aim /= max(np.linalg.norm(s.aim), 1e-6); s.half = math.atan(18 / lens) + .16; i = list(SC).index(name); sky(st, d.get('sky', 2 + 5.3 * i), (.85, 1., .6, .95, .75)[i % 5]); sn = d.get('sun', {}).get(st, []) if isinstance(d.get('sun', {}), dict) else d['sun']; Q.sun(st, *sn); [setattr(o.data, 'specular_factor', .22 if st == 'N' and False else .05) for o in bpy.data.objects if st == 'H' and o.type == 'LIGHT' and o.data.type == 'SUN']; d['fn'](s); dark(st); s.check(); c = Q.cam(cam, to, lens); print(st, name, 'objects', s.n, 'meshes', len(s.M), 'tris %.1fM' % (s.tris / 1e6), 'unique %.1fM' % (sum(t for _, t in s.M.values()) / 1e6), 'built', round(time.time() - t), 's', flush=True); print('  heaviest:', ', '.join(f'{a} {b}: {c / 1e6:.1f}M' for (a, b), c in sorted(s.cnt.items(), key=lambda q: -q[1])[:7]), flush=True); return s, c
if __name__ == '__main__':
    kw = dict(x.split('=', 1) for x in ARG if '=' in x); st, name, path = [x for x in ARG if '=' not in x][:3]
    for k in st:
        s, c = build(k, name, kw); os.makedirs('work/used', exist_ok=True); json.dump(dict(models=sorted({q[0].split('#')[0] for q in s.M}), mats=sorted({m.name.split('.')[0] for m in bpy.data.materials if m.users and m.name.startswith('MI_CM_')})), open(f'work/used/{name}_{k}.json', 'w'))
        if 'only' in kw: continue
        gate(); t = time.time(); p = path.replace('@', k); EX = dict(N=-.36, H=1.92, S=.68)[k] + SC[name].get('ev', {}).get(k, 0); Q.render(os.path.abspath(p), int(kw.get('w', 960)), int(kw.get('h', 540)), int(kw.get('spp', 24)), float(kw.get('expo', EX)), eng=kw.get('eng', 'BLENDER_EEVEE')); print('done', p, round(time.time() - t), 's', flush=True)
