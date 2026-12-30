"""moving pictures. SCRIPT=loop.py ./scene.sh <style> <scene> work/lp/<name>_@ n=192 f0=0 f1=192 w=1280 h=720 spp=24 [arc=.10 rise=.03 push=.05]
A slow camera swing that ends where it began; leaves sway, flags turn, lanterns and boats bob, water slides by whole texture tiles, so frame n equals frame 0."""
import sys, os, math, time, numpy as np, bpy
from mathutils import Vector
import scene as SCN
from cm import stage as Q
ARG = sys.argv[sys.argv.index('--') + 1:]; kw = dict(x.split('=', 1) for x in ARG if '=' in x); st, name, path = [x for x in ARG if '=' not in x][:3]; F = lambda k, d: float(kw.get(k, d)); n = int(F('n', 192)); f0, f1 = int(F('f0', 0)), int(F('f1', n)); TAU = 2 * math.pi
TREE = ('YangNa', 'RainTree', 'BodhiTree', 'BanyanTree', 'TeakTree', 'KhasiPine', 'Cherry', 'GoldenShower', 'FlameTree', 'Frangipani', 'CoconutPalm', 'SugarPalm', 'ArecaPalm', 'Bamboo', 'BananaPlant', 'TreeFern'); GRASS = ('GrassTuft', 'WildFlowers', 'FernCluster', 'LotusFlower', 'Verbena', 'RicePatch', 'Marigold')
def flow(m, du, dv):
    """slide all textures of a material by whole tiles during the loop"""
    T = m.node_tree; N, L = T.nodes, T.links; uv = N.new('ShaderNodeUVMap'); mp = N.new('ShaderNodeMapping'); L.new(uv.outputs[0], mp.inputs[0])
    for x in list(N):
        if x.type == 'TEX_IMAGE': L.new(mp.outputs[0], x.inputs[0])
    return lambda t: setattr(mp.inputs['Location'], 'default_value', (-du * t, -dv * t, 0))
def veil(m, cycles):
    """white water on cards: the picture slides down a third of the card and fades into a second copy half a beat later, so no edge and no jump is seen; puffs of spray only breathe"""
    T = m.node_tree; N, L = T.nodes, T.links; A = next((x for x in N if x.type == 'TEX_IMAGE' and x.image and '_BC' in x.image.name), None)
    if A is None: return lambda t: None
    ends = [(o, [l.to_socket for l in A.outputs[o].links]) for o in (0, 1)]; uv = N.new('ShaderNodeUVMap'); sx = N.new('ShaderNodeSeparateXYZ'); L.new(uv.outputs[0], sx.inputs[0]); gt = N.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = .75; L.new(sx.outputs[0], gt.inputs[0]); amp = N.new('ShaderNodeMapRange'); L.new(gt.outputs[0], amp.inputs[0]); amp.inputs[3].default_value = .34; amp.inputs[4].default_value = .035
    B = N.new('ShaderNodeTexImage'); B.image = A.image; B.interpolation = A.interpolation; V = []
    for x in (A, B):
        v = N.new('ShaderNodeValue'); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L.new(v.outputs[0], mu.inputs[0]); L.new(amp.outputs[0], mu.inputs[1]); ad = N.new('ShaderNodeMath'); ad.operation = 'ADD'; L.new(sx.outputs[1], ad.inputs[0]); L.new(mu.outputs[0], ad.inputs[1]); cb = N.new('ShaderNodeCombineXYZ'); L.new(sx.outputs[0], cb.inputs[0]); L.new(ad.outputs[0], cb.inputs[1]); L.new(cb.outputs[0], x.inputs[0]); V.append(v)
    w = N.new('ShaderNodeValue')
    for o, E in ends:
        mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA' if o == 0 else 'FLOAT'; q = [i for i in mx.inputs if i.enabled]; L.new(w.outputs[0], q[0]); L.new(A.outputs[o], q[1]); L.new(B.outputs[o], q[2]); r = [i for i in mx.outputs if i.enabled][0]; [L.new(r, e) for e in E]
    def f(t): p = (t * cycles) % 1; V[0].outputs[0].default_value = p - .5; V[1].outputs[0].default_value = (p + .5) % 1 - .5; w.outputs[0].default_value = abs(2 * p - 1)
    return f
def setup(st):
    g = np.random.default_rng(5); act = []
    for o in list(bpy.context.scene.objects):
        b = o.name.split('.')[0]; r = o.rotation_euler.copy(); l = o.location.copy(); a, q = g.uniform(0, TAU), int(g.integers(1, 3))
        def add(f, o=o): act.append(f)
        if b.startswith('SkyLantern'):
            w = g.uniform(.25, .7); add(lambda t, o=o, l=l, r=r, a=a, w=w: (setattr(o, 'location', l + Vector((.5 * w * math.sin(TAU * t + a), .3 * w * math.cos(TAU * t + a * 2), w * math.sin(TAU * t + a * 3)))), setattr(o, 'rotation_euler', (r[0] + .05 * math.sin(TAU * t + a), r[1] + .05 * math.cos(TAU * t + a), r[2] + .10 * math.sin(TAU * t + a)))))
        elif b.startswith('Tung') and st != 'H': add(lambda t, o=o, r=r, a=a, q=q: setattr(o, 'rotation_euler', (r[0], r[1], r[2] + math.radians(5) * (math.sin(TAU * t + a) + .4 * math.sin(TAU * t * (q + 1) + a * 2)))))
        elif b.startswith(TREE) and 'Dead' not in b: k = math.radians(.35 if st != 'H' else .15); add(lambda t, o=o, r=r, a=l.x * .08, q=q, k=k: setattr(o, 'rotation_euler', (r[0] + k * .5 * math.sin(TAU * t * q + a), r[1] + k * (math.sin(TAU * t - a) + .4 * math.sin(TAU * t * (q + 1) + a)), r[2])))
        elif b.startswith(GRASS): add(lambda t, o=o, r=r, a=l.x * .35, q=q: setattr(o, 'rotation_euler', (r[0], r[1] + math.radians(1.6) * (math.sin(TAU * t * 2 - a) + .5 * math.sin(TAU * t * (q + 2) + a)), r[2])))
        elif b.startswith(('Krathong', 'ScorpionTailBoat', 'BoatB', 'WaterHyacinth', 'LotusPads')): h = .012 if b.startswith(('Lotus', 'Water', 'Krathong')) else .03; add(lambda t, o=o, l=l, r=r, a=a, h=h: (setattr(o, 'location', l + Vector((0, 0, h * math.sin(TAU * t * 2 + a)))), setattr(o, 'rotation_euler', (r[0] + .02 * math.sin(TAU * t * 2 + a * 2), r[1] + .02 * math.sin(TAU * t + a), r[2] + .02 * math.sin(TAU * t + a)))))
    for m in bpy.data.materials:
        b = m.name.split('_')[-1]
        if b == 'water': act.append(flow(m, 0, 1))
        elif b == 'foam': act.append(flow(m, 0, 2))
        elif b in ('brookwater', 'paddywater', 'brookfoam'): act.append(flow(m, 0, dict(brookwater=2, paddywater=0, brookfoam=2)[b]))
        elif b == 'frothwater': act.append(flow(m, 0, 3))
        elif b == 'mistveil': act.append(veil(m, 12))
    return act
s, c = SCN.build(st, name, kw); d = SCN.SC[name]; v = lambda k: np.array([float(x) for x in kw[k].split(',')] if k in kw else (d[k][st] if isinstance(d[k], dict) else d[k]), float); eye, to = v('cam'), v('to'); u = to - eye; L = np.linalg.norm(u[:2]); right = np.array([u[1], -u[0], 0]) / L; fw = np.array([u[0], u[1], 0]) / L; act = setup(st); ex = float(kw.get('expo', dict(N=-.36, H=1.92, S=.68)[st] + d.get('ev', {}).get(st, 0))); out = os.path.abspath(path.replace('@', st)); os.makedirs(out, exist_ok=True); sc = bpy.context.scene; t0 = time.time()
A_, U_, P_ = F('arc', .10) * L, F('rise', .02) * L, F('push', .05) * L
for i in range(f0, f1, int(F('step', 1))):
    f = f'{out}/{i:04d}.jpg'
    if os.path.exists(f): continue
    t = i / n; e = eye + right * A_ * math.sin(TAU * t) + fw * P_ * (1 - math.cos(TAU * t)) + np.array([0, 0, U_ * (1 - math.cos(TAU * t))]); c.location = e; c.rotation_euler = (Vector(to) - Vector(e)).to_track_quat('-Z', 'Y').to_euler(); [a(t) for a in act]; t1 = time.time(); Q.render(f, int(F('w', 1280)), int(F('h', 720)), int(F('spp', 24)), ex, eng='BLENDER_EEVEE'); print('frame', i, round(time.time() - t1, 1), 's', flush=True)
