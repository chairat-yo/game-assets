"""Turns any registered asset into Blender objects (solid part + shadow-less leaves part) and caches the meshes for instancing."""
import bpy, numpy as np, math, os, importlib
from mathutils import Vector, Matrix
from .core import *
from . import core, geo
MODS = ('props_a', 'props_b', 'props_c', 'env_a', 'env_b', 'props_d', 'props_e')
def reg():
    R = {}
    for m in MODS:
        if os.path.exists(os.path.join(os.path.dirname(__file__), m + '.py')):
            for k, v in importlib.import_module('tg.' + m).REG.items(): R[k] = dict(v, mod=m)
    return R
_R = None
def info(i):
    global _R
    _R = _R or reg(); return _R[i]
def make(i, coll=None, name=None):
    """-> [solid, leaves]; missing parts are left out. Leaves object is parented to the solid."""
    r = info(i); m = r['fn'](); n = name or i
    if not isinstance(m, tuple): return [build(n, m, r['ol'], r['ao'], coll)]
    s, l = m; out = []
    if len(s.f): out.append(build(n, s, r['ol'], r['ao'], coll))
    if len(l.f):
        o = build(n + '_leaves' if len(s.f) else n, l, r.get('lol', r['ol']), 0, coll); o.visible_shadow = False; out.append(o)
        if len(s.f): o.parent = out[0]
    return out
def sheet(groups, path, cols, W=1600, cell=1.12, view=(.42, -1, .42), bg=('#dfeeea', '#f2f0dc'), samples=16):
    n = len(groups); rows = -(-n // cols); d = Vector(view).normalized(); q = d.to_track_quat('Z', 'Y'); X, Y = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0)); bpy.context.view_layer.update()
    for i, g in enumerate(groups):
        pts = np.array([(x.matrix_world @ Vector(c))[:] for x in g for c in x.bound_box]); lo, hi = pts.min(0), pts.max(0); C = Vector((lo + hi) / 2); ex = max(np.ptp(pts @ np.array(X)), np.ptp(pts @ np.array(Y))); k = 1 / ex; r, c_ = divmod(i, cols)
        T = Matrix.Translation(X * ((c_ - (cols - 1) / 2) * cell) - Y * ((r - (rows - 1) / 2) * cell)) @ Matrix.Scale(k, 4) @ Matrix.Translation(-C); g[0].matrix_world = T @ g[0].matrix_world
    stage(bg, res=(W, int(W * rows / cols)), samples=samples); camera(d * 50, (0, 0, 0), ortho=max(cols, rows) * cell if cols >= rows else rows * cell); render(path)
class Kid: pass
def kid(name, coll=None):
    """Append a cached kid (rig, body, face, outline)."""
    p = os.path.join(ROOT, 'build', f'kid_{name}.blend')
    with bpy.data.libraries.load(p) as (a, b): b.objects = list(a.objects)
    canon(b.objects); k = Kid(); k.name = name
    for o in b.objects:
        (coll or bpy.context.scene.collection).objects.link(o); o.animation_data_clear()
        if o.type == 'ARMATURE': k.rig = o
        elif 'face' in o.name: k.face = o
        elif 'outline' in o.name: k.hull = o; o.visible_shadow = False
        else: k.body = o
    return k
