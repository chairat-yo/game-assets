"""Turns the cage into finished game meshes (LOD0-2) with UVs, weights and face shapes."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
from cage import *
from rig import *

PARTS = ["skin", "mouth", "inner_ear", "nostril", "eye", "tooth", "tongue", "nail", "toe", "tuft"]
# UV tiles for the small pieces: name -> relative size on the texture sheet
EYE_UV = .72    # the eye tile is stretched so the iris gets more pixels than the hidden back of the ball
TILES = dict(eye=.175, tooth=.050, tongue=.085, nail=.045, toe=.070)
_uv_cache = None


def uv_layout():
    """Unwrap once, on the adult, and reuse it so skins can be swapped between characters."""
    global _uv_cache
    if _uv_cache: return _uv_cache
    g = Cage(CHARACTERS["capy_adult"]); T = g.T; seam = set()
    def cut(ids, closed=False):
        ids = [i for i in ids]
        for a, b in zip(ids, ids[1:] + (ids[:1] if closed else [])):
            if a >= 0 and b >= 0: seam.add(frozenset((a, b)))
    cut(list(T[0]), True); cut(list(T[11]), True); cut([T[r, 10] for r in range(22)])
    cut([g.G[4][3], g.G[3][3]]); cut([g.G[3][3], g.mouth_loops[0][16], g.mouth_loops[1][16], g.mouth_loops[2][16], g.mouth_loops[3][16]])
    cut(g.mouth_loops[3], True)
    for i in (4, 16): cut(g.nostril_ids[i:i + 4], True)       # nostril pockets get their own island
    for q in (0, 10, 11, 21): cut([l[q] for l in g.mouth_loops[3:]])
    for (name, sx), L in g.leg_rings.items():
        ring = g.patch_ring(T, FRONT if name == "front" else HIND, LEG_K, sx)
        cut(ring, True); cut([ring[4]] + [l[4] for l in L]); cut(L[-1], True)
    for sx in (1, -1):
        E = g.ear_loops[sx]["loops"]; cut(E[0], True); cut([l[7] for l in E[:4]]); cut(E[3], True)
        cut(g.eye_loops[sx]["loops"][4], True)
    me = bpy.data.meshes.new("uv"); bm = bmesh.new()
    vs = [bm.verts.new(p) for p in g.p]; fs = [bm.faces.new([vs[i] for i in f]) for f in g.f]
    bm.verts.index_update()
    for e in bm.edges: e.seam = frozenset((e.verts[0].index, e.verts[1].index)) in seam
    tiles = {}
    for n, z in TILES.items():
        q = [bm.verts.new((x, 5, y)) for x, y in ((0, 0), (z, 0), (z, z), (0, z))]; tiles[n] = bm.faces.new(q)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("uv", me); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    me.uv_layers.new(name="UVMap"); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.004); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.zeros(len(me.loops) * 2); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 4, 2)
    n = len(g.f); area = lambda q: .5 * abs(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])) + .5 * abs(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]))
    P = g.p[np.array(g.f)]; a3 = .5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) + .5 * np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]), axis=1)
    # the face gets more texture than the belly
    comp = islands(g.f, seam); dens = np.sqrt(area(uv[:n]).sum() / a3.sum())
    for c in set(comp):
        m = comp == c; cen = uv[:n][m].mean((0, 1)); parts = {g.part[i] for i in np.where(m)[0]}
        zc = P[m].mean((0, 1)); boost = 1.45 if zc[1] < -.33 and zc[2] > .45 else .8 if parts <= {"mouth"} else 1
        if P[m][..., 2].max() < .001: boost = .55
        uv[:n][m] = (uv[:n][m] - cen) * boost + cen
    for i, z in enumerate(TILES.values()): uv[n + i] = A([[0, 0], [1, 0], [1, 1], [0, 1]]) * z * dens * 1.25 + 3 + i
    me.uv_layers[0].data.foreach_set("uv", uv.ravel())
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=.006, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    me.uv_layers[0].data.foreach_get("uv", (u := np.zeros(len(me.loops) * 2))); u = u.reshape(-1, 4, 2)
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    _uv_cache = (u[:n], {k: u[n + i] for i, k in enumerate(TILES)}); return _uv_cache


def islands(F, seam):
    par = list(range(len(F))); by = {}
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i, f in enumerate(F):
        for j in range(4):
            e = frozenset((f[j], f[(j + 1) % 4]))
            if e in seam: continue
            if e in by: par[find(i)] = find(by[e])
            by[e] = i
    return A([find(i) for i in range(len(F))])


# ------------------------------------------------------------ small pieces
def ball(nu, nv, front=1.0):
    """Sphere whose pole is +Z, with an azimuthal UV (pole in the middle)."""
    v = [(0, 0, 1)]; uv = [(.5, .5)]; f = []
    for j in range(1, nv):
        a = math.pi * j / nv * front
        for i in range(nu):
            b = 2 * math.pi * i / nu; v.append((math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)))
            r = .485 * j / (nv - 1); uv.append((.5 + r * math.cos(b), .5 + r * math.sin(b)))
    for i in range(nu): f.append((0, 1 + i, 1 + (i + 1) % nu))
    for j in range(nv - 2):
        for i in range(nu):
            a, b = 1 + j * nu, 1 + (j + 1) * nu; k = (i + 1) % nu; f.append((a + i, b + i, b + k, a + k))
    return A(v, float), A(uv, float), f


def pieces(C, lod):
    """Eyes, teeth, tongue and nails: (part, verts, uvs, faces, weights)."""
    s = scale_of(C); out = []; mz, mh, _ = C["muzzle"]; mzf = mz[1] - mh[1]
    e, er = C["eye"]; d = A(C["eye_dir"], float); d /= np.linalg.norm(d)
    nu, nv = ((24, 11), (14, 7), (10, 5))[lod]
    for t, sx in (("L", 1), ("R", -1)):
        f = d * A([sx, 1, 1]); side = np.cross([0, 0, 1], f); side /= np.linalg.norm(side); up = np.cross(f, side)
        v, uv, fc = ball(nu, nv, .74); k = uv - .5; r = np.linalg.norm(k, axis=1, keepdims=True) / .485 + 1e-9; uv = .5 + k * r ** (EYE_UV - 1)
        out.append(("eye", A(e) * A([sx, 1, 1]) + (v[:, :1] * side + v[:, 1:2] * up + v[:, 2:] * f) * er, uv, fc, {f"eye_{t}": 1}))
    if lod == 2: return out
    nu, nv = ((8, 6), (6, 4))[lod]
    def box(part, c, h, w, round_=.55):
        v, uv, fc = ball(nu if nu % 4 == 0 else 8, nv); q = np.sign(v) * np.abs(v) ** round_
        v = A(c, float) + q[:, [0, 2, 1]] * A([1, -1, 1]) * A(h, float); out.append((part, v, uv, fc, w))
    lip = lambda z: float(mz[1] - march(lambda p: surface(C, p, "torso"), A([[0, mz[1], z]]), A([[0, -1., 0]]), .5)[0])   # front of the snout at height z
    f0, f1 = lip(C["mouth_z"] + .012 * s), lip(C["mouth_z"] - .018 * s)
    for sx in (1, -1):
        box("tooth", (.0150 * s * sx, f0 + .031 * s, C["mouth_z"] + .018 * s), (.0140 * s, .009 * s, .0190 * s), {"head": 1})
        box("tooth", (.0105 * s * sx, f1 + .031 * s, C["mouth_z"] - .010 * s), (.0098 * s, .007 * s, .014 * s), {"jaw": 1})
    v, uv, fc = ball(12 if lod == 0 else 8, 8 if lod == 0 else 5)
    c = A([0, f1 + .105 * s, C["mouth_z"] - .0095 * s])
    v = c + v[:, [0, 1, 2]] * A([.040, .072, .0105]) * s
    tw = np.clip((c[1] - v[:, 1]) / (.10 * s) + .35, 0, 1); out.append(("tongue", v, uv, fc, {"tongue": tw, "jaw": 1 - tw}))
    for which, bone in (("front", "fingers"), ("hind", "toes")):
        for t, sx in (("L", 1), ("R", -1)):
            for cx, cy, u, tr in toe_layout(C, which):
                def add(part, size, c, r, flat):
                    v, uv, fc = ball(*size); q = v[:, [0, 2, 1]] * A([1, -1, 1])          # pole faces forward
                    a = -.30 * u; q = q * A(r); q = np.stack([q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a), q[:, 2]], 1)
                    v = A(c) + q; v[:, 2] = np.maximum(v[:, 2], flat); v[:, 0] *= sx
                    out.append((part, v, uv, [f[::-1] for f in fc] if sx < 0 else fc, {f"{bone}_{t}": 1}))
                add("toe", (8, 7) if lod == 0 else (6, 4), (cx, cy, tr * .78), (tr * .98, tr * 1.45, tr * .84), 0)
                add("nail", (8, 6) if lod == 0 else (6, 4), (cx - .30 * u * tr * -1.0, cy - tr * 1.18, tr * .74), (tr * .42, tr * .60, tr * .36), .0015 * s)
    return out


# ------------------------------------------------------------- face shapes
def shape_offsets(C, P, lid, eye_info, corner, J, line):
    """Offsets for every face shape. lid is 0..1, how much a vertex belongs to the lids."""
    s = scale_of(C); D = {f: np.zeros_like(P) for f in FACE}
    ball_ = lambda c, r: (lambda f: f * f * (3 - 2 * f))(np.clip(1 - np.linalg.norm(P - A(c), axis=1) / r, 0, 1))[:, None]
    for sx, t in ((1, "L"), (-1, "R")):
        E = eye_info[sx]; q = P - E["c"]; on = (lid > 0) & (P[:, 0] * sx > 0); r = E["r"]
        S, U, F = q @ E["side"], q @ E["up"], q @ E["f"]; m = np.hypot(U, F); ph = np.arctan2(U, F)
        half = 1.02 * r; x = np.clip(np.abs(S) / half, 0, 1)
        def roll(line, top, bottom, grow):
            """Slide the lids over the eyeball to a target line (radians)."""
            w = lid * np.where(ph > line, top, bottom); p2 = ph + (line - ph) * w
            rad = np.sqrt(S * S + m * m) / r; need = np.maximum(rad, 1.055 + .035 * (1 - np.clip(lid * 1.0, 0, 1))) if grow else rad
            m2 = np.sqrt(np.maximum((need * r) ** 2 - S * S, (m * .9) ** 2)); m2 = np.where((lid > .98) & (rad < 1.0), m, m2)
            n = E["side"] * S[:, None] + E["up"] * (m2 * np.sin(p2))[:, None] + E["f"] * (m2 * np.cos(p2))[:, None]
            return np.where(on[:, None], n - q, 0)
        D[f"blink_{t}"] = roll(np.radians(-9 + 8 * x ** 2), 1.0, 1.0, True)
        D[f"happy_{t}"] = roll(np.radians(14 - 26 * x ** 2), 1.0, 1.0, True) + ball_(E["c"] - E["up"] * r * 1.6, .10 * s) * A([0, 0, .010 * s]) * (lid < .01)[:, None]
        D["wide_eyes"] += np.where(on[:, None], roll(np.radians(np.where(ph > 0, 62, -52)) * (1 - .3 * x), .55, .4, False), 0)
        b = A(C["brow"][0]) * A([sx, 1, 1]); above = np.clip(1 - lid * 1.2, 0, 1)[:, None]; inner = np.clip(.5 - S * -np.sign(E["side"][1]) / r * .5, 0, 1)
        D["brow_up"] += ball_(b + A([.012 * sx * s, 0, .02 * s]), .125 * s) * A([0, -.004 * s, .029 * s]) * above + roll(np.radians(68), .85, 0, False)
        D["brow_down"] += ball_(b + A([0, -.01 * s, .02 * s]), .13 * s) * A([-.006 * s * sx, -.012 * s, -.028 * s]) * above + roll(np.radians(16), .85, 0, True)
        co = corner * A([sx, 1, 1]); near = ball_(co, .085 * s); wide = ball_(co, .13 * s)
        D["smile"] += ball_(co + A([.03 * sx, .05, .05]) * s, .10 * s) * A([.012 * sx, -.004, .012]) * s
        D["frown"] += ball_(co, .12 * s) * A([.004 * sx, .002, -.031]) * s
        k, kr = C["cheek"]; ck = A(((k[0] + kr * .70) * sx, k[1] - .05 * s, k[2] - .01 * s)); D["puff"] += ball_(ck, .17 * s) * A([.058 * sx, -.016, .006]) * s + ball_(co, .10 * s) * A([.012 * sx, -.004, 0]) * s
    mz, mh, _ = C["muzzle"]; mid = A([0, corner[1], C["mouth_z"]]); xw = np.clip(1 - (P[:, 0] / (abs(corner[0]) * 1.15)) ** 2, 0, 1)[:, None]; f = A([0, mz[1] - mh[1], C["mouth_z"]]); lip = ball_(f, .13 * s); J = J[:, None]
    D["frown"] += lip * xw * A([0, 0, .015]) * s
    # shapes that slide along the lip line itself, so the opening is an oval and never a beak
    ln = np.concatenate([line[:-1] + (line[1:] - line[:-1]) * k for k in (0, .25, .5, .75)]); dl = np.concatenate([np.linalg.norm(P[i:i + 500, None] - ln[None], axis=2).min(1) for i in range(0, len(P), 500)])
    near = lambda r: (lambda f: (f * f * (3 - 2 * f))[:, None])(np.clip(1 - dl / (r * s), 0, 1)); u = np.clip(np.abs(P[:, 0]) / abs(corner[0]), 0, 1.2)[:, None]; X = P[:, :1]; ov = np.sqrt(np.maximum(1 - np.minimum(u, 1) ** 2, 0))
    D["mouth_o"] += near(.075) * ((A([0, -.006, .005]) * (1 - J) + A([0, -.002, -.040]) * J) * ov * s - X * A([.30, 0, 0]))
    D["smile"] += near(.125) * (A([0, 0, .025]) * s * np.minimum(u, 1) ** 2 + X * A([.10, 0, 0]))
    D["lips_part"] += lip * xw * (A([0, -.003, .013]) * (1 - J) + A([0, 0, -.006]) * J) * s
    for f in FACE:
        for sx in (1, -1):
            E = eye_info[sx]; q = P + D[f] - E["c"]; r = np.linalg.norm(q, axis=1); on = (P[:, 0] * sx > 0) & (lid < .98) & (r < 1.05 * E["r"]) & (np.linalg.norm(P - E["c"], axis=1) >= r)
            D[f][on] += q[on] * (1.05 * E["r"] / r[on] - 1)[:, None]
    return D


# ---------------------------------------------------------------- assembly
def tufts(C, P, F, U, part, W, at, lod):
    """Shaggy fur: slim tapered strands in small clumps, lying along the hair flow.
    They borrow UVs, weights, normals and face shapes from the skin right under
    each point, so colour, light and motion always match the body."""
    if lod == 2: return None
    s = scale_of(C); rng = np.random.default_rng(11); f = lambda p: surface(C, p); st = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1)[:, None]
    ok = [i for i, p in enumerate(part) if p == "skin"]; Q = P[np.array([F[i] for i in ok])]; cen = Q.mean(1); nrm = gradient(f, cen)
    ey, z0 = C["eye"][0][1], C["front"][2] * .56; ny, sy = C["neck"][0][1], C["skull"][0][1]
    lidf = np.array([at["lid"][list(F[i])].max() for i in ok]); den = np.ones(len(ok)); head = (cen[:, 2] > C["chin"][0][2] - .055 * s)
    den[(cen[:, 1] < ey + .030 * s) & head] = 0; den[lidf > 0] = 0; den[cen[:, 2] < z0] = 0; den[nrm[:, 2] < -.72] = 0; den[cen[:, 0] < .010 * s] = 0
    den[np.linalg.norm(cen - A(C["eye"][0]), axis=1) < C["eye"][1] * 2.0] = 0
    den[(cen[:, 1] < C["ear"][0][1] + .05 * s) & (cen[:, 0] < .050 * s) & (cen[:, 2] > C["skull"][0][2])] = 0
    den[np.linalg.norm(cen - A(C["ear"][0]), axis=1) < C["ear"][1] * 1.45] = 0
    face = np.clip((cen[:, 1] - ey - .02 * s) / (.17 * s), 0, 1); face = np.where(head, face, 1)       # short hair near the face, long on the body
    ruff = np.exp(-((cen[:, 1] - ny - .02 * s) / (.10 * s)) ** 2) + np.exp(-((cen[:, 1] - C["rump"][0][1] - .12 * s) / (.12 * s)) ** 2)
    T = np.zeros(0, int)
    for i in rng.permutation(np.where(den > 0)[0]):
        r = (.030 + .022 * face[i] - .006 * min(ruff[i], 1)) * s * (1 if lod == 0 else 1.28)
        if not len(T) or ((cen[T] - cen[i]) ** 2).sum(1).min() > r * r: T = np.append(T, i)
    K_ = 3 if lod == 0 else 1; T = np.repeat(T, K_); n = len(T); fan = np.tile([0, -1, 1][:K_], n // K_)[:, None]; n0 = nrm[T]; c = cen[T]; fc_ = face[T][:, None]
    up = np.interp(-c[:, 1], [-C["rump"][0][1], -ny], [C["rump"][0][2], C["neck"][0][2]]); hd = st(ny + .02 * s, sy, c[:, 1])
    down = .75 + 1.1 * np.clip((up + .06 * s - c[:, 2]) / (.20 * s), 0, 1)
    flow = np.stack([0 * down, 1 + 0 * down, -down], 1) * (1 - hd) + A([.22, 1, -.55]) * hd + np.repeat(rng.normal(0, .13, (n // K_, 3)), K_, 0)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True); flow = unit(flow - n0 * (flow * n0).sum(1, keepdims=True)); sd = np.cross(n0, flow)
    flow = unit(flow + sd * fan * (.20 + .10 * rng.random((n, 1)))); sd = np.cross(n0, flow)
    c = c + sd * fan * .0085 * s + flow * (fan == 0) * .010 * s
    ln = (.105 + .050 * rng.random((n, 1)) + .022 * np.minimum(ruff[T], 1)[:, None]) * (.34 + .66 * fc_) * (.60 + .40 * st(z0, z0 + .12 * s, c[:, 2])) * np.where(fan == 0, 1, .78) * s
    wd = ln * (.088 + .030 * rng.random((n, 1))) * (1.35 - .35 * fc_) * (1 if lod == 0 else 1.3); ts = (0, .34, .70, 1.0); base = project(f, np.concatenate([c + flow * ln * t for t in ts]), 4).reshape(4, n, 3); col = []
    for q, (w, h) in enumerate(((.75, -.035), (1.0, .040), (.66, .055))):
        for k in (-1, 1): col.append(base[q] + sd * k * w * wd + n0 * ln * h)
    col.append(base[3] + n0 * ln * .035); col = np.stack(col, 1); m_ = 7                          # n x 7 x 3
    UV = U.reshape(-1, 4, 2)[ok]; near = lambda p: ((p[:, None] - cen[None]) ** 2).sum(-1).argmin(1); c0 = UV[T].mean(1); c1 = UV[near(base[2])].mean(1)
    a, b = UV[T, 1] - UV[T, 0], UV[T, 3] - UV[T, 0]; dl = np.linalg.norm(c1 - c0, axis=1); bad = (dl > .09) | (dl < .004); jit = (UV[T, 2] - UV[T, 0]) * rng.uniform(-.35, .35, (n, 1))
    c0[bad] -= b[bad] * .16; c1[bad] = c0[bad] + b[bad] * .32; jit[bad] *= .3; jit *= 1 if lod == 0 else .3; dr = unit(c1 - c0); e = np.stack([-dr[:, 1], dr[:, 0]], 1) * np.linalg.norm(a, axis=1, keepdims=True) * .30   # across the strand, never along it
    cu = np.stack([c0 + jit + (c1 - c0) * t + e * k for t in ts[:3] for k in (-1, 1)] + [c1 + jit], 1)
    fc = [(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 6)]; x = col[0]; flip = np.cross(x[1] - x[0], x[3] - x[0]) @ n0[0] < 0; V_, F_, U_, N_, src = [], [], [], [], []
    soft = np.stack([gradient(f, base[q]) for q in (0, 0, 1, 1, 2, 2, 3)], 1) + sd[:, None] * (A([-.16, .16] * 3 + [0])[None, :, None])
    for sx in (1, -1):
        o = len(P) + len(V_) * m_; g = [q[::-1] for q in fc] if flip == (sx > 0) else fc; M = A([sx, 1, 1])
        for t in range(n):
            F_ += [tuple(o + m_ * t + q for q in x) for x in g]; U_ += [cu[t, q] for x in g for q in x]
        V_ += list(col * M); N_ += list(soft * M); src.append(((P[None] - (base[[0, 0, 1, 1, 2, 2, 3]].transpose(1, 0, 2).reshape(-1, 3) * M)[:, None]) ** 2).sum(-1).argmin(1))
    k = np.concatenate(src); Wt = W[k].copy(); e = [GAME.index("ear_L"), GAME.index("ear_R")]; Wt[:, GAME.index("head")] += Wt[:, e].sum(1); Wt[:, e] = 0      # fur never hangs on a moving ear
    return np.concatenate(V_), F_, A(U_), Wt, k, np.concatenate(N_)


def low_body(g, W, uv, at):
    """LOD1 is the cage itself, except for the nostrils: four corners cannot draw an
    oval, so that patch keeps the finer LOD0 loops, flattened onto the snout."""
    P1, F1, U1, part1, W1, at1 = g.fine; n0 = len(g.p); U1 = U1.reshape(-1, 4, 2); nid = g.nostril_ids; lev = {}
    for j, i in enumerate(nid): lev[i] = j % 12 // 4
    faces, uvs, part, mids = [], [], [], {}; patch = [i for i, f in enumerate(g.f) if any(v in lev for v in f)]
    for i in patch:                                   # (v, v2) -> vertex in the middle of that edge
        for q in F1[4 * i:4 * i + 4]:
            c = [v for v in q if v < n0]; assert len(c) == 1 and c[0] in g.f[i]
            for v in q:
                if v >= n0: mids.setdefault(v, set()).add(c[0])
    mid = {frozenset(s): v for v, s in mids.items() if len(s) == 2}; rim = {}
    for i, f in enumerate(g.f):
        if i in patch:
            if max(lev.get(v, -1) for v in f) < 2:
                for k in range(4 * i, 4 * i + 4): faces.append(F1[k]); uvs.append(U1[k]); part.append(part1[k])
            elif min(lev.get(v, -1) for v in f) == 1:   # first row inside the hole: remember its rim, in order
                for k in range(4 * i, 4 * i + 4):
                    q = F1[k]
                    for a in range(4):
                        e = (q[a], q[(a + 1) % 4]); on = lambda v: lev.get(v) == 1 if v < n0 else {lev.get(x) for x in mids[v]} == {1}
                        if on(e[0]) and on(e[1]): rim[e[0]] = (e[1], U1[k][a])
        else:
            nf, nu = [], []
            for a in range(4):
                v, w = f[a], f[(a + 1) % 4]; nf.append(v); nu.append(uv[i][a]); m = mid.get(frozenset((v, w)))
                if m is not None: nf.append(m); nu.append((uv[i][a] + uv[i][(a + 1) % 4]) * .485 + uv[i].mean(0) * .03)
            faces.append(tuple(nf)); uvs.append(np.array(nu)); part.append(g.part[i])
    while rim:                                        # close each hole with one flat, dark polygon
        v = next(iter(rim)); loop, lu = [], []
        while v in rim: w, u = rim.pop(v); loop.append(v); lu.append(u); v = w
        lu = np.array(lu); d = lu - lu.mean(0); r = np.linalg.norm(d, axis=1, keepdims=True); lu = lu.mean(0) + d / r * r.min() * .8; assert len(loop) == 8
        for q in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)): faces.append(tuple(loop[k] for k in q)); uvs.append(lu[list(q)]); part.append("nostril")   # round, so no triangle is flat in UV
    used = np.zeros(len(P1), bool); used[[v for f in faces for v in f]] = True; new = np.cumsum(used) - 1
    P = P1.copy(); P[:n0] = g.p; extra = np.zeros(len(P1), bool); extra[n0:] = True; extra[nid] = True; extra &= used
    P[extra] = project(g.fall, P[extra], 6); order = sorted(range(len(faces)), key=lambda i: len(faces[i]) != 4)
    soft = np.array([f or t in ("nose", "lip0", "lip1", "lip2", "lid0", "nos0", "nos1", "nos2") for f, t in zip(g.free, g.tag)] + [True] * (len(P1) - n0))
    unfold(P, faces, part, g, n0, used); g.low_normals = np.where(soft[:, None], gradient(g.fall, P), g.normals)[used]
    W2 = W1.copy(); W2[:n0] = W; at2 = {k: np.concatenate([at[k], v[n0:]])[used] for k, v in at1.items()}
    out = P[used], [tuple(int(new[v]) for v in faces[i]) for i in order], np.concatenate([uvs[i] for i in order]), [part[i] for i in order], W2[used], {**at2, "src": np.arange(used.sum())}
    g.low = out; return out


def unfold(P, faces, part, g, n0, used):
    """Relax LOD1 wherever a face has folded over, until every face points outward."""
    F = [f for f, p in zip(faces, part) if p in ("skin", "nostril")]; T = np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)] + [(f[i], f[(i + 1) % 4], f[(i + 3) % 4]) for f in F if len(f) == 4 for i in (1, 3)])
    ok = np.ones(len(P), bool); ok[:n0] = [f or t in ("nose", "nos0", "nos1", "lid0") for f, t in zip(g.free, g.tag)]; ok &= used
    E = np.array(sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))})); free = [i for i in range(len(P)) if i >= n0 or g.free[i] or g.tag[i] == "nose"]; on = np.zeros(len(P), bool); on[free] = True
    for it in range(80):
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; n = np.cross(b - a, c - a); d = (n * gradient(g.fall, (a + b + c) / 3)).sum(1) / (np.linalg.norm(n, axis=1) + 1e-12)
        bad = (d < .25) & on[T].any(1)
        if not bad.any(): break
        v = np.zeros(len(P), bool); v[T[bad]] = True
        acc = np.zeros_like(P); k = np.zeros(len(P)); np.add.at(acc, E[:, 0], P[E[:, 1]]); np.add.at(acc, E[:, 1], P[E[:, 0]]); np.add.at(k, E.ravel(), 1)
        v &= ok; P[v] += .5 * (acc[v] / k[v, None] - P[v]); P[v] = project(g.fall, P[v], 3)


def triangles(me):
    me.calc_loop_triangles(); m = len(me.loop_triangles); g = lambda k, n, t: (lambda b: (me.loop_triangles.foreach_get(k, b), b.reshape(-1, n) if n > 1 else b)[1])(np.zeros(m * n, t))
    return (g("vertices", 3, int), g("polygon_index", 1, int)), g("normal", 3, float)


def folded(me):
    """Count outer triangles whose winding disagrees with their shading normals."""
    me.calc_loop_triangles(); m = len(me.loop_triangles); n = np.zeros(m * 3); me.loop_triangles.foreach_get("normal", n); L = np.zeros(m * 3, int); me.loop_triangles.foreach_get("loops", L)
    c = np.zeros(len(me.loops) * 3); me.corner_normals.foreach_get("vector", c); poly = np.zeros(m, int); me.loop_triangles.foreach_get("polygon_index", poly); part = np.zeros(len(me.polygons), int); me.attributes["part"].data.foreach_get("value", part)
    d = (n.reshape(-1, 3) * c.reshape(-1, 3)[L.reshape(-1, 3)].mean(1)).sum(1); return int(((d < 0) & ~np.isin(part[poly], [PARTS.index("mouth"), PARTS.index("tuft")])).sum())


step_ = lambda a, b, x: float(np.clip((x - a) / (b - a), 0, 1))


def cage_attributes(g):
    lid = {"lid1": .42, "lid2": .72, "lid3": 1, "lid4": 1, "lid5": 1}
    surf = A([1. if f or t in ("nose", "lid0", "lip0", "ear0", "leg") else 0. for f, t in zip(g.free, g.tag)])
    sole = A([1. if t == "sole" else 0. for t in g.tag])
    return dict(surf=surf, lid=A([lid.get(t, 0.) for t in g.tag]), sole=sole, lip=A([{"lip2": 1., "lip3": .45, "lip1": .12}.get(t, 0.) for t in g.tag]))


def body_arrays(g, W, uv, level):
    """Cage (level 0) or one Catmull-Clark step pulled back onto the sculpt (level 1)."""
    at = cage_attributes(g)
    if level == 0:
        return low_body(g, W, uv, at)
    me = bpy.data.meshes.new("t"); me.from_pydata([tuple(p) for p in g.p], [], g.f); ob = bpy.data.objects.new("t", me); bpy.context.scene.collection.objects.link(ob)
    l = me.uv_layers.new(name="UVMap"); l.data.foreach_set("uv", uv.ravel()); me.polygons.foreach_set("material_index", [PARTS.index(p) for p in g.part])
    for p in PARTS: me.materials.append(None)
    chan = {**{f"w{i}": W[:, i] for i in range(W.shape[1])}, **at}
    for k, v in chan.items(): me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", v.astype(np.float32))
    m = ob.modifiers.new("s", "SUBSURF"); m.levels = 1; m.uv_smooth = "NONE"
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); n = len(ev.vertices)
    P = np.zeros(n * 3); ev.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    F = [tuple(p.vertices) for p in ev.polygons]; U = np.zeros(len(ev.loops) * 2); ev.uv_layers[0].data.foreach_get("uv", U)
    part = [PARTS[p.material_index] for p in ev.polygons]
    def rd(k): a = np.zeros(n, np.float32); ev.attributes[k].data.foreach_get("value", a); return a.astype(float)
    W2 = np.stack([rd(f"w{i}") for i in range(W.shape[1])], 1); at2 = {k: rd(k) for k in at}
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    pull = np.clip((at2["surf"] - .45) / .5, 0, 1); pull[at2["sole"] > .3] = 0
    for _ in range(2):
        q = project(g.fall, P, 4); P = P + (q - P) * pull[:, None]
    P[at2["sole"] > .6, 2] = 0; P[:, 2] = np.maximum(P[:, 2], 0)
    # keep every lid vertex clear of the eyeball
    for sx, E in g.eye_loops.items():
        q = P - E["c"]; r = np.linalg.norm(q, axis=1); on = (at2["lid"] > .2) & (P[:, 0] * sx > 0) & (r > .96 * E["r"]) & (r < 1.045 * E["r"])
        P[on] = E["c"] + q[on] / r[on, None] * 1.045 * E["r"]
    P[np.abs(P[:, 0]) < 1e-5, 0] = 0
    return P, F, U.reshape(-1, 2), part, tidy(W2), at2


def make_mesh(name, C, g, W, lod, rig, mat):
    uv, tiles = uv_layout(); P, F, U, part, W, at = body_arrays(g, W, uv, 1 if lod == 0 else 0)
    if lod == 0: g.fine = (P, F, U, part, W, at)
    if lod == 2: P, F, U, part, W, at = decimated(P, F, U, part, W, at)
    Pl, Fl, Ul, pl, Wl, lid = [P], list(F), [U], list(part), [W], [at["lid"]]; n = nbody = len(P)
    nq = sum(len(f) == 4 for f in F); tf = tufts(C, P, F[:nq], U[:4 * nq], part[:nq], W, at, lod)      # quads come first
    if tf: Pl.append(tf[0]); Fl += tf[1]; Ul.append(tf[2]); pl += ["tuft"] * len(tf[1]); Wl.append(tf[3]); lid.append(np.zeros(len(tf[0]))); n += len(tf[0])
    small = []
    for prt, v, uvq, fc, w in pieces(C, lod):
        small.append(prt)
        o, a, _, b = tiles[prt]; w2 = np.zeros((len(v), len(GAME)))
        for k, x in w.items(): w2[:, GAME.index(k)] = x
        Fl += [tuple(i + n for i in f) for f in fc]; pl += [prt] * len(fc)
        Ul.append(np.concatenate([o + uvq[list(f)][:, :1] * (a - o) + uvq[list(f)][:, 1:] * (b - o) for f in fc]))
        Pl.append(v); Wl.append(w2); lid.append(np.zeros(len(v))); n += len(v)
    tooth = np.concatenate([np.full(len(v), p == "tooth") for p, v in zip([""] * (len(Pl) - len(small)) + small, Pl)])
    tongue = np.concatenate([np.full(len(v), p == "tongue") for p, v in zip([""] * (len(Pl) - len(small)) + small, Pl)])
    P, U, W, lid = np.concatenate(Pl), np.concatenate(Ul), np.concatenate(Wl), np.concatenate(lid)
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in P], [], Fl); me.materials.append(mat)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", U.ravel().astype(np.float32))
    me.attributes.new("part", "INT", "FACE").data.foreach_set("value", [PARTS.index(p) for p in pl])
    la = np.zeros(len(P)); la[:nbody] = at["lip"]; me.attributes.new("lip", "FLOAT", "POINT").data.foreach_set("value", la.astype(np.float32))
    me.attributes.new("lid", "FLOAT", "POINT").data.foreach_set("value", lid.astype(np.float32))
    me.shade_smooth()
    nn = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("normal", nn); nn = nn.reshape(-1, 3)
    if lod == 0: k = len(g.p); assert np.abs(P[:k] - g.p).max() < .05 * scale_of(C); g.normals = nn[:nbody].copy()
    else:                                             # low LODs borrow the smooth normals of LOD0 and of the sculpt
        own = nn[:nbody].copy(); nn[:nbody] = g.low_normals[at["src"]]
        if lod == 2:                                  # but not from inside a nostril: that would smear a shadow down the snout
            rim = sorted({v for f, q in zip(Fl, pl) if q == "nostril" for v in f}); c = P[rim]; hit = (np.linalg.norm(P[:nbody, None] - c[None], axis=2).min(1) < .030 * scale_of(C))
            nn[:nbody][hit] = own[hit]
    if tf:                                            # fur is lit like the skin below it, so clumps blend instead of looking like scales
        q = tf[5]; nn[nbody:nbody + len(q)] = q / np.linalg.norm(q, axis=1, keepdims=True)
    tri, fn = triangles(me); keep = np.array([p not in ("mouth", "tuft") for p in pl])[tri[1]]
    for _ in range(12):                               # on sharp lid and ear edges, lean the shading normal back to its own face
        m = keep & ((nn[tri[0]].mean(1) * fn).sum(1) < .06)
        if not m.any(): break
        for k in range(3): np.add.at(nn, tri[0][m, k], fn[m] * .35)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    me.normals_split_custom_set_from_vertices([tuple(x) for x in nn])
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    for i, b in enumerate(GAME):
        vg = ob.vertex_groups.new(name=b)
        for j in np.where(W[:, i] > 0)[0]: vg.add([int(j)], float(W[j, i]), "REPLACE")
    ob.parent = rig; m = ob.modifiers.new("Armature", "ARMATURE"); m.object = rig
    if True:                                          # every LOD has the same 12 shapes, so one set of clips drives them all
        nb = nbody; eye = lambda q, w, l: shape_offsets(C, q, l, g.eye_loops, g.p[g.mouth_loops[2][10]], w[:, GAME.index("jaw")], g.p[g.mouth_loops[2]])
        if lod < 2: off = eye(P[:nb], W[:nb], lid[:nb])
        else: off = {k: v[at["src"]] for k, v in eye(g.low[0], g.low[4], g.low[5]["lid"]).items()}
        ob.shape_key_add(name="Basis", from_mix=False)
        for f in FACE:
            k = ob.shape_key_add(name=f, from_mix=False); q = P.copy(); q[:nb] += off[f]; 
            if tf: q[nb:nb + len(tf[0])] += off[f][tf[4]]
            if f in ("mouth_o", "smile"): q[tooth] += A([0, .055 if f == "mouth_o" else .030, 0]) * scale_of(C)      # closed lips: teeth stay out of sight
            if f == "mouth_o": q[tongue] += A([0, .010, -.026]) * scale_of(C)      # the tongue drops with the lower lip
            if lod == 2 and f[-2:] in ("_L", "_R"):          # few lid polygons here: tuck the ball in behind them
                E = g.eye_loops[1 if f[-1] == "L" else -1]; m = W[nb:, GAME.index("eye_" + f[-1])] > .5; q[nb:][m] -= E["f"] * E["r"] * .42
            k.data.foreach_set("co", q.ravel().astype(np.float32)); k.slider_max = 1
            d = k.driver_add("value").driver; d.type = "AVERAGE"; v = d.variables.new(); v.targets[0].id = rig; v.targets[0].data_path = f'pose.bones["CTRL_head"]["{f}"]'
    me.validate(); return ob


def decimated(P, F, U, part, W, at):
    """LOD2: collapse the cage symmetrically, keeping UVs and weights."""
    me = bpy.data.meshes.new("t"); me.from_pydata([tuple(p) for p in P], [], F); ob = bpy.data.objects.new("t", me); bpy.context.scene.collection.objects.link(ob)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", U.ravel()); [me.materials.append(None) for _ in PARTS]
    me.polygons.foreach_set("material_index", [PARTS.index(p) for p in part])
    hold = sorted({v for f, p in zip(F, part) if p == "nostril" for v in f}); vg = ob.vertex_groups.new(name="free")
    vg.add([i for i in range(len(P)) if i not in set(hold)], 1, "REPLACE"); vg.add(hold, 0, "REPLACE")      # nostril rings are never collapsed
    m = ob.modifiers.new("d", "DECIMATE"); m.vertex_group = "free"; m.vertex_group_factor = 1000; m.ratio = .40; m.use_symmetry = True; m.symmetry_axis = "X"
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); n = len(ev.vertices)
    Q = np.zeros(n * 3); ev.vertices.foreach_get("co", Q); Q = Q.reshape(-1, 3); F2 = [tuple(p.vertices) for p in ev.polygons]
    U2 = np.zeros(len(ev.loops) * 2); ev.uv_layers[0].data.foreach_get("uv", U2); part2 = [PARTS[p.material_index] for p in ev.polygons]
    near = ((Q[:, None] - P[None]) ** 2).sum(-1).argmin(1); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    span = lambda V, G, pt: max(np.ptp(V[list(f)], 0).max() for f, p in zip(G, pt) if p == "nostril")
    assert span(Q, F2, part2) < 1.35 * span(P, F, part), "a nostril face was stretched by the reduction"
    side = [sum(np.linalg.norm(np.cross(Q[f[i]] - Q[f[0]], Q[f[i + 1]] - Q[f[0]])) for f, p in zip(F2, part2) if p == "nostril" and Q[list(f), 0].mean() * sx > 0 for i in range(1, len(f) - 1)) for sx in (1, -1)]
    assert min(side) > .75 * max(side), "the two nostrils differ in size"
    return Q, F2, U2.reshape(-1, 2), part2, W[near], {k: v[near] for k, v in at.items()}
