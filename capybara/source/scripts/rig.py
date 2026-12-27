"""One skeleton for every capybara, plus the animator's control rig.

Game bones (exported) have plain names: hips, spine_01, head, forearm_L ...
Everything with a CTRL_, FK_, IK_ or ORG_ prefix stays in the .blend file."""
import bpy, math
import numpy as np
from mathutils import Vector, Matrix
from shapes import *

V = Vector


def joints(C):
    """name -> (head, tail, parent) for the game skeleton, in rest pose."""
    s = scale_of(C); J = {}
    (r, rr), (m, mr), (c, cr), (n, nr) = C["rump"], C["mid"], C["chest"], C["neck"]
    sk, skr = C["skull"]; mz, mh, _ = C["muzzle"]
    p_hip = V((0, r[1] + rr * .42, r[2] + rr * .10)); p_sp = V((0, m[1] + .06 * s, m[2] + mr * .22))
    p_ch = V((0, c[1] + .06 * s, c[2] + cr * .22)); p_nk = V((0, n[1] + .02 * s, n[2] + .01 * s))
    p_hd = V((0, sk[1] + .055 * s, sk[2] - .050 * s)); p_nose = V((0, mz[1] - mh[1], sk[2] - .030 * s))
    J["root"] = (V((0, 0, 0)), V((0, -.18 * s, 0)), None)
    J["hips"] = (p_hip, p_sp, "root"); J["spine_01"] = (p_sp, p_ch, "hips")
    J["chest"] = (p_ch, p_nk, "spine_01"); J["neck"] = (p_nk, p_hd, "chest")
    J["head"] = (p_hd, V((0, mz[1], p_hd.z + (p_nose.z - p_hd.z) * .6)), "neck")
    J["belly"] = (V((0, m[1], m[2] - mr * .35)), V((0, m[1], m[2] - mr * .95)), "spine_01")
    mzf = mz[1] - mh[1]
    J["nose"] = (V((0, mzf + .070 * s, C["nostril"][1] - .008 * s)), V((0, mzf - .01 * s, C["nostril"][1] - .008 * s)), "head")
    J["jaw"] = (V((0, sk[1] - .045 * s, C["mouth_z"] + .055 * s)), V((0, mz[1] - mh[1] * .75, C["mouth_z"] - .035 * s)), "head")
    J["tongue"] = (V((0, mz[1] + .02 * s, C["mouth_z"] - .012 * s)), V((0, mzf + .045 * s, C["mouth_z"] - .010 * s)), "jaw")
    for t, sx in (("L", 1), ("R", -1)):
        X = lambda x, y, z: V((x * sx, y, z))
        e, er = C["eye"]; d = V(C["eye_dir"]).normalized()
        b, w, h = C["ear"]; u = V((.42, .20, 1)).normalized()
        J[f"ear_{t}"] = (X(*b), X(*(V(b) + u * h)), "head")
        J[f"eye_{t}"] = (X(*e), X(*(V(e) + d * er)), "head")
        k, kr = C["cheek"]
        J[f"cheek_{t}"] = (X(k[0] * .5, k[1] - .02 * s, k[2]), X(k[0] + kr * .95, k[1] - .05 * s, k[2]), "head")
        (x, y), fr, h = C["front"]; ft = C["foot_f"]
        top, el, an = h * 1.02, h * .62 * .74, .060 * s
        J[f"shoulder_{t}"] = (X(x * .55, c[1] + .03 * s, c[2] + cr * .30), X(x, y, top), "chest")
        J[f"upperarm_{t}"] = (X(x, y, top), X(x, y + .024 * s, el), f"shoulder_{t}")
        J[f"forearm_{t}"] = (X(x, y + .024 * s, el), X(x, y + .004 * s, an), f"upperarm_{t}")
        J[f"hand_{t}"] = (X(x, y + .004 * s, an), X(x, y - ft[1] * .55, .022 * s), f"forearm_{t}")
        J[f"fingers_{t}"] = (X(x, y - ft[1] * .55, .022 * s), X(x, y - ft[1] * 1.30, .018 * s), f"hand_{t}")
        (x, y), hr, h = C["hind"]; ft = C["foot_h"]
        top, el, an = h * 1.05, h * .62 * .74, .060 * s
        J[f"thigh_{t}"] = (X(x, y + .012 * s, top), X(x, y - .026 * s, el), "hips")
        J[f"shin_{t}"] = (X(x, y - .026 * s, el), X(x, y + .016 * s, an), f"thigh_{t}")
        J[f"foot_{t}"] = (X(x, y + .016 * s, an), X(x, y - ft[1] * .55, .022 * s), f"shin_{t}")
        J[f"toes_{t}"] = (X(x, y - ft[1] * .55, .022 * s), X(x, y - ft[1] * 1.30, .018 * s), f"foot_{t}")
    J["socket_head"] = (V((0, sk[1] + .01 * s, sk[2] + skr[2] * .985)), V((0, sk[1] + .01 * s, sk[2] + skr[2] * .985 + .06 * s)), "head")
    J["socket_back"] = (V((0, m[1] + .03 * s, m[2] + mr * .99)), V((0, m[1] + .03 * s, m[2] + mr * .99 + .06 * s)), "spine_01")
    J["socket_mouth"] = (V((0, mzf - .004 * s, C["mouth_z"] + .004 * s)), V((0, mzf - .064 * s, C["mouth_z"] + .004 * s)), "head")
    return J


GAME = list(joints(CHARACTERS["capy_adult"]))
SOCKETS = [b for b in GAME if b.startswith("socket")]
LIMBS = {}
for _t in "LR":
    LIMBS[f"front_{_t}"] = [f"upperarm_{_t}", f"forearm_{_t}", f"hand_{_t}", f"fingers_{_t}", f"shoulder_{_t}"]
    LIMBS[f"hind_{_t}"] = [f"thigh_{_t}", f"shin_{_t}", f"foot_{_t}", f"toes_{_t}", "hips"]
FACE = ["blink_L", "blink_R", "happy_L", "happy_R", "wide_eyes", "smile", "frown", "mouth_o", "lips_part", "puff", "brow_up", "brow_down"]


def skin_weights(g):
    """Harmonic weights on the cage: name a few loops, solve smoothly between."""
    C, s, P, T = g.C, g.s, g.p, g.T; n = len(P); ix = {b: i for i, b in enumerate(GAME)}
    W = np.zeros((n, len(GAME))); fix = np.zeros(n, bool)
    def put(ids, **kw):
        for i in np.atleast_1d(ids):
            if i < 0: continue
            W[i] = 0; fix[i] = True
            for b, w in kw.items(): W[i, ix[b]] = w
    K20 = range(20); side = lambda k: "L" if k < 10 else "R"
    for row in g.B: put(row, hips=1)
    for r in (0, 1): put([T[r, k] for k in K20 if min(k, 20 - k) <= 5], hips=1)
    for r in (2, 3): put([T[r, k] for k in K20 if min(k, 20 - k) <= 3], hips=1)
    put([T[5, k] for k in K20 if min(k, 20 - k) <= 6], spine_01=1)
    put([T[5, k] for k in (8, 9, 10, 11, 12)], spine_01=.45, belly=.55)
    put([T[7, k] for k in K20 if min(k, 20 - k) <= 2], chest=1); put([T[8, k] for k in K20 if min(k, 20 - k) <= 2], chest=1)
    put([T[9, 10], T[8, 10]], chest=1)
    put(T[10], chest=.35, neck=.65); put(T[11], neck=.72, head=.28)
    for r in range(12, 22): put(T[r], head=1)
    put([T[12, k] for k in range(20)], neck=.22, head=.78)
    for row in g.G: put(row, head=1)
    for sx, t in ((1, "L"), (-1, "R")):
        I = lambda k: k if sx > 0 else (20 - k) % 20
        for r in (7, 8):
            for k in (4, 5): put(T[r, I(k)], chest=.45, **{f"shoulder_{t}": .55})
        for r in (2, 3):
            put(T[r, I(5)], hips=.72, **{f"thigh_{t}": .28})
        for name, bones in (("front", LIMBS[f"front_{t}"]), ("hind", LIMBS[f"hind_{t}"])):
            a, b, c, d = bones[:4]; L = g.leg_rings[(name, sx)]
            put(L[0], **{a: .88, b: .12}); put(L[1], **{a: .5, b: .5}); put(L[2], **{b: .92, c: .08}); put(L[3], **{b: .42, c: .58})
            y0 = C[name][0][1] - C["foot_f" if name == "front" else "foot_h"][1] * .55
            sole = [i for i in range(n) if g.tag[i] == "sole" and P[i, 0] * sx > 0 and abs(P[i, 1] - C[name][0][1]) < .2 * s]
            for i in list(L[4]) + list(L[5]) + sole:
                f = np.clip((y0 + .022 * s - P[i, 1]) / (.044 * s), 0, 1); f = f * f * (3 - 2 * f); put(i, **{c: 1 - f, d: f})
        E = g.ear_loops[sx]["loops"]
        put(E[0], head=.55, **{f"ear_{t}": .45})
        for i in range(n):
            if g.tag[i] in ("ear1", "ear2", "ear3", "ear4", "ear5") and P[i, 0] * sx > 0: put(i, **{f"ear_{t}": 1})
        for l in g.eye_loops[sx]["loops"]: put(l, head=1)
    # jaw: everything under the lip line, harmonic toward the throat and cheeks
    head_i, jaw_i = ix["head"], ix["jaw"]; J = np.zeros(n); jf = np.ones(n, bool)
    for r in range(15, 22):
        for k in range(20):
            if min(k, 20 - k) >= 6 and T[r, k] >= 0: jf[T[r, k]] = False
    for k in (10, 9, 11):
        for r in (19, 20, 21): J[T[r, k]] = 1; jf[T[r, k]] = True
    for i in g.G[3]: jf[i] = False
    for i in g.G[4]: J[i] = 1; jf[i] = True
    for li, l in enumerate(g.mouth_loops):
        for q, i in enumerate(l):
            low = q >= 11; t = abs((q % 11) / 5 - 1); jf[i] = True
            J[i] = (1 - .5 * t ** 7 if low else .5 * t ** 7) if li < 5 else (.5 if low else .25)
    for i in g.nostril_ids: J[i] = 0; jf[i] = True
    A_ = np.zeros((n, n)); E = g.edges; A_[E[:, 0], E[:, 1]] = A_[E[:, 1], E[:, 0]] = 1; Lp = np.diag(A_.sum(1)) - A_
    J[~jf] = np.linalg.solve(Lp[np.ix_(~jf, ~jf)], -Lp[np.ix_(~jf, jf)] @ J[jf])
    # remaining vertices of the head belong to it before the jaw is carved out
    for i in range(n):
        if g.tag[i].startswith(("lip", "nos")): put(i, head=1)
    W[~fix] = np.linalg.solve(Lp[np.ix_(~fix, ~fix)], -Lp[np.ix_(~fix, fix)] @ W[fix])
    W[:, jaw_i] = W[:, head_i] * J; W[:, head_i] *= 1 - J
    # soft secondary areas borrow weight from the head
    def soft(bone, c, r, amt):
        f = np.clip(1 - np.linalg.norm(P - A(c), axis=1) / r, 0, 1); f = f * f * (3 - 2 * f) * amt
        W[:, ix[bone]] += W[:, head_i] * f; W[:, head_i] *= 1 - f
    mz, mh, _ = C["muzzle"]
    soft("nose", (0, mz[1] - mh[1], C["nostril"][1] - .012 * s), .125 * s, .9)
    for sx, t in ((1, "L"), (-1, "R")):
        k, kr = C["cheek"]; soft(f"cheek_{t}", ((k[0] + kr * .7) * sx, k[1] - .03 * s, k[2]), .13 * s, .75)
    return tidy(W)


def tidy(W, keep=4):
    W = np.where(W < .012, 0, W); o = np.argsort(-W, 1)[:, keep:]
    np.put_along_axis(W, o, 0, 1)
    return W / W.sum(1, keepdims=True)


# --------------------------------------------------------------- control rig
def widget(name, kind, col):
    if name in bpy.data.objects: return bpy.data.objects[name]
    v, e = [], []
    def ring(n, f):
        b = len(v); v.extend(f(2 * math.pi * i / n) for i in range(n)); e.extend((b + i, b + (i + 1) % n) for i in range(n))
    if kind == "circle": ring(32, lambda a: (math.cos(a), math.sin(a), 0))
    if kind == "ringxz": ring(32, lambda a: (math.cos(a), 0, math.sin(a)))
    if kind == "ball":
        for f in (lambda a: (math.cos(a), math.sin(a), 0), lambda a: (math.cos(a), 0, math.sin(a)), lambda a: (0, math.cos(a), math.sin(a))): ring(20, f)
    if kind == "square": v = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]; e = [(0, 1), (1, 2), (2, 3), (3, 0)]
    if kind == "root":
        ring(40, lambda a: (math.cos(a), math.sin(a), 0)); b = len(v)
        v += [(-.18, -1.02, 0), (.18, -1.02, 0), (0, -1.28, 0)]; e += [(b, b + 1), (b + 1, b + 2), (b + 2, b)]
    if kind == "foot": ring(24, lambda a: (.9 * math.cos(a), 1.25 * math.sin(a) - .25, 0))
    me = bpy.data.meshes.new(name); me.from_pydata(v, e, []); o = bpy.data.objects.new(name, me); col.objects.link(o); return o


def build_rig(C, name):
    s = scale_of(C); J = joints(C); sc = bpy.context.scene
    arm = bpy.data.armatures.new(name + "_rig"); ob = bpy.data.objects.new(name + "_rig", arm); sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); eb = arm.edit_bones
    def bone(n, h, t, parent=None, roll=None, deform=False, like=None):
        b = eb.new(n); b.head, b.tail = V(h), V(t); b.use_deform = deform
        if like: b.roll = eb[like].roll
        else: b.align_roll(roll or V((0, 0, 1)))
        if parent: b.parent = eb[parent]
        return b
    UP, FWD = V((0, 0, 1)), V((0, -1, 0))
    for n, (h, t, p) in J.items():
        bone(n, h, t, p, FWD if abs((t - h).normalized().z) > .8 else UP, True)
    def ctrl(n, at, parent, size=.10):
        """Controls are aligned to the world so channels read naturally."""
        b = bone(n, at, V(at) + V((0, size * s, 0)), parent); return b
    def org(n, parent): bone("ORG_" + n, J[n][0], J[n][1], parent, like=n)
    H = lambda n: J[n][0]
    ctrl("CTRL_root", (0, 0, 0), None, .3); org("root", "CTRL_root")
    ctrl("CTRL_cog", (0, C["mid"][0][1], C["mid"][0][2]), "CTRL_root", .2)
    ctrl("CTRL_hips", H("spine_01"), "CTRL_cog"); org("hips", "CTRL_hips")
    ctrl("CTRL_spine", H("spine_01"), "CTRL_cog"); org("spine_01", "CTRL_spine")
    ctrl("CTRL_chest", H("chest"), "CTRL_spine"); org("chest", "CTRL_chest")
    ctrl("CTRL_neck", H("neck"), "CTRL_chest"); org("neck", "CTRL_neck")
    ctrl("CTRL_head", H("head"), "CTRL_neck"); org("head", "CTRL_head")
    ctrl("CTRL_belly", H("belly"), "CTRL_spine"); org("belly", "CTRL_belly")
    for n in ("nose", "jaw"): ctrl("CTRL_" + n, H(n), "CTRL_head", .06); org(n, "CTRL_" + n)
    ctrl("CTRL_tongue", H("tongue"), "CTRL_jaw", .05); org("tongue", "CTRL_tongue")
    e, er = C["eye"]; d = V(C["eye_dir"]).normalized(); far = .32 * s
    eyes = V((0, e[1] + d.y * far, e[2] + d.z * far)); ctrl("CTRL_eyes", eyes, "CTRL_head", .06)
    for t, sx in (("L", 1), ("R", -1)):
        ctrl(f"CTRL_ear_{t}", H(f"ear_{t}"), "CTRL_head", .05); org(f"ear_{t}", f"CTRL_ear_{t}")
        ctrl(f"CTRL_cheek_{t}", H(f"cheek_{t}"), "CTRL_head", .05); org(f"cheek_{t}", f"CTRL_cheek_{t}")
        ctrl(f"CTRL_eye_{t}", H(f"eye_{t}") + V((d.x * sx, d.y, d.z)) * far, "CTRL_eyes", .04); org(f"eye_{t}", "CTRL_head")
        ctrl(f"CTRL_shoulder_{t}", H(f"shoulder_{t}"), "CTRL_chest", .06); org(f"shoulder_{t}", f"CTRL_shoulder_{t}")
        for limb, body in ((f"front_{t}", f"ORG_shoulder_{t}"), (f"hind_{t}", "ORG_hips")):
            a, b, c, e2 = LIMBS[limb][:4]; prev = body
            for n in (a, b, c, e2): bone("FK_" + n, *J[n][:2], prev, like=n); prev = "FK_" + n
            foot = H(c).copy(); foot.z = 0
            ctrl(f"CTRL_foot_{limb}", foot, "CTRL_root", .08)
            ctrl(f"CTRL_heel_{limb}", H(e2), f"CTRL_foot_{limb}", .05)
            bone("IK_" + a, *J[a][:2], body, like=a); bone("IK_" + b, *J[b][:2], "IK_" + a, like=b)
            bone("IK_" + c, *J[c][:2], f"CTRL_heel_{limb}", like=c)
            bone("IK_" + e2, *J[e2][:2], f"CTRL_foot_{limb}", like=e2)
            k = H(b); ctrl(f"CTRL_pole_{limb}", k + V((0, (.34 if limb[0] == "f" else -.34) * s, 0)), "CTRL_root", .04)
    for n in SOCKETS: org(n, "ORG_" + J[n][2])
    angles = {}
    for limb, (a, b, *_) in LIMBS.items():
        ba, bb = eb["IK_" + a], eb["IK_" + b]; pole = eb[f"CTRL_pole_{limb}"].head
        axis = ba.tail - ba.head; nrm = (bb.tail - ba.head).cross(pole - ba.head); proj = nrm.cross(axis)
        an = ba.x_axis.angle(proj); angles[limb] = -an if ba.x_axis.cross(proj).angle(axis) < 1 else an
    bpy.ops.object.mode_set(mode="POSE"); pb = ob.pose.bones
    for b in pb: b.rotation_mode = "XYZ" if b.name.startswith("CTRL") else "QUATERNION"
    # ---- animator settings live on two controls
    root, hd = pb["CTRL_root"], pb["CTRL_head"]
    def prop(b, n, default, lo, hi, desc):
        b[n] = default; b.id_properties_ui(n).update(min=lo, max=hi, soft_min=lo, soft_max=hi, description=desc)
    for l in LIMBS: prop(root, "ik_" + l, 1.0, 0.0, 1.0, "1 = foot stays planted (IK), 0 = swing the limb (FK)")
    for f in FACE: prop(hd, f, 0.0, 0.0, 1.0, "Face shape")
    def drive(owner, path, prop_path, idx=-1):
        dr = owner.driver_add(path).driver; dr.type = "AVERAGE"; v = dr.variables.new(); v.targets[0].id = ob; v.targets[0].data_path = prop_path
    def copy(bone, target):
        c = pb[bone].constraints.new("COPY_TRANSFORMS"); c.target = ob; c.subtarget = target; c.name = target.split("_")[0]; return c
    limb_bones = {b: l for l, bs in LIMBS.items() for b in bs[:4]}
    for n in GAME:
        if n in limb_bones:
            copy(n, "FK_" + n); c = copy(n, "IK_" + n)
            drive(c, "influence", f'pose.bones["CTRL_root"]["ik_{limb_bones[n]}"]')
        else: copy(n, "ORG_" + n)
    for limb, (a, b, c, d2, _) in LIMBS.items():
        k = pb["IK_" + b].constraints.new("IK"); k.target = ob; k.subtarget = "IK_" + c; k.chain_count = 2
        k.pole_target = ob; k.pole_subtarget = f"CTRL_pole_{limb}"; k.pole_angle = angles[limb]; k.use_stretch = False
    for n, ax, lo, hi in (("CTRL_jaw", "x", -.06, .80), ("CTRL_jaw", "z", -.20, .20)):
        k = pb[n].constraints.get("Limit") or pb[n].constraints.new("LIMIT_ROTATION"); k.name = "Limit"; k.owner_space = "LOCAL"; k.use_transform_limit = True
        setattr(k, f"use_limit_{ax}", True); setattr(k, f"min_{ax}", lo); setattr(k, f"max_{ax}", hi)
    for t in "LR":
        k = pb[f"ORG_eye_{t}"].constraints.new("DAMPED_TRACK"); k.target = ob; k.subtarget = f"CTRL_eye_{t}"; k.track_axis = "TRACK_Y"
    # ---- how it looks to the animator
    wc = bpy.data.collections.new("widgets"); sc.collection.children.link(wc); wc.hide_viewport = wc.hide_render = True
    R_ = C["mid"][1]
    looks = {"CTRL_root": ("root", 2.1 * R_, 9), "CTRL_cog": ("square", 1.35 * R_, 9), "CTRL_hips": ("ringxz", 1.10 * R_, 9), "CTRL_spine": ("ringxz", 1.18 * R_, 9),
             "CTRL_chest": ("ringxz", 1.08 * R_, 9), "CTRL_neck": ("ringxz", .24 * s, 9), "CTRL_head": ("ringxz", .30 * s, 9), "CTRL_belly": ("ball", .05 * s, 4),
             "CTRL_jaw": ("ball", .05 * s, 4), "CTRL_nose": ("ball", .03 * s, 4), "CTRL_tongue": ("ball", .025 * s, 4), "CTRL_eyes": ("square", .10 * s, 4)}
    cols = {k: arm.collections.new(k) for k in ("Body", "Face", "Legs IK", "Legs FK", "Game skeleton", "Mechanism")}
    for b in pb:
        n = b.name; left, right = n.endswith("_L"), n.endswith("_R"); theme = "THEME04" if left else "THEME01" if right else "THEME09"
        if n in GAME: cols["Game skeleton"].assign(b); continue
        if n.startswith(("ORG_", "IK_")): cols["Mechanism"].assign(b); continue
        if n.startswith("FK_"): kind, size, where = "ringxz", .10 * s, "Legs FK"
        elif "foot" in n: kind, size, where = "foot", .10 * s, "Legs IK"
        elif "heel" in n: kind, size, where = "ball", .035 * s, "Legs IK"
        elif "pole" in n: kind, size, where = "ball", .02 * s, "Legs IK"
        elif n in looks: kind, size, _ = looks[n]; where = "Face" if _ == 4 and "belly" not in n else "Body"
        elif "shoulder" in n: kind, size, where = "ball", .05 * s, "Body"
        else: kind, size, where = "ball", .028 * s, "Face"
        cols[where].assign(b); b.custom_shape = widget("WGT_" + kind, kind, wc); b.use_custom_shape_bone_size = False
        b.custom_shape_scale_xyz = (size,) * 3; b.color.palette = theme
        if n.startswith("CTRL_ear"): b.custom_shape_translation = V((.03 * s * (1 if left else -1), 0, C["ear"][2] * 1.2))
        if n == "CTRL_jaw": b.custom_shape_translation = V((0, C["muzzle"][0][1] - J["jaw"][0].y, -.16 * s))
        if n.startswith("CTRL_cheek"): b.custom_shape_translation = V((.17 * s * (1 if left else -1), 0, 0))
        if n == "CTRL_belly": b.custom_shape_translation = V((0, 0, -R_ * .85))
        if n == "CTRL_nose": b.custom_shape_translation = V((0, -.12 * s, 0))
        b.lock_scale = (n not in ("CTRL_root",),) * 3
        if n.startswith("FK_") and not n.startswith(("FK_upperarm", "FK_thigh")): b.lock_location = (True,) * 3
    for k in ("Legs FK", "Game skeleton", "Mechanism"): cols[k].is_visible = False
    bpy.ops.object.mode_set(mode="OBJECT"); ob.show_in_front = True
    return ob
