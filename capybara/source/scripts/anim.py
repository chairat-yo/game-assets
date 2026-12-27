"""blender -b --factory-startup -P anim.py -- capy_adult
Animates the control rig. Every clip is plain keyframes on CTRL_ bones, so it can be edited by hand."""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from shapes import *
from rig import FACE, LIMBS

pi, tau = math.pi, 2 * math.pi
sin = lambda t: math.sin(tau * t); cos = lambda t: math.cos(tau * t)
bump = lambda t, c, w: math.exp(-(((t - c + .5) % 1 - .5) / w) ** 2)           # a soft pulse that also loops


def track(t, *keys):
    """Smooth value through (time, value) pairs."""
    if t <= keys[0][0]: return keys[0][1]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t <= b: u = (t - a) / (b - a); return x + (y - x) * u * u * (3 - 2 * u)
    return keys[-1][1]


def curve_through(t, *keys):
    """Hermite curve through (time, value, speed): real arcs for push-off, flight and landing."""
    if t <= keys[0][0]: return keys[0][1]
    for (a, x, v), (b, y, w) in zip(keys, keys[1:]):
        if t <= b:
            h = b - a; u = (t - a) / h; return (2 * u ** 3 - 3 * u * u + 1) * x + (u ** 3 - 2 * u * u + u) * h * v + (3 * u * u - 2 * u ** 3) * y + (u ** 3 - u * u) * h * w
    return keys[-1][1]


class Pose(dict):
    """p['head.rx'] = radians, p['cog.z'] = metres on an adult; scaled for each character."""
    def add(self, **kw):
        for k, v in kw.items(): k = k.replace("__", "."); self[k] = self.get(k, 0) + v
        return self
    def feet(self, **kw):
        for l in LIMBS:
            for k, v in kw.items(): self[f"foot_{l}.{k}"] = self.get(f"foot_{l}.{k}", 0) + v
    def face(self, **kw):
        for k, v in kw.items(): self["@" + k] = min(1, max(0, self.get("@" + k, 0) + v))
    def blink(self, v): self.face(blink_L=v, blink_R=v)
    def happy(self, v): self.face(happy_L=v, happy_R=v)
    def ears(self, back=0, out=0, up=0):
        self.add(**{"ear_L__rx": -back, "ear_R__rx": -back, "ear_L__ry": out, "ear_R__ry": -out})
    def breathe(self, t, n=1, a=1):
        b = sin(t * n); self.add(cog__z=.004 * a * b, chest__rx=-.012 * a * b, belly__z=-.007 * a * b, head__rx=.010 * a * sin(t * n - .12), nose__z=.0015 * a * sin(t * n * 2))


def gait(p, t, stride, lift, duty, phase, drop):
    p.add(cog__z=-drop)
    for l in LIMBS:
        u = (t + phase[l]) % 1; f = f"foot_{l}"; h = f"heel_{l}"
        if u < duty:
            k = u / duty; p[f + ".y"] = stride * (k - .5); p[h + ".rx"] = .55 * max(0, (k - .72) / .28) ** 2
        else:
            k = (u - duty) / (1 - duty); e = k * k * (3 - 2 * k)
            p[f + ".y"] = stride * (.5 - e); p[f + ".z"] = lift * math.sin(pi * k) ** 1.2
            p[h + ".rx"] = .55 * (1 - min(1, k * 2.2)) ** 2; p[f + ".rx"] = .45 * math.sin(pi * min(1, k * 1.5)) - .22 * math.sin(pi * max(0, k * 2 - 1))


# ------------------------------------------------------------------ clips
def idle(p, t):
    p.breathe(t, 2); p.add(hips__ry=.012 * sin(t), cog__x=.004 * sin(t), head__ry=.02 * sin(t + .1), head__rz=.03 * sin(t + .3))
    p.blink(max(bump(t, .30, .012), bump(t, .82, .012))); p.add(ear_L__rx=-.5 * bump(t, .55, .018) + .25 * bump(t, .59, .015), ear_R__rx=-.4 * bump(t, .12, .016))
    p.add(nose__z=.004 * sin(t * 12) * bump(t, .45, .08)); p.face(smile=.15)


def look_around(p, t):
    y = track(t, (0, 0), (.14, .62), (.40, .62), (.58, -.62), (.84, -.62), (1, 0)); e = track(t, (0, 0), (.08, 1), (.20, .35), (.40, .35), (.48, -1), (.62, -.35), (.84, -.35), (.94, 0))
    p.breathe(t, 2); p.add(head__rz=y * .62, neck__rz=y * .34, chest__rz=y * .10, head__ry=-y * .12, eyes__x=.06 * e, head__rx=-.06 * abs(y), ear_L__rz=y * .4, ear_R__rz=y * .4, cog__x=y * .012)
    p.blink(max(bump(t, .06, .014), bump(t, .47, .016), bump(t, .92, .014))); p.ears(back=-.10 * abs(y))


WALK = dict(hind_L=0, front_L=.25, hind_R=.5, front_R=.75)
def walk(p, t):
    gait(p, t, .200, .050, .64, {k: -v for k, v in WALK.items()}, .024); w = t
    p.add(cog__z=.007 * cos(2 * w), hips__rz=.060 * sin(w), hips__ry=.045 * cos(w), chest__rz=-.045 * sin(w - .25), chest__ry=-.030 * cos(w - .25), cog__x=.009 * cos(w))
    p.add(neck__rx=.035 * cos(2 * w + .15), head__rx=.030 * cos(2 * w + .30), head__rz=.030 * sin(w - .1), belly__x=.010 * sin(w - .15), belly__z=.006 * cos(2 * w - .2), nose__z=.002 * sin(4 * w))
    for x, o in (("L", 0), ("R", .5)): p.add(**{f"ear_{x}__rx": .10 * cos(2 * w - .2), f"shoulder_{x}__y": .014 * -cos(w + o + .25)})
    p.blink(bump(t, .4, .03)); p.face(smile=.2)


def trot(p, t):
    ph = dict(hind_L=0, front_R=0, hind_R=.5, front_L=.5); gait(p, t, .235, .075, .46, ph, .030)
    p.add(cog__z=.020 * -cos(2 * t + .06), hips__rz=.05 * sin(t), hips__ry=.05 * cos(t), chest__rz=-.04 * sin(t), cog__rx=.02 * sin(2 * t), neck__rx=-.05 + .05 * cos(2 * t + .2), head__rx=.05 + .04 * cos(2 * t + .35), belly__z=.013 * cos(2 * t - .1))
    p.ears(back=.18 + .16 * cos(2 * t - .15)); p.face(smile=.35)


def run(p, t):
    ph = dict(hind_L=0, hind_R=-.07, front_L=.46, front_R=.38); gait(p, t, .255, .070, .40, ph, .030); a = t
    p.add(cog__z=.026 * cos(a - .80), cog__rx=.070 * sin(a + .06), hips__rx=-.14 * cos(a - .02), chest__rx=.10 * cos(a - .02), neck__rx=-.10 - .10 * cos(a), head__rx=.06 - .06 * sin(a + .06), belly__z=.020 * cos(a + .05), belly__y=.010 * sin(a), cog__y=.012 * sin(a))
    p.ears(back=.55 + .22 * sin(a)); p.face(smile=.5, brow_down=.2)
    p.add(cheek_L__z=.006 * sin(a - .1), cheek_R__z=.006 * sin(a - .1))


def jump(p, t):
    h, v = .26, 2 * .26 / .18                                                    # height and matching take-off speed
    p.add(cog__z=curve_through(t, (0, 0, 0), (.19, -.085, 0), (.35, .058, v), (.53, .058 + h, 0), (.71, .040, -v), (.81, -.080, 0), (.92, .006, 0), (1, 0, 0)))
    p.add(cog__rx=track(t, (0, 0), (.17, .08), (.31, -.07), (.37, -.07), (.53, 0), (.69, .12), (.81, .03), (1, 0)))
    for l in LIMBS:                                                              # front feet leave first, land first
        a, b = (.315, .715) if l[0] == "f" else (.352, .735)
        if a < t < b: u = (t - a) / (b - a); arc = 4 * u * (1 - u); p.add(**{f"foot_{l}__z": (h + .045) * arc, f"foot_{l}__y": (-.035 if l[0] == "f" else .045) * arc, f"foot_{l}__rx": .50 * arc})
        p.add(**{f"heel_{l}__rx": .60 * bump(t, a + .004, .036)})
    p.add(neck__rx=track(t, (0, 0), (.18, .16), (.32, -.16), (.55, 0), (.70, -.10), (.82, .18), (1, 0)), head__rx=track(t, (0, 0), (.20, .06), (.34, -.10), (.6, .04), (.84, .10), (1, 0)), belly__z=track(t, (0, 0), (.20, .012), (.32, -.022), (.55, .018), (.76, -.030), (.88, .012), (1, 0)))
    p.ears(back=track(t, (0, 0), (.2, .3), (.36, .75), (.55, -.1), (.68, -.45), (.82, .55), (.92, -.1), (1, 0))); p.blink(bump(t, .80, .03)); p.face(wide_eyes=track(t, (.2, 0), (.35, .7), (.66, .7), (.76, 0)), smile=track(t, (.2, 0), (.4, .7), (.8, .3), (1, 0)))


BODY = dict(lean=1, sit=.10, belly=.14, chin=.80, graze=.60)      # solved per character so bodies rest on the ground


def seated(p, k=1):
    p.add(cog__z=-BODY["sit"] * k, cog__rx=-(.13 + .12 * BODY["lean"]) * k, hips__rx=-(.34 - .07 * BODY["lean"]) * k, chest__rx=-.05 * k, neck__rx=(.05 + .04 * BODY["lean"]) * k, head__rx=(.10 + .08 * BODY["lean"]) * k, belly__y=-.012 * k)
    for x, s in (("L", 1), ("R", -1)): p.add(**{f"foot_hind_{x}__y": -.085 * k, f"foot_hind_{x}__x": .040 * s * k, f"foot_hind_{x}__rz": .30 * s * k, f"foot_front_{x}__y": .022 * k})


def sit_down(p, t):
    k = track(t, (0, 0), (.12, -.06), (.62, 1.08), (.80, .97), (1, 1)); seated(p, k)
    st = math.sin(pi * min(1, max(0, (t - .18) / .22))); s2 = math.sin(pi * min(1, max(0, (t - .36) / .22)))
    p.add(foot_hind_L__z=.030 * st, foot_hind_R__z=.030 * s2, hips__ry=.05 * (st - s2), head__rx=.10 * bump(t, .3, .14)); p.blink(bump(t, .55, .06)); p.ears(back=.25 * bump(t, .62, .08)); p.face(smile=.15)


def sit_idle(p, t):
    seated(p); p.breathe(t, 2, .8); p.add(head__rz=.10 * sin(t), head__ry=.05 * sin(t + .2), eyes__x=.02 * sin(t)); p.blink(max(bump(t, .22, .014), bump(t, .70, .014), bump(t, .745, .012)))
    p.add(ear_L__rx=-.5 * bump(t, .40, .016), ear_R__rx=-.5 * bump(t, .86, .016), nose__z=.004 * sin(t * 12) * bump(t, .58, .07)); p.face(smile=.15)


def loaf(p, k=1):
    p.add(cog__z=-BODY["belly"] * k, chest__rx=.10 * k)
    for x, s in (("L", 1), ("R", -1)): p.add(**{f"foot_front_{x}__y": -.085 * k, f"foot_front_{x}__x": -.012 * s * k, f"foot_hind_{x}__y": -.100 * k, f"foot_hind_{x}__x": .034 * s * k, f"foot_hind_{x}__rz": .22 * s * k})


def sleep(p, t):
    loaf(p); b = sin(t); p.add(cog__z=.005 * b, belly__z=-.010 * b, chest__rx=.20 - .008 * b, neck__rx=BODY["chin"] + .004 * b, head__rx=.34 - BODY["chin"], head__ry=.05, neck__y=-.012, belly__x=.004 * b, nose__z=.002 * sin(2 * t)); p.blink(1); p.ears(back=.45 - .04 * b, out=.10); p.add(ear_L__rx=-.35 * bump(t, .62, .025)); p.face(smile=.30)


def eat(p, t):
    c = t * 6; nib = max(0, sin(c)); up = bump(t, .5, .10) * 0
    p.add(cog__rx=.10, cog__z=-.045, chest__rx=.20, neck__rx=BODY["graze"] - .015 * sin(t), head__rx=-.02 + .02 * nib, head__rz=.10 * sin(t), jaw__rx=.02 + .16 * nib, nose__z=.004 * nib, belly__z=-.004 * sin(2 * t), jaw__rz=.05 * sin(c / 2)); p.face(brow_up=.7, wide_eyes=.45, smile=.35, lips_part=.45 * nib, puff=.25 + .25 * sin(c + .4))
    p.add(foot_front_L__x=.018, foot_front_R__x=-.018); p.blink(max(bump(t, .35, .02), bump(t, .8, .02))); p.ears(back=.12 + .04 * sin(c)); p.add(ear_R__rx=-.4 * bump(t, .55, .02), cheek_L__x=.006 * nib, cheek_R__x=-.006 * nib)


def yawn(p, t):
    o = track(t, (0, 0), (.18, .10), (.42, 1), (.62, 1.05), (.80, 0), (1, 0)); i = track(t, (0, 0), (.35, 1), (.62, 1), (.80, -.3), (1, 0))
    p.breathe(t, 1, .5); p.add(neck__rx=-.22 * o, head__rx=-.20 * o, jaw__rx=.56 * o, chest__rx=-.06 * i, belly__z=-.012 * i, tongue__rx=-.30 * o, tongue__y=-.020 * o, tongue__z=.010 * o, cog__y=.012 * o, head__ry=.05 * o)
    p.blink(min(1, o * 1.2)); p.ears(back=.55 * o, out=.12 * o); p.face(brow_up=.5 * o, lips_part=.35 * o, smile=.25 * track(t, (.75, 0), (.9, 1), (1, 0)))
    p.add(head__rz=.10 * sin(t * 5) * bump(t, .86, .05), jaw__rz=.10 * sin(t * 6) * bump(t, .84, .05))


def happy(p, t):
    u = (2 * t) % 1; h, v = .062, 2 * .062 / .23; sq = bump(u, .13, .10)          # two hops: squash, push, fly, cushion
    p.add(cog__z=curve_through(u, (0, -.026, -.12), (.13, -.040, 0), (.36, .004, v), (.59, .004 + h, 0), (.82, .004, -v), (1, -.026, -.12)))
    p.add(cog__ry=.07 * sin(t), hips__rz=.10 * cos(t), chest__rz=-.07 * cos(t), head__ry=-.14 * sin(t), head__rx=-.05 + .05 * sq, neck__rx=-.05, belly__z=-.014 * cos(u - .1))
    for l in LIMBS:
        a, b = (.35, .81) if l[0] == "f" else (.375, .835)
        if a < u < b: k = (u - a) / (b - a); arc = 4 * k * (1 - k); p.add(**{f"foot_{l}__z": (h + .006) * arc, f"foot_{l}__rx": .30 * arc})
    p.happy(1); p.face(smile=.8, mouth_o=.25); p.add(jaw__rx=.15 + .04 * sin(u)); p.ears(back=.26 * cos(u - .25), out=.10)


def swim(p, t):
    p.add(cog__rx=-.045 + .02 * sin(t), cog__z=.010 * sin(2 * t), chest__rz=.05 * sin(t), hips__rz=-.08 * sin(t), hips__rx=.05, neck__rx=-.10, head__rx=.06 + .02 * sin(2 * t), head__rz=-.03 * sin(t), belly__z=.004 * sin(2 * t))
    for l, o in dict(front_L=0, hind_R=.06, front_R=.5, hind_L=.56).items():
        a = t + o; p.add(**{f"foot_{l}__y": .085 * cos(a) + (.03 if l[0] == "h" else -.02), f"foot_{l}__z": .055 + .040 * sin(a), f"foot_{l}__rx": .55 + .45 * sin(a + .1)})
    p.ears(back=.25 + .05 * sin(2 * t)); p.blink(bump(t, .6, .04)); p.face(smile=.25)


def soak(p, t):
    loaf(p); b = sin(t); p.add(cog__z=.007 * b, cog__ry=.012 * sin(t + .2), belly__z=-.010 * b, chest__rx=-.10 - .016 * b, neck__rx=-.06 + .02 * b, head__rx=.03 + .02 * sin(t - .1), head__ry=.06 * sin(t + .1)); p.blink(1); p.ears(back=.20 + .04 * b, out=.06); p.face(smile=.75, puff=.18 + .12 * max(0, -b), brow_up=.3); p.add(ear_R__rx=-.45 * bump(t, .7, .02), nose__z=.002 * sin(3 * t))


def startled(p, t):
    k = track(t, (0, 0), (.06, -.3), (.16, 1), (.60, .85), (1, 0)); z = .10 * math.sin(pi * min(1, max(0, (t - .07) / .14)))
    p.add(cog__z=z + .006 * k - .02 * bump(t, .24, .03), neck__rx=-.22 * k, head__rx=.10 * k, chest__rx=-.06 * k, cog__y=.020 * k, belly__z=.012 * bump(t, .24, .03), eyes__x=.05 * track(t, (.30, 0), (.36, 1), (.44, 1), (.50, -1), (.58, -1), (.66, 0)))
    p.feet(z=max(0, z - .01)); p.ears(back=-.30 * k); p.add(jaw__rx=.20 * max(0, k)); p.face(wide_eyes=k, brow_up=.8 * k, mouth_o=.9 * k); p.blink(bump(t, .72, .02)); p.add(head__rx=.008 * sin(t * 14) * bump(t, .4, .1))


CLIPS = [  # name, frames at 30 fps, loops, function
    ("Idle", 120, 1, idle), ("LookAround", 120, 1, look_around), ("Walk", 32, 1, walk), ("Trot", 20, 1, trot), ("Run", 18, 1, run), ("Jump", 40, 0, jump),
    ("SitDown", 40, 0, sit_down), ("SitIdle", 120, 1, sit_idle), ("StandUp", 36, 0, lambda p, t: sit_down(p, 1 - t)), ("Sleep", 100, 1, sleep), ("Eat", 96, 1, eat), ("Yawn", 80, 0, yawn), ("Happy", 28, 1, happy),
    ("Swim", 36, 1, swim), ("Soak", 120, 1, soak), ("Startled", 50, 0, startled)]


RESERVE = .018                  # stand with a little bend left in the legs, so breathing never locks them
AIR = {"Jump", "Happy", "Run", "Trot", "Startled", "Swim"}


def units(C):
    """Feet and body travel scale with leg length; everything else with overall size."""
    s, leg = scale_of(C), C["front"][2] / .300
    return lambda key: 1 if key[0] == "@" or key[-3:-1] == ".r" else leg if key.startswith(("foot", "cog")) else s


def sample(C, name, n, loop, fn, every=None):
    st = every or (1 if n <= 50 else 2); fr = list(range(0, n + 1, st)); U = units(C); out = []
    for f in fr:
        p = Pose(); fn(p, (f / n) % 1 if loop else f / n); p.add(cog__z=-RESERVE); out.append({k: v * U(k) for k, v in p.items()})
    return fr, out


class Body:
    """Evaluates the real rig and the full skinned mesh, fur included, to measure contacts."""
    def __init__(self, rig, C):
        self.rig, self.C, self.pb = rig, C, rig.pose.bones; ob = bpy.data.objects[C["name"] + "_LOD0"]; me = ob.data; n = len(me.vertices)
        self.P = np.ones((n, 4)); co = np.zeros(n * 3); (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", co); self.P[:, :3] = co.reshape(-1, 3)
        names = [g.name for g in ob.vertex_groups]; self.W = np.zeros((n, len(names)))
        for v in me.vertices:
            for g in v.groups: self.W[v.index, g.group] = g.weight
        self.i4 = np.argsort(-self.W, 1)[:, :4]; self.w4 = np.take_along_axis(self.W, self.i4, 1)
        self.names = names; self.inv = np.stack([np.linalg.inv(np.array(rig.data.bones[b].matrix_local)) for b in names]); w = lambda *k: self.W[:, [names.index(b) for b in k]].sum(1)
        self.leg = {l: w(*LIMBS[l][1:4]) > .5 for l in LIMBS}; self.head = w("head", "jaw", "nose", "cheek_L", "cheek_R", "tongue") > .5
        self.trunk = ~(np.any(list(self.leg.values()), 0) | self.head)      # thighs and upper arms count as body: they touch the ground when sitting
        self.eye = w("eye_L", "eye_R", "ear_L", "ear_R") > .5; self.trunk &= ~self.eye
    def pose(self, p):
        for b in self.pb:
            if b.name.startswith("CTRL_") and "pole" not in b.name:
                k = b.name[5:]; b.location = [p.get(f"{k}.{a}", 0) for a in "xyz"]; b.rotation_euler = [p.get(f"{k}.r{a}", 0) for a in "xyz"]
        self.read()
    def read(self):
        bpy.context.view_layer.update(); M = np.stack([np.array(self.pb[b].matrix) for b in self.names]) @ self.inv
        z = (self.w4 * (M[:, 2][self.i4] * self.P[:, None]).sum(2)).sum(1); pb = self.pb
        self.gap = {l: np.array(pb["IK_" + b].tail - pb["IK_" + c].head) for l, (a, b, c, *_) in LIMBS.items()}
        self.knee = {l: math.degrees(pb[a].matrix.to_3x3().col[1].angle(pb[b].matrix.to_3x3().col[1])) for l, (a, b, *_) in LIMBS.items()}
        self.hip = pb["hips"].head.z; self.low = dict(trunk=z[self.trunk].min(), head=z[self.head].min(), **{l: z[m].min() for l, m in self.leg.items()}); return self


def solve_rest(body):
    """Find how low each body sits, lies, rests its chin and grazes."""
    C = body.C; leg = C["front"][2] / .300; BODY["lean"] = 1 if C["wide"] < 1.1 else 0        # a wide belly leaves no room to lean back
    def lows(fn, part, n=5):
        r = []
        for p in sample(C, "", 8, 1, fn, 2)[1]: body.pose(p); r.append(body.low[part])
        return min(r)
    for _ in range(3):
        BODY["sit"] += (lows(sit_idle, "trunk") + .004) / leg; BODY["belly"] += (lows(soak, "trunk") + .004) / leg
    for key, fn, want in (("chin", sleep, -.002), ("graze", eat, .004)):
        for _ in range(7):
            e = lows(fn, "head") - want * scale_of(C); BODY[key] = min(1.35, max(.1, BODY[key] + e / (.42 * scale_of(C))))
    lie = lows(sleep, "trunk"); BODY["sleep"] = lie
    print("REST-POSE", C["name"], {k: round(float(v), 3) for k, v in BODY.items()})


def settle(body, name, poses, loop):
    """Close any leg gap and lift anything below the floor, then smooth the corrections."""
    for it in range(7):
        dz = np.zeros(len(poses)); df = {l: np.zeros((len(poses), 3)) for l in LIMBS}
        for i, p in enumerate(poses):
            body.pose(p); dz[i] += max(0, -.004 - body.low["trunk"], -.004 - body.low["head"] if name != "Sleep" else 0)
            for l in LIMBS:
                g = body.gap[l]; d = np.linalg.norm(g)
                if d > 2e-4:
                    if p.get(f"foot_{l}.z", 0) > .006 * scale_of(body.C): df[l][i] += g * 1.08
                    else: dz[i] -= d * 1.15
                df[l][i][2] += max(0, -.0008 - body.low[l])
                if name == "Run" and it > 1 and body.low[l] < -.002: dz[i] += (-.0008 - body.low[l]) * .8      # leg fully folded: lift the body as well
        def soft(x):
            if it > 2: return x
            q = np.concatenate([x[-2:-1], x, x[1:2]]) if loop else np.concatenate([x[:1], x, x[-1:]]); y = .25 * q[:-2] + .5 * q[1:-1] + .25 * q[2:]
            return np.where(np.abs(y) > np.abs(x), y, x)
        dz = soft(dz)
        for l in LIMBS: df[l] = np.stack([soft(df[l][:, k]) for k in range(3)], 1)
        for i, p in enumerate(poses):
            p["cog.z"] = p.get("cog.z", 0) + dz[i]
            for l in LIMBS:
                for k, x in enumerate("xyz"): p[f"foot_{l}.{x}"] = p.get(f"foot_{l}.{x}", 0) + df[l][i][k]
        if loop: poses[-1] = dict(poses[0])
        if abs(dz).max() < 3e-4 and max(abs(v).max() for v in df.values()) < 3e-4: break


def write(rig, C, body, name, n, loop, fn):
    fr, poses = sample(C, name, n, loop, fn); settle(body, name, poses, loop)
    act = bpy.data.actions.new(name); act.use_fake_user = True; slot = act.slots.new("OBJECT", "Rig")
    bag = act.layers.new("Base").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    for b in [b for b in rig.pose.bones if b.name.startswith("CTRL_") and "pole" not in b.name]:
        k = b.name[5:]
        for path, axes in (("location", "xyz"), ("rotation_euler", ("rx", "ry", "rz"))):
            for i, a in enumerate(axes): curve(bag, f'pose.bones["{b.name}"].{path}', i, fr, [p.get(f"{k}.{a}", 0) for p in poses], b.name)
    for x in FACE: curve(bag, f'pose.bones["CTRL_head"]["{x}"]', 0, fr, [p.get("@" + x, 0) for p in poses], "CTRL_head")
    for l in LIMBS: curve(bag, f'pose.bones["CTRL_root"]["ik_{l}"]', 0, fr, [1.0] * len(fr), "CTRL_root")
    act.use_frame_range = True; act.frame_start, act.frame_end = 0, n; act.use_cyclic = bool(loop); return act, slot


def curve(bag, path, i, fr, vals, group):
    if max(vals) - min(vals) < 1e-6: fr, vals = fr[:1], vals[:1]
    fc = bag.fcurves.new(path, index=i); fc.keyframe_points.add(len(fr)); co = np.empty(2 * len(fr), np.float32); co[::2] = fr; co[1::2] = vals
    fc.keyframe_points.foreach_set("co", co)
    for k in fc.keyframe_points: k.interpolation = "BEZIER"; k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
    fc.update()


if __name__ == "__main__":
    name = sys.argv[sys.argv.index("--") + 1]; path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blend", name + ".blend")
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path)); C = CHARACTERS[name]; rig = bpy.data.objects[name + "_rig"]
    if rig.animation_data: rig.animation_data.action = None
    for a in list(bpy.data.actions): bpy.data.actions.remove(a)
    C = dict(C, name=name); sc = bpy.context.scene; hidden = [o for o in bpy.data.objects if o.type == "MESH"]
    vis = {o.name: o.hide_viewport for o in hidden}
    for o in hidden: o.hide_viewport = True                     # measuring uses its own light mesh
    body = Body(rig, C); solve_rest(body); made = [write(rig, C, body, *c) for c in CLIPS]
    ad = rig.animation_data or rig.animation_data_create(); sc.render.fps = 30; sc.frame_start, sc.frame_end = 0, CLIPS[0][1]
    # ---- every frame of every clip must pass, or the build fails
    bad = []; summary = {}; where = {}
    for (cn, n, loop, _), (act, slot) in zip(CLIPS, made):
        ad.action = act; ad.action_slot = slot; gap = floor = snap = 0; last = None
        for f in range(n + 1):
            sc.frame_set(f); body.read(); gap = max(gap, max(np.linalg.norm(g) for g in body.gap.values())); floor = min(floor, *body.low.values())
            if cn == "Idle" and f == 0: stand = (body.hip, body.knee["hind_L"], body.low["hind_L"])
            if cn == "Jump" and f < n / 2 and body.low["hind_L"] < stand[2] + .004: push = (body.hip - stand[0], body.knee["hind_L"] - stand[1])     # last frame on the ground wins
            if last: snap, where[cn] = max((snap, where.get(cn, "")), *((abs(body.knee[l] - last[l]), f"{l} f{f}") for l in LIMBS))
            last = dict(body.knee)
        summary[cn] = f"{gap * 1000:.1f}/{floor * 1000:.1f}/{snap:.0f}"; limit = 45 if cn in AIR else 25
        if gap > .0015 or floor < -.010 or snap > limit: bad.append(f"{cn} {summary[cn]} knee {where[cn]}")
    if push[0] < 0 or push[1] > 0: bad.append("Jump push-off")      # hips up and legs straighter than standing when the feet leave
    print("JUMP push-off", name, f"hips {push[0] * 1000:+.0f} mm, hind knee {push[1]:+.0f} deg against standing"); print("CHECK (gap mm, floor mm, knee deg/frame)", name, summary); print("CHECK", name, "FAILED " + str(bad) if bad else "PASSED")
    for o in hidden: o.hide_viewport = vis[o.name]
    ad.action, ad.action_slot = made[0]; sc.frame_set(0); bpy.ops.wm.save_mainfile()
    if bad and "--force" not in sys.argv: sys.exit(1)
