"""Sculpted form of each capybara, written as a signed distance field.
Units are metres. Forward is -Y, up is +Z, the character's left is +X."""
import numpy as np

A = np.array

CHARACTERS = {
    # Proportions follow real capybaras: a tall narrow brick of a head, a straight
    # line from ear to nose, a tiny mouth under the snout, high set-back eyes and
    # ears, a ruff instead of a neck, a high round rump and slim dark legs.
    "capy_adult": dict(s=1.0, lid_open=.90, wide=1.0,
        rump=((0, .300, .432), .258), mid=((0, .110, .402), .256), chest=((0, -.085, .418), .232),
        neck=((0, -.170, .520), .216),
        skull=((0, -.285, .665), (.158, .185, .162)),
        muzzle=((0, -.478, .628), (.108, .186, .136), .080),
        chin=((0, -.455, .505), (.078, .122, .052)),
        cheek=((.080, -.335, .578), .124),
        brow=((.092, -.366, .742), .042),
        eye=((.1200, -.3960, .7340), .0475), eye_dir=(.80, -.55, .24),
        ear=((.112, -.205, .800), .049, .072),
        front=((.116, -.105), .053, .300), hind=((.134, .290), .064, .310),
        foot_f=(.056, .092), foot_h=(.060, .114),
        mouth_z=.518, mouth_w=.30, smile=.016, nostril=(.046, .712),
    ),
    "capy_pup": dict(s=.78, lid_open=.96, wide=1.0,
        rump=((0, .150, .240), .142), mid=((0, .055, .228), .142), chest=((0, -.045, .240), .130),
        neck=((0, -.080, .300), .130),
        skull=((0, -.140, .410), (.130, .142, .134)),
        muzzle=((0, -.254, .374), (.085, .122, .100), .064),
        chin=((0, -.242, .284), (.062, .084, .038)),
        cheek=((.068, -.172, .342), .096),
        brow=((.076, -.200, .468), .034),
        eye=((.0990, -.2190, .4550), .0460), eye_dir=(.77, -.60, .20),
        ear=((.092, -.080, .515), .042, .062),
        front=((.069, -.055), .034, .175), hind=((.077, .148), .040, .180),
        foot_f=(.038, .059), foot_h=(.040, .071),
        mouth_z=.294, mouth_w=.31, smile=.015, nostril=(.036, .436),
    ),
    "capy_chonk": dict(s=1.14, lid_open=.72, wide=1.27,
        rump=((0, .345, .530), .372), mid=((0, .115, .492), .380), chest=((0, -.120, .510), .318),
        neck=((0, -.225, .600), .282),
        skull=((0, -.345, .760), (.190, .207, .186)),
        muzzle=((0, -.560, .716), (.130, .200, .154), .092),
        chin=((0, -.536, .578), (.100, .136, .064)),
        cheek=((.128, -.395, .640), .168),
        brow=((.106, -.434, .846), .048),
        eye=((.1410, -.4680, .8370), .0510), eye_dir=(.80, -.55, .24),
        ear=((.134, -.250, .913), .056, .080),
        front=((.202, -.140), .076, .345), hind=((.236, .345), .088, .355),
        foot_f=(.078, .112), foot_h=(.082, .136),
        mouth_z=.592, mouth_w=.31, smile=.018, nostril=(.055, .812),
    ),
}


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def ellipsoid(p, c, r):
    q = p - A(c); r = A(r)
    k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1) + 1e-9
    return k0 * (k0 - 1) / k1


def sphere(p, c, r):
    return np.linalg.norm(p - A(c), axis=-1) - r


def capsule(p, a, b, ra, rb):
    a, b = A(a, float), A(b, float); ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - (ra + (rb - ra) * t)


def rbox(p, c, h, r):
    q = np.abs(p - A(c)) - (A(h) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def mirrored(p):
    q = p.copy(); q[..., 0] = np.abs(q[..., 0]); return q


def scale_of(C):
    return C["s"]


def torso(C, p):
    s = scale_of(C); w = 1 + (C["wide"] - 1) * np.clip((p[..., 1] - C["neck"][0][1] + .02) / .16, 0, 1)
    p = p.copy(); p[..., 0] = p[..., 0] / w
    (r, rr), (m, mr), (c, cr), (n, nr) = C["rump"], C["mid"], C["chest"], C["neck"]
    d = capsule(p, r, m, rr, mr)
    d = smin(d, capsule(p, m, c, mr, cr), .05 * s)
    d = smin(d, capsule(p, c, n, cr, nr), .10 * s)
    return d


def head(C, p):
    s = scale_of(C); q = mirrored(p)
    d = ellipsoid(p, *C["skull"])
    mc, mh, mr = C["muzzle"]
    # the muzzle narrows a little toward the nose and is deepest at the lip
    pm = p.copy(); t = np.clip((A(mc)[1] - p[..., 1]) / mh[1], -1, 1)
    pm[..., 0] = p[..., 0] / (1 - .10 * t)
    d = smin(d, rbox(pm, mc, mh, mr), .145 * s)
    d = smin(d, sphere(q, *C["cheek"]), .07 * s)
    d = smin(d, ellipsoid(p, *C["chin"]), .035 * s)
    d = smin(d, sphere(q, *C["brow"]), .06 * s)
    e, er = C["eye"]
    d = smin(d, sphere(q, A(e) - A(C["eye_dir"]) * er * .16, er * 1.10), .030 * s)
    return d


def leg_points(C, which):
    (x, y), r, h = C[which]
    return dict(top=A((x, y, h)), r=r)


def toe_layout(C, which):
    """Centre (left side) and radius of each toe: four in front, three behind."""
    (x, y), r, h = C[which]; fw, fl = C["foot_f" if which == "front" else "foot_h"]; n = 4 if which == "front" else 3
    tr = fw * (.345 if n == 4 else .43); out = []
    for i in range(n):
        u = (i / (n - 1) - .5) * 2; out.append((x + u * (fw * 1.02 - tr * .80), y - fl * (1.04 - .20 * u * u), u, tr))
    return out


def legs(C, p, toes=False):
    s = scale_of(C); q = mirrored(p); out = None
    for which, foot, n in (("front", "foot_f", 4), ("hind", "foot_h", 3)):
        (x, y), r, h = C[which]; fw, fl = C[foot]
        back = .010 * s if which == "front" else .022 * s
        d = capsule(q, (x, y, h), (x, y + back * .4, .06 * s), r * 1.22, r * .84)
        d = smin(d, ellipsoid(q, (x, y - fl * .30, .030 * s), (fw * 1.02, fl * .92, .046 * s)), .035 * s)
        if toes:
            for cx, cy, u, tr in toe_layout(C, which):
                d = smin(d, ellipsoid(q, (cx, cy, tr * .80), (tr, tr * 1.3, tr * .86)), .010 * s)
        out = d if out is None else np.minimum(out, d)
    return out


def surface(C, p, part="all", toes=False):
    s = scale_of(C)
    if part == "torso": return smin(torso(C, p), head(C, p), .09 * s)
    if part == "head": return head(C, p)
    d = smin(torso(C, p), head(C, p), .09 * s)
    d = smin(d, legs(C, p, toes), .055 * s)
    return np.maximum(d, -p[..., 2])          # soles are flat on the ground


def gradient(f, p, e=1e-4):
    g = np.zeros_like(p)
    for i in range(3):
        o = np.zeros(3); o[i] = e
        g[..., i] = f(p + o) - f(p - o)
    return g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12)


def project(f, p, steps=5):
    p = p.copy()
    for _ in range(steps):
        p -= np.clip(f(p), -.05, .05)[..., None] * gradient(f, p) * .95
    return p


def march(f, o, d, far=.9):
    """Distance along rays o+t*d, starting inside, to the surface (batched)."""
    o, d = np.broadcast_arrays(np.asarray(o, float), np.asarray(d, float))
    lo = np.zeros(len(o)); hi = np.full(len(o), far)
    for n in (33, 17, 17, 17):                # each pass narrows the bracket 16x or more
        ts = lo + (hi - lo) * np.linspace(0, 1, n)[:, None]
        out = f(o + ts[..., None] * d) >= 0
        i = np.where(out.any(0), np.argmax(out, axis=0), n - 1); j = np.maximum(i - 1, 0); r = np.arange(len(o))
        lo, hi = ts[j, r], ts[i, r]
    return (lo + hi) / 2
