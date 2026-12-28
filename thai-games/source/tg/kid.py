"""Chibi Thai children: sculpted from distance fields, skinned to a 32-bone rig, with face shape keys."""
import bpy, numpy as np, math
from mathutils import Vector, Matrix
from . import sdf, geo, core
from .geo import *
from .sdf import cone, ball, ellip, union, smin, smax
UA, FA = .125, .115; dA = np.array([math.cos(math.radians(42)), 0, -math.sin(math.radians(42))]); SHO = np.array([.080, .004, .600]); ELB = SHO + dA * UA; WRI = ELB + dA * FA; HNX = WRI + dA * .046; F1 = HNX + dA * .025; F2 = F1 + dA * .023
HIP = np.array([.056, 0, .382]); KNE = np.array([.064, -.005, .214]); ANK = np.array([.066, .008, .052]); BAL = np.array([.071, -.046, .020]); TOE = np.array([.073, -.082, .016])
J = {'root': ((0, 0, 0), (0, .15, 0), None), 'hips': ((0, 0, .40), (0, 0, .455), 'root'), 'spine': ((0, 0, .455), (0, 0, .53), 'hips'), 'chest': ((0, 0, .53), (0, .004, .625), 'spine'), 'neck': ((0, .004, .625), (0, .006, .672), 'chest'), 'head': ((0, .006, .672), (0, .01, .985), 'neck'), 'hair': ((0, .02, .985), (0, .02, 1.09), 'head')}
_L = {'clav': ((.018, .004, .605), SHO, 'chest'), 'arm': (SHO, ELB, 'clav'), 'fore': (ELB, WRI, 'arm'), 'hand': (WRI, HNX, 'fore'), 'fing': (HNX, F1, 'hand'), 'tip': (F1, F2, 'fing'), 'thumb': (WRI + dA * .014 + np.array([0, -.018, 0]), WRI + dA * .040 + np.array([0, -.046, 0]), 'hand'),
      'thigh': (HIP, KNE, 'hips'), 'shin': (KNE, ANK, 'thigh'), 'foot': (ANK, BAL, 'shin'), 'toe': (BAL, TOE, 'foot')}
mx = np.array([-1, 1, 1])
for k, (a, b, p) in _L.items():
    for s, q in (('.L', 1), ('.R', mx)): J[k + s] = (np.array(a) * q, np.array(b) * q, p if p in ('chest', 'hips') else p + s)
J = {k: (np.array(a, float), np.array(b, float), p) for k, (a, b, p) in J.items()}

NECK = .024
for k in ('head', 'hair'): J[k] = (J[k][0] - [0, 0, NECK if k == 'hair' else NECK * .6], J[k][1] - [0, 0, NECK], J[k][2])
J['neck'] = (J['neck'][0], J['head'][0], 'chest')
def limb_prims():
    out = []                                                           # (bone, sdf, group)
    up = np.array([0, 0, 1.]); nrm = np.cross(dA, [0, 1, 0]); nrm = nz(nrm)  # back-of-hand normal
    for s, q in (('.L', np.ones(3)), ('.R', mx)):
        c = lambda a, b, ra, rb: cone(np.array(a) * q, np.array(b) * q, ra, rb); e = lambda p, r: ball(np.array(p) * q, r)
        out += [('arm' + s, c(SHO, ELB, .0355, .0275), 'body'), ('fore' + s, c(ELB, WRI, .0285, .0215), 'body'), ('clav' + s, c((.03, .004, .6), SHO, .034, .034), 'body')]
        palm = WRI + dA * .027; ax = np.stack([dA, [0, 1, 0], nz(np.cross(dA, [0, 1, 0]))], 1) * q[:, None]
        out += [('hand' + s, ellip(palm * q, (.032, .0315, .0180), ax), 'hand'), ('hand' + s, c(WRI - dA * .01, WRI + dA * .012, .0215, .0195), 'hand')]
        for i, (y, l, sp) in enumerate(((-.0245, .90, -.0070), (-.0083, 1., -.0024), (.0083, .97, .0024), (.0240, .82, .0068))):
            b0 = HNX - dA * .008 + np.array([0, y * .88, 0]); b1 = HNX + dA * .025 * l + np.array([0, y + sp * .8, 0]); b2 = b1 + dA * .019 * l + np.array([0, sp * .8, 0]) + np.array([-.67, 0, -.74]) * .003
            out += [('fing' + s, c(b0, b1, .0098, .0092), 'hand%d' % i), ('tip' + s, c(b1, b2, .0092, .0086), 'hand%d' % i)]
        t0, t1 = J['thumb' + '.L'][0], J['thumb' + '.L'][1]; out += [('thumb' + s, c(t0 + dA * .002, t1, .0122, .0098), 'thumb')]
        out += [('thigh' + s, c(HIP, KNE, .054, .037), 'body'), ('shin' + s, c(KNE, ANK, .0365, .0265), 'body'), ('shin' + s, ellip((KNE * .62 + ANK * .38 + [0, .010, 0]) * q, (.034, .034, .05)), 'body')]
        out += [('foot' + s, c(ANK + [0, .012, -.026], BAL + [-.001, .006, .004], .0265, .0250), 'foot'), ('foot' + s, c(ANK + [0, 0, .01], ANK + [0, -.004, -.02], .0262, .027), 'foot'), ('toe' + s, ellip((BAL + [0, -.010, .001]) * q, (.0345, .026, .0185)), 'foot')]
        for i, (x, y, r) in enumerate(((-.0190, -.040, .0142), (.0010, -.0395, .0107), (.0135, -.0355, .0098), (.0245, -.0290, .0090), (.0335, -.0205, .0083))): out += [('toe' + s, c(BAL + [x, y * .5, 0], BAL + [x, y, r - .0205], r * .95, r), 'toe%d' % i)]
    out += [('hips', ellip((0, .002, .405), (.090, .074, .064)), 'body'), ('spine', ellip((0, -.009, .470), (.083, .077, .068)), 'body'), ('chest', ellip((0, 0, .553), (.082, .062, .066)), 'body'), ('neck', cone((0, .004, .612), (0, .006, .70), .036, .034), 'body')]
    return out
PR = limb_prims()
def group(names, k): return union([f for b, f, g in PR if g in names], k)
f_body0 = union([(f, .034 if b in ('hips', 'spine', 'chest', 'neck') else .026 if b[:4] in ('clav', 'thig') else .012) for b, f, g in sorted(PR, key=lambda x: x[0] not in ('hips', 'spine', 'chest', 'neck')) if g == 'body'])
def f_hand(p):
    d = group(('hand',), .010)(p)
    for i in range(4): d = smin(d, group(('hand%d' % i,), .003)(p), .0028)
    return smin(d, group(('thumb',), .006)(p), .008)
def f_foot(p):
    d = group(('foot',), .022)(p)
    for i in range(5): d = smin(d, group(('toe%d' % i,), .003)(p), .0022)
    return d
def f_body(p): return smin(smin(f_body0(p), f_hand(p), .010), f_foot(p), .014)
def head_sdf(cheek=1.):
    fs = [(ellip((0, .014, .846), (.158, .152, .148)), .05), (ellip((0, -.016, .774), (.136 * cheek, .122, .105)), .07)]
    for q in (1, -1): fs += [(ellip((q * .092, -.052, .755), (.055, .060, .049)), .05)]
    fs += [(ellip((0, -.139, .789), (.0155, .0135, .0105)), .014)]
    u = union(fs)
    return u
def f_ear(q):
    A = R('z', q * 24) @ R('y', q * 10); o, i = ellip((q * .160, .014, .792), (.0165, .0310, .0395), A), ellip((q * .1755, .004, .794), (.0120, .0190, .0260), A); lobe = ellip((q * .150, .006, .764), (.013, .016, .016))
    return lambda p: smax(smin(o(p), lobe(p), .014), -i(p), .006)
f_head = head_sdf()
def bone_dist(P):
    names = list(J); D = np.full((len(P), len(names)), 1e3)
    for b, f, g in PR: i = names.index(b); D[:, i] = np.minimum(D[:, i], f(P))
    D[:, names.index('head')] = np.minimum(D[:, names.index('head')], f_head(P) + np.maximum(.70 - P[:, 2], 0) * 1.4)
    return names, D
def weights(P, sig=.010, only=None, drop=()):
    names, D = bone_dist(P); D = np.maximum(D, -.02)
    for i, n in enumerate(names):
        if n in drop or (only and n not in only): D[:, i] = 1e3
        if n.endswith('.L'): D[:, i] += np.maximum(-P[:, 0], 0) * 4
        if n.endswith('.R'): D[:, i] += np.maximum(P[:, 0], 0) * 4
    W = np.exp(-(D - D.min(1, keepdims=True)) / sig); k = np.sort(W, 1)[:, -4][:, None]; W = np.where(W >= np.maximum(k, .02), W, 0); return names, W / W.sum(1, keepdims=True)

class Part:                                                            # mesh + normals + weights, collected into one skinned mesh
    def __init__(s, m, n, w): s.m, s.n, s.w = m, n, w
class Kid:
    def __init__(s, name, skin='#f0b184', **k): s.name, s.skin = name, col(skin); s.parts = []; s.face = []; s.opt = k; s.solids = [f_body, f_head]
    def add(s, m, f=None, rigid=None, w=None, n=None, **k):
        m = geo.unify(m)
        n = (sdf.grad(f, m.v) if f is not None else core.vnormals(m)) if n is None else n
        if f is not None and not any(f is g for g in s.solids): s.solids.append(f)
        if rigid is not None: W = np.zeros((len(m.v), len(J))); W[:, list(J).index(rigid)] = 1
        else: W = weights(m.v, **k)[1] if w is None else w
        s.parts.append(Part(m, n, W)); return m
def soft_ao(K, P, N):
    o = np.zeros(len(P))
    for h, w in ((.025, .35), (.045, .35), (.075, .30)): q = P + N * h; d = np.min([g(q) for g in K.solids], 0); o += w * np.clip((h - d) / h, 0, 1)
    return smooth(.12, .95, o)
def blush(P, c, r, k=.5): return np.exp(-(((P - c) / r) ** 2).sum(1)) * k

def skin_body(K, cover=None):
    """Bare body; cover(p)<0 marks volume hidden by clothes (removed)."""
    R_ = '#e8786a'
    def shade(P):
        k = np.zeros(len(P))
        for q in (1, -1):
            S = np.array([q, 1, 1.])
            for c, r, a in ((KNE + [0, -.036, 0], .026, .5), (ELB + [0, .026, 0], .022, .45), (F2, .02, .5), (TOE + [0, 0, .006], .022, .45), (ANK + [0, .03, -.03], .02, .35)): k = np.maximum(k, blush(P, c * S, r, a))
        return k
    A = [(f_body, (-.32, -.12, .038), (.32, .12, .668), .0125), (f_body, None, None, .0056), (f_body, None, None, .0064)]
    b = sdf.mesh(f_body, (-.25, -.12, .03), (.25, .12, .69), .0105)
    wr = lambda p: np.maximum(np.minimum(*[((p - (WRI * [q, 1, 1])) @ (-dA * [q, 1, 1])) for q in (1, -1)]) + .004, .15 - np.abs(p[:, 0]))       # <0 past the wrists
    an = lambda p: p[:, 2] - (ANK[2] + .006)
    b = sdf.split(b, lambda p: np.minimum(wr(p), an(p)), keep='out'); b = sdf.split(b, lambda p: .684 - p[:, 2], keep='out')
    for q in (1, -1):
        for x, y in ((-.0080, -.089), (.0085, -.087), (.0195, -.082), (.0295, -.074)): K.add(sdf.stroke(f_foot, [(q * (BAL[0] + x - .001), BAL[1] + .046 + y + .012, .036), (q * (BAL[0] + x), BAL[1] + .046 + y, .030)], .0034, .0009, mix(K.skin, '#a8432f', .6)), f_foot, rigid='foot.L' if q > 0 else 'foot.R')
    if cover: b = sdf.split(b, cover, keep='out')
    K.add(b.color(K.skin).mat('skin').paint(shade, R_), f_body)
    for q in (1, -1):
        c = (WRI + dA * .042) * [q, 1, 1]; h = sdf.mesh(f_body, c - .072, c + .072, .0050, relax=3); h = sdf.split(h, lambda p: (p - WRI * [q, 1, 1]) @ (-dA * [q, 1, 1]) + .002, keep='in')
        K.add(h.color(K.skin).mat('skin').paint(shade, R_), f_body)
        c = (ANK * .4 + BAL * .6) * [q, 1, 1]; h = sdf.mesh(f_body, c - [.055, .085, .035], c + [.055, .075, .05], .0060, relax=3); h = sdf.split(h, lambda p: p[:, 2] - (ANK[2] + .008), keep='in')
        K.add(h.color(K.skin).mat('skin').paint(shade, R_), f_body)
def head(K, hairline=None, ears=True):
    m = sdf.mesh(f_head, (-.2, -.18, .64), (.2, .19, 1.02), .0100); m = sdf.split(m, lambda p: np.maximum(p[:, 2] - .690, np.hypot(p[:, 0], p[:, 1] - .005) - .030), keep='out')
    if hairline: m = sdf.split(m, hairline, keep='out')
    def sh(P):
        k = np.zeros(len(P))
        for q in (1, -1): k = np.maximum(k, blush(P, np.array([q * .163, -.002, .80]), .02, .55))
        return np.maximum(k, blush(P, np.array([0, -.152, .789]), .013, .5))
    n = sdf.grad(f_head, m.v); fr = smooth(.02, -.10, m.v[:, 1])[:, None]; n = nz(n + fr * np.array([0, -.35, .42]))     # flatter face shading: keeps the shadow under the chin
    K.add(m.color(K.skin).mat('skin').paint(sh, '#e8786a'), f_head, rigid='head', n=n)
    for q in (1, -1):
        if K.opt.get('hair') in ('hijab', 'bob'): break
        g = f_ear(q); e = sdf.mesh(g, (min(q * .125, q * .19), -.035, .735), (max(q * .125, q * .19), .06, .85), .0062, relax=4); c = np.array([q * .176, .002, .794])
        K.add(e.color(K.skin).mat('skin').paint(lambda P: blush(P, c, .017, .75), '#dd6f5c'), g, rigid='head')
        K.add(sdf.stroke(g, [(q * .172, -.008, .812), (q * .170, .008, .806), (q * .168, .012, .790), (q * .170, .0, .778)], .0036, .0009, mix(K.skin, '#a8432f', .6)), g, rigid='head')
    K.add(sdf.stroke(f_head, [(-.0085, -.15, .7815), (0, -.155, .7775), (.0085, -.15, .7815)], .0034, .0010, mix(K.skin, '#a8432f', .62)), f_head, rigid='head')
    K.face_parts = face(K)
INKC = '#33191a'
def arc_pts(cx, cz, w, h, n=9, tilt=0.): t = np.linspace(-1, 1, n); return cx + t * w, cz + h * (1 - t * t) + tilt * t
def fband(X, Z0, Z1, off, c, cols=None, mat='face'):                    # strip between two curves on the face
    k = np.linspace(0, 1, 4)[:, None]; return sdf.decal(f_head, np.stack([X] * 4), Z0[None] * (1 - k) + Z1[None] * k, off, c, mat, cols, True)
IRIS = ['#6b3a26', '#b3693a']
def eye_shape(q, kind, girl):
    """Same topology for every expression so they can be shape keys. Returns list of decals."""
    cx, cz = q * .0640, .8075; rx, rz = .0245, .0345; O = []
    n = 30; h = np.arange(n + 1) / n * 2 * np.pi; r = np.linspace(0, 1, 4)[:, None]
    def disc(cx, cz, rx, rz, off, cin, cout=None, sq=0., up=0., w=1.):   # sq: 1 = squashed to a line along an arc of height up
        x = np.cos(h) * r * rx * w; z = np.sin(h) * r * rz * (1 - sq) + up * (1 - (x / (rx * w)) ** 2) * sq
        top = (np.sin(h) * r)[..., None] * .5 + .5; cc = col(cin) * top + col(cout or cin) * (1 - top); return sdf.decal(f_head, cx + x, cz + z, off, cin, 'face', cc, True)
    sq, up, dz = {'open': (0, 0, 0), 'blink': (.93, -.007, -.006), 'happy': (.90, .017, -.004), 'wide': (-.10, 0, .002), 'squint': (.52, .003, -.002)}[kind]
    O.append(disc(cx, cz + dz, rx * 1.02, rz, .0012, '#2a1413', IRIS[0], sq, up))
    O.append(disc(cx, cz + dz - rz * .30 * (1 - sq), rx * .66, rz * .50, .0017, IRIS[0], IRIS[1], sq, up * .9, .9))
    O.append(disc(cx, cz + dz, rx * .56, rz * .60, .0022, '#1c0d0f', None, sq, up * .9))
    hd = 0 if sq < .8 else 1
    O.append(disc(cx - .0085, cz + dz + rz * .40 * (1 - sq) + up * hd * .8, .0092 * (1 - .97 * hd), .0112 * (1 - .97 * hd), .0028, '#ffffff', None, sq * .6, 0)); O.append(disc(cx + .0085, cz + dz - rz * .48 * (1 - sq) + up * hd * .8, .0042 * (1 - .97 * hd), .0046 * (1 - .97 * hd), .0028, '#fff3e0', None, sq * .6, 0))
    t = np.linspace(-1, 1, 17); w = rx * 1.10; o = t * q
    if kind in ('open', 'wide', 'squint'): k = {'open': 1., 'wide': 1.1, 'squint': .46}[kind]; zc = cz + dz + rz * k * np.sqrt(np.maximum(1 - (.90 * t) ** 2, 0)) + .0012
    else: zc = cz + {'blink': -.010, 'happy': .006}[kind] + {'blink': -.007, 'happy': .017}[kind] * (1 - t * t)
    if girl and kind != 'happy': zc = zc + np.maximum(o - .60, 0) * .020
    th = (.0072 if girl else .0056) * np.sqrt(np.maximum(1 - np.abs(t) ** 3, 0)) + .0002
    O.append(fband(cx + t * w, zc + th * .75, zc - th * .45, .0032, INKC)); return O
def mouth_shape(kind):
    t = np.linspace(-1, 1, 15); cz = .7475; O = []
    W, up, dn, cv = {'smile': (.0250, .0016, .0016, .0105), 'open': (.0270, .0012, .0240, .0075), 'o': (.0115, .0085, .0125, .000), 'grit': (.0225, .0040, .0050, .003), 'sad': (.0200, .0016, .0016, -.008)}[kind]
    mid_ = cz - cv * (1 - t * t) + cv * .5; e = np.sqrt(np.maximum(1 - t * t, 0)); z0, z1 = mid_ + up * e, mid_ - dn * e
    O.append(fband(t * W, z0 + .0016 * (e * .5 + .5), z1 - .0022 * (e * .7 + .3), .0014, INKC)); O.append(fband(t * W * .86, z0 * .98 + z1 * .02 - .0002, z1 + .0004 * e, .0019, '#a8303a', None))
    tk = {'open': 1, 'o': .5}.get(kind, .02); O.append(fband(t * W * .55, mid_ - dn * e * (1 - .52 * tk) , z1 + .0008 * e, .0024 if tk > .1 else .0004, '#ff8d86')); th = {'open': 1., 'grit': 1.6}.get(kind, .02); O.append(fband(t * W * .70, z0 - .0004 - .0044 * th * np.minimum(1, e * 1.6), z0 - .0006 * e, .0026 if th > .1 else .0004, '#fffdf4')); return O
def brow_shape(q, kind, girl):
    t = np.linspace(-1, 1, 11); dz, tilt, hh = {'n': (0, 0, .006), 'up': (.012, .002, .009), 'angry': (-.004, -.0095, .002), 'sad': (.004, .008, .004)}[kind]; w = .0205; zc = .8700 + dz + hh * (1 - t * t) - tilt * t * q * -1; th = (.0036 if girl else .0052) * np.sqrt(np.maximum(1 - np.abs(t) ** 2.6, 0)) * (.62 - .38 * t * q); return [fband(q * .066 + t * w, zc + th, zc - th * .6, .0014, K_BROW)]
K_BROW = '#3b2220'
EXPR = {'basis': dict(e='open', m='smile', b='n'), 'blink': dict(e='blink'), 'happy': dict(e='happy'), 'wide': dict(e='wide', b='up'), 'squint': dict(e='squint', b='angry'), 'mouth_open': dict(m='open'), 'mouth_o': dict(m='o'), 'grit': dict(m='grit'), 'sad': dict(m='sad', b='sad')}
def face(K):
    girl = K.opt.get('girl', False); out = {}; IRIS[:] = K.opt.get('iris', ['#6b3a26', '#b3693a'])
    for ex, d in EXPR.items():
        d = {**EXPR['basis'], **d}; L = [x for q in (1, -1) for x in eye_shape(q, d['e'], girl)] + mouth_shape(d['m']) + [x for q in (1, -1) for x in brow_shape(q, d['b'], girl)]; out[ex] = L
    for q in (1, -1): ck = sdf.ell_decal(f_head, q * .099, .7665, .0285, .0195, .0007, '#f58a7c', 'skin', n=20, rings=4, edge=K.skin); K.add(ck, f_head, rigid='head', n=nz(sdf.grad(f_head, ck.v) + np.array([0, -.35, .42])))
    fl = [np.cross(x.v[x.f[:, 1]] - x.v[x.f[:, 0]], x.v[x.f[:, 2]] - x.v[x.f[:, 0]]).sum(0)[1] > 0 for x in out['basis']]
    return {k: join([x.flip() if z else x for x, z in zip(L, fl)]) for k, L in out.items()}

# ---------------------------------------------------------------- hair
def head_off(o): return lambda p: ellip((0, .014, .846), (.158 + o, .152 + o, .148 + o))(p)
def flower(c1='#fffaf0', c2='#ffcf3a', r=.022, n=5, th=.004):
    L = []
    for k in range(n):
        p = ribbon([(0, 0, 0), (0, r * .5, r * .22), (0, r, r * .12)], [r * .35, r * .95, r * .12], th=th, c=c1, sub=4, k=5, cup=.25, cols=None, up=(0, 0, 1)); p = p.paint(lambda P: 1 - smooth(r * .15, r * .62, np.hypot(P[:, 0], P[:, 1])), c2); L.append(p.rot('z', k * 360 / n))
    return join(L + [ell(r * .16, r * .16, r * .14, 8, c=mix(c2, '#e07020', .3)).move(0, 0, r * .1)])
def leaf_tuft(base, dirs, r, c, mat='hair'):
    b = np.array(base, float); return join([tube([b, b + np.array(d) * .5 + np.array(e) * .2, b + np.array(d)], lambda t: r * (1 - t) ** .75 + .0006, 8, c, mat, sub=5) for d, e in dirs])
def bead_ring(c, R_, r, n, col1, col2=None, tilt=None, z=None):
    L = []
    for k in range(n): h = 2 * np.pi * k / n; L.append(ell(r, r, r * .9, 8, c=col2 if col2 and k % 2 else col1).move(R_ * math.cos(h), R_ * math.sin(h), 0))
    m = join(L); return (m.mat3(frame(tilt)) if tilt is not None else m).move(*c)
def solid(K, f, lo, hi, vox, c, mat='plain', uv=None, wk=None, relax=5): m = sdf.mesh(f, lo, hi, vox, c, mat, relax, uv); return m
def hair_lines(K, f, n, z0, z1, c, y0=.02, r=.1, w=.0045, spread=(-1, 1), seed=1, w_=None):
    q = np.random.default_rng(seed)
    for k in range(n):
        h = np.pi * (.5 + spread[0] + (spread[1] - spread[0]) * (k + .5) / n) + q.uniform(-.06, .06); d = np.array([math.cos(h), math.sin(h)]); a, b = z0 - q.uniform(0, .02), z1 + q.uniform(0, .05)
        P = [(d[0] * r * u, y0 + d[1] * r * u, a + (b - a) * s) for s, u in ((0, .45), (.35, .95), (.7, 1.25), (1, 1.35))]; K.add(sdf.stroke(f, P, w, .0010, c), f, rigid='head')
def hair(K, style, c='#2b2026'):
    hi = mix(c, '#7a6a8a', .35); lo_ = mix(c, '#000000', .35); rg = dict(rigid='head')
    if style in ('juk', 'klae', 'ko'):
        spots = {'juk': [((0, .022, .996), .072, (0, .1, 1))], 'klae': [((s * .098, .012, .958), .052, (s * .72, 0, .7)) for s in (1, -1)], 'ko': [((0, -.072, .974), .056, (0, -.55, .85))]}[style]
        for C, R0, D in spots:
            C, D = np.array(C), nz(np.array(D, float)); cap = lambda p, C=C, R0=R0: smax(head_off(.0055)(p), np.linalg.norm(p - C, axis=1) - R0 - .007 * np.cos(6 * np.arctan2(p[:, 1] - C[1], p[:, 0] - C[0])), .012)
            f = union([(cap, .01), (cone(C - D * .01, C + D * .020, R0 * .55, .016), .035)]); m = sdf.mesh(f, C - .1, C + .1, .0085, c, 'hair', 5, lambda P: np.stack([np.arctan2(P[:, 1] - C[1], P[:, 0] - C[0]) / 6.283 * 1, np.linalg.norm(P - C, axis=1) * 5], 1)); K.add(m.swapuv(), f, **rg)
            for k in range(9):
                h = 2 * np.pi * k / 9 + .2; X = frame(D); e = X[:, 0] * math.cos(h) + X[:, 1] * math.sin(h); K.add(sdf.stroke(f, [C + D * .018 + e * .016, C + D * .008 + e * R0 * .45, C + e * R0 * .86], .0036, .0009, lo_), f, **rg)
            big = style == 'juk'; B = C + D * (.052 if big else .040); rb = .036 if big else .026; g = union([(ellip(B, (rb, rb, rb * .86), frame(D)), .012), (cone(C + D * .012, B, .017, .02), .02)])
            m = sdf.mesh(g, B - .07, B + .07, .0075, c, 'hair', 5, lambda P: np.stack([np.arctan2((P - B) @ frame(D)[:, 1], (P - B) @ frame(D)[:, 0]) / 6.283, (P - B) @ D * 6], 1)); bone = 'hair' if big else 'head'; K.add(m.swapuv(), g, rigid=bone)
            for k in range(4 if big else 3):                           # swirl lines + loose tip
                X = frame(D); P = [B + D * rb * .8 * math.cos(u) + (X[:, 0] * math.cos(k * 1.6 + u * 1.3) + X[:, 1] * math.sin(k * 1.6 + u * 1.3)) * rb * math.sin(u) for u in (.35, .8, 1.3, 1.9, 2.4)]; K.add(sdf.stroke(g, P, .0045, .0009, lo_), g, rigid=bone)
            X = frame(D); K.add(leaf_tuft(B + D * rb * .55, [(D * .030 + X[:, 0] * .014, X[:, 1] * .02), (D * .026 - X[:, 0] * .016, X[:, 0] * -.02), (D * .022 + X[:, 1] * .018, D * .02)], rb * .34, c), rigid=bone)
            if K.opt.get('garland', big): K.add(bead_ring(C + D * .026, .0245 if big else .021, .0078 if big else .0066, 11 if big else 10, '#fffdf2', '#fff3c4', D), rigid=bone)
            else: K.add(torus(.0185, .0065, 18, 8, K.opt.get('tie', '#e23b3b')).mat3(frame(D)).move(*(C + D * .026)), rigid=bone)
        return
    ph = np.random.default_rng(3).random(9) * 6
    def cap(win, off=.013, ext=()):
        def f(p):
            d = head_off(off)(p)
            for g, k in ext: d = smin(d, g(p), k)
            return smax(d, -win(p), .015)
        return f
    zig = lambda p, a, n: a * np.abs(np.sin(np.arctan2(p[:, 0], .16 - p[:, 1]) * n))
    if style == 'bob':
        win = lambda p: smax(smax(p[:, 2] - .874 - zig(p, .010, 9), np.abs(p[:, 0]) - .121 + np.maximum(p[:, 2] - .8, 0) * .2, .02), p[:, 1] + .030, .03); f = cap(win, .014, [(ellip((0, .045, .790), (.158, .125, .125)), .05), (ellip((.118, .0, .765), (.047, .070, .078)), .04), (ellip((-.118, .0, .765), (.047, .070, .078)), .04)]); g = lambda p: smax(f(p), .708 + .012 * np.cos(p[:, 0] * 22) - p[:, 2], .02)
    elif style in ('pia', 'bun', 'pony'):
        win = lambda p: smax(p[:, 2] - .918 + .30 * np.abs(p[:, 0]) + 2.2 * p[:, 0] ** 2 , p[:, 1] + .012 - .25 * np.maximum(.85 - p[:, 2], 0), .02); f = cap(win, .012, [(ellip((0, .055, .800), (.140, .105, .105)), .05)]); g = lambda p: smax(f(p), .722 - p[:, 2], .02)
    elif style == 'short':
        win = lambda p: smax(p[:, 2] - .893 - zig(p, .022, 6.5) - .25 * p[:, 0], p[:, 1] + .010 + np.maximum(.86 - p[:, 2], 0) * -.30, .018); f = cap(win, .013); g = lambda p: smax(f(p), .752 - .3 * np.maximum(.05 - p[:, 1], 0) - p[:, 2], .02)
    elif style == 'hijab':
        win = lambda p: ellip((0, -.17, .800), (.116, .17, .100))(p); f0 = (lambda h_: lambda p: smax(h_(p), -win(p), .010))(union([(lambda p: f_head(p) - .015, .02), (ellip((0, .02, .775), (.150, .135, .115)), .06), (cone((0, .012, .70), (0, .004, .600), .070, .100), .06), (ellip((0, -.012, .575), (.112, .088, .060)), .04)])); g = lambda p: smax(f0(p), .528 + .05 * (np.abs(p[:, 0]) / .1) ** 2 + .008 * np.cos(p[:, 0] * 70) - p[:, 2], .012)
        cc = K.opt.get('scarf', '#3aa6a0'); m = sdf.mesh(g, (-.21, -.19, .50), (.21, .22, 1.03), .0125, cc, 'plain', 5); m = sdf.split(m, lambda p: win(p) - .012, c=mix(cc, '#ffffff', .45)); W = weights(m.v, only=('head', 'neck', 'chest'))[1]; n_ = list(J); t = smooth(.60, .72, m.v[:, 2]); W = np.zeros_like(W); W[:, n_.index('head')] = t; W[:, n_.index('chest')] = 1 - t
        K.add(m, g, w=W); K.cover_head = lambda p: g(p) + .010
        for P in ([(.09, -.12, .70), (.03, -.13, .655), (-.05, -.12, .625), (-.09, -.09, .60)], [(-.10, -.10, .70), (-.05, -.13, .665), (.02, -.12, .640)], [(.10, -.06, .66), (.06, -.10, .60), (.0, -.11, .575)], [(.02, -.12, .600), (.0, -.12, .565), (-.01, -.12, .545)]): K.add(sdf.stroke(g, P, .0055, .0009, mix(cc, '#12303a', .55)), g, w=None, only=('head', 'neck', 'chest'))
        return
    m = sdf.mesh(g, (-.215, -.19, .68), (.215, .22, 1.03), .0108, c, 'hair', 5, lambda P: np.stack([np.arctan2(P[:, 1] - .02, P[:, 0]) / 6.283 * 2, P[:, 2] * 3.2], 1)); m = m.swapuv(); m.uv = m.uv * [1, 1]; K.add(m, g, **rg); K.cover_head = lambda p: g(p) + .010
    for k, h in enumerate(np.linspace(-1.02, 1.02, 13)):                 # painted highlight band
        d = np.array([math.sin(h), -math.cos(h)]); a = .945 + .010 * math.cos(h * 2) - .004 * (k % 2); L = (.017, .026)[k % 2] * (1 - .35 * abs(h)); K.add(sdf.stroke(g, [(d[0] * r_ * .15, .01 + d[1] * r_ * .15, z) for r_, z in ((.85, a + L), (.93, a), (1., a - L))], .0165 - .004 * (k % 2), .0007, mix(c, '#8f7ab8', .40)), g, **rg)
    if style == 'bob':
        for k, x in enumerate(np.linspace(-.095, .095, 7)): K.add(sdf.stroke(g, [(x * .35, -.10, .985), (x * .75, -.15, .945), (x, -.16, .90), (x * 1.02, -.16, .878)], .0045, .0010, lo_), g, **rg)
        hair_lines(K, g, 11, .97, .74, lo_, spread=(-.62, .62), r=.13)
    elif style == 'short':
        for k, x in enumerate(np.linspace(-.09, .10, 6)): K.add(sdf.stroke(g, [(x * .4 + .02, -.07, .985), (x * .8 + .012, -.14, .95), (x, -.16, .912)], .0048, .0010, lo_), g, **rg)
        hair_lines(K, g, 9, .96, .80, lo_, spread=(-.6, .6), r=.13)
    else:
        for x in (-.10, -.066, -.03, .03, .066, .10): K.add(sdf.stroke(g, [(x * .12, -.05, .995), (x * .6, -.13, .955), (x * 1.05, -.12, .90 - abs(x) * .3), (x * 1.25, -.04, .86 - abs(x) * .3)], .0042, .0010, lo_), g, **rg)
        hair_lines(K, g, 9, .97, .80, lo_, spread=(-.55, .55), r=.13)
        if style == 'pia':
            for s in (1, -1):
                P = catmull([(s * .128, .030, .775), (s * .160, .000, .735), (s * .158, -.040, .690), (s * .142, -.070, .640), (s * .134, -.082, .590)], 8); L = lens(P); L /= L[-1]; n = 9
                for k in range(n):
                    t = (k + .5) / n; q = np.array([np.interp(t, L, P[:, i]) for i in range(3)]); d = nz(np.array([np.interp(min(1, t + .05), L, P[:, i]) - np.interp(max(0, t - .05), L, P[:, i]) for i in range(3)])); r = .0265 * (1 - .42 * t); X = frame(d); K.add(ell(r * .98, r * .78, r * .72, 12, c=c, mat='hair').rot('y', 24 * (1 if k % 2 else -1)).mat3(X).move(*(q + X[:, 0] * r * .18 * (1 if k % 2 else -1))), rigid='head' if t < .42 else 'chest', )
                q = P[-1]; K.add(leaf_tuft(q, [((s * .008, -.010, -.040), (0, 0, 0)), ((-s * .006, .002, -.036), (0, 0, 0))], .0125, c), rigid='chest'); rb = K.opt.get('tie', '#ff5a7a'); K.add(torus(.0135, .0055, 14, 8, rb).mat3(frame((0, .2, -1))).move(*q), rigid='chest')
                for a in (1, -1): K.add(ribbon([(0, 0, 0), (a * .014, -.008, .008), (a * .028, -.006, .002), (a * .012, -.002, -.004), (0, 0, 0)], .013, th=.003, c=rb, sub=4, k=3).move(*(q + [0, -.014, 0])), rigid='chest')
        else:
            B = np.array([0, .070, 1.022]) if style == 'bun' else np.array([0, .150, .90]); D = nz(B - [0, .01, .85]); gg = union([(ellip(B, (.054, .054, .040), frame(D)), .01), (cone(B - D * .045, B, .035, .035), .02)]); K.add(sdf.mesh(gg, B - .085, B + .085, .0095, c, 'hair', 5, lambda P: np.stack([np.arctan2((P - B) @ frame(D)[:, 1], (P - B) @ frame(D)[:, 0]) / 6.283, (P - B) @ D * 5], 1)).swapuv(), gg, **rg); X = frame(D)
            for k in range(5): K.add(sdf.stroke(gg, [B + D * .036 * math.cos(u) + (X[:, 0] * math.cos(k * 1.257 + u) + X[:, 1] * math.sin(k * 1.257 + u)) * .052 * math.sin(u) for u in (.25, .7, 1.2, 1.7)], .005, .0009, lo_), gg, **rg)
            K.add(bead_ring(B - D * .030, .046, .0085, 16, '#fffdf2', '#ffe9a8', D), **rg)
            for a, r in ((-.6, .032), (.15, .026), (.8, .022)):
                d = nz(X[:, 0] * math.sin(a) * 1. + np.array([0, -1, .25]) * math.cos(a)); K.add(flower(K.opt.get('petal', '#fff6ea'), '#ffc83a', r).mat3(frame(nz(d + D * .5))).move(*(B + d * .050 - D * .004)), **rg)
# ---------------------------------------------------------------- clothes (closed solids slightly larger than the body)
cyl_uv = lambda cx=0, su=3, sv=.18, z0=0: (lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0] - cx) / 6.2832 * 1, (P[:, 2] - z0) / sv], 1))
def pants(style):
    if style == 'chong':
        L = [(ellip((0, .004, .405), (.106, .096, .062)), .02)] + [(cone(np.array([q * .060, 0, .365]), np.array([q * .071, -.002, .222]), .073, .049), .030) for q in (1, -1)] + [(ellip((0, .070, .385), (.055, .035, .06)), .04)]; f0 = union(L); bot = lambda p: .196 - p[:, 2]
        return lambda p: smax(smax(f0(p), p[:, 2] - .446, .010), bot(p), .012)
    if style == 'shorts':
        f0 = union([(ellip((0, .003, .405), (.104, .089, .070)), .02)] + [(cone(np.array([q * .056, 0, .385]), np.array([q * .0795, -.002, .25]), .060, .0555), .012) for q in (1, -1)] + [(ellip((0, .002, .338), (.052, .070, .040)), .014)]); return lambda p: smax(smax(f0(p), p[:, 2] - .450, .010), .262 - p[:, 2], .008)
    if style == 'sin':
        def f(p): z = np.clip((.45 - p[:, 2]) / .33, 0, 1); a = .112 + .010 * z ** .8; b = .094 + .012 * z; an = np.arctan2(p[:, 1], p[:, 0]); r = np.sqrt((p[:, 0] / a) ** 2 + ((p[:, 1] - .002) / b) ** 2); return smax(smax((r - 1 - .018 * z * np.cos(an * 9)) * .088, p[:, 2] - .450, .01), .118 - p[:, 2], .008)
        return f
def torso(off, zlo, zhi, k=.012): return lambda p: smax(smax(f_torso(p) - off, zlo - p[:, 2], k), p[:, 2] - zhi, k)
f_torso = union([(f, .034) for b, f, g in PR if b in ('hips', 'spine', 'chest', 'neck')] + [(cone((q * .03, .004, .597), SHO * [q, 1, 1] * [.82, 1, 1], .034, .034), .026) for q in (1, -1)])
def tails(K, P0, c, mat, L=.085, bone='hips', n=2, w=.036):
    for k in range(n): s = (k - .5) * 1.; q = np.array(P0); K.add(ribbon([q, q + [s * .016, -.016, -.016], q + [s * .030, -.022, -L * .55], q + [s * .036, -.014, -L]], [w * .5, w * .85, w, w * 1.05], up=(0, -1, 0), th=.005, c=c, mat=mat, sub=5, k=5, cup=.12, uv=.16).uvs(1, .25), rigid=bone)
    K.add(blob(.017, 2, c, mat, 3, .1, uv=.16).scale(1.1, .8, .9).move(*(np.array(P0) + [0, -.006, 0])), rigid=bone)
def dress(K):
    o = K.opt; cov = []; b = o.get('bottom', 'chong'); c1 = o.get('c1', '#d8322f'); c2 = o.get('c2', '#ffc53a'); pm = o.get('pmat', 'plain'); f = pants(b); f = (lambda f0: lambda p: smax(f0(p), p[:, 2] - .385, .006))(f) if o.get('long') else f; dk = mix(c1, '#2a1030', .55) if pm in ('plain', 'pikul') else '#3a1a2a'; lo, hi = (-.15, -.13, .09), (.15, .13, .47)
    leg = ('hips', 'spine', 'thigh.L', 'thigh.R', 'shin.L', 'shin.R')
    m = sdf.mesh(f, lo, hi, .0122, c1 if pm in ('plain', 'pikul') else '#ffffff', pm, 6, lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0]) / 6.2832, P[:, 2] / .17], 1)); m.uv = m.uv * ([4, 1] if pm != 'plain' else [1, 1])
    sw = lambda P: weights(P, .022 if b == 'sin' else .014, only=leg)[1]
    if b == 'sin':
        def sw(P): nm = list(J); W = np.zeros((len(P), len(nm))); t = smooth(.43, .20, P[:, 2]) * .95; s = smooth(-.055, .055, P[:, 0]); u = smooth(.23, .12, P[:, 2]) * .55; W[:, nm.index('hips')] = 1 - t; [W.__setitem__((slice(None), nm.index(n)), v) for n, v in (('thigh.L', t * s * (1 - u)), ('thigh.R', t * (1 - s) * (1 - u)), ('shin.L', t * s * u), ('shin.R', t * (1 - s) * u))]; return W
        m = sdf.split(m, lambda p: p[:, 2] - .222, c='#ffffff', mat=o.get('hem', 'teenjok')); z = m.fp()[..., 2]; h = z.max(1) < .2221; m.uv[h, :, 1] = (z[h] - .118) / .104; m.uv[h, :, 0] *= 5 / (4 if pm != 'plain' else 1); m = sdf.split(m, lambda p: np.abs(p[:, 2] - .4305) - .0125, c=c2, mat='plain')
    else:
        zb = .196 if b == 'chong' else .262; m = sdf.split(m, lambda p: p[:, 2] - (zb + .020), c=c2 if o.get('band', True) else c1, mat='plain'); m = sdf.split(m, lambda p: p[:, 2] - (zb + .0035), c=dk, mat='plain')
    K.add(m, f, w=sw(m.v)); cov.append(lambda p: f(p) + .0045)
    st = lambda P, w=.0052, cc=dk: K.add(sdf.stroke(f, P, w, .0010, cc), f, w=None, sig=.014, only=leg)
    if b == 'chong':
        for q in (1, -1):
            for P in ([(q * .012, -.10, .425), (q * .030, -.10, .385), (q * .036, -.09, .345)], [(q * .030, -.10, .432), (q * .062, -.09, .392), (q * .076, -.08, .335)], [(q * .055, -.09, .436), (q * .095, -.06, .395), (q * .112, -.04, .345)], [(q * .050, -.08, .275), (q * .078, -.07, .255), (q * .100, -.05, .262)], [(q * .040, .10, .40), (q * .075, .09, .35), (q * .085, .07, .29)]): st(P)
        st([(0, -.11, .432), (0, -.11, .385), (0, -.09, .335)], .0060)
        P = [(0, .060, .318), (0, .105, .350), (0, .118, .395), (0, .100, .448), (0, .086, .462)]; K.add(ribbon(P, [.030, .040, .044, .040, .026], side=(1, 0, 0), th=.012, c=mix(c1, '#ffffff', .10) if pm in ('plain', 'pikul') else '#ffffff', mat=pm, sub=5, k=5, cup=-.12, uv=.17), rigid='hips')   # the tucked "tail"
    elif b == 'shorts':
        for q in (1, -1): st([(q * .020, -.09, .425), (q * .032, -.09, .37), (q * .030, -.08, .32)], .0048); st([(q * .085, -.05, .42), (q * .105, -.02, .36), (q * .112, -.02, .30)], .0040)
        st([(0, -.10, .435), (0, -.10, .39), (0, -.08, .345)], .0055)
    else:
        for x in (-.07, -.03, .03, .072): st([(x * .8, -.10, .42), (x, -.11, .33), (x * 1.08, -.11, .235)], .0044)
    # waist
    if o.get('sash'):
        fs = lambda p: smax(union([(ellip((0, .001, .442), (.104, .092, .060)), .02)])(p), np.abs(p[:, 2] - .448) - .021, .012); m = sdf.mesh(fs, (-.14, -.13, .41), (.14, .13, .48), .0105, '#ffffff', o['sash'], 5, lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0]) / 6.2832, P[:, 2] / .16], 1)); m.uv = m.uv * [4, 1]; K.add(m, fs, only=('hips', 'spine')); cov.append(lambda p: fs(p) + .005); tails(K, (.052, -.082, .447), '#ffffff', o['sash'])
    elif b != 'sin' and o.get('top') != 'shirt':
        wr_ = .012 if o.get('top') == 'krachao' else 0; T = [((.095 + wr_) * math.cos(h), .002 + (.085 + wr_) * math.sin(h), .447) for h in np.linspace(0, 2 * np.pi, 28, endpoint=False)]; K.add(rope(T, .0115, c2 if not o.get('band', True) else mix(c1, '#ffffff', .18), closed=True, pitch=9, strands=2, mat='plain'), rigid='hips'); K.add(blob(.016, 2, c2 if not o.get('band', True) else mix(c1, '#ffffff', .25), 'plain', 2, .08).move(0, -.088 - wr_, .446), rigid='hips')
    # top
    t = o.get('top'); tc = o.get('t1', '#fffaf0'); t2 = o.get('t2', '#e9dcc8'); tm = o.get('tmat', 'plain'); bw = ('hips', 'spine', 'chest', 'neck', 'clav.L', 'clav.R', 'arm.L', 'arm.R'); td = mix(tc, '#3a2a55', .45)
    if t in ('shirt', 'mohom'):
        lg_ = o.get('long'); sl = [union([(cone(SHO * [q, 1, 1] - dA * [q, 1, 1] * .012, ELB * [q, 1, 1], .0440, .0385), .01), (cone(ELB * [q, 1, 1], WRI * [q, 1, 1], .0385, .0400), .02)]) if lg_ else cone(SHO * [q, 1, 1] - dA * [q, 1, 1] * .012, SHO * [q, 1, 1] + dA * [q, 1, 1] * .082, .0440, .0470) for q in (1, -1)]; zb = .398 if t == 'mohom' else .322 if lg_ else .425; cut = .226 if lg_ else .066
        if lg_: bw = bw + ('fore.L', 'fore.R', 'thigh.L', 'thigh.R')
        def ft(p):
            d = smin(f_torso(p) - .0105, ellip((0, .001, .44), (.108, .096, .07))(p) if not lg_ else cone(np.array([0, .003, .47]), np.array([0, .005, .30]), .108, .131)(p * [1, 1.12, 1]), .03)
            for q, s in zip((1, -1), sl): d = smin(d, smax(s(p), (p - SHO * [q, 1, 1]) @ (dA * [q, 1, 1]) - cut, .008), .022)
            d = smax(d, -ellip((0, -.012, .668), (.050, .062, .052))(p), .008); d = smax(d, zb - p[:, 2], .010)
            return d
        m = sdf.mesh(ft, (-.31, -.15, .30) if lg_ else (-.18, -.13, .38), (.31, .15, .66) if lg_ else (.18, .13, .66), .0118, tc, tm, 6, lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0]) / 6.2832, P[:, 2] / .16], 1)); m.uv = m.uv * [4, 1]
        for q in (1, -1): m = sdf.split(m, lambda p, q=q: np.maximum(cut - .0115 - (p - SHO * [q, 1, 1]) @ (dA * [q, 1, 1]), .095 - np.abs(p[:, 0])), c=t2, mat='plain')
        m = sdf.split(m, lambda p: ellip((0, -.012, .668), (.058, .070, .060))(p), c=t2, mat='plain')
        if lg_: m = sdf.split(m, lambda p: np.maximum(p[:, 2] - .338, np.abs(p[:, 0]) - .15), c=t2, mat='plain')
        if t == 'mohom': m = sdf.split(m, lambda p: np.maximum(np.abs(p[:, 0]) - .0085, p[:, 1] + .02), c=t2, mat='plain')
        W = weights(m.v, .012, only=bw)[1]; K.add(m, ft, w=W); cov.append(lambda p: ft(p) + .0045); sk = lambda P, w=.0044: K.add(sdf.stroke(ft, P, w, .0010, td), ft, sig=.012, only=bw)
        for q in (1, -1): sk([(q * .078, -.05, .575), (q * .066, -.07, .545), (q * .068, -.08, .505)]); sk([(q * .098, -.04, .435), (q * .080, -.08, .450), (q * .064, -.09, .478)], .0036)
        if t == 'mohom':
            for z in (.595, .545, .495, .445): P = sdf.front(ft, [0.], [z])[0]; K.add(ell(.0062, .0040, .0062, 10, c='#fff3dc').move(*P), rigid='chest' if z > .53 else 'spine' if z > .455 else 'hips')
    elif t == 'krachao':                                                # sleeveless collared-lace top with straps
        def ft(p):
            d = f_torso(p) - .0090; neckline = p[:, 2] - (.588 + .012 * (np.abs(p[:, 0]) / .06) ** 2 + np.maximum(p[:, 1], 0) * .1); arm = np.minimum(*[ball(np.array([q * .124, .004, .598]), .047)(p) for q in (1, -1)]); return smax(smax(smax(d, neckline, .006), -arm, .008), .420 - p[:, 2], .010)
        m = sdf.mesh(ft, (-.13, -.12, .40), (.13, .12, .64), .0108, tc, tm, 6, lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0]) / 6.2832, P[:, 2] / .16], 1)); m.uv = m.uv * [4, 1]; m = sdf.split(m, lambda p: .576 + .012 * (np.abs(p[:, 0]) / .06) ** 2 - p[:, 2], c=t2, mat='plain'); K.add(m, ft, sig=.012, only=bw[:4]); cov.append(lambda p: ft(p) + .004)
        for q in (1, -1): P = sdf.project(lambda p: f_torso(p) - .006, np.array(catmull([(q * .052, -.060, .592), (q * .058, -.040, .622), (q * .060, .0, .636), (q * .058, .040, .622), (q * .052, .060, .592)], 6)), 4); K.add(tube(P, .0072, 8, t2, 'plain', flat=.6), sig=.012, only=('chest', 'clav.L', 'clav.R', 'neck'))
        for k in range(17): h = 2 * np.pi * k / 17; x, y = .072 * math.cos(h), .060 * math.sin(h); z = .588 + .012 * (abs(x) / .06) ** 2; P = sdf.project(lambda p: f_torso(p) - .010, np.array([[x, y, z]]), 5)[0]; K.add(ell(.0082, .0082, .0082, 8, c=t2).move(*P), rigid='chest')
        for z in (.555, .52, .485): P = sdf.front(ft, [0.], [z])[0]; K.add(ell(.0052, .0036, .0052, 8, c=o.get('btn', '#ff8aa0')).move(*P), rigid='chest' if z > .53 else 'spine')
        for q in (1, -1): K.add(sdf.stroke(ft, [(q * .075, -.05, .55), (q * .060, -.07, .525), (q * .055, -.08, .495)], .0040, .0010, td), ft, only=bw[:4]); K.add(sdf.stroke(ft, [(q * .085, -.04, .432), (q * .068, -.08, .450), (q * .050, -.08, .470)], .0036, .0010, td), ft, only=bw[:4])
    elif t == 'sabai':                                                  # wrapped chest cloth with one shoulder drape
        ft = torso(.0095, .505, .588, .010); m = sdf.mesh(ft, (-.13, -.12, .49), (.13, .12, .61), .0105, tc, tm, 6, lambda P: np.stack([np.arctan2(P[:, 1], P[:, 0]) / 6.2832, P[:, 2] / .16], 1)); m = sdf.split(m, lambda p: .578 - p[:, 2], c=t2, mat='plain'); m = sdf.split(m, lambda p: p[:, 2] - .515, c=t2, mat='plain'); K.add(m, ft, only=bw[:4]); cov.append(lambda p: ft(p) + .004); g = lambda p: f_torso(p) - .012
        P = sdf.project(g, np.array(catmull([(-.055, -.070, .525), (-.020, -.075, .555), (.025, -.066, .590), (.058, -.030, .630), (.060, .015, .634), (.052, .055, .600), (.044, .078, .540), (.040, .092, .470)], 5)), 4); K.add(ribbon(P, [.052, .054, .054, .050, .050, .054, .058, .062], side=None, up=(0, -1, 0), th=.005, c=mix(tc, '#ffffff', .12), mat=tm, k=5, uv=.2), sig=.02, only=('chest', 'spine', 'clav.L'))
    elif t is None:                                                     # bare chest: belly button + chest marks
        K.add(sdf.stroke(f_body, [(-.006, -.09, .474), (0, -.09, .470), (.006, -.09, .474)], .0040, .0009, '#b9654a'), f_body, only=('hips', 'spine'))
        for q in (1, -1): K.add(sdf.stroke(f_body, [(q * .012, -.08, .545), (q * .032, -.08, .537), (q * .052, -.06, .546)], .0034, .0009, '#cf8059'), f_body, only=('spine', 'chest')); K.add(sdf.stroke(f_body, [(q * .010, -.06, .607), (q * .035, -.06, .611), (q * .058, -.05, .606)], .0032, .0009, '#cf8059'), f_body, only=('chest',))
        if o.get('drape'): g = lambda p: f_torso(p) - .010; P = sdf.project(g, np.array(catmull([(.090, -.056, .470), (.050, -.075, .530), (.0, -.070, .580), (-.052, -.036, .626), (-.060, .015, .636), (-.030, .058, .598), (.030, .080, .530), (.085, .062, .470)], 5)), 4); K.add(ribbon(P, .046, up=(0, -1, 0), th=.006, c='#ffffff', mat=o['drape'], k=5, uv=.17).uvs(1, .28), sig=.02, only=('chest', 'spine', 'clav.R'))
    return (lambda p: np.min([g(p) for g in cov], 0))
# ---------------------------------------------------------------- rig + assembly
def armature(name):
    a = bpy.data.armatures.new(name + '_rig'); o = bpy.data.objects.new(name + '_rig', a); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT')
    for k, (h, t, p) in J.items(): b = a.edit_bones.new(k); b.head, b.tail = h, t; b.parent = a.edit_bones[p] if p else None; b.use_deform = k != 'root'
    bpy.ops.object.mode_set(mode='OBJECT'); a.display_type = 'STICK'
    for b in o.pose.bones: b.rotation_mode = 'QUATERNION'
    return o
def make(name, outline=.0030, **opt):
    global K_BROW
    K = Kid(name, **opt); K_BROW = mix(opt.get('hc', '#2b2026'), '#4a2c20', .5); hair(K, opt.get('hair', 'juk'), opt.get('hc', '#2b2026')); head(K, (lambda p: K.cover_head(p)) if hasattr(K, 'cover_head') else None); skin_body(K, dress(K))
    for fn in opt.get('extras', ()): fn(K)
    m = join([p.m for p in K.parts]); hd = [list(J).index('head'), list(J).index('hair')]; drop = lambda v, w: v - w[:, None] * [0, 0, NECK]; N = np.concatenate([p.n for p in K.parts]); W = np.concatenate([p.w for p in K.parts]); m.v = drop(m.v, W[:, hd].sum(1)); A = 1 - .26 * soft_ao(K, m.v, N)[:, None] * (1 - np.array([.62, .40, .50])); I = np.where(m.f < 0, m.f[:, :1], m.f); m.c = m.c * np.where((m.m == mid('face'))[:, None, None], 1, A[I]); rig = armature(name); ob = core.build(name, m, 0, 0, normals=N)
    if K.opt.get('verbose'): print([(len(p.m.f), geo.MATS[p.m.m[0]]) for p in K.parts if len(p.m.f) > 250])
    nm = list(J)
    def skin(o, W):
        gs = [o.vertex_groups.new(name=n) for n in nm]
        for j in np.nonzero(W.max(0) > 0)[0]:
            for i in np.nonzero(W[:, j] > .004)[0]: gs[j].add([int(i)], float(W[i, j]), 'REPLACE')
        o.parent = rig; md = o.modifiers.new('Armature', 'ARMATURE'); md.object = rig
    skin(ob, W); core.add_outline(ob, outline); h = core.hull(ob); h.modifiers.clear(); w_ = np.where(np.isin(np.arange(len(m.v)), m.f[np.isin(m.m, [mid('face')])]), 0, 1.)[:, None]; h.data.vertices.foreach_set('co', (m.v + N * outline * w_ - N * (1 - w_) * .002).ravel()); h.data.update();  h.parent = rig; h.name = name + '_outline'
    # decal strokes sit on the surface: keep them out of the outline shell
    gs = [h.vertex_groups.new(name=n) for n in nm]
    for j in np.nonzero(W.max(0) > 0)[0]:
        for i in np.nonzero(W[:, j] > .004)[0]: gs[j].add([int(i)], float(W[i, j]), 'REPLACE')
    md = h.modifiers.new('Armature', 'ARMATURE'); md.object = rig
    F = K.face_parts; b = F['basis'].move(0, 0, -NECK); fo = core.build(name + '_face', b, 0, 0); skin(fo, np.eye(len(J))[[nm.index('head')] * len(b.v)]); fo.shape_key_add(name='Basis')
    for k, x in F.items():
        if k == 'basis': continue
        s = fo.shape_key_add(name=k); s.data.foreach_set('co', (x.v - [0, 0, NECK]).ravel()); s.value = 0
    rig['tg_kid'] = name; return rig, ob, fo, h
CAST = {
 'Juk':  dict(hair='juk', c1='#d9342b', c2='#ffc83d', sash='blue_check', skin='#eeb083'),
 'Klae': dict(hair='klae', c1='#2f9a5b', c2='#ffe07a', skin='#e2a06f', tie='#ffb02e', drape='red_check'),
 'Ko':   dict(hair='ko', bottom='shorts', c1='#3d4d8f', c2='#6d7fc4', top='mohom', t1='#33479a', t2='#22306e', skin='#f2b98d', tie='#e23b3b'),
 'Pia':  dict(hair='pia', girl=True, c1='#8d4fb8', c2='#ffd257', pmat='pikul', top='krachao', t1='#fff8ee', t2='#ffd6de', skin='#f4bd93', hc='#33222a'),
 'Mali': dict(hair='juk', girl=True, garland=True, c1='#f0a21f', c2='#d9355a', top='sabai', t1='#f2557e', t2='#ffd257', skin='#f0b48a', hc='#30212a'),
 'Kaew': dict(hair='bun', girl=True, bottom='sin', c1='#7d2340', c2='#ffc83d', pmat='khit', top='mohom', t1='#ff9db0', t2='#d94f74', skin='#f6c49c', hc='#2c2028'),
 'Thong':dict(hair='short', bottom='shorts', c1='#7a5a3a', c2='#96744c', sash='green_check', top='shirt', t1='#2f7f8c', t2='#1f5a68', skin='#d2905f', hc='#241b20'),
 'Suda': dict(hair='bob', girl=True, bottom='chong', c1='#1f7a86', c2='#ffb648', top='krachao', t1='#ffe27a', t2='#fff6dc', btn='#e2574c', skin='#e9a878', hc='#2a1c22'),
 'Aisha':dict(hair='hijab', girl=True, scarf='#38a89d', bottom='sin', c1='#ffffff', c2='#ffd257', pmat='batik', hem='batik', top='shirt', long=True, t1='#ffd9cf', t2='#f08f86', skin='#e8ab7d'),
}
