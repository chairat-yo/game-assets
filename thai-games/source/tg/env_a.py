"""Environment 1: trees, palms, plants, rocks, clouds. A function returns solid M or (solid, leaves); leaves cast no shadow (the solid core does)."""
from .geo import *
from . import sdf
from .props_a import lash, bamboo
REG = {}
def env(id, th, en, ol=.010, kind='nature', ao=0., lol=None):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, lol=lol or ol, kind=kind, ao=ao, fn=f); return f
    return d
GR = ('#b7d65a', '#7dba45', '#4f9440', '#33693a')                        # light, mid, deep, core
def fib(n): i = np.arange(n) + .5; z = 1 - 2 * i / n; h = i * 2.399963; r = np.sqrt(1 - z * z); return np.stack([r * np.cos(h), r * np.sin(h), z], 1)
def leaf6(w=.46, droop=.16, fold=.10, gap=.035):                          # pointed oval folded on the midrib: a front and a back plate, 2 quads each, a hair apart
    v = np.array([(0, 0, 0), (w * .40, .26, -fold), (w * .46, .58, -fold - droop * .3), (0, 1, -droop), (-w * .46, .58, -fold - droop * .3), (-w * .40, .26, -fold)]); v = np.r_[v, v - [0, 0, gap]]; f = np.array([(0, 1, 2, 3), (0, 3, 4, 5), (9, 8, 7, 6), (11, 10, 9, 6)])
    return M(v, f, np.stack([v[f][..., 0] / w + .5, v[f][..., 1]], -1), None, np.full(4, mid('leafcore')), np.full(4, 180.))
def lobes(r, seed, n=11, k=.52):                                          # one puff = a cluster of round lobes, so the outline is lumpy and never a balloon
    q = np.random.default_rng(seed); U = nz(fib(n) + q.normal(size=(n, 3)) * .22); rr = r * k * (.86 + .34 * q.random(n)); return np.r_[[[0, 0, 0]], U * (r - rr * .92)[:, None]], np.r_[r * .74, rr]
def shoot(U, c, r):                                                       # distance to the lumpy surface along unit rays U, and the lobe that is hit
    b = U @ c.T; d = b * b - (c ** 2).sum(1) + r ** 2; t = np.where(d > 0, b + np.sqrt(np.maximum(d, 0)), 0); j = t.argmax(1); return t[np.arange(len(U)), j], j
def foliage(B, leaf=.32, dens=1., pal=GR, seed=0, w=.46, lift=.42, flat=.82, proto=None, lo=-.62, jit=.42, inner=.88, tw=.5, per=3):
    """Leafy canopy from puffs B=[(x,y,z,r)]: lumpy dark cores under rosettes of pointed leaves in three clean values; leaves carry the lump's normal, so the toon light falls in big shapes."""
    q = np.random.default_rng(seed); B = np.array(B, float); C = B[:, :3]; R_ = B[:, 3]; K = np.array([1, 1, flat]); cen = np.average(C, axis=0, weights=R_ ** 2); z0, z1 = (C[:, 2] - R_ * flat).min(), (C[:, 2] + R_ * flat).max(); P = proto or leaf6(w); leaf = leaf * .74; L, Md, D, X = map(col, pal); Lb = [lobes(r, seed * 17 + i) for i, r in enumerate(R_)]; core = []; out = []
    zz = lambda z: np.clip((z - z0) / (z1 - z0 + 1e-9), 0, 1); hue = lambda p, ln: .42 * zz(p[..., 2]) + .58 * (ln[..., 2] * .5 + .5)
    for i, (c, r) in enumerate(Lb):
        m = blob(1, 2, X, 'leafcore', seed * 31 + i, 0.); u = nz(m.v); t, j = shoot(u, c, r); ln = nz((u * t[:, None] - c[j]) / K); m = M(u * t[:, None] * inner * K + C[i], m.f, m.uv, m.c, m.m, m.a); m.n = nz(ln * .55 + nz(m.v - cen) * .45); I = np.where(m.f < 0, m.f[:, :1], m.f); h = hue(m.fp(), m.n[I])[..., None]; m.c = mix(X, D, .25) * (1 - h) + mix(D, Md, .55) * h; core.append(m)
        n = max(14, int(dens * 46 * (R_[i] / leaf) ** 2 / per)); u = nz(fib(n) + q.normal(size=(n, 3)) * .9 / math.sqrt(n)); t, j = shoot(u, c, r); p = u * t[:, None]; ln = nz((p - c[j]) / K); p = p * K * (inner + .05 * q.random((n, 1))) + C[i]; ok = (u[:, 2] > lo)
        for o in range(len(B)):
            if o != i: e = (p - C[o]) / K; l_ = np.linalg.norm(e, axis=1); ok &= l_ > shoot(e / l_[:, None], *Lb[o])[0] * inner * .96
        p, ln = p[ok], ln[ok]; n = len(p)
        if not n: continue
        h = hue(p, ln) + q.normal(size=n) * .10 * tw / .5; sh = nz(ln * .55 + nz(p - cen) * .45); dn = np.array([0, 0, -1.]) + q.normal(size=(n, 3)) * jit; T = nz(dn - (dn * ln).sum(1)[:, None] * ln); Bt = np.cross(ln, T)
        for k in range(per):                                             # a spray of leaves fanned round the down-slope, like shingles
            a = ((k - (per - 1) / 2) * .92 + q.normal(size=n) * .22)[:, None]; d = nz(T * np.cos(a) + Bt * np.sin(a) + ln * (lift + .30 * q.random((n, 1)))); s = leaf * (.76 + .48 * q.random(n)) * (1 if k == (per - 1) / 2 else .84); hk = h + q.normal(size=n) * .06; c0 = np.where((hk > .68)[:, None], L, np.where((hk > .42)[:, None], Md, mix(D, Md, .20))); v = 1 + .05 * q.normal(size=(n, 1)); out.append(inst(P, p + ln * .01 * k, d, nz(ln + q.normal(size=(n, 3)) * .38), s, np.clip(c0 * .86 * v, 0, 1), np.clip(c0 * 1.03 * v, 0, 1), sh))
    return join(core), join(out)
def timber(paths, vox, k=.12, c='#8a6248', uv=(3, 1.1), mat='bark', wob=0., relax=4):
    """Trunk + limbs as one smooth body. paths = [(points, radii)]."""
    fs = []; P_ = []
    for P, r in paths:
        Q = catmull(P, 4); R_ = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(r)), r); fs += [(sdf.cone(Q[i], Q[i + 1], R_[i], R_[i + 1]), k * min(1, R_[i] / .16)) for i in range(len(Q) - 1)]; P_.append(np.c_[Q - R_[:, None], Q + R_[:, None]])
    A = np.concatenate(P_); f = sdf.union(fs, k)
    g = (lambda p: f(p) + wob * np.sin(np.arctan2(p[:, 1], p[:, 0]) * 7 + 1.7 * np.sin(p[:, 2] * 2.3)) * np.clip(1.4 - p[:, 2], 0, 1)) if wob else f
    return sdf.mesh(g, A[:, :3].min(0), A[:, 3:].max(0), vox, c, mat, relax, lambda p: np.c_[np.arctan2(p[:, 1], p[:, 0]) / 6.2832 * uv[0], p[:, 2] / uv[1]])
def roots(n, r, h, seed=0, spread=1.):
    q = np.random.default_rng(seed); o = []
    for k in range(n): a = 6.2832 * (k + .35 * q.random()) / n; b = a + q.normal() * .25; o.append(([(.30 * r * math.cos(a), .30 * r * math.sin(a), h), (.75 * r * math.cos(a), .75 * r * math.sin(a), h * .35), (1.25 * r * spread * math.cos(b), 1.25 * r * spread * math.sin(b), .02), (1.9 * r * spread * math.cos(b), 1.9 * r * spread * math.sin(b), -.10)], [r * .34, r * .30, r * .20, r * .08]))
    return o
def sash(r, z, cs, h=.16, seed=0):                                       # sacred three-colour cloth
    out = []
    for i, c in enumerate(cs): out.append(tube(circle(r + .012 * i, 28, z + i * h * .62), h * .40, 8, c, 'cloth', closed=True, flat=.5, up=(1, 0, 0)))
    x = np.array([0, -r - .04, z + h * .6]); out.append(ell(.10, .07, .09, 12, c=cs[0], mat='cloth').move(*x))
    for i, c in enumerate(cs): out.append(ribbon([x + [(i - 1) * .04, -.03, 0], x + [(i - 1) * .13, -.10, -.28], x + [(i - 1) * .16, -.04, -.62]], [.07, .13, .15], side=(1, .1, 0), th=.012, c=c, mat='cloth', sub=5))
    return join(out)
@env('rain_tree', 'ต้นจามจุรี (ก้ามปู)', 'Giant rain tree', .016, lol=.0055)
def _():
    B = [(0, 0, 5.9, 1.75), (2.3, .3, 5.35, 1.55), (-2.35, -.2, 5.4, 1.6), (.5, 1.9, 5.35, 1.5), (-.6, -1.75, 5.35, 1.45), (3.85, -.5, 4.75, 1.15), (-3.95, .55, 4.8, 1.2), (1.75, -1.75, 4.95, 1.2), (-1.95, 1.95, 4.95, 1.25), (2.35, 2.05, 4.75, 1.1), (-2.2, -1.95, 4.75, 1.1), (1.1, .1, 6.65, 1.15), (-1.2, .4, 6.55, 1.1)]
    T = timber([([(0, 0, -.1), (.05, 0, .9), (-.05, .05, 1.9), (.05, .02, 2.9)], [.58, .47, .42, .40]), ([(.05, 0, 2.6), (.8, .1, 3.5), (1.9, .2, 4.3), (3.2, -.1, 4.7)], [.34, .27, .19, .10]), ([(.0, 0, 2.5), (-.8, 0, 3.4), (-1.9, .05, 4.2), (-3.3, .3, 4.7)], [.34, .27, .19, .10]), ([(0, 0, 2.8), (.1, .7, 3.7), (.4, 1.5, 4.6)], [.30, .22, .12]), ([(0, 0, 2.8), (-.15, -.65, 3.7), (-.5, -1.4, 4.6)], [.28, .20, .11]), ([(0, 0, 2.9), (.15, 0, 4.2), (.0, .05, 5.4)], [.32, .24, .12]), ([(1.1, .1, 3.75), (1.5, -.7, 4.2), (1.8, -1.4, 4.6)], [.18, .13, .08]), ([(-1.1, .0, 3.65), (-1.5, .8, 4.2), (-1.8, 1.5, 4.6)], [.18, .13, .08])] + roots(8, .62, .75, 3), .085, .30, '#8d6a52', (4, 1.6), wob=.030); c, l = foliage(B, .50, 1.0, seed=1, w=.60); return T + c, l
@env('banyan', 'ต้นไทรผูกผ้าสามสี', 'Sacred banyan with ribbons', .014, lol=.005)
def _():
    B = [(0, 0, 4.7, 1.55), (1.7, .2, 4.15, 1.25), (-1.75, .1, 4.2, 1.3), (.2, 1.5, 4.2, 1.2), (-.2, -1.4, 4.05, 1.15), (2.7, -.3, 3.5, .85), (-2.75, .2, 3.55, .9), (1.2, -1.4, 3.7, .85), (-1.4, 1.4, 3.75, .85)]
    q = np.random.default_rng(5); air = []
    for k in range(13): a = k * .483 + q.normal() * .1; R_ = 1.1 + 1.1 * q.random(); x, y = R_ * math.cos(a), R_ * math.sin(a); L = 1.0 + 1.3 * q.random(); air.append(tube([(x, y, 3.5), (x + .04, y, 3.5 - L * .5), (x - .03, y + .02, 3.5 - L)], [.022, .016, .006], 6, '#a98566', 'bark', sub=4))
    col_ = [([(x, y, 2.9), (x * .98, y, 1.6), (x * 1.02, y, .4), (x * 1.05, y, -.08)], [.07, .06, .075, .11]) for x, y in ((1.25, .25), (-1.15, .45), (-.55, -1.05), (.85, -.85))]
    T = timber([([(.1 * math.cos(a) , .1 * math.sin(a), -.05), (.24 * math.cos(a + .5), .24 * math.sin(a + .5), .9), (.17 * math.cos(a + 1.1), .17 * math.sin(a + 1.1), 1.9), (.30 * math.cos(a + 1.5), .30 * math.sin(a + 1.5), 2.8)], [.36, .21, .19, .17]) for a in np.arange(5) * 1.2566] + [([(0, 0, 2.4), (.8, .1, 3.0), (2.2, -.1, 3.4)], [.24, .17, .08]), ([(0, 0, 2.3), (-.8, .1, 2.95), (-2.2, .2, 3.45)], [.24, .17, .08]), ([(0, 0, 2.4), (.1, .7, 3.1), (.2, 1.3, 3.8)], [.22, .15, .08]), ([(0, 0, 2.4), (-.1, -.6, 3.0), (-.2, -1.2, 3.6)], [.20, .14, .08]), ([(0, 0, 2.5), (0, 0, 4.2)], [.26, .12])] + col_ + roots(9, .55, .5, 8, 1.1), .070, .13, '#9a7a62', (5, 1.4)); c, l = foliage(B, .40, 1.0, ('#a6cf57', '#68a942', '#3f8440', '#2c5e38'), 7, w=.62); return T + c + join(air) + sash(.50, 1.05, ('#e8483e', '#ffd257', '#3aa65a')), l
def fruit_tree(B, H, seed, pal, leaf, trunk, c='#8a6248', extra=None):
    T = timber(trunk, .044, .12, c, (3, 1.1)); co, l = foliage(B, leaf, 1., pal, seed, w=.42); return T + co + (extra or M()), l
def mango(s=.13): m = ell(.40, .33, .52, 14, c='#e9b93a', mat='gloss').map(lambda v: np.c_[v[:, 0] + .10 * v[:, 2] ** 2 * 1.2, v[:, 1], v[:, 2]]).paint(lambda P: smooth(-.1, .5, P[:, 2]) * .8, '#8dbb3f'); return (m + tube([(.02, 0, .50), (0, 0, 1.2), (.1, 0, 4.2)], [.045, .03, .03], 5, '#6f8a3a')).scale(s).move(0, 0, -.55 * s)
@env('mango_tree', 'ต้นมะม่วง', 'Mango tree', .011, lol=.0045)
def _():
    B = [(0, 0, 3.15, 1.02), (.95, .15, 2.75, .84), (-.98, -.05, 2.8, .86), (.15, .95, 2.75, .8), (-.1, -.9, 2.65, .8), (.05, .1, 3.8, .72), (.75, -.65, 2.45, .55), (-.75, .65, 2.45, .55)]
    ex = join([mango().move(*p) for p in ((.55, -1.28, 1.98), (.72, -1.18, 2.02), (-.42, -1.40, 2.02), (-.98, -.62, 1.98), (1.22, -.55, 1.96), (-.60, -1.30, 1.94), (1.35, .30, 2.02))])
    return fruit_tree(B, 4, 11, ('#9fca4e', '#5fa03f', '#3c7f3e', '#2a5a36'), .36, [([(0, 0, -.05), (.03, 0, .7), (-.03, 0, 1.4)], [.21, .16, .15]), ([(0, 0, 1.25), (.4, .05, 1.9), (.9, .1, 2.5)], [.13, .10, .05]), ([(0, 0, 1.25), (-.4, 0, 1.9), (-.9, 0, 2.5)], [.13, .10, .05]), ([(0, 0, 1.3), (.05, .4, 2.0), (.1, .8, 2.5)], [.11, .08, .05]), ([(0, 0, 1.3), (-.05, -.35, 2.0), (-.1, -.7, 2.4)], [.11, .08, .05]), ([(0, 0, 1.3), (0, 0, 2.8)], [.13, .06])] + roots(6, .22, .26, 2), extra=ex)
def petal_flower(c1, c2, r, n=5, twist=.35, cup=.35, mat='plain'):
    P = leafp(.62, .06, -cup, mat, .58); a = np.arange(n) / n * 6.2832; d = np.stack([np.cos(a), np.sin(a), np.full(n, .15)], 1); return inst(P, d * r * .06, d, np.stack([-np.sin(a) * twist, np.cos(a) * twist, np.ones(n)], 1), r, col(c2), col(c1), np.tile([[0, 0, 1.]], (n, 1)))
def sprinkle(m, pts, nr, seed=0, spin=True):
    q = np.random.default_rng(seed); return join([m.rot('z', q.random() * 360 if spin else 0).aim(n).move(*p) for p, n in zip(pts, nr)])
@env('frangipani', 'ต้นลีลาวดี', 'Frangipani tree', .009, lol=.008)
def _():
    q = np.random.default_rng(4); br = [([(0, 0, -.05), (.05, 0, .5), (-.02, 0, 1.0)], [.16, .125, .12])]; tips = []
    def grow(p, d, L, r, k):
        e = p + d * L; m = p + d * L * .5 + np.array([0, 0, -.03]); br.append(([p, m, e], [r, r * .85, r * .8]))
        if k == 0: tips.append((e, d)); return
        for j in range(3 if k == 2 else 2): a = j * 6.2832 / (3 if k == 2 else 2) + q.random() * 1.5; u = nz(np.cross(d, [0, 0, 1.]) + [1e-3, 0, 0]); w = np.cross(d, u); grow(e, nz(d * .78 + (u * math.cos(a) + w * math.sin(a)) * .72 + np.array([0, 0, .28])), L * .78, r * .74, k - 1)
    for a in (0.3, 2.3, 4.4): grow(np.array([0, 0, .92]), nz(np.array([math.cos(a), math.sin(a), .95])), .62, .10, 2)
    T = timber(br, .028, .05, '#a08e80', (2, .8), 'bark', relax=3); L = []; P = leafp(.36, .10, .16, at=.6); F = []
    for e, d in tips:
        n = 9; a = np.arange(n) * 2.4; u = nz(np.cross(d, [.3, 1, 0])); w = np.cross(d, u); D = nz(d * .45 + np.cos(a)[:, None] * u + np.sin(a)[:, None] * w); c = np.array([mix('#5fa544', '#a9d25a', q.random()) for _ in range(n)]); L.append(inst(P, np.tile(e, (n, 1)), D, d + [0, 0, .3], .42 * (.8 + .4 * q.random(n)), c * .9, c, nz(D * .4 + [0, 0, 1.])))
        for j in range(3): v = nz(d + q.normal(size=3) * .55 + [0, 0, .3]); F.append(petal_flower('#fffaf0', '#ffc83d', .115).aim(v).move(*(e + v * .13)))
    return T, join(L + F)
# palms ------------------------------------------------------------------------------------------------------------------
def frond(L, up, az, seed=0, n=24, c=('#5a9a3f', '#a6cf55'), W=.34, sag=1.15, lw=.060):
    """One feather leaf: rachis + leaflets, starting at the origin, heading az, rising `up` rad then sagging."""
    q = np.random.default_rng(seed); s = np.linspace(0, 1, 14); th = up - sag * s ** 1.25 * 1.55; dx, dz = np.cos(th), np.sin(th); x, z = np.r_[0, np.cumsum(dx[:-1])] * L / 13, np.r_[0, np.cumsum(dz[:-1])] * L / 13; P = np.c_[x, 0 * x, z]; T = nz(np.gradient(P, axis=0)); N = np.cross(T, [0, 1., 0]); N = np.where(N[:, 2:] < 0, -N, N) if False else np.stack([-T[:, 2], 0 * x, T[:, 0]], 1)
    r = tube(P, [.034 * L / 2, .020 * L / 2, .006], 6, mix(c[0], '#e8d27a', .45), 'leafplain', up=(0, 1, 0)); t = np.linspace(.10, .985, n); I = lambda A: np.stack([np.interp(t, s, A[:, k]) for k in range(3)], 1); Pp, Tt, Nn = I(P), I(T), I(N); out = [r]; prof = np.sin(np.pi * np.clip(t * .86 + .12, 0, 1)) ** .7 * W * L * .80 + .04
    for sd in (1, -1):
        j = q.normal(size=n) * .07; d = nz(Tt * (.62 + .5 * t[:, None]) + np.array([0, sd, 0]) * 1. + np.array([0, 0, -1.]) * (.42 + j[:, None]) + Nn * .12); cc = np.array([mix(c[0], c[1], np.clip(.35 + .5 * u + q.normal() * .13, 0, 1)) for u in t]); out.append(inst(leafp(1, .5, .18, at=.35), Pp, d, Nn + [0, -sd * .5, 0], np.stack([np.full(n, lw * L / 2), prof * (.92 + .16 * q.random(n)), np.full(n, .06)], 1), cc * .92, cc, nz(Nn * .5 + [0, 0, .5] + Tt * .25)))
    return join(out).rot('z', math.degrees(az))
def trunk_ringed(P, r, c, c2, n=12, step=.16, flare=1.5, mat='plain', amp=.05):
    Q = catmull(P, 12); L = lens(Q); k = int(L[-1] / step); s = np.linspace(0, L[-1], k * 3 + 1); X = np.stack([np.interp(s, L, Q[:, i]) for i in range(3)], 1); t = s / L[-1]; R_ = np.interp(t, np.linspace(0, 1, len(r)), r) * (1 + (flare - 1) * np.exp(-s / .30)); j = np.arange(len(s)) % 3; R_ = R_ * (1 + amp * np.array([1.1, -.35, .15])[j]); q = np.random.default_rng(3); C = np.array([mix(c, c2, [.75, .25, 0][a] + .12 * q.random()) for a in j]); return tube(X, R_, n, c, mat, caps='flat', cols=C, a=34)
def nut(c='#7fae3e', r=.13): return ell(r, r, r * 1.18, 14, c=c, mat='gloss').tint(lambda P: 1 - .25 * smooth(.02, .16, P[:, 2:3]) * np.ones((1, 3)))
def coco(P, seed, H, nf=15, L=2.25):
    q = np.random.default_rng(seed); top = np.array(P[-1], float); tr = trunk_ringed(P, [.155, .125, .115, .105], '#b99a78', '#6f5140'); F = []
    for k in range(nf): t = k / (nf - 1); F.append(frond(L * (.86 + .22 * q.random()) * (.80 if t > .85 else 1), 1.25 - 1.25 * (1 - t) ** .8 - .10 * q.random(), k * 2.39996, seed * 50 + k, c=(mix('#4f8f3c', '#9a8a40', max(0, .30 - t) * 1.6), mix('#93c04c', '#c2a04a', max(0, .30 - t) * 1.6))).move(*(top + [0, 0, .06])))
    nuts = [nut(['#8fbf45', '#c9a23e', '#7fae3e'][k % 3], .125 + .012 * (k % 2)).move(*(top + [.20 * math.cos(k * 1.05), .20 * math.sin(k * 1.05), -.10 - .07 * (k % 2)])) for k in range(6)]; core = ell(.20, .20, .26, 14, c='#a88a5a', mat='leafplain').move(*top); return join([tr, core] + nuts), join(F)
@env('coconut_palm', 'ต้นมะพร้าว', 'Coconut palm, leaning', .011, lol=.008)
def _(): return coco([(0, 0, -.05), (.18, 0, 1.4), (.62, .05, 3.0), (1.35, .10, 4.55)], 1, 4.5)
@env('coconut_palm_tall', 'ต้นมะพร้าวสูง', 'Coconut palm, tall', .012, lol=.009)
def _(): return coco([(0, 0, -.05), (-.10, 0, 2.0), (.05, 0, 4.2), (.25, 0, 6.2)], 2, 6.2, 16, 2.4)
@env('areca_palm', 'ต้นหมาก', 'Areca palms', .008, lol=.007)
def _():
    S, F = [], []
    for k, (x, y, h, lx) in enumerate(((0, 0, 3.6, .15), (.42, .22, 2.8, .35), (-.36, .18, 3.1, -.30))):
        P = [(x, y, -.05), (x + lx * .3, y, h * .5), (x + lx, y, h)]; top = np.array(P[-1]); S += [trunk_ringed(P, [.060, .048, .044], '#a9b08a', '#6f7f5a', 9, .20, 1.4), tube([top - [0, 0, .05], top + [0, 0, .25], top + [0, 0, .55]], [.052, .064, .030], 10, '#7fb04a', 'leafplain', sub=3)] + [ell(.032, .032, .040, 8, c='#e8902e', mat='gloss').move(*(top + [.075 * math.cos(a), .075 * math.sin(a), -.05 - .05 * (j % 3)])) for j, a in enumerate(np.arange(9) * .9)]
        F += [frond(1.05, 1.15 - .16 * j, j * 2.4 + k, k * 20 + j, 14, W=.40, sag=.95, lw=.12).move(*(top + [0, 0, .52])) for j in range(7)]
    return join(S), join(F)
def fan(R_, seg=17, seed=0, c=('#5f8f4a', '#a3bf5a'), arc=5.0):           # palmate leaf in XY plane, petiole along -Y: joined to half its radius, then free drooping blades
    q = np.random.default_rng(seed); hw = arc / seg / 2; V, F, Cc = [(0, 0, 0)], [], [col(c[0]) * .8]; zf = lambda r, dr: -.30 * max(0, r - .30) ** 1.7 * dr
    for i in range(seg):
        a = np.pi / 2 - arc / 2 + arc * (i + .5) / seg; u = (i + .5) / seg * 2 - 1; Lr = (1 - .22 * u * u) * (1 + .07 * q.normal()); dr = 1 + .8 * abs(q.normal()) + .8 * abs(u); k = len(V); tw = .05 * q.normal()
        for r, w, lift in ((.46, .96, 0), (.76, .46, .0)):
            for s_ in (-1, 0, 1): b = a + s_ * hw * w + (r > .6) * tw; V.append((r * Lr * math.cos(b), r * Lr * math.sin(b), zf(r, dr) + (.030 if s_ == 0 else 0))); Cc.append(mix(c[0], c[1], .45 * r + (.18 if s_ == 0 else 0)))
        V.append((Lr * math.cos(a + tw * 1.4), Lr * math.sin(a + tw * 1.4), zf(1., dr) - .06 * dr)); Cc.append(mix(c[0], c[1], .95)); l5, m5, r5, l8, m8, r8, tp = range(k, k + 7)
        F += [(0, l5, m5, r5), (l5, l8, m8, m5), (m5, m8, r8, r5), (l8, tp, r8, m8), (r5, l5, 0, -1), (r5, r8, l8, l5), (r8, tp, l8, -1)]
    V = np.array(V, float) * R_; F = np.array(F); n = len(V); bk = np.arange(len(F)) % 7 > 3; F[bk] = np.where(F[bk] < 0, -1, F[bk] + n); V = np.r_[V, V - [0, 0, .016 * R_]]; I = np.where(F < 0, F[:, :1], F); C = np.array(Cc + Cc)[I]; C[bk] *= .88; m = M(V, F, V[I][..., :2] / R_ * .5 + .5, C, np.full(len(F), mid('leafcore')), np.full(len(F), 180.)); f0 = V[F[0]]; return m if np.cross(f0[1] - f0[0], f0[2] - f0[0])[2] > 0 else m.flip()
def outward2(g, s): i = g.f[0]; n = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]).sum(0); return g if n[2] * s > 0 else g.flip()
@env('sugar_palm', 'ต้นตาลโตนด', 'Sugar palm', .013, lol=.0040)
def _():
    H = 5.2; q = np.random.default_rng(6); P = [(0, 0, -.05), (.04, 0, 1.8), (-.03, 0, 3.6), (.04, 0, H)]; top = np.array(P[-1], float); S = [trunk_ringed(P, [.23, .19, .19, .20], '#6f6058', '#3f3432', 14, .19, 1.45, amp=.045), ell(.30, .30, .34, 14, c='#5a4a40').move(*top)]; F = []; U = fib(34); U = U[U[:, 2] > -.55]
    for k, u in enumerate(U):
        d = nz(u + [0, 0, .20] + q.normal(size=3) * .08); L = .74 + .34 * q.random(); e = top + d * L + [0, 0, .12]; S.append(tube([top + [0, 0, .1], top + d * L * .55 + [0, 0, .16], e], [.036, .024, .018], 5, '#8fa04a', 'leafplain', sub=3)); dead = u[2] < -.30; X = nz(np.cross(d, [0, 0, 1.]) + [1e-4, 0, 0]); Z = np.cross(X, d); w = q.normal() * .4; Z2 = nz(Z * math.cos(w) + X * math.sin(w) + d * .25)
        g_ = np.clip(.45 + .5 * u[2] + q.normal() * .22, 0, 1); f = fan(.88 + .16 * q.random(), 17, k, ('#9a7f4a', '#d2b46c') if dead else (mix('#2f6b48', '#5f9c4a', g_), mix('#5f9a4c', '#b4d264', g_))); A = np.stack([np.cross(d, Z2), d, Z2], 1); A = np.stack([nz(A[:, 0]), d, nz(np.cross(nz(A[:, 0]), d))], 1); f = f.mat3(A).move(*e); f.n = nz(np.tile(nz(d * .75 + [0, 0, .35]), (len(f.v), 1)) + nz(f.v - top) * .5); F.append(f)
    for k in range(7): a = k * .9; S.append(ell(.115, .115, .105, 12, c='#3b2a2e', mat='gloss').move(*(top + [.30 * math.cos(a), .30 * math.sin(a), -.14 - .08 * (k % 2)])))
    return join(S), join(F)
def banana_leaf(L, up, az, seed, c=('#5fa53f', '#b5d95c'), W=.50, sag=1.):
    q = np.random.default_rng(seed); s = np.linspace(0, 1, 26); th = up - sag * s ** 1.5 * 1.7; x, z = np.r_[0, np.cumsum(np.cos(th[:-1]))] * L / 25, np.r_[0, np.cumsum(np.sin(th[:-1]))] * L / 25; P = np.c_[x, 0 * x, z]; w = W * np.clip(np.sin(np.pi * np.clip(s * .93 + .035, 0, 1)), 0, 1) ** .55; w[:4] = [.05, .05, .06, .20]; w[-1] = .02
    for j in q.choice(np.arange(7, 23), 4, False): w[j] *= .42 + .3 * q.random()
    C = np.stack([mix(c[0], c[1], .30 + .5 * t + .12 * (i % 2)) for i, t in enumerate(s)]); m = ribbon(P, w, side=(0, 1, 0), th=.014, mat='leafplain', cols=C, k=5, fold=.22, cup=-.18, a=180); Tn = nz(np.gradient(P, axis=0)); rib = tube(P + np.stack([-Tn[:, 2], 0 * s, Tn[:, 0]], 1) * .010, [.032, .020, .006], 6, '#dcea9a', 'leafplain', up=(0, 1, 0)); g = join([m, rib]); g = g if m.v[:, 2].size else g; g.n = nz(np.tile([[.25, 0, 1.]], (len(g.v), 1)) + np.c_[np.sign(g.v[:, 1:2]) * 0, g.v[:, 1:2] * 1.6, 0 * g.v[:, :1]]); return g.rot('z', math.degrees(az))
def banana_plant(h, seed, nl=8, fruit=False, L=1.5):
    q = np.random.default_rng(seed); S = [tube([(0, 0, -.04), (.02, 0, h * .5), (0, 0, h)], [.150, .112, .065], 12, '#c2cc7a', 'leafplain', sub=5, caps='flat').paint(lambda P: (np.sin(np.arctan2(P[:, 1], P[:, 0]) * 3 + P[:, 2] * 5) > .55) * .45, '#8a7a4a')]; F = [banana_leaf(L * (.85 + .3 * q.random()), 1.35 - .10 * k - .1 * q.random(), k * 2.4 + seed, seed * 40 + k, sag=.75 + .07 * k).move(0, 0, h - .05) for k in range(nl)]
    if fruit:
        St = catmull([(0, 0, h - .05), (.18, -.10, h + .16), (.36, -.20, h - .05), (.40, -.22, h - .55), (.40, -.22, h - .95)], 5); S.append(tube(St, .024, 7, '#8fae4a', 'leafplain')); S.append(tube([St[-1] + [0, 0, .02], St[-1] - [0, 0, .12], St[-1] - [0, 0, .25]], [.035, .075, .012], 10, '#8d3350', 'gloss', sub=4))
        for r in range(5):
            z = h - .22 - r * .12
            for j in range(9): a = j * .698 + r * .35; R_ = .085 - .004 * r; c = np.array([.40, -.22, z]); d = np.array([math.cos(a), math.sin(a), 0]); S.append(tube([c + d * .025, c + d * R_, c + d * (R_ + .035) + [0, 0, .07], c + d * (R_ + .030) + [0, 0, .115]], [.014, .021, .020, .008], 5, mix('#e9d24a', '#a9c84a', r / 5), 'gloss', sub=2))
    return join(S), join(F)
@env('banana_clump', 'กอกล้วย', 'Banana clump', .009, lol=.007)
def _():
    R_ = [(banana_plant(1.75, 1, 9, True, 1.65), (0, 0)), (banana_plant(1.25, 2, 7, False, 1.35), (.62, .30)), (banana_plant(.95, 3, 6, False, 1.05), (-.55, .28)), (banana_plant(.35, 4, 4, False, .62), (.28, -.42))]; return join([a[0].move(x, y, 0) for a, (x, y) in R_]), join([a[1].move(x, y, 0) for a, (x, y) in R_])
@env('bamboo_clump', 'กอไผ่', 'Bamboo clump', .009, lol=.007)
def _():
    q = np.random.default_rng(9); S, F = [], []; P = leafp(.20, .08, .25, at=.35)
    for k in range(17):
        a = k * 2.4; r = .12 + .42 * math.sqrt(k / 17); b = np.array([r * math.cos(a), r * math.sin(a), 0]); o = nz(np.array([math.cos(a), math.sin(a), 0]) + q.normal(size=3) * [.3, .3, 0]); H = 3.6 + 1.5 * q.random(); ln = .35 + r * 1.3; C = catmull([b - [0, 0, .05], b + o * ln * .15 + [0, 0, H * .4], b + o * ln * .7 + [0, 0, H * .78], b + o * ln * 1.35 + [0, 0, H * .99]], 14); L = lens(C); n = int(L[-1] / .30); s = np.linspace(0, L[-1], n * 4 + 1); X = np.stack([np.interp(s, L, C[:, i]) for i in range(3)], 1); j = np.arange(len(s)) % 4; rr = np.interp(s / L[-1], [0, .7, 1], [.040, .028, .008]) * np.array([1.22, 1, .97, 1.])[j]; c = mix('#6fa03e', '#c0c257', q.random() * .8); cols = np.array([mix(c, '#efe9b0', [.65, .0, 0, .12][i]) for i in j]); S.append(tube(X, rr, 8, c, 'plain', cols=cols, a=60))
        T = nz(np.gradient(X, axis=0))
        for i in range(int(len(X) * .38), len(X), 2):
            m = 6; dirs = nz(q.normal(size=(m, 3)) + T[i] * .6 + [0, 0, -.35]); tt = i / len(X); cc = np.array([mix('#5c9c3d', '#b9d65c', np.clip(.2 + .7 * tt + .2 * q.normal(), 0, 1)) for _ in range(m)]); F.append(inst(P, X[i] + dirs * .03, dirs, [0, 0, 1], .26 + .16 * q.random(m), cc * .92, cc, nz(o * .5 + [0, 0, .8] + dirs * .35)))
    return join(S) + join([tube([(x, y, -.02), (x, y, h)], [.055, .045, .008], 9, '#9a7a4a', 'plain', sub=4) for x, y, h in ((.70, -.1, .42), (-.62, -.30, .30), (.1, -.66, .5))]), join(F)
# low plants ---------------------------------------------------------------------------------------------------------------
def tuft(n, h, sp, seed, c=('#5f9c3d', '#b5d65c'), w=.16, lean=.55, mat='leafplain'):
    q = np.random.default_rng(seed); a = q.random(n) * 6.2832; r = sp * np.sqrt(q.random(n)); d = nz(np.c_[np.cos(a) * lean * (.4 + q.random(n)), np.sin(a) * lean * (.4 + q.random(n)), np.ones(n)]); t = q.random(n)[:, None]; k = col(c[0]) * (1 - t * .5) + col(c[1]) * t * .5; return inst(leafp(w, .05, .22, mat, .30), np.c_[r * np.cos(a), r * np.sin(a), np.full(n, -.008)], d, np.c_[np.cos(a), np.sin(a), .4 + 0 * a], h * (.6 + .5 * q.random(n)), k * .86, k * .4 + col(c[1]) * .6, np.tile([[0, 0, 1.]], (n, 1)))
@env('grass_tuft_a', 'กอหญ้า ๑', 'Grass tuft A', .0035, ao=0)
def _(): return M(), tuft(11, .20, .055, 1)
@env('grass_tuft_b', 'กอหญ้า ๒', 'Grass tuft B', .0035)
def _(): return M(), tuft(20, .27, .11, 2)
@env('grass_tuft_c', 'หญ้าแห้ง', 'Dry grass tuft', .0035)
def _(): return M(), tuft(13, .26, .07, 3, ('#b99a4a', '#ecd680'), mat='plain')
def wild(seed, c1, c2, n=6, h=.20, r=.030, pt=6):
    q = np.random.default_rng(seed); L = [tuft(9, .14, .10, seed + 50)]; S = []
    for k in range(n): a = k * 2.4; R_ = .13 * math.sqrt((k + .5) / n); b = np.array([R_ * math.cos(a), R_ * math.sin(a), 0]); e = b * 1.25 + [0, 0, h * (.7 + .5 * q.random())]; S.append(tube([b, (b + e) / 2 + [.008, 0, 0], e], .0035, 5, '#6fa544', 'leafplain')); v = nz(np.array([b[0] * 2.5, b[1] * 2.5 - .25, 1])); L.append(petal_flower(c1, c1, r, pt, .1, .1).aim(v).move(*e)); L.append(ell(r * .30, r * .30, r * .22, 8, c=c2).aim(v).move(*(e + v * r * .10)))
    return M(), join(L + S)
@env('flowers_white', 'ดอกหญ้าขาว', 'White wildflowers', .0018)
def _(): return wild(3, '#fffaf2', '#ffc83d')
@env('flowers_pink', 'ดอกบานไม่รู้โรย', 'Globe amaranth', .0018)
def _():
    q = np.random.default_rng(6); L = [tuft(8, .15, .10, 77)]
    for k in range(8): a = k * 2.4; R_ = .14 * math.sqrt((k + .5) / 8); b = np.array([R_ * math.cos(a), R_ * math.sin(a), 0]); e = b * 1.3 + [0, 0, .16 + .12 * q.random()]; L += [tube([b, e], .0035, 5, '#6fa544', 'leafplain'), ell(.020, .020, .023, 10, c=['#d64ba0', '#e873b8'][k % 2]).move(*(e + [0, 0, .015])), inst(leafp(.4, .05, .1), np.tile(e, (4, 1)), [(1, 0, .2), (-1, 0, .2), (0, 1, .2), (0, -1, .2)], [0, 0, 1], .035, col('#6fa544'))]
    return M(), join(L)
@env('flowers_marigold', 'ดาวเรือง', 'Marigolds', .0016)
def _():                                                                      # full pom-pom heads: a dome under rings of ruffled petals, lighter to the crown
    q = np.random.default_rng(8); L = []
    for k in range(8):
        a = k * 2.4; R_ = .16 * math.sqrt((k + .5) / 8); b = np.array([R_ * math.cos(a), R_ * math.sin(a), 0]); e = b * 1.15 + [0, 0, .20 + .10 * q.random()]; r = .030 + .006 * q.random(); lo, hi = [('#f58a12', '#ffb62e'), ('#ffae1c', '#ffd84a')][k % 2]
        L += [tube([b, e], .0042, 5, '#5f9440', 'leafplain'), ell(r * .34, r * .34, r * .34, 8, c='#6fa544', mat='leafplain').move(*(e - [0, 0, r * .10])), ell(r * .90, r * .90, r * .72, 14, c=lo).move(*(e + [0, 0, r * .55]))]
        for m, el, f in ((13, -.08, 0), (12, .28, .5), (10, .66, 0), (7, 1.02, .5), (3, 1.38, 0)):
            t = (np.arange(m) + f) / m * 6.2832 + q.random(m) * .16; u = np.c_[np.cos(t) * math.cos(el), np.sin(t) * math.cos(el), np.full(m, math.sin(el))]; w = np.clip((el + .1) / 1.5, 0, 1); c = col(lo) * (1 - w) + col(hi) * w
            L.append(inst(leafp(.95, .12, .16, 'leafplain', .66), e + [0, 0, r * .55] + u * [r * .74, r * .74, r * .58], u + [0, 0, .12], [0, 0, 1], r * .50, c * .94, np.minimum(c * 1.06, 1), u))
        m = 6; t = q.random(m) * 6.28; L.append(inst(leafp(.38, .08, .2), b + (e - b) * q.random((m, 1)) * .72, np.c_[np.cos(t), np.sin(t), np.full(m, .5)], [0, 0, 1], .075, col('#5f9c3d'), col('#86b94c'), np.tile([[0, 0, 1.]], (m, 1))))
    return M(), join(L)
def bush(B, leaf, pal, seed, w=.55, fl=None):
    c, l = foliage(B, leaf, 1.5, pal, seed, w=.50, lo=-.35)
    if fl:
        q = np.random.default_rng(seed + 9); L = [l]
        for x, y, z, r in B:
            for u in fib(18):
                if u[2] > -.05 and q.random() < .42:
                    p = np.array([x, y, z]) + u * r * [1.03, 1.03, .88]
                    if all(np.linalg.norm((p - b[:3]) / [1, 1, .85]) > b[3] * .98 for b in np.array(B)): L.append(petal_flower(*fl, 5, .3, .25).aim(nz(u + [0, 0, .25])).move(*p))
        l = join(L)
    return c, l
@env('bush', 'พุ่มไม้', 'Round bush', .0075, lol=.0034)
def _(): return bush([(0, 0, .34, .42), (.40, .05, .26, .32), (-.38, -.03, .27, .33), (.05, -.30, .20, .25)], .185, GR, 21)
@env('hibiscus_bush', 'พุ่มชบา', 'Hibiscus bush', .0065, lol=.0032)
def _(): return bush([(0, 0, .42, .42), (.30, .10, .34, .30), (-.30, .06, .36, .32), (0, -.1, .72, .27)], .165, ('#9fca4e', '#5fa03f', '#3c7f3e', '#2a5a36'), 22, .5, ('#ff5a6a', '#c8203a', .088))
@env('ixora_hedge', 'รั้วดอกเข็ม', 'Ixora hedge', .0060, lol=.003)
def _(): return bush([(x, .03 * math.sin(x * 9), .27, .27) for x in np.linspace(-.8, .8, 6)], .125, ('#86bd4a', '#4f9440', '#397a3e', '#285535'), 23, .5, ('#ff8a3a', '#ffd257', .050))
@env('croton', 'ต้นโกสน', 'Croton shrub', .0050)
def _():
    q = np.random.default_rng(3); S, L = [], []; Cs = [('#ffd257', '#ff8a3a'), ('#c8303a', '#ff9a4a'), ('#5f9c3d', '#ffe07a'), ('#8d2f4a', '#e8483e')]
    for k in range(6):
        a = k * 1.05; b = np.array([.06 * math.cos(a), .06 * math.sin(a), 0]); e = b * 3.2 + [0, 0, .40 + .20 * q.random()]; S.append(tube([b, (b + e) / 2 + [0, 0, .06], e], [.016, .012, .009], 6, '#8a6248', 'bark', sub=3)); n = 17; t = np.linspace(.35, 1.02, n); A = np.arange(n) * 2.4; P = b + (e - b) * t[:, None]; d = np.c_[np.cos(A), np.sin(A), .1 + 1.2 * t ** 3]; c = [Cs[int(q.integers(4))] for _ in range(n)]; L.append(inst(leafp(.34, .10, .22, at=.5), P, d, [0, 0, 1], .20 + .06 * q.random(n), np.array([col(x[0]) for x in c]), np.array([col(x[1]) for x in c]), nz(d * .4 + [0, 0, 1.])))
    return join(S), join(L)
@env('taro', 'ต้นบอน', 'Elephant-ear taro', .0055)
def _():
    q = np.random.default_rng(12); S, L = [], []
    for k in range(8):
        a = k * 2.4; h = .35 + .40 * q.random(); d = np.array([math.cos(a), math.sin(a), 0]); e = d * (.12 + .28 * q.random()) + [0, 0, h]; S.append(tube([d * .03, d * .05 + [0, 0, h * .6], e], [.016, .012, .008], 6, '#8fb04a', 'leafplain', sub=4)); r = .16 + .10 * q.random(); o = np.array([(0, .10), (.30, .45), (.62, .30), (.80, -.15), (.62, -.62), (.30, -1.05), (0, -1.45), (-.30, -1.05), (-.62, -.62), (-.80, -.15), (-.62, .30), (-.30, .45)]); o = catmull(np.c_[o, 0 * o[:, 0]], 2, True)[:, :2]; f = prism(o, .05, .02, mix('#4f9440', '#8cc24e', q.random()), mat='leafplain', seg=1).map(lambda v: np.c_[v[:, :2], v[:, 2] - .22 * v[:, 1] ** 2 * (v[:, 1] < 0) + .22 * np.abs(v[:, 0])]).scale(r); f = f + tube([(0, .05 * r, .045 * r), (0, -.7 * r, -.065 * r), (0, -1.4 * r, -.40 * r)], [.010 * 1, .007, .002], 5, '#d5e89a', 'leafplain', sub=3); f = f.rot('x', 28).rot('z', math.degrees(a) + 90).move(*e); f.n = nz(np.tile(nz(d * .4 + [0, 0, 1.]), (len(f.v), 1))); L.append(f)
    return join(S), join(L)
def rock(s, seed, c='#a7a2a0', vox=.05, n=13):
    q = np.random.default_rng(seed); N = nz(q.normal(size=(n, 3)) * [1, 1, .9]); D = .62 + .30 * q.random(n)
    def f(p):
        d = None
        for u, h in zip(N, D): e = p @ u - h; d = e if d is None else sdf.smax(d, e, .10)
        return sdf.smax(sdf.smax(d, -p[:, 2] - .35, .06), np.linalg.norm(p, axis=1) - 1.05, .12)
    m = sdf.mesh(f, (-1.2,) * 3, (1.2,) * 3, .13, c, 'stone', 1); m.a[:] = 28; m.uv = m.fp()[..., :2] * .5 + m.fp()[..., 2:] * .35; m = m.paint(lambda P: smooth(.30, .62, P[:, 2] + .18 * np.sin(P[:, 0] * 5 + seed) * np.cos(P[:, 1] * 4)) * .75, '#8fae52'); return m.scale(*s).ground().move(0, 0, -.03 * s[2])
@env('rock_a', 'ก้อนหิน ๑', 'Boulder', .009)
def _(): return rock((.52, .42, .42), 1) + rock((.24, .20, .17), 7, '#b5aeaa').move(.60, -.16, 0)
@env('rock_b', 'ก้อนหิน ๒', 'Flat rock', .008)
def _(): return rock((.50, .36, .20), 4, '#b0a59c')
@env('pebbles', 'กรวด', 'Pebbles', .0035)
def _(): q = np.random.default_rng(2); return join([rock((.045 + .03 * q.random(), .04, .028), k, ['#c2b8ae', '#a9a3a8', '#d3c4ac'][k % 3]).rot('z', k * 50).move(.14 * math.cos(k * 2.4) * math.sqrt(k / 5), .14 * math.sin(k * 2.4) * math.sqrt(k / 5), 0) for k in range(7)])
@env('stepping_stones', 'ทางหินแผ่น', 'Stepping stones', .006)
def _(): return join([rock((.24, .20, .065), 10 + k, '#b9b0aa').rot('z', k * 40).move(k * .52 - 1.05, .08 * (-1) ** k, 0) for k in range(5)])
# water plants
def pad(r, seed, c='#6fb04a'):
    a = np.linspace(.16, 6.12, 30); q = np.random.default_rng(seed); rr = r * (1 + .03 * np.sin(a * 9 + seed)); T = np.stack([np.stack([rr * k * np.cos(a), rr * k * np.sin(a), z + 0 * a], 1) for k, z in ((.02, .004), (.45, .002), (.88, .004), (1., .022))]); C = np.stack([np.tile(mix(c, '#d5ea8a', .6), (30, 1)), np.tile(mix(c, '#b7d96a', .25), (30, 1)), np.tile(col(c), (30, 1)), np.tile(mix(c, '#3f7d3f', .35), (30, 1))]); g = shell(T, .006, c, 'leafplain'); t = np.clip(np.linalg.norm(g.fp()[..., :2], axis=-1, keepdims=True) / r, 0, 1); g.c = np.where(t > .9, mix(c, '#3f7d3f', .30), mix(c, '#c5e07a', .35) * (1 - t) + col(c) * t); return g.rot('z', seed * 77)
def lotus(r, open_=1., c=('#fff2f6', '#ff7aa8')):
    L = []
    for i, (n, u, k) in enumerate(((8, .25, 1.), (7, .75, .92), (6, 1.7, .78), (5, 4., .62))): a = np.arange(n) / n * 6.2832 + i * .4; u = u / max(open_, .15) if open_ < 1 else u; d = np.c_[np.cos(a), np.sin(a), np.full(n, u)]; L.append(inst(leafp(.46, .12, -.16, 'plain', .58), nz(d * [1, 1, .1]) * r * .08, d, [0, 0, 1], r * k, col(c[0]), col(c[1]), nz(d * [.5, .5, .2] + [0, 0, .8])))
    return join(L + [ell(r * .17, r * .17, r * .15, 10, c='#ffd257').move(0, 0, r * .18)])
@env('lotus_patch', 'กอบัว', 'Lotus patch', .0045)
def _():
    P = [(0, 0, .26), (.42, .10, .20), (-.38, .16, .22), (.10, .44, .18), (-.18, -.36, .21), (.36, -.30, .15), (-.62, -.16, .13)]; S = [pad(r, k, ['#6fb04a', '#5a9f46', '#86bd4e'][k % 3]).move(x, y, .008) for k, (x, y, r) in enumerate(P)]; L = []
    for x, y, h, r, o in ((.18, .16, .22, .13, 1), (-.20, .06, .30, .11, .55), (.05, -.22, .16, .10, .12), (-.44, .40, .24, .12, 1)): L += [tube([(x * 1.1, y, -.02), (x, y, h)], .008, 6, '#6f9a44', 'leafplain'), lotus(r, o).move(x, y, h)]
    return join(S), join(L)
@env('reeds', 'ต้นธูปฤๅษี', 'Cattail reeds', .0045)
def _():
    q = np.random.default_rng(14); L = [tuft(26, .80, .20, 31, ('#5a9440', '#a9cc5a'), .065, .28)]; S = []
    for k in range(6): a = k * 2.4; b = np.array([.14 * math.cos(a), .14 * math.sin(a), -.02]); h = .75 + .25 * q.random(); e = b * 1.5 + [0, 0, h]; S += [tube([b, e, e + [0, 0, .08]], [.006, .005, .002], 5, '#8fae4a', 'leafplain'), tube([e - [0, 0, .20], e - [0, 0, .02]], .020, 9, '#8a4e2a', 'plain')]
    return join(S), join(L)
@env('rice_clump', 'กอข้าวเขียว', 'Green rice clump', .0035)
def _(): return M(), tuft(16, .36, .045, 40, ('#6fb03e', '#c5e35c'), .085, .42)
@env('rice_gold', 'กอข้าวรวงทอง', 'Golden rice clump', .0035)
def _():
    q = np.random.default_rng(41); a = np.arange(10) * 2.4; L = [tuft(16, .34, .045, 42, ('#a3a83e', '#f0d060'), .085, .45)]
    for x in a: d = np.array([math.cos(x), math.sin(x), 0]); L.append(tube([d * .03, d * .07 + [0, 0, .30], d * .16 + [0, 0, .37], d * .24 + [0, 0, .28]], [.003, .003, .011, .003], 5, ['#ffc83d', '#f2b52e'][int(x) % 2], 'plain', sub=4))
    return M(), join(L)
@env('rice_stubble', 'ตอซังข้าว', 'Rice stubble', .0035)
def _(): return M(), tuft(9, .11, .035, 43, ('#c9a04a', '#f0d890'), .14, .25, 'plain')
@env('sugar_cane', 'กออ้อย', 'Sugar cane', .006)
def _():
    q = np.random.default_rng(15); S, F = [], []
    for k in range(8): a = k * 2.4; b = np.array([.16 * math.cos(a), .16 * math.sin(a), -.02]) * math.sqrt((k + 1) / 5); h = 1.5 + .5 * q.random(); e = b * 2.0 + [0, 0, h]; S.append(trunk_ringed([b, (b + e) / 2, e], [.026, .024, .020], '#a8b04a', '#8d4a5a', 8, .17, 1.05)); n = 9; t = q.random(n) * 6.28; F.append(inst(leafp(.085, .05, .45, at=.3), np.tile(e, (n, 1)) - np.c_[0 * t, 0 * t, .4 * q.random(n)], np.c_[np.cos(t) * .95, np.sin(t) * .95, np.ones(n)], np.c_[np.cos(t), np.sin(t), .3 + 0 * t], .95 * (.7 + .4 * q.random(n)), col('#5f9c3d'), col('#b9d65c'), nz(np.c_[np.cos(t) * .5, np.sin(t) * .5, np.ones(n)])))
    return join(S), join(F)
# sky and far ----------------------------------------------------------------------------------------------------------------
def cloud(B, n=70, seed=0, sz=.30, vox=.12):                             # heaped puffs with flat-ish base
    q = np.random.default_rng(seed); B = np.array(B, float); X = []
    for b in B:
        U = fib(int(n * b[3] ** 1.5)); U = U[U[:, 2] > -.25]; r = sz * (.55 + .75 * q.random(len(U))) * (.6 + .5 * b[3]); X.append(np.c_[b[:3] + U * b[3] * [1, .8, 1] * .88, r])
    X = np.concatenate(X + [B]); fs = [sdf.ball(x[:3], x[3]) for x in X]; f = lambda p: sdf.smax(sdf.union(fs, .055)(p), -(p[:, 2] + .16 + .07 * np.sin(p[:, 0] * 3.1)), .22); m = sdf.mesh(f, (X[:, :3] - X[:, 3:]).min(0), (X[:, :3] + X[:, 3:]).max(0), vox, '#ffffff', 'cloud', 2); cen = np.average(B[:, :3], axis=0, weights=B[:, 3]); n0 = sdf.grad(f, m.v); m.n = nz(n0 * .62 + nz(m.v - cen) * .38); return m.tint(lambda P: 1 - (1 - np.array([.90, .94, 1.])) * smooth(.45, -.15, P[:, 2:3]))
@env('cloud_a', 'ก้อนเมฆ ๑', 'Cumulus cloud A', 0, 'sky')
def _(): return cloud([(0, 0, .45, .85), (.95, .05, .25, .62), (-.98, 0, .22, .64), (1.7, 0, .05, .40), (-1.75, 0, .03, .42), (-.35, -.05, .95, .55), (.5, 0, 1.02, .48)], seed=1)
@env('cloud_b', 'ก้อนเมฆ ๒', 'Cumulus cloud B', 0, 'sky')
def _(): return cloud([(0, 0, .22, .55), (.78, 0, .12, .42), (-.72, 0, .10, .40), (1.45, 0, 0, .28), (.22, 0, .55, .36)], seed=2, sz=.26)
@env('cloud_c', 'ก้อนเมฆ ๓', 'Towering cloud', 0, 'sky')
def _(): return cloud([(0, 0, .55, 1.0), (1.05, 0, .35, .75), (-1.1, 0, .30, .75), (2.0, 0, .10, .5), (-1.95, 0, .05, .48), (.15, 0, 1.45, .80), (-.55, 0, 1.15, .62), (.55, 0, 2.05, .52)], seed=3, sz=.36, vox=.14)
def hills(R, c, base, H=1., n=140, seed=5):
    x = np.linspace(-10, 10, n); y = np.linspace(-1, 1, 14); h = sum((a * H * np.exp(-np.abs((x - c_) / w) ** e)) ** 4 for a, c_, w, e in R) ** .25 + .02; P = np.stack([np.stack([x, y * 1.6 + 0 * x, h * np.maximum(1 - np.abs(y) ** 2.4, 0) ** .5], 1) for y in y]); g = grid(P, mat='far', a=180.); i = g.f[0]; g = g if np.cross(g.v[i[1]] - g.v[i[0]], g.v[i[3]] - g.v[i[0]])[2] > 0 else g.flip(); return g.color(c).paint(lambda P: smooth(1.7 * H, .0, P[:, 2]) * .75, base)
@env('hill_far', 'ทิวเขาไกล', 'Limestone hills, far', 0, 'sky')
def _(): q = np.random.default_rng(12); return hills([(1.0 + 2.5 * q.random() ** 1.3 * (1 - abs(c) / 13), c + q.normal() * .35, .45 + .75 * q.random(), 1.7 + 1.4 * q.random()) for c in np.linspace(-9.2, 9.2, 19)] + [(1.5, -4, 4.5, 2), (1.6, 3.5, 4.5, 2)], '#8fc3c4', '#d9ecdc', n=220)
@env('hill_near', 'เนินเขาเขียว', 'Green hills, near', 0, 'sky')
def _(): return hills([(1.4, -7., 2.4, 2.), (1.9, -3., 2.2, 2.), (1.3, .6, 2.4, 2.), (2.1, 4.2, 2.3, 2.), (1.2, 8., 2.2, 2.)], '#86b96a', '#cfe3a5', .8)
