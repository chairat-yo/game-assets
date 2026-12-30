"""Building parts. Buildings face -Y, X is across, Z is up; metres."""
import numpy as np, math
from .geo import *
from . import sdf as D
MORTAR = (.66, .55, .43); LOD = [0]                                            # LOD[0] is set by assets.build for parts that take no style
# ------------------------------------------------------------------ brickwork
def bricks(st, w, h, seed=0, keep=None, ch=None, mortar=True, depth=.035, xo=0.):
    """brick facing on x 0..w, z 0..h, front at y=0 looking to -y. keep(x, z) -> bool array drops bricks"""
    if st.lod: return farbricks(w, h, keep, .28 if st.lod == 1 else .56, st.k)
    bw, bh, gap = st.brick; g = np.random.default_rng(abs(int(seed)) + 7); nr = max(1, round(h / (bh + gap))); rh = h / nr; c = ch or (.004 if st.k != 'S' else .014); X0, X1, Z = [], [], []
    n = int(w / (bw + gap)) + 3
    for r in range(nr): a = (np.arange(n) - (.5 if r % 2 else 0.)) * (bw + gap) - xo % (bw + gap); X0.append(np.maximum(a + gap / 2, 0)); X1.append(np.minimum(a + bw + gap / 2, w)); Z.append(np.full(n, r * rh))
    X0, X1, Z = map(np.concatenate, (X0, X1, Z)); k = X1 - X0 > .05; X0, X1, Z = X0[k], X1[k], Z[k]; xc, zc = (X0 + X1) / 2, Z + rh / 2
    if keep is not None: k = keep(xc, zc); X0, X1, Z, xc, zc = (q[k] for q in (X0, X1, Z, xc, zc))
    m = len(xc)
    if m == 0: return Part()
    mort = Part()
    if mortar:
        a0, a1 = np.where(X0 <= .001, X0, X0 - gap / 2), np.where(X1 >= w - .001, X1, X1 + gap / 2); y = np.full(m, .012 if st.k != 'S' else .022); v = np.stack([np.stack([a, y, b], 1) for a, b in ((a0, Z), (a1, Z), (a1, Z + rh), (a0, Z + rh))], 1); mort = Part(v.reshape(-1, 3), np.arange(m * 4).reshape(-1, 4), v[:, :, [0, 2]], mid('concrete')).tint(MORTAR if st.k == 'N' else (st.pick(1, .8, 1),) * 3 * np.array(MORTAR) if st.k == 'H' else (1.0, .82, .68))
    lost = g.random(m) < st.pick(.001, .02 + .10 * sstep(.25, .6, vnoise(np.stack([xc * 1.1, zc * 1.1, xc * 0 + seed], 1), 1, 5, 2)) + .06 * sstep(.8, 1, zc / h), 0); q = ~lost; X0, X1, Z, xc, zc = (t[q] for t in (X0, X1, Z, xc, zc)); m = len(xc); j = st.bjit; z0, z1 = Z + gap / 2, Z + rh - gap / 2
    y = -g.random(m) * .006 * j + np.where(g.random(m) < st.erode, g.random(m) * .022, 0); rx, rz = g.normal(size=m) * .012 * j, g.normal(size=m) * .03 * j; dx, dz = g.normal(size=(2, m)) * .0012 * j
    def ring(ins, yy): return np.stack([np.stack([a + dx, y + yy + (a - xc) * rx + (b - zc) * rz, b + dz], 1) for a, b in ((X0 + ins, z0 + ins), (X1 - ins, z0 + ins), (X1 - ins, z1 - ins), (X0 + ins, z1 - ins))], 1)
    rr = [ring(c, 0.), ring(0, c), ring(0, depth)]
    if st.k == 'S': rr = [ring(c, 0.), ring(c * .3, c * .3), ring(0, c), ring(0, depth)]
    V = np.concatenate(rr, 1); nv = V.shape[1]; F = [[0, 1, 2, 3]] + [[a + i, a + (i + 1) % 4, i + a - 4 + (1 - 4 * (i == 3)), i + a - 4][::1] for a in range(4, nv, 4) for i in range(4)]; F = np.array(F); f = (F[None] + np.arange(m)[:, None, None] * nv).reshape(-1, 4); v = V.reshape(-1, 3); uvo = g.random((m, 1, 2)) * 3; vu = V[..., [0, 2]].copy(); vu[..., 1] -= V[..., 1]; vu = (vu + uvo).reshape(-1, 2)
    t = st.tints(m, st.pick(.17, .2, .13), st.pick(.04, .04, .06)); q3 = np.stack([xc * .45, zc * .45, xc * 0 + seed * .37], 1); t *= (1 + st.pick(.16, .22, .04) * vnoise(q3, 1, 41, 2))[:, None]; pt = sstep(.36, .44, vnoise(q3, 1.7, 43, 2)) * st.pick(1, 1, 0); t *= 1 - pt[:, None] * np.array([.16, .22, .26]); dark = g.random(m) < st.pick(.07, .1, 0); t[dark] *= .72; p = Part(v, f, vu[f], mid('brick'), np.repeat(t, nv, 0)); return p + mort
def farbricks(w, h, keep=None, cell=.28, k='N'):
    """flat stand-in for a brick face, for the lower levels of detail"""
    if keep is None: X, Z = np.array([0, w]), np.array([0, h])
    else: X, Z = np.linspace(0, w, max(2, round(w / cell) + 1)), np.linspace(0, h, max(2, round(h / (cell * .7)) + 1))
    p = grid(np.stack(np.broadcast_arrays(X[:, None], 0., Z[None]), -1), 'brickwall', np.stack(np.meshgrid(X, Z, indexing='ij'), -1))
    if normals(p)[0, 1] > 0: p = p.flip()
    if keep is None: return p
    c = p.v[p.f].mean(1); q = keep(c[:, 0], c[:, 2]); return p.cp(f=p.f[q], uv=p.uv[q], m=p.m[q])
def brickbox(st, sx, sy, sz, seed=0, top=True, keep=None):
    """solid with brick on four sides, standing on z=0, centred in x and y"""
    a = [bricks(st, sx, sz, seed, keep).mv(-sx / 2, -sy / 2, 0), bricks(st, sy, sz, seed + 1, xo=.14).mv(-sy / 2, -sx / 2, 0).rot('z', 90), bricks(st, sx, sz, seed + 2, keep).mv(-sx / 2, -sy / 2, 0).rot('z', 180), bricks(st, sy, sz, seed + 3, xo=.14).mv(-sy / 2, -sx / 2, 0).rot('z', 270)]
    if top: a.append(bricks(st, sx, sy, seed + 4).mv(-sx / 2, 0, -sy / 2).rot('x', -90).mv(0, 0, sz))
    return join(a)
def merlon(st, w=1.06, h=.98, t=.46, seed=0):
    """battlement: shoulders, then a blunt point, laid in whole bricks"""
    if st.lod: x = w / 2; return prism([(-x, 0), (x, 0), (x, h * .48), (x * .22, h), (-x * .22, h), (-x, h * .48)], t, .01, 'brickwall')
    prof = lambda z: np.where(z < .42, 1 - .04 * z, (1 - np.clip((z - .42) / .58, 0, 1) ** 1.9) ** .62 * .90 + .083)
    if st.k == 'S':                                                            # one fat carved lotus bud
        z = np.linspace(0, 1, 15); q = np.r_[np.c_[prof(z) * w / 2, z * h], np.c_[-prof(z) * w / 2, z * h][::-1]]; i = np.r_[np.c_[prof(z) * w * .33, .14 * h + z * h * .70], np.c_[-prof(z) * w * .33, .14 * h + z * h * .70][::-1]]; return prism(q, t * 1.12, .055, 'brick') + join([prism(i, .05, .02, 'brick').tint((1.12, 1.08, 1.05)).mv(0, s_ * t * .56, 0) for s_ in (-1, 1)])
    bw, bh, gap = st.brick; g = np.random.default_rng(abs(int(seed))); nr = max(4, round(h / (bh + gap))); rh = h / nr; o = []; top = 1.01 if st.k == 'N' or g.random() > .45 else .35 + .5 * g.random()
    for r in range(nr):
        z = (r + .5) / nr; hw = w / 2 * float(prof(z)); n = max(1, round(2 * hw / (bw + gap))); e = np.linspace(-hw, hw, n + 1)
        if z > top + .10 * g.normal(): break
        if r % 2 and n > 1: e = np.r_[-hw, (e[1:] + e[:-1]) / 2, hw]
        for a, c in zip(e[:-1], e[1:]):
            if g.random() < st.pick(0, .07, 0) * (z > .4): continue
            q = box(c - a - gap, t + g.normal() * .006 * st.bjit, rh - gap * .7, .005, 'brick', grain=0); q = q.uvm(1, o=tuple(g.random(2) * 3)).rot('z', g.normal() * .6 * st.bjit).tint(st.tints(1, .18, .04)[0]); o.append(q.mv((a + c) / 2, 0, (r + .5) * rh))
        o.append(box(2 * hw - .03, t - .03, rh, 0, 'brick').tint((.42, .40, .38)).mv(0, 0, (r + .5) * rh))
    return join(o)
# ------------------------------------------------------------------ roofs
def curve(p0, p1, bow, n=24):
    """roof slope from ridge p0 to eave p1 (x, z), hanging below the straight line by bow x length"""
    t = np.linspace(0, 1, n)[:, None]; p0, p1 = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(p1 - p0); return p0 + (p1 - p0) * t + np.array([0, -1.]) * bow * L * (4 * t * (1 - t)) * .35 * (1 + .5 * (2 * t - 1))
def tiles(st, cv, y0, y1, seed=0, m='rooftile', tint=(1, 1, 1), size=None, under=True):
    """clay tiles on the slope cv (k,2: x, z from ridge to eave), on the +x side, between y0 and y1"""
    if st.lod:                                                                 # courses as strips, then one sheet
        q = np.c_[np.interp(np.linspace(0, 1, 7 if st.lod == 1 else 4), np.linspace(0, 1, len(cv)), cv[:, 0]), np.interp(np.linspace(0, 1, 7 if st.lod == 1 else 4), np.linspace(0, 1, len(cv)), cv[:, 1])]; L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; Y = np.array([y0, y1]); P = np.stack([np.stack([q[:, 0], np.full(len(q), y), q[:, 1] + .02], 1) for y in Y], 1); u = grid(P, {'rooftile': 'tilefar', 'silver': 'silver'}.get(m, m), np.stack(np.meshgrid(-L, Y, indexing='ij'), -1)[..., ::-1]).tint(tint); u = u if normals(u)[:, 2].sum() > 0 else u.flip(); return u + u.mv(0, 0, -.05).flip().mat('teakdark')
    tw, ex, th = size or st.tile; g = np.random.default_rng(abs(int(seed)) + 31); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; nr = max(2, round(L[-1] / ex)); ex = L[-1] / nr; nc = max(1, round((y1 - y0) / tw)); tw = (y1 - y0) / nc; s = (np.arange(nr) + .5) * ex; P = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); e = ex * .6
    T = nz(np.stack([np.interp(s + e, L, cv[:, k]) - np.interp(s - e, L, cv[:, k]) for k in (0, 1)], 1)); N = np.stack([-T[:, 1], T[:, 0]], 1); r, c = np.meshgrid(np.arange(nr), np.arange(nc), indexing='ij'); r, c = r.ravel(), c.ravel(); yy = y0 + (c + .5 + np.where(r % 2, .25, -.25)) * tw; yy = np.clip(yy, y0 + tw * .3, y1 - tw * .3); n = len(r)
    lost = np.zeros(n, bool)
    if st.lose: q = vnoise(np.stack([P[r, 0] * .5, yy * .5, P[r, 1] * .1], 1), 1., seed, 2); lost = (q > .46 - st.lose * 1.0) | (g.random(n) < st.lose * .28)
    sl = g.normal(size=n) * st.slip; tilt = g.normal(size=n) * .010 * st.bjit; yaw = g.normal(size=n) * .012 * st.bjit; big = g.random(n) < st.pick(0, .035, 0); yaw[big] += g.normal(size=big.sum()) * .3; sl[big] += .05
    w, l = tw * .485, ex * .5; lift = th * 1.15; b = th * .35                     # tile: x = along y axis, y = down the slope, z = normal
    if st.k == 'S': k = 5; a = np.linspace(-1, 1, k); bot = np.stack([a * w, l + (1 - np.abs(a) ** 2.4) * ex * .16 - ex * .10], 1)
    else: bot = np.array([[-w, l], [0, l + .007], [w, l]])
    k = len(bot); top = np.stack([bot[:, 0], np.full(k, -l * 1.7)], 1); zt = 0.0; V = np.concatenate([np.c_[top, np.full(k, zt)], np.c_[bot[:, 0] * .97, bot[:, 1] - b, np.full(k, lift + .0)], np.c_[bot, np.full(k, lift - b)], np.c_[bot, np.full(k, lift - th)]]); F = [[a * k + i, (a + 1) * k + i, (a + 1) * k + i + 1, a * k + i + 1] for a in range(3) for i in range(k - 1)] + [[a * k + e_, (a + 1) * k + e_, (a + 1) * k + e_, a * k + e_] for a in () for e_ in ()]
    sd = [[0, 3 * k, 2 * k, k], [k - 1, 2 * k - 1, 3 * k - 1, 4 * k - 1]]; F = F + sd; unit = Part(V, F, m=mid(m)); unit = unit.cp(uv=np.where(np.arange(len(F))[:, None, None] >= 0, V[np.array(F)][..., [0, 1]] + V[np.array(F)][..., [2, 2]] * [0, 1], 0)); a = np.arange(n)[~lost]
    R = np.zeros((n, 3, 3)); R[:, 1, 0] = 1; R[:, 0, 1] = T[r, 0]; R[:, 2, 1] = T[r, 1]; R[:, 0, 2] = N[r, 0]; R[:, 2, 2] = N[r, 1]; sg = np.sign(np.linalg.det(R[0])); R[:, 1, 0] *= sg; R = R @ rots('z', np.degrees(yaw)) @ rots('x', np.degrees(tilt)); t = np.stack([P[r, 0] + T[r, 0] * sl, yy, P[r, 1] + T[r, 1] * sl], 1); streak = 1 + .10 * vnoise(np.stack([yy * 1.3, r * .12, r * 0], 1), 1., seed + 3, 2); col = st.tints(n, .20, .05) * streak[:, None] * np.asarray(tint)
    dk = g.random(n) < .08; col[dk] *= .62; o = [arr(unit, R[a], t[a], None, col[a], g.random((n, 2))[a] * 3)]
    q = o[0].v[np.where(o[0].f < 0, o[0].f[:, [2]], o[0].f)]
    if len(q) and np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])[:, 2].sum() < 0: o[0] = o[0].flip()   # outside of the tiles faces up on both slopes
    if under:
        q = cv - np.array([0, .03])
        if st.k != 'H': G = np.stack([np.stack([q[:, 0], np.full(len(q), yv), q[:, 1]], 1) for yv in (y0 + .01, y1 - .01)], 1); u = grid(G, 'teakdark'); o += [u, u.mv(0, 0, -.02).flip()]
        else:                                                                  # open battens and rafters show through the holes
            for i in np.arange(0, nr, 2): o.append(box(.035, y1 - y0 - .02, .025, 0, 'teak').tint((.7, .7, .7)).T(M4(frame((-T[i, 1], 0, T[i, 0]), (0, 1, 0)) @ rotm('z', 0), (P[i, 0], (y0 + y1) / 2, P[i, 1] - .02))) if False else beam((P[i, 0], y0 + .01, P[i, 1] - .02), (P[i, 0], y1 - .01, P[i, 1] - .02), .04, .025, 0, 'teak').tint((.7, .7, .7)))
            for yv in np.arange(y0 + .15, y1, .62): Q = np.c_[q[:, 0], np.full(len(q), yv), q[:, 1] - .07][::4]; o.append(sweep(Q, rect(.07, .10, .004), 'teak').tint((.65, .62, .6)))
    return join(o)
def leaf(L=.2, w=.09, d=.03, m='gilt', bend=.25, base=.55, seg=9):
    """one flat flame leaf standing on z=0, tip up, in the x-z plane"""
    t = np.linspace(0, 1, seg if not LOD[0] else 4); hw = w * np.interp(t, [0, .25, .6, 1], [base, 1, .62, .02]) / 2; cx = bend * L * t ** 2; return prism(np.r_[np.c_[cx + hw, t * L], np.c_[cx - hw, t * L][::-1]], d, d * .3, m)
def horn(path, r, m='gilt', flat=.55, n=10, up=(1, 0, 0)):
    """tapered flat horn: path (k,3), radii"""
    q = catmull(path, (6, 3, 2)[LOD[0]]); n = (n, 6, 4)[LOD[0]]; rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); s = circ(1, n); return sweep(q, s, m, up=up, scale=np.stack([rr, rr * flat], 1))
def chofa(st, H=1.1, m='gilt'):
    """tall finial of the ridge; it leans out over the gable towards -y"""
    k = H * st.orn; P = np.array([(0, .16, -.10), (0, -.02, .05), (0, -.16, .22), (0, -.15, .42), (0, -.02, .60), (0, .02, .78), (0, -.05, 1.0)]) * k; o = [horn(P, np.array([.11, .115, .10, .068, .046, .026, .006]) * k, m, .5)]; o.append(horn(np.array([(0, -.14, .26), (0, -.27, .31), (0, -.33, .25)]) * k, np.array([.05, .03, .006]) * k, m, .5))
    for a, L in ((.30, .20), (.42, .17), (.54, .13)): o.append(horn(np.array([(0, -.10, a), (0, .03, a + .04), (0, .07, a + L)]) * k, np.array([.036, .028, .004]) * k, m, .45))
    return join(o)
def hanghong(st, H=.75, m='gilt'):
    """lower end of a bargeboard: a naga-like flame that runs to +x and turns up, two smaller tongues hugging its back"""
    k = H * st.orn; o = [horn(np.array([(-.30, 0, .16), (-.06, 0, .01), (.16, 0, -.03), (.31, 0, .06), (.345, 0, .24), (.30, 0, .40), (.38, 0, .62)]) * k, np.array([.085, .115, .125, .115, .085, .05, .004]) * k, m, .42, up=(0, 1, 0))]
    for a, b, c, r in (((.20, .06), (.245, .25), (.20, .42), .062), ((.06, .05), (.115, .19), (.07, .33), .052)): o.append(horn(np.array([(a[0], 0, a[1]), (b[0], 0, b[1]), (c[0], 0, c[1])]) * k, np.array([r, r * .95, .004]) * k, m, .36, up=(0, 1, 0)))
    o.append(horn(np.array([(.34, 0, .06), (.45, 0, .05), (.52, 0, .12), (.485, 0, .18)]) * k, np.array([.05, .038, .022, .005]) * k, m, .42, up=(0, 1, 0))); o.append(lathe([(.030, 0), (.026, .012), (.001, .02)], 10, m, cap=False).sc(k * 1.3).rot('x', 90).mv(.27 * k, -.05 * k, .17 * k)); return join(o)
def barge(st, cv, y, m='gilt', w=.30, fin=True, seed=0, leaves=True, m2='mosaic'):
    """bargeboard with flame leaves along the slope cv at the gable plane y (front looks to -y), +x side"""
    w = w * (1 + .25 * (st.orn - 1)); P = np.c_[cv[:, 0], np.full(len(cv), y), cv[:, 1]]; g = np.random.default_rng(abs(int(seed))); o = [sweep(P + [0, 0, -.02], rect(.085, w, .012 * st.bev), m, up=(0, 0, 1))]
    if m2: o.append(sweep(P + [0, -.046, -.03], rect(.02, w * .42, .004), m2, up=(0, 0, 1)))
    L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]
    if leaves:
        sp = .135 * (1 if st.k != 'S' else 1.75); n = max(1, int((L[-1] - .45) / sp)); s = (np.arange(n) + .8) * sp; pts = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); T = nz(np.stack([np.interp(s + .1, L, cv[:, k]) - np.interp(s - .1, L, cv[:, k]) for k in (0, 1)], 1)); lf = leaf(.165 * (1 if st.k != 'S' else 1.75), .150 * (1 if st.k != 'S' else 1.75), .035, m, -.55, .95, 6); k = g.random(n) > st.pick(0, .24, 0)
        ang = np.degrees(np.arctan2(T[:, 1], T[:, 0])); o.append(arr(lf, rots('y', -ang * 1.0), np.c_[pts[:, 0], np.full(n, y), pts[:, 1] + w * .42])[...] if False else arr(lf, rots('y', -ang)[k], np.c_[pts[:, 0] - T[:, 1] * w * .46, np.full(n, y), pts[:, 1] + T[:, 0] * w * .46][k]))
    if fin and g.random() > st.pick(0, .2, 0): o.append(hanghong(st, .78, m).mv(cv[-1, 0] - .02, y, cv[-1, 1] + .02))
    return join(o)
def mirror(p): return p.sc(-1, 1, 1)
class RoofSpec:
    """W half width at the eaves, H ridge height, E eave height, secs [(y0, y1, step)], split where the upper roof ends"""
    def __init__(s, W, H, E, secs, split=.50, gap=.32, dz=.85, dw=.42, tint=(1, 1, 1), gild='gilt', wood='teakdark', panel='kanok', tile='rooftile', mos='mosaic', fin=1.0): s.__dict__.update(locals()); del s.__dict__['s']; s.xi = W * split - .22
def slopes(st, R, k):
    W, H, E = R.W - k * R.dw, R.H - k * R.dz, R.E - k * R.dz * .30; xa = W * R.split; za = E + (H - E) * (1 - R.split) ** 1.12; b = st.curve * .42; up, lo = curve((0.0, H), (xa, za), b), curve((xa - .30, za - R.gap), (W, E), b * .8); t = np.linspace(0, 1, len(up)); up[:, 1] += st.flick * .55 * t ** 7; lo[:, 1] += st.flick * t ** 6; return [up, lo]
def roof(st, R, seed=0):
    """stepped Lanna roof: every section has a steep upper slope and a low skirt; sections step down to both ends"""
    o = []; sz = tuple(np.array(st.tile) * max(1., (R.H / 8.5)) ** .85)
    for i, (y0, y1, k) in enumerate(R.secs):
        S = slopes(st, R, k)
        for j, cv in enumerate(S):
            a = tiles(st, cv, y0, y1, seed + i * 10 + j, R.tile, R.tint, sz); b = tiles(st, cv, -y1, -y0, seed + i * 10 + j + 5, R.tile, R.tint, sz).rot('z', 180); o += [a, b]
            for sx in (1, -1): x, z = cv[-1]; o.append(beam((sx * (x - .05), y0 + .02, z - .11), (sx * (x - .05), y1 - .02, z - .11), .05, .15, .008, R.wood))      # eave board
            if j == 0:
                for sx in (1, -1): x, z = cv[-1]; o.append(beam((sx * (x - .18), y0 + .05, z - R.gap * .75), (sx * (x - .18), y1 - .05, z - R.gap * .75), .06, R.gap * 1.1, .008, 'lacquer' if R.panel == 'kanok' else R.wood))
        h = S[0][0, 1]; L_ = y1 - y0; nr = max(2, round(L_ / st.pick(.42, .42, .62))) if st.lod < 2 else 2; Y = np.linspace(y0 - .02, y1 + .02, nr + 1); rise = lambda y: .20 * (1 if st.k != 'S' else 1.7) * np.abs((y - (y0 + y1) / 2) / (L_ / 2)) ** 5; sec = np.array([[-.13, -.14], [.13, -.14], [.115, .05], [.085, .085], [-.085, .085], [-.115, .05]]) * (1 if st.k != 'S' else 1.45); rm = 'limewash' if R.panel != 'silver' else 'silver'; rt = st.pick((.86, .82, .74), (.7, .7, .66), (1, .97, .92))
        for a, b in zip(Y[:-1], Y[1:]): o.append(sweep(np.array([(0, a + .004, h + .05 + rise(a)), (0, b - .004, h + .05 + rise(b))]), sec, rm).tint(np.array(rt) * st.tints(1, .07, .02)[0]))      # plaster ridge, cast piece by piece
        for ye, face, nb in ((y0, 1, i - 1), (y1, -1, i + 1)):                   # exposed gable ends
            if 0 <= nb < len(R.secs) and R.secs[nb][2] < k: continue
            for cv in S:
                e = barge(st, cv, 0, R.gild, seed=seed + i, m2=R.mos); e = e + mirror(e); o.append((e if face > 0 else e.rot('z', 180)).mv(0, ye - .04 * face, 0))
            c = chofa(st, 1.25 * R.fin, R.gild); o.append((c if face > 0 else c.rot('z', 180)).mv(0, ye - .05 * face, h + .05 + .18 * (1 if st.k != 'S' else 1.7)))
            first = not (0 <= nb < len(R.secs)); y = ye + face * (.42 if first else .22); o.append(gable(st, R, S, y, face, first))
    return sagging(st, join(o), R)
def sagging(st, p, R):
    """old timber: every section of the roof hangs between its gables, more at the ridge than at the eaves"""
    if st.sag <= 0: return p
    y, z = p.v[:, 1], p.v[:, 2]; d = np.zeros(len(y))
    for i, (y0, y1, k) in enumerate(R.secs): t = np.clip((y - y0) / (y1 - y0), 0, 1); d += np.where((y >= y0) & (y <= y1), 4 * t * (1 - t), 0) * st.sag * min(1.5, (y1 - y0) / 6) * (1 + .3 * math.sin(i * 2.3))
    w = .30 + .70 * np.clip((z - R.E) / (R.H - R.E), 0, 1); v = p.v.copy(); v[:, 2] -= d * w; v[:, 0] += d * w * .25 * np.sin(y * .9); return p.cp(v=v)
def gable(st, R, S, y, face, rich):
    """filled gable. Inner steps are plain boards. The front one has a coffered field over the nave and a framed wing over each aisle"""
    up, lo = S; zb = lo[-1, 1] + .35; hw = lambda z: np.interp(-z, -np.r_[up[:, 1], lo[:, 1]], np.r_[up[:, 0], lo[:, 0]]); o = []
    def clean(q): k = np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 2e-3; return q[k]
    top = up[0, 1] - .12
    if not rich:
        z = np.linspace(top, zb, 30); x = hw(z + .035); o.append(prism(clean(np.r_[np.c_[x, z], np.c_[-x, z][::-1]]), .06, .005, R.wood))
    else:
        xi = R.xi; zm = max(up[-1, 1] - .25, zb + .5); z = np.linspace(top, zm, 26); x = np.minimum(hw(z + .035), max(xi + .16, up[-1, 0] - .12)); o.append(prism(clean(np.r_[np.c_[x, z], np.c_[-x, z][::-1]]), .06, .005, R.panel)); wd = x[-1]
        zs = [zm]; bay = max(.62, (top - zm) / 4.2)
        while zs[-1] + bay < top - .45: zs.append(zs[-1] + bay)
        for n, z in enumerate(zs):
            w = min(hw(z + .1) - .14, wd)
            if w < .2: continue
            bw = .24 if n == 0 else .17; o += [box(2 * w, .18, bw, .02 * st.bev, R.gild).mv(0, -.06, z), box(2 * w - .06, .22, .06, .012, 'lacquer' if R.panel == 'kanok' else R.wood).mv(0, -.06, z - bw / 2 - .03)]; z2 = zs[n + 1] if n + 1 < len(zs) else top - .2; nb = max(1, int(round(2 * hw(z2) / (bay * 1.25)))); nb += nb % 2 == 0; xs = np.linspace(-1, 1, nb + 1) * max(min(hw(z2) - .12, wd - .08), .2)
            for x in xs: o.append(box(.12, .15, z2 - z, .015 * st.bev, R.gild).mv(x, -.05, (z + z2) / 2))
            for a, b in zip(xs[:-1], xs[1:]):                                  # every bay: stepped frame and a rosette
                c, m_, W2, H2 = (a + b) / 2, (z + z2) / 2, b - a - .14, z2 - z - .18
                if min(W2, H2) < .16 or n + 1 >= len(zs): continue
                for q, t in ((1., .05), (.74, .09)): P = np.array([(-1, -.6), (-.6, -.6), (-.6, -1), (.6, -1), (.6, -.6), (1, -.6), (1, .6), (.6, .6), (.6, 1), (-.6, 1), (-.6, .6), (-1, .6)]) * [W2 / 2 * q, H2 / 2 * q] + [c, m_]; o.append(sweep(np.c_[P[:, 0], np.full(12, -.035 - t * .3), P[:, 1]], rect(.035, .05, .008), R.gild, up=(0, -1, 0), closed=True))
                r = min(W2, H2) * .27; o.append(lathe([(r * .34, 0), (r * .30, .03), (r * .12, .06), (.002, .065)], 14, R.gild, cap=False).rot('x', 90).mv(c, -.04, m_)); o += [leaf(r, r * .72, .035, R.gild, 0, .4).mv(0, 0, r * .22).rot('y', a_).mv(c, -.05, m_) for a_ in range(0, 360, 45)]
        x0 = xi + .10; X = np.linspace(x0, lo[-1, 0] - .55, 12); Z = np.interp(X, np.r_[up[:, 0], lo[lo[:, 0] > up[-1, 0]][:, 0]], np.r_[up[:, 1], lo[lo[:, 0] > up[-1, 0]][:, 1]]) - .16; Z = np.minimum(Z, np.interp(X, lo[:, 0], lo[:, 1]) - .10); wz = max(zb, 0)
        for s in (1, -1):
            P = clean(np.r_[np.c_[X, np.maximum(Z, wz + .02)], [[X[-1], wz], [X[0], wz]]]) * [s, 1]; o += [prism(P, .06, .005, R.panel), sweep(np.c_[P[:, 0], np.full(len(P), -.05), P[:, 1]], rect(.09, .10, .015 * st.bev), R.gild, up=(0, -1, 0), closed=True)]; xm = X[0] + (X[-1] - X[0]) * .52; o.append(box(.10, .12, max(.05, np.interp(xm, X, Z) - wz), .012, R.gild).mv(s * xm, -.05, (np.interp(xm, X, Z) + wz) / 2))
    p = join(o); return (p if face > 0 else p.rot('z', 180)).mv(0, y, 0)
def pelmet(st, w, h, m='kanok', edge='gilt', d=.07, cusps=2):
    """khong khiu: hanging arch between two columns. x -w/2..w/2, top at z=0"""
    t = np.linspace(-1, 1, 41); a = np.abs(t); z = -h * (.34 + .66 * a ** 2.2) + h * .10 * np.abs(np.sin(a * np.pi * (cusps + .5))) * (a > .08); z = np.where(a < .07, -h * .56, z); low = np.c_[t * w / 2, z]; poly = np.r_[low, [[w / 2, 0], [-w / 2, 0]]]; o = [prism(poly, d, .01, m), sweep(np.c_[low[:, 0], np.zeros(41), low[:, 1]], rect(d + .05, .06 * st.orn, .012), edge, up=(0, 0, 1)), box(w, d + .06, .09, .015, edge).mv(0, 0, -.03)]
    n = int(w / .16); xs = (np.arange(n) + .5) / n * w - w / 2; zz = np.interp(xs, low[:, 0], low[:, 1]); o.append(arr(leaf(.15 * st.orn, .11, .03, edge, 0).sc(1, 1, -1), None, np.c_[xs, np.zeros(n), zz + .01])); return join(o)
def bracket(st, h=1.1, d=.75, m='kanok', edge='gilt', drop=0.):
    """carved eave bracket (khan thuai) in the y-z plane reaching to -y; hangs from z=0, its outer end lies `drop` lower"""
    t = np.linspace(0, 1, 14); q = np.c_[d * (1 - t) ** 1.3 * (1 + .10 * np.sin(t * 15)), -drop * (1 - t) ** 1.3 - h * t]; poly = np.r_[[[0, 0]], q]; return prism(poly, .07, .015, m).rot('z', -90) + sweep(np.c_[np.zeros(14), -q[:, 0], q[:, 1]], rect(.10, .05, .01), edge, up=(1, 0, 0))
# ------------------------------------------------------------------ naga
def scales(n, k, L, r, sz=.10):
    """relief of overlapping scales on a tube: n rings, k around, length L; each scale rises to a rounded lip"""
    u = np.linspace(0, L, n)[:, None] / sz; a = np.arange(k)[None] / k * max(6, round(2 * np.pi * r / sz)); d = np.zeros((n, k))
    for q in (0, 1): v = (u + q * .5) % 1; w = np.abs((a + q * .5) % 1 - .5) * 2; d = np.maximum(d, np.where(v < 1 - .55 * w ** 2.2, .25 + .75 * v, 0))
    return d
def nagahead(st, m='stone', vox=.012, crest=1., teeth='limewash', mouth='lacquer', tint=(1, 1, 1), crestm=None):
    """Lanna naga head about 1.2 m tall with the crest, looking to -y, open jaws; the neck joint lies below the origin"""
    g1 = 1.15 if st.k == 'S' else 1.
    # one long skull that runs into the upper jaw and curls up at the tip, a lower jaw that hangs open, brows, cheeks and neck
    L = [(D.ell((0, .02, .02), (.135, .17, .125)), .05), (D.chain([(0, -.08, .035), (0, -.24, .015), (0, -.40, .035), (0, -.50, .10)], [.118, .098, .078, .055], ((0, 0, 1), 1.55)), .05), (D.chain([(0, -.48, .09), (0, -.555, .17), (0, -.53, .26), (0, -.47, .285)], [.052, .042, .026, .008]), .03), (D.chain([(0, .05, -.09), (0, -.12, -.185), (0, -.30, -.225), (0, -.42, -.20)], [.105, .085, .066, .042], ((0, 0, 1), 1.6)), .04), (D.chain([(0, -.41, -.20), (0, -.475, -.17), (0, -.485, -.115)], [.034, .024, .008]), .025), (D.chain([(0, .07, -.02), (0, .16, -.20), (0, .17, -.42)], [.145, .16, .165]), .07)]
    X = [(D.chain([(.055, -.20, .115), (.105, -.13, .150), (.135, -.02, .150), (.150, .07, .20)], [.018, .034, .030, .008]), .018), (D.ell((.10, -.115, .085), (.038, .045, .038)), .014), (D.ell((.036, -.485, .135), (.024, .03, .022)), .012), (D.chain([(.10, -.02, -.02), (.115, -.16, -.035), (.088, -.34, -.012), (.052, -.47, .055)], [.020, .017, .014, .010]), .012), (D.chain([(.095, .0, -.12), (.082, -.16, -.165), (.062, -.32, -.185), (.03, -.42, -.165)], [.020, .015, .012, .008]), .012), (D.ell((.115, .02, -.05), (.045, .075, .07)), .03)]
    f = D.U(L, .04); h = D.U(X, .015); cut = D.chain([(0, -.02, -.075), (0, -.20, -.085), (0, -.46, -.055)], [.045, .062, .055], ((1, 0, 0), .8))
    def g(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .015); return -D.smin(-d, cut(p), .015)
    o = [D.mesh(g, (-.24, -.60, -.44), (.24, .36, .31), vox, m, .25)]
    if LOD[0] < 2:
        w = [cone_(.013 * g1, .062 * g1).rot('x', 180).mv(s * x, y, z) for s in (-1, 1) for x, y, z in ((.086, -.12, -.030), (.080, -.19, -.028), (.072, -.255, -.022), (.063, -.32, -.012), (.052, -.38, .0))] + [cone_(.017 * g1, .115 * g1).rot('x', 176).mv(s * .044, -.445, .02) for s in (-1, 1)] + [cone_(.012 * g1, .055 * g1).mv(s * x, y, z) for s in (-1, 1) for x, y, z in ((.070, -.17, -.165), (.062, -.235, -.182), (.054, -.30, -.190))] + [cone_(.015 * g1, .10 * g1).rot('x', 6).mv(s * .034, -.40, -.185) for s in (-1, 1)]
        o.append(join(w).mat(teeth)); T = catmull([(0, -.05, -.13), (0, -.22, -.155), (0, -.40, -.13), (0, -.52, -.155), (0, -.60, -.10)], 4); o.append(sweep(T, circ(1, 8), mouth, up=(0, 0, 1), scale=np.c_[np.interp(np.linspace(0, 1, len(T)), [0, .6, 1], [.045, .036, .010]), np.full(len(T), .014)]))
        for s in (-1, 1): o += [D_eye(st).rot('z', s * 62).mv(s * .118, -.135, .088)]
    o[0] = o[0].tint(tint); k = crest * st.orn; mm = crestm or m; ct = (1, 1, 1) if crestm else tint; fl = lambda pts, r, flat=.42: horn(np.array(pts), np.array(r), mm, flat, 10).tint(ct)
    # flame crest on the centre line: each tongue is an S curve, the front one is the tallest
    for y0, h_, r0 in ((-.10, .80, .088), (-.015, .60, .080), (.065, .44, .070), (.13, .30, .058)): o.append(fl([(0, y0, .08), (0, y0 - .02, .08 + h_ * .28 * k), (0, y0 + .075, .08 + h_ * .55 * k), (0, y0 + .035, .08 + h_ * .80 * k), (0, y0 + .095, .08 + h_ * 1.05 * k)], [r0 * .9, r0 * 1.1, r0 * .85, r0 * .48, .004]))
    for s in (-1, 1):                                                          # ears and beard flames, swept back
        for a, b, c, r0 in (((.12, .03, .07), (.19, .13, .16), (.20, .30, .34), .050), ((.125, .06, .0), (.20, .19, .02), (.225, .37, .12), .048), ((.11, .07, -.09), (.18, .20, -.11), (.20, .36, -.05), .044), ((.075, -.10, -.21), (.09, .0, -.29), (.10, .10, -.40), .036)):
            q = [(s * a[0], a[1], a[2]), (s * b[0], b[1], b[2]), (s * c[0], c[1], c[2])]; o.append(horn(np.array(q), np.array([r0, r0 * .95, .004]), mm, .45, 8, up=(.3, -1, 0)).tint(ct))
    return join(o)
def cone_(r, h): return lathe([(r, 0), (r * .72, h * .45), (r * .30, h * .85), (.0008, h)], 9, 'limewash', cap=False)
def D_eye(st): return lathe([(.036, 0), (.033, .013), (.021, .023), (.0008, .028)], 14, 'limewash', cap=False).rot('x', 90) + lathe([(.017, .0), (.014, .006), (.0008, .009)], 10, 'steel', cap=False).tint((.12, .10, .10)).rot('x', 90).mv(0, -.0235, 0)
def naga(st, path, r=.17, m='stone', head=1., crest=True, taper=None, scale=.10, fan=1, vox=.012, tint=(1, 1, 1), belly=None, crestm=None):
    """body along path (from the tail end to the neck); the head sits on the last point and looks along -y.
    The body swells from the tail to the chest; the belly side carries broad plates instead of scales"""
    P = resample(catmull(path, 8), max(12, int(np.linalg.norm(np.diff(np.array(path, float), axis=0), axis=1).sum() / ((.022 if st.k != 'S' else .032) * max(1, scale / .13) * (1, 5, 12)[st.lod])))); n = len(P); k = (28, 12, 8)[st.lod]; L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; T = nz(np.gradient(P, axis=0)); X = nz(np.cross(T, np.broadcast_to((.001, .3, 1.), T.shape))); X = np.where(np.abs(X[:, :1]) < .2, [[1., 0, 0]], X); X = X * np.sign(X[:, :1]); Y = np.cross(X, T); rr = r * np.interp(np.linspace(0, 1, n), [0, .15, .55, .84, .93, 1], taper or [.40, .72, .95, 1.30, 1.18, .98]); a = 2 * np.pi * np.arange(k) / k; b = scales(n, k, L[-1], r, scale * 1.25); back = -np.cross(X, T); sgn = np.sign((back * Y).sum(1)).mean(); w = sstep(.45, .72, -np.sin(a) * sgn)[None]; pl = ((L[:, None] / (scale * .95)) % 1) ** .6; b = b * (1 - w) + pl * w * .8
    R = rr[:, None] * (1 + b * .17); Q = P[:, None] + X[:, None] * (np.cos(a)[None] * R)[..., None] + Y[:, None] * (np.sin(a)[None] * R)[..., None]; g = grid(Q, m, np.stack(np.meshgrid(L, np.arange(k + 1) / k * 2 * np.pi * r, indexing='ij'), -1)[:, :], wv=True); c = np.array(tint, float) * (.62 + .38 * b[..., None]); c = c * (1 - w[..., None]) + np.array(tint if belly is None else belly, float) * (.70 + .30 * b[..., None]) * w[..., None]; g = g.cp(c=c.reshape(-1, 3)); o = [orient(g), ngon(Q[0], m, False).tint(tint)]; cm_ = crestm or m; ct = (1, 1, 1) if crestm else tint
    if crest:
        sp = .15 * (1 if st.k != 'S' else 1.6) * max(1, r / .2); s = np.arange(.2, L[-1] - .12, sp); I = np.clip(np.searchsorted(L, s), 1, n - 2)
        for i in I: up = -np.cross(X[i], T[i]); q = rr[i] / r; o.append(leaf(.19 * st.orn * q * max(1, r / .2), .17 * st.orn * q * max(1, r / .2), .05, cm_, -.5, .9, 6).rot('z', 90).tint(ct).T(M4(np.stack([np.cross(T[i], up), T[i], up], 1), P[i] + up * rr[i] * .92)))
    hd = nagahead(st, m, vox * (1, 2.2, 3.5)[st.lod], tint=tint, crestm=cm_ if crestm else None); h0 = P[-1]
    if fan == 1: o.append(hd.mv(0, -.17, .42).sc(head).mv(h0))
    else:
        o.append(prism(np.c_[np.r_[np.sin(np.linspace(0, np.pi, 25)) * .62, -np.sin(np.linspace(0, np.pi, 25)[::-1][1:-1]) * .62] * head, np.r_[-.35 + 1.75 * np.linspace(0, 1, 25), (-.35 + 1.75 * np.linspace(0, 1, 25))[::-1][1:-1]] * head], .16, .05, m).mv(h0 + [0, .03, .1]))
        for i in range(fan): t = i - (fan - 1) / 2; q = t / max(1, (fan - 1) / 2); sc = head * (.78 - .20 * abs(q)); o.append(hd.mv(0, -.17, .42).sc(sc).rot('y', q * 38).mv(h0 + np.array([q * .42 * head, -.10 * (1 - abs(q)) - .05, .34 * head * (1 - q * q) - .02])))
        lf = leaf(.34 * head, .22 * head, .07, m, 0); A = np.linspace(-1, 1, 9); o += [lf.rot('y', a_ * 75).mv(h0 + np.array([math.sin(a_ * 1.5) * .60 * head, .04, (.62 + .85 * math.cos(a_ * 1.45)) * head])) for a_ in A]
    return join(o)
# ------------------------------------------------------------------ stupas
def bell(r, h, z=0., n=9):
    """profile of a Lanna bell: flared lip, waist, shoulder"""
    t = np.linspace(0, 1, n); q = np.array([1.0, .93, .87, .83, .80, .77, .72, .60, .42]); return [(r * a, z + h * b) for a, b in zip(np.interp(t, np.linspace(0, 1, 9), q), t)]
def rings(r0, r1, h, z, n):
    """spire rings, shrinking upwards"""
    o = []
    for i in range(n): a, b = r0 + (r1 - r0) * i / n, r0 + (r1 - r0) * (i + 1) / n; z0, dz = z + h * i / n, h / n; o += [(b * .93, z0), (a, z0 + dz * .22), (a, z0 + dz * .62), (b * .93, z0 + dz * .92)]
    return o
def chattra(st, r=.5, n=5, m='gilt'):
    """tiered metal parasol for the tip of a spire; base at z=0"""
    o = [cyl(r * .06, r * .03, r * (n * .62 + 1.6), 10, 0, m)]; z = r * .25
    for i in range(n):
        q = r * (1 - i / n * .82); k = 24; a = np.arange(k) * 2 * np.pi / k; pr = np.array([(q * .10, .20 * q), (q * .55, .16 * q), (q * .92, .03 * q), (q, 0), (q * .985, -.16 * q)]); P = np.stack([np.stack([np.cos(a) * x, np.sin(a) * x, np.full(k, z + y)], 1) for x, y in pr], 1); g = grid(P, m, wu=True); o += [g, g.mv(0, 0, -.004).flip()]; lf = leaf(q * .24, q * .20, .012, m, 0).sc(1, 1, -1); b = np.arange(12) * 30; o.append(arr(lf, rots('z', b), np.c_[np.sin(np.radians(b)) * q, -np.cos(np.radians(b)) * q, np.full(12, z - .14 * q)])); z += r * .62 * (1 - i / n * .45)
    o.append(lathe([(r * .10, z), (r * .13, z + r * .10), (r * .05, z + r * .22), (r * .07, z + r * .30), (.002, z + r * .75)], 12, m, cap=False)); return join(o)
def parasol(st, h=3.6, r=.75, m='gilt', tiers=1):
    """standing ceremonial parasol of pierced metal (as round the Doi Suthep chedi)"""
    top_ = h + (tiers - 1) * .42; o = [lathe([(.16, 0), (.16, .05), (.07, .12), (.05, .2)], 14, m), cyl(.035, .024, top_ + .12, 12, 0, m)]; k = 36
    for i in range(tiers):
        q = r * (1 - .28 * i); q = max(q, r * .22); z = h - .18 + i * .42; a = np.arange(k) * 2 * np.pi / k; pr = np.array([(.03, .34 * q), (q * .30, .30 * q), (q * .65, .18 * q), (q * .95, .02 * q), (q, -.02), (q, -.26 * q)]); P = np.stack([np.stack([np.cos(a) * x * (1 + .012 * np.cos(a * 12)), np.sin(a) * x * (1 + .012 * np.cos(a * 12)), np.full(k, z + y)], 1) for x, y in pr], 1); g = grid(P, m, wu=True); o += [g, g.mv(0, 0, -.006).flip()]; b = np.arange(18) * 20; o.append(arr(leaf(q * .16, q * .16, .015, m, 0).sc(1, 1, -1), rots('z', b), np.c_[np.sin(np.radians(b)) * q, -np.cos(np.radians(b)) * q, np.full(18, z - .25 * q)])); o += [lathe([(q + .012, z - .03), (q + .02, z), (q + .012, z + .03)], 36, m, cap=False)]
    q = r * (1 - .28 * (tiers - 1)); z = top_ - .18 + .34 * q; o.append(lathe([(.03, z - .02), (.06, z + .03), (.025, z + .09), (.045, z + .13), (.002, z + .42)], 12, m)); return join(o)
# ------------------------------------------------------------------ bases, columns, walls
def base(st, sx, sy, h, m='limewash', lip=.35, r=.03):
    """moulded lotus plinth, rectangular, standing on z=0"""
    pr = np.array([(lip, 0), (lip, .10), (lip * .90, .115), (lip * .90, .19), (lip * .78, .205), (lip * .52, .29), (lip * .20, .355), (lip * .20, .40), (0, .415), (0, .47), (lip * .12, .485), (lip * .12, .535), (0, .55), (0, .61), (lip * .20, .625), (lip * .20, .665), (lip * .45, .74), (lip * .62, .82), (lip * .62, .86), (lip * .55, .875), (lip * .55, 1)]) if st.k != 'S' else np.array([(lip, 0), (lip, .14), (lip * .82, .20), (lip * .25, .40), (0, .46), (0, .60), (lip * .30, .66), (lip * .68, .84), (lip * .68, 1)]); pr[:, 1] *= h; pr = fillet(pr, r * st.bev, 2); b = .03 * st.bev; P = []
    for e, z in pr: x, y = sx / 2 + e, sy / 2 + e; P.append(np.array([[x, -y + b, z], [x, y - b, z], [x - b, y, z], [-x + b, y, z], [-x, y - b, z], [-x, -y + b, z], [-x + b, -y, z], [x - b, -y, z]]))
    P = np.array(P); q = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()]; per = np.r_[0, np.linalg.norm(np.diff(np.r_[P[0], P[0][:1]], axis=0), axis=1).cumsum()]; uv = np.stack(np.meshgrid(per, q, indexing='ij'), -1); g = grid(P.transpose(1, 0, 2), m, uv, wu=True); return g + ngon(P[-1], m)
def column(st, h, r=.24, m='lacquer', cap='gilt', n=28, foot='limewash'):
    """round column with lotus capital, base at z=0"""
    n = st.n(n if st.k != 'S' else 20, 9); o = [loft([(r * 1.5, 0), (r * 1.5, .10), (r * 1.25, .16), (r * 1.25, .24), (r * 1.05, .30)], 'circle', n=n, m=foot, r=.02), loft([(r * 1.02, .28), (r, h * .5), (r * .9, h - r * 1.9)], 'circle', n=n, m=m, r=0, cap=False).uvswap(), loft([(r * .98, h - r * 2.1), (r * 1.02, h - r * 2.0), (r * .92, h - r * 1.9), (r * 1.1, h - r * 1.3), (r * 1.5, h - r * .5), (r * 1.55, h - r * .3), (r * 1.55, h)], 'circle', n=n, m=cap, r=.012)]; k = 14
    a = np.arange(k) * 360 / k; lf = leaf(r * 1.5, r * .55, .025, cap, 0).rot('x', 14).mv(0, -r * 1.0, h - r * 1.95); return join(o + [arr(lf, rots('z', a), np.zeros((k, 3)))])
def pillar(st, w, h, m='limewash', cap='gilt'): return loft([(w * .75, 0), (w * .75, .14), (w * .62, .22), (w * .62, .30), (w * .5, .36), (w * .48, h - .42), (w * .56, h - .36), (w * .56, h - .28), (w * .72, h - .10), (w * .72, h)], 'square', b=.02 * st.bev, m=m, r=.012 * st.bev)
def planks(st, w, h, m='teak', bw=.22, d=.035, vert=True, seed=0):
    """boarded wall, x -w/2..w/2, z 0..h, front at y=0"""
    n = max(1, round((w if vert else h) / (bw * (1 if st.k != 'S' else 1.6)))); b = (w if vert else h) / n; g = np.random.default_rng(abs(int(seed))); o = []
    for i in range(n):
        if g.random() < st.pick(0, .05, 0): continue
        a = (i + .5) * b; L = (h if vert else w) - g.random() * st.pick(0, .06, 0); q = box(b - .006, d, L, .005 * st.bev, m, grain=2) if vert else box(L, d, b - .006, .005 * st.bev, m, grain=0); q = q.uvm(1, o=tuple(g.random(2) * 4)).tint(st.tints(1, .16, .03)[0]); q = q.rot('y', g.normal() * st.pick(0, .35, 0)); o.append(q.mv(a - w / 2, d / 2 - g.random() * .004, h / 2) if vert else q.mv(0, d / 2 - g.random() * .004, a))
    o.append(box(w - .02, .01, h - .02, 0, m).tint((.35, .33, .32)).mv(0, d + .006, h / 2)); return join(o)
def panels(st, w, h, m='teakdark', pw=.62, ph=.95, seed=0, t=.09):
    """framed teak panel wall (fa pakon): stiles, rails and sunk boards; x -w/2..w/2, front at y=0"""
    nx, nz_ = max(1, round(w / pw)), max(1, round(h / ph)); g = np.random.default_rng(abs(int(seed))); X = np.linspace(-w / 2, w / 2, nx + 1); Z = np.linspace(0, h, nz_ + 1); f = .075 * (1 if st.k != 'S' else 1.35); o = [box(w, .02, h, 0, m).tint((.55, .52, .5)).mv(0, t, h / 2)]
    for i in range(nx):
        for j in range(nz_):
            if g.random() < st.pick(0, .05, 0): continue
            q = box(X[1] - X[0] - f * .8, .03, Z[1] - Z[0] - f * .8, .010 * st.bev, m, grain=2).uvm(1, o=tuple(g.random(2) * 4)).tint(st.tints(1, .15, .03)[0]); q = q.rot('y', g.normal() * st.pick(0, .6, 0)); o.append(q.mv((X[i] + X[i + 1]) / 2, t * .62, (Z[j] + Z[j + 1]) / 2))
            if st.k != 'S': o.append(box(X[1] - X[0] - f * 2.6, .02, Z[1] - Z[0] - f * 2.6, .008, m, grain=2).tint(st.tints(1, .12, .03)[0]).mv((X[i] + X[i + 1]) / 2, t * .42, (Z[j] + Z[j + 1]) / 2))
    o += [box(f, t, h, .010 * st.bev, m, grain=2).tint(st.tints(1, .12, .03)[0]).mv(x, t / 2, h / 2) for x in X] + [box(w, t * .92, f, .010 * st.bev, m, grain=0).tint(st.tints(1, .12, .03)[0]).mv(0, t / 2, z) for z in Z]; return join(o)
def window(st, w=1.0, h=1.5, frame_='gilt', fill='teakdark', bars=5, m='kanok', arch=True, room=9.):
    """framed opening with turned bars; stands at z=0, front at y=0"""
    o = [box(w, .05, h, .0, 'teakdark').tint((.10, .09, .09)).mv(0, .08, h / 2)]
    for s in (-1, 1): o.append(box(.13, .16, h + .1, .02 * st.bev, frame_).mv(s * (w / 2 + .05), 0, h / 2))
    o += [box(w + .50, .22, .13, .025 * st.bev, frame_).mv(0, -.03, -.05), box(w + .36, .20, .12, .02 * st.bev, frame_).mv(0, -.02, h + .06)]
    for x in (np.arange(bars) + 1) / (bars + 1) * w - w / 2: o.append(loft([(.024, 0), (.024, h * .30), (.038, h * .34), (.022, h * .38), (.034, h * .5), (.022, h * .62), (.038, h * .66), (.024, h * .70), (.024, h)], 'circle', n=10, m=fill, r=.006).mv(x, .02, 0))
    if arch and h * 1.11 + .12 + h * .52 * (1 + .40 * st.orn) < room: o.append(crownarch(st, w + .3, h * .52, m, frame_).mv(0, -.01, h + .11))
    return join(o)
def crownarch(st, w, h, m='kanok', edge='gilt'):
    """sum: pointed flame pediment above a door or window, base at z=0"""
    t = np.linspace(0, 1, 16); hw = w / 2 * (1 - t) ** .62 * (1 + .10 * np.sin(t * 9)); poly = np.r_[np.c_[hw, t * h], np.c_[-hw, t * h][::-1][1:]]; o = [prism(poly, .08, .015, m)]; P = np.c_[hw, np.zeros(16), t * h]
    for s in (1, -1):
        Q = P * [s, 1, 1]; o.append(sweep(Q, rect(.13, .06, .012), edge, up=(0, 1, .01))); T = nz(np.gradient(Q, axis=0))
        for i in range(1, 15): a = math.degrees(math.atan2(T[i, 2] * s, T[i, 0] * s)); o.append(leaf(h * .20 * st.orn, h * .13, .04, edge, .3 * s).rot('y', s * (90 - abs(math.degrees(math.atan2(T[i, 2], abs(T[i, 0]) + 1e-6)))) * .8).mv(*Q[i]))
    o.append(leaf(h * .42 * st.orn, h * .16, .05, edge, 0).mv(0, 0, h * .96)); return join(o)
def door(st, w=1.7, h=3.0, leafm='lacquer', frame_='gilt', m='kanok', open_=0.):
    o = [box(w + .02, .04, h, 0, 'teakdark').tint((.08, .07, .07)).mv(0, .16, h / 2)]
    for s in (-1, 1):
        l = box(w / 2 - .01, .06, h - .02, .008, leafm).mv(s * w / 4, 0, h / 2)
        for a, b in ((.05, .30), (.34, .62), (.66, .95)): l = l + box(w / 2 - .22, .03, (b - a) * h - .06, .012, frame_).mv(s * w / 4, -.035, (a + b) / 2 * h) + box(w / 2 - .30, .03, (b - a) * h - .14, .01, m if m != 'kanok' else 'lacquer').mv(s * w / 4, -.045, (a + b) / 2 * h)
        if open_: l = l.mv(-s * w / 2, 0, 0).rot('z', s * open_).mv(s * w / 2, 0, 0)
        o += [l, pillar(st, .24, h + .15, frame_).mv(s * (w / 2 + .13), -.05, 0)]
    o += [box(w + .75, .32, .16, .03 * st.bev, frame_).mv(0, -.04, h + .16), crownarch(st, w + .55, h * .46, m, frame_).mv(0, -.06, h + .24)]; return join(o)
def stairs(st, w, h, run, m='limewash', n=None):
    """steps rising towards +y, foot at y=0, z=0"""
    n = n or max(2, round(h / .165)); g = np.random.default_rng(3); return join([box(w, run / n * (n - i) + .02, h / n, .015 * st.bev, m).mv(0, run / n * i + run / n * (n - i) / 2, h / n * (i + .5)).rot('z', g.normal() * st.pick(0, .15, 0)) for i in range(n)])
