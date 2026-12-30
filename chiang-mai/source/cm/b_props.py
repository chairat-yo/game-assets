"""festival, temple and craft props after photographs (normal and horror). The stylish set keeps its own designs in s_fest.py"""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D, a_props as A_
from .assets import asset
from .a_props import (A3, RG, sin, cos, pi, bx, rest, agree, gnorm, wire, rd, pipe, rod, ringt, turn, ball, spl, rr, plate, slab, blade, tuft, fin, bamboo, lash, T_, flame, soft, pillow)
G_ = 'Festival and craft'
# ------------------------------------------------------------------ helpers
def sw(p, uvk=None, tint=None, **d):
    """other materials for the faces of a finished part; uvk: {new material: uv factor}, tint: {new material: colour}"""
    m = p.m.copy(); uv = p.uv.copy(); o = p
    for a, b in d.items(): k = p.m == mid(a); m[k] = mid(b); uv[k] *= (uvk or {}).get(b, 1.)
    o = p.cp(m=m, uv=uv)
    if tint:
        c = o.c.copy()
        for a, t in tint.items(): v = np.unique(o.f[o.m == mid(a)]); c[v[v >= 0]] *= hexc(t) if isinstance(t, str) else np.asarray(t, float)
        o = o.cp(c=c)
    return o
def hc(st, n, h=None):
    """painted colour: hex as seen in sun; horror greys and darkens it"""
    c = hexc(n) if isinstance(n, str) else A3(n, float); return c if st.k != 'H' else (hexc(h) if h else (c * .45 + .55 * c.mean()) * .62)
def fl_uv(cell, X, Y): return np.stack([(cell % 4 + .5 + X * .49) / 4, 1 - (cell // 4 + .5 - Y * .49) / 4], -1)
def bloom(st, P, N, r, cell=0, tint=None, seed=0, dome=.35, n=10, jit=.2, droop=0., up=None, fresh=False):
    """flower heads from the sheet 'propflower' on points P, looking along N. dome: height in radii, droop: rim hangs back"""
    P = A3(P, float).reshape(-1, 3); 
    if not len(P): return Part()
    N = np.broadcast_to(A3(N, float), P.shape); g = RG(seed + 177); n = max(6, st.n(n, 6)); a = 2 * pi * np.arange(n) / n; R = A3((.03, .62, 1.)) if st.lod == 0 and np.max(r) < .0135 else A3((.03, .5, .82, 1.)) if st.lod == 0 else A3((.03, .7, 1.)) if st.lod == 1 else A3((.03, 1.)); Q = np.stack([np.stack([cos(a) * q, sin(a) * q, np.full(n, dome * (1 - q ** 2) - droop * q ** 4)], 1) for q in R], 1); uv = fl_uv(cell, Q[..., 0], Q[..., 1]); uv = np.concatenate([uv, uv[:1]]); d = grid(Q, 'propflower', uv, wu=True); d = d if normals(d)[:, 2].sum() > 0 else d.flip()
    M = np.stack([frame(nz(q) + g.normal(size=3) * jit, up if up is not None else (0, 0, 1)) @ rotm('z', g.random() * 360 if up is None else g.normal() * 9) for q in N]); t = np.ones(3) if tint is None else hexc(tint) if isinstance(tint, str) else A3(tint, float); t = np.broadcast_to(t, P.shape) * (1 + (g.random((len(P), 1)) - .5) * .26) * (1 + (g.random((len(P), 3)) - .5) * .06)
    if st.k == 'H' and not fresh: t = t * .85
    s = np.broadcast_to(r, (len(P),)) * (1 + (g.random(len(P)) - .5) * .28); return arr(d, M, P, np.stack([s] * 3, 1), t)
def ringp(n, r, z, a0=0., a1=360.): a = np.radians(a0 + (a1 - a0) * np.arange(n) / n); return np.stack([cos(a) * r, sin(a) * r, np.full(n, float(z))], 1)
def folded(st, L=.05, w=.022, d=.30, back=True):
    """one pointed fold of banana leaf (klip), standing on the origin, front to -y: two flaps, the right one over the left"""
    R = A3([0, .34, .70, 1.]) if not st.lod and L > .028 else A3([0, .55, 1.]); W = np.interp(R, [0, .34, .7, 1], [1, .84, .47, .03]); o = []; u = lambda P, s: np.stack([(P[..., 2] * .80 + s * P[..., 0] * .60), (P[..., 0] * .80 - s * P[..., 2] * .60)], -1)
    for s, x in ((-1, (-.5, -.22, .06)), (1, (-.10, .22, .5))):
        P = np.stack([np.stack([A3(x) * w * q, -d * w * q * (1 - (2 * A3(x)) ** 2) - (.0007 if s > 0 else 0) * (q > .1), np.full(3, L * t)], 1) for t, q in zip(R, W)]); o.append(agree(grid(P, 'tongleaf', u(P, s)), np.broadcast_to((0, -1., .1), P.shape)))
    if back and not st.lod: P = np.stack([np.stack([A3((-.5, .5)) * w * q, A3((0., 0.)), np.full(2, L * t)], 1) for t, q in zip(R, W)]); o.append(agree(grid(P, 'tongleaf', u(P, 1)), np.broadcast_to((0, 1., 0), P.shape)))
    return join(o)
def foldrow(st, R, z, n, L, w, lean=0., tilt=0., c=(1, 1, 1), seed=0, jit=.06, d=.30, a0=0., skip=.0, r2=1., back=False):
    """ring of n folds: lean = slanted along the ring, tilt = outwards (degrees)"""
    g = RG(seed + 11); n = max(5, n // (1, 2, 4)[st.lod]); w = w * (1, 1.7, 3.)[st.lod]; p = folded(st, L, w, d, back); a = 360 / n * np.arange(n) + a0; e = st.pick(1., 3.2, 1.); M = rots('z', a) @ rots('x', tilt + g.normal(size=n) * 1.6 * e) @ rots('y', lean + g.normal(size=n) * 2. * e); t = np.radians(a - 90); T = np.stack([cos(t) * R, sin(t) * R * r2, np.full(n, float(z))], 1); k = np.ones(n, bool) if st.k != 'H' else g.random(n) > skip + .10; v = 1 + (g.random((n, 1)) - .5) * .34; cc = A3(c) * v * (1 + (g.random((n, 3)) - .5) * .10)
    if st.k == 'H': cc = cc * A3([1.05, 1., .9])
    return arr(p, M[k], T[k], np.stack([1 + g.normal(size=n) * jit] * 3, 1)[k], cc[k])
def petals(st, P, N, L=.012, w=.008, c='#f0f0f0', seed=0, cup=.35, jit=.5):
    """loose petals lying on points P"""
    P = A3(P, float).reshape(-1, 3); g = RG(seed + 31); s = A3((0, .45, 1.)); h = A3((.35, 1., .45)); Q = np.stack([np.stack([(s - .5) * L, k * h * w / 2, cup * w * (k * k * h + (2 * s - 1) ** 2 * .6)], 1) for k in (-1, 0, 1)], 1); p = grid(Q, 'cottoncloth'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); n = len(P); M = np.stack([frame(nz(q) + g.normal(size=3) * jit) @ rotm('z', g.random() * 360) for q in np.broadcast_to(A3(N, float), P.shape)]); return arr(p, M, P, None, hc(st, c) * (1 + (g.random((n, 1)) - .5) * .30))
def collar(st, R, z, n, L=.034, w=.020, c='#8a1470', tilt=20., seed=0, a0=0., cup=.30):
    """ring of soft petals, each folded a little along the middle and curled at the tip, lying outwards over one another"""
    g = RG(seed + 61); nu, nv = (7, 5) if not st.lod else (3, 3); n = n // (1, 2, 3)[st.lod]; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); h = np.interp(u, [0, .15, .45, .75, .93, 1], [.22, .50, .95, 1., .62, .10]); P = np.stack([v * h * w / 2, -u * L * (1 - .10 * v * v), cup * w * (np.abs(v) ** 1.6) * h + .30 * L * sin(u * 2.2) ** 2 * .6 - .16 * L * u ** 3], -1); p = grid(P, 'cottoncloth'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); k = .72 + .42 * np.clip(-p.v[:, 1] / L, 0, 1); p = p.tint(np.repeat(k[:, None], 3, 1)); a = 360 / n * np.arange(n) + a0 + g.normal(size=n) * 3.; t = np.radians(a - 90); return arr(p, rots('z', a) @ rots('x', tilt + g.normal(size=n) * 7) @ rots('y', g.normal(size=n) * 11), np.stack([cos(t) * R, sin(t) * R, z + .003 * g.random(n)], 1), np.stack([g.uniform(.82, 1.15, n)] * 3, 1), hc(st, c) * g.uniform(.78, 1.18, (n, 1)))
def lily(st, r=.045, seed=0, c='#f2efe4'):
    """white lily seen from the side and above: six long pointed petals that curl back, green throat, stamens with brown tips; opens upwards from the origin"""
    nu, nv = (9, 5) if not st.lod else (4, 3); o = []; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij')
    for i in range(6): f = .92 if i % 2 else 1.; h = np.interp(u, [0, .2, .55, .85, 1], [.16, .55, 1., .5, .03]) * (.32 if i % 2 else .40); x = r * f * (.10 + 1.02 * u ** 1.15); z = r * (.95 * sin(np.clip(u * 1.25, 0, 1.6)) - .62 * np.clip(u - .55, 0, 1) ** 1.5 * 2.2 + .10 * v * v * h); P = np.stack([x, v * h * r, z], -1); q = twoside(P, 'cottoncloth'); y = np.hypot(q.v[:, 0], q.v[:, 1]) / r; g_ = np.clip(1 - y / .38, 0, 1)[:, None]; o.append(q.tint(hc(st, c) * (1 - g_) + hc(st, '#a9b86a') * g_).rot('z', 60 * i + 7))
    if not st.lod: o += [wire([(0, 0, .1 * r), (cos(a) * r * .16, sin(a) * r * .16, r * .7), (cos(a) * r * .30, sin(a) * r * .30, r * 1.02)], .0006, 4, 'banstem').tint((1.1, 1.2, .8)) + ball(st, .0021, 'crust', 6, .6).sc(1.7, 1, 1).rot('z', math.degrees(a) + 90).mv(cos(a) * r * .31, sin(a) * r * .31, r * 1.03).tint((.75, .42, .25)) for a in np.arange(6) * 1.047 + .5]
    return join(o)
def twoside(P, m, t=.0008):
    N = gnorm(P); a = grid(P + N * t / 2, m); s = (normals(a) * N.reshape(-1, 3)[:len(a.v)]).sum() > 0; b = grid(P - N * t / 2, m); return (a if s else a.flip()) + (b.flip() if s else b)
def joss(st, L=.17, r=.0015, lit=True, n=3, c='#b08a4c', k=.33):
    """joss stick on the origin: thin red foot, thicker paste, grey ash at the tip"""
    o = [wire([(0, 0, 0), (0, 0, L * k)], r * .6, 4 if st.lod else 5, 'plastic').tint(hc(st, '#8e2a22')), wire([(0, 0, L * k), (0, 0, L * .93)], r, 4 if st.lod else 7, 'plastic').tint(hc(st, c))]
    if not st.lod: o += [wire([(0, 0, L * .93), (0, 0, L)], [r * .9, r * .75], 5, 'plastic').tint((.42, .41, .40))] + ([ball(st, r * 1.05, 'glowred', 6).mv(0, 0, L * .935)] if lit and st.k == 'N' else [])
    return join(o)
def wax(st, r=.006, h=.12, c='#d9a62e', lit=True, seed=0, twist=False, bend=0.):
    """candle with a melted top, run-down drops and a black wick; never two alike"""
    g = RG(seed + 5); n = max(6, st.n(9)); k = 3 if st.lod else 7
    if twist: n = max(12, st.n(24, 9)); k = 10 if st.lod else 44; t = np.linspace(0, 1, k + 1); a = 2 * pi * np.arange(n) / n; R = r * (1 - .30 * t)[:, None] * (1 + .15 * cos(3 * (a[None] - t[:, None] * h / r * .42))); P = np.stack([cos(a) * R, sin(a) * R, np.broadcast_to((t * h)[:, None], R.shape)], -1).transpose(1, 0, 2); b = grid(P, 'plastic', wu=True); b = agree(b, P - [0, 0, h / 2] * A3([1, 1, 1]) * [0, 0, 1] - [0, 0, 0]) if False else b; b = b if (normals(b) * (b.v * [1, 1, 0])).sum() > 0 else b.flip(); b = b + cyl(r * .7, r * .5, .003, 9, 0, 'plastic').mv(0, 0, h - .001)
    else: b = lathe([(r * 1.02, 0), (r, h * .3), (r * .98, h - r * .9), (r * 1.10, h - r * .5), (r * .92, h), (r * .5, h - r * .35), (.0006, h - r * .45)][(0 if not st.lod else 0):], n, 'plastic', 0, False)
    o = [b.tint(hc(st, c, '#7a6c48'))]
    if not st.lod and not twist:
        for a in g.random(int(g.integers(1, 4))) * 6.28: e = h * g.uniform(.25, .8); o.append(wire([(cos(a) * r, sin(a) * r, h - r * .6), (cos(a) * r * 1.06, sin(a) * r * 1.06, h - e * .5), (cos(a) * r * 1.05, sin(a) * r * 1.05, h - e)], [r * .22, r * .26, r * .36], 5, 'plastic').tint(hc(st, c, '#7a6c48') * 1.06))
    o.append(wire([(0, 0, h - r * .5), (0, 0, h + r * .5), (r * .3, 0, h + r * 1.1)], max(.0006, r * .11), 4, 'rubber'))
    if lit and st.k == 'N': o.append(flame(st, r * .62, r * 4.6).mv(r * .1, 0, h + r * .6))
    p = join(o); return p if not bend else p.map(lambda v: v + np.c_[bend * (v[:, 2] / h) ** 2 * h, 0 * v[:, 0], -.3 * abs(bend) * (v[:, 2] / h) ** 3 * h])
# ------------------------------------------------------------------ krathongs
@asset('Krathong_A', G_, 'กระทงใบตอง')
def krathonga(st):
    """photo: three tiers, each side a tight herringbone of narrow dark folds, marigold petals on the shoulders, white crown-flower string along the edges, yellow and purple orchids with globe amaranths, lily and roses on top, joss sticks"""
    H = st.k == 'H'; o = []; dk = (.60, .66, .50); g = RG(41); T = ((.118, .004, .034), (.082, .038, .032), (.048, .070, .030))
    for q, (R, z, h) in enumerate(T):
        o.append(cyl(R * .965, R * .94, h, st.n(30, 10), .002, 'banstem').mv(0, 0, z - .003)); n = int(R * 1180)
        for j in range(3): o.append(foldrow(st, R - .001 + .0012 * (2 - j) - .003 * (j == 2), z - .004 + j * h * .30, n, h * .78, .0088, (-34, 34, -30)[j], (5, 3, -4)[j], A3(dk) * (.9 + .13 * j), 50 + 7 * q + j, .05, .35, j * 180 / n, back=j == 2))
        r2 = T[q + 1][0] if q < 2 else .0; nn = int(520 * R) // (1, 2, 5)[st.lod] * 3; a = g.random(nn) * 6.28; b = np.sqrt(g.uniform((r2 + .002) ** 2, (R - .010) ** 2, nn)); o.append(petals(st, np.c_[cos(a) * b, sin(a) * b, z + h - .002 + .004 * g.random(nn)], (0, 0, 1), .011, .0075, '#ee8208', 60 + q)); nb = int(R * 330) // (1, 1, 2)[st.lod]; mg = lambda P_, sd, rr=.0118: bloom(st, P_, P_ * [3.5, 3.5, 0] + [0, 0, 1.], rr, 0, (1.10, .52, .045), sd, 1.0, 10, .35) + bloom(st, P_ - [0, 0, .001], (0, 0, 1), rr * 1.12, 7, (1.0, .40, .03), sd + 1, .25, 8, .2); o.append(mg(ringp(nb, (R - .009 + r2) / 2 + .002, z + h + .005), 63 + q)); o.append(mg(ringp(int(nb * .7), r2 + .010, z + h + .006, 9), 66 + q, .0105) if q < 2 else mg(ringp(9, .030, z + h + .005, 9), 66 + q, .0105))
        ng = int(R * 6.28 / .0052) // (1, 2, 4)[st.lod]; P = ringp(ng, R - .003, z + h * .97); P[:, 2] += .0022 * sin(np.arange(ng) * 2 * pi / ng * 9 * 1.); o.append(arr(ball(st, .0034, 'plastic', 6, .85, 3), None, P[:: 1 if not H else 2], None, np.tile(hc(st, '#e6e1d2'), (len(P[:: 1 if not H else 2]), 1)) * (1 + (g.random((len(P[:: 1 if not H else 2]), 1)) - .5) * .12)))
        m = (13, 9, 6)[q] - (4 if H else 0); P = ringp(m, R + .004, z + h * .62, q * 17); o.append(bloom(st, P, P * [1, 1, 0] + [0, 0, .06], .0165, 4, None if q != 1 else (1.0, .98, .42), 70 + q, .16, 9, .25)); 
        if q != 1: P = ringp(m, R - .008, z + h + .008, q * 17 + 180 / m); o.append(bloom(st, P, P * [1, 1, 0] + [0, 0, .10], .0155, 5, '#d8cf62', 75 + q, .16, 9, .3))
        P = ringp(m, R + .0015, z + h + .010, q * 17 + 90 / m); o.append(bloom(st, P, P * [1, 1, 0] + [0, 0, .06], .0062, 10, None, 80 + q, .8, 8, .3))
    z = .102; o += [bloom(st, [(.027, -.014, z + .010), (-.028, -.010, z + .010), (.010, .026, z + .010), (-.020, .022, z + .010)], [(.7, -.5, 1), (-.7, -.4, 1), (.3, .7, 1), (-.5, .6, 1)], .022, 3, (.98, .44, .56), 90, .62, 12, .12), lily(st, .047 * (1 if not H else .8)).rot('x', 20).mv(.002, -.012, z + .010), lily(st, .036).rot('x', -26).rot('y', 24).mv(.012, .016, z + .008), bloom(st, ringp(5, .030, z + .004, 20), [(cos(q * 1.2566 + .35), sin(q * 1.2566 + .35), .5) for q in range(5)], .026, 12, None, 92, .1, 8, .2)]
    for i, (x, y) in enumerate(((.020, .030), (.026, .026), (.016, .035))): o.append(joss(st, .135, .0011, not H).rot('x', -3 - 2 * i).rot('y', 2 * i + (38 if H and i == 1 else 0)).mv(x, y, z))
    o.append(wax(st, .0036, .100 if not H else .04, '#dca21c', True, 3).rot('y', -5).mv(-.022, .026, z)); return fin(st, join(o), 75, .003, (5, 7), 8, .5, dust=.1)
@asset('Krathong_B', G_, 'กระทงดอกกล้วยไม้')
def krathongb(st):
    """photo: round bowl set with rows of small folds and purple orchids by turns, loose petals inside the rim, small upper cup of dark folds with rolled white petals, red twisted candle, three thick joss sticks"""
    H = st.k == 'H'; g = RG(43); o = []; hh = .078; prof = spl([-.2, 0, .25, .5, .75, 1.], [.060, .078, .104, .113, .104, .088]); R = lambda t: float(prof(t)); lv = A3([0, .15, .3, .5, .7, .85, 1.]); o.append(lathe([(.001, .0)] + [(R(t) - .005, t * hh) for t in lv] + [(R(1) - .012, hh - .001), (.02, hh - .012), (.001, hh - .012)], st.n(30, 10), 'banstem', 0, False))
    for j, t in enumerate((-.02, .10, .22, .34, .46, .58, .70, .82, .92)):
        r = R(max(t, 0)); sl = math.degrees(math.atan2(R(t + .06) - R(t - .06), .12 * hh)); n = int(r * 420); o.append(foldrow(st, r - .003, t * hh, n, .0165, .0125, (j % 2 * 2 - 1) * 14, sl + 10, (A3([.92, .92, .50]) if j % 2 else A3([.62, .70, .48])) * (1.05 if j % 3 else .92), 100 + j, .08, .4, j * 180 / n, back=j == 8))
    for j, t in enumerate((.16, .42, .67, .90)):
        n = (13, 15, 15, 13)[j]; r = R(t) + .0045; P = ringp(n, r, t * hh + .003, j % 2 * 180 / n)
        if H: P = P[g.random(n) > .3]
        o += [bloom(st, P, P * [1, 1, 0] + [0, 0, .035 + .05 * (t - .4)], .0170, 4, (1.05, .72, 1.05), 110 + j, .10, 9, .12, up=(0, 0, 1)), arr(ball(st, .0042, 'plastic', 7, 1.1, 5), None, P * [1.035, 1.035, 1] - [0, 0, .007], None, np.tile(hc(st, '#4a1448'), (len(P), 1)))]
    o += [collar(st, .066, hh + .001, 30, .036, .021, '#7c0f66', 8, 120, 0), collar(st, .055, hh + .004, 26, .036, .021, '#8a1674', -4, 121, 6), collar(st, .046, hh + .008, 22, .032, .020, '#961d80', -20, 122, 3)]
    z = hh - .010; o.append(cyl(.036, .040, .040, st.n(20, 8), .002, 'banstem').mv(0, 0, z))
    for j in range(5): o.append(foldrow(st, .0385 + .0022 * j, z + .002 + .0075 * j, 30 + 2 * j, .017, .0115, (j % 2 * 2 - 1) * 26, 14 + 3 * j, A3([.58, .64, .48]) * (.9 + .04 * j), 130 + j, .06, .35, j * 6, back=j == 4))
    for j, (r, n) in enumerate(((.035, 26), (.0285, 22), (.022, 17), (.0155, 12))):          # white petals rolled into small horns
        n = n // (1, 1, 2)[st.lod]; c = A3([(-.5, 0, 0), (-.30, -.34, 0), (0, -.46, 0), (.30, -.34, 0), (.5, 0, 0)]); Q = np.stack([c * .0085 * q + [0, 0, h] for q, h in ((.35, 0), (.9, .009), (1.15, .0135))], 0); hp = grid(Q, 'cottoncloth'); P = ringp(n, r, z + .037 + .004 * j, j * 9); t = np.degrees(np.arctan2(P[:, 1], P[:, 0])) + 90; o.append(arr(hp, rots('z', t) @ rots('x', np.full(n, 52. - 12 * j)), P, None, np.tile(hc(st, '#ece4d2'), (n, 1)) * (1 + (g.random((n, 1)) - .5) * .12)))
    o.append(wax(st, .0085, .115 if not H else .06, (.52, .022, .014), True, 1, True).rot('y', 3).mv(0, 0, z + .036))
    for i in range(3): o.append(joss(st, .175, .0027, not H, c='#b48a3c', k=.12).rot('y', -5 + 1.5 * i + (30 if H and i == 2 else 0)).rot('x', 2 * i - 2).mv(-.052 + .003 * i, .010 * (i - 1) + .004, hh - .012))
    return fin(st, join(o), 76, .003, (5, 7), 8, .5, dust=.1)
# ------------------------------------------------------------------ Bo Sang umbrellas
UBASE = ('#a8322a', '#b02c22', '#5f9150', '#45458a')
def saumb(st, R=.55, op=1., cell=0, hl=.78, seed=0, nr=36, handle='#1d1815', fringe=0.):
    """sa-paper umbrella, top at z=0, handle down. Photos: about 36 fine bamboo ribs that press through the oiled paper, slightly scalloped edge with a string hem, black lacquered cap, below a net of coloured thread between ribs and struts"""
    H = st.k == 'H'; n = nr // (1, 2, 3)[st.lod]; ph = np.radians(12 + 64 * op); pl = .26 * (1 - op) + .006; az = np.linspace(0, 2 * pi, 2 * n + 1); T = A3([.028, .20, .42, .64, .84, 1.]) if not st.lod else A3([.03, .5, 1.]); bul = .055; rad = lambda t: R * t * sin(ph); zz = lambda t: -R * cos(ph) * (t * (1 - bul * 2) + t * t * bul * 2) - R * .015 * t * t; od = np.arange(2 * n + 1) % 2
    f = lambda t: 1 - (pl * t ** .5 + .012 * (t > .95)) * od; P = np.stack([np.stack([rad(t) * f(t) * cos(az), rad(t) * f(t) * sin(az), zz(t) - (.006 * R * t if op > .8 else 0) * od], 1) for t in T], 1); cu = A3([cell % 2 * .5 + .25, .75 - cell // 2 * .5]); tt = np.broadcast_to(T, P.shape[:2]); uv = np.stack([cu[0] + .243 * tt * cos(az)[:, None], cu[1] + .243 * tt * sin(az)[:, None]], -1); o = []; g = RG(seed); base = hc(st, UBASE[cell]); Pi = P * [.996, .996, 1] - [0, 0, .0016]; torn = {3, 4, 5, 17} if H and not st.lod else set()
    for i in range(0, n, 1 if torn else n):
        if i in torn: continue
        S = np.s_[2 * i:2 * i + (3 if torn else 2 * n + 1)]; a = grid(P[S], 'umbart', uv[S]); a = a if normals(a)[:, 2].sum() > 0 else a.flip(); b = grid(Pi[S], 'paper', uv[S] * 2); b = b if normals(b)[:, 2].sum() < 0 else b.flip(); o += [a, b.tint(base * 1.05)]
    E = P[::1, -1][:-1]; o.append(wire(E, .0014, 3, 'cottoncloth', closed=True).tint(hc(st, '#1c1a1e'))); s0 = zz(.5) * .5 - R * (.60 - .30 * op); mr = .50; J = []
    for i in range(n):
        a = az[2 * i]; q = A3([cos(a), sin(a), 0]); L = A3([q * rad(t) * .992 + [0, 0, zz(t) - .0045] for t in ((.045, .25, .5, .75, .985) if not st.lod else (.05, .99))]); d = A3([-sin(a), cos(a), 0.])
        o.append(sweep(L, rect(.0042, .0050, .0008), 'bamboo', up=(0, 0, 1), cap=False).tint((.92, .86, .74)) if not st.lod else wire(L, .0022, 3, 'bamboo', cap=False)); m_ = q * rad(mr) + [0, 0, zz(mr) - .007]; J.append(m_)
        if st.lod < 2: o.append(wire([q * .015 + [0, 0, s0], (q * .015 + [0, 0, s0]) * .5 + m_ * .5 + d * .0, m_] if not st.lod else [q * .015 + [0, 0, s0], m_], .0019, 4 if not st.lod else 3, 'bamboo', cap=False).tint((1., .92, .78)))
    J = A3(J)
    if fringe and st.lod < 2:                                                   # crocheted white edge and fringe
        m_ = int(6.28 * R / .0075) // (1, 3)[st.lod]; b = 2 * pi * np.arange(m_) / m_; g3 = RG(seed + 9); rr = rad(1.) * (1 - pl * .45); o.append(ringt(st, rr, .0042, 'cottoncloth', 72, 5).tint(hc(st, '#e6e0d2')).mv(0, 0, zz(1.) - .003)); f3 = wire([(0, 0, 0), (.0015, 0, -.5), (0, 0, -1.)], [.0011, .0013, .0017], 3, 'cottoncloth', cap=False); f3 = f3.sc(1, 1, 1); o.append(arr(f3, rots('z', np.degrees(b)), np.stack([cos(b) * rr, sin(b) * rr, np.full(m_, zz(1.) - .005)], 1), np.stack([np.full(m_, 1. + 1.2 * st.lod)] * 2 + [fringe * g3.uniform(.82, 1.1, m_)], 1), hc(st, '#e6e0d2') * g3.uniform(.82, 1.06, (m_, 1))))
    if not st.lod and not H:                                                    # coloured threads laced from strut to strut
        c0 = A3([0, 0, s0])
        for k, (t, c, w) in enumerate(((1.0, '#b03a2e', 0), (.93, '#d8a63a', 1), (.86, '#3f7a4a', 0), (.79, '#e4dccb', 1), (.72, '#3a4f8f', 0), (.64, '#b03a2e', 1))): Q = c0 + (J - c0) * t - [0, 0, .001]; Q[1::2] = c0 + (J[1::2] - c0) * (t - (.045 if w else 0)) - [0, 0, .001]; o.append(wire(Q, .0008, 3, 'cottoncloth', closed=True).tint(hexc(c)))
        for t, c in ((.80, '#d8a63a'), (.955, '#b03a2e')): Q = A3([[rad(t) * cos(az[2 * i]), rad(t) * sin(az[2 * i]), zz(t) - .0075] for i in range(n)]); o.append(wire(Q, .0008, 3, 'cottoncloth', closed=True).tint(hexc(c)))
    hub = lambda z, h, r: lathe([(r * .8, 0), (r, h * .15), (r, h * .42), (r * .82, h * .5), (r, h * .58), (r, h * .85), (r * .7, h)], st.n(16, 8), 'raklac', 0, True).tint(hc(st, '#4a3524')).mv(0, 0, z)
    ink = hc(st, handle); o += [hub(-.040, .034, .017), hub(s0 - .016, .032, .018), rod(st, (0, 0, .0), (0, 0, -hl), .0078, 'raklac', 12).tint(ink), lathe([(.034, -.016), (.032, -.004), (.020, .006), (.013, .012), (.0115, .024), (.015, .030), (.0155, .038), (.010, .046), (.0055, .052), (.0008, .054)], st.n(18, 8), 'raklac', 0, False).tint(hc(st, '#191513')), lathe([(.0008, 0), (.0105, .001), (.0125, .008), (.0115, .060), (.0135, .064), (.0100, .070), (.0080, .078)], st.n(14, 8), 'raklac', 0, False).tint(ink).mv(0, 0, -hl - .006)]
    if not st.lod: o += [ringt(st, .0128, .0011, 'oldbrass', 14, 5).mv(0, 0, -hl + .058), wire([(0, -.0078, s0 - .030), (0, -.014, s0 - .034), (0, -.0078, s0 - .050)], .0010, 4, 'steel')]
    return join(o)
def utilt(R, op, hl): ph = np.radians(12 + 64 * op); return math.degrees(math.atan2(hl - R * cos(ph) * 1.02, R * sin(ph)))
@asset('BoSangUmbrella_A', G_, 'ร่มบ่อสร้าง (กาง)')
def bosanga(st): R, hl = .58, .84; return fin(st, saumb(st, R, 1., 0, hl).rot('z', 20).rot('x', utilt(R, 1., hl + .07)), 79, .006, (0, 0), 3, .5, dust=.2)
@asset('BoSangUmbrella_B', G_, 'ร่มบ่อสร้าง (หุบครึ่ง)')
def bosangb(st):
    """half shut to dry, handle in a bamboo socket on a wooden cross (umbrella yard at Bo Sang)"""
    hl = .84; o = [saumb(st, .56, .46, 2, hl).mv(0, 0, hl + .06)]; o += [bx(st, .40, .055, .038, .004, 'agedteak', True, 'x'), bx(st, .055, .40, .038, .004, 'agedteak', True, 'y').mv(0, 0, .0385)]; o += [bamboo(st, (0, 0, .0765), (0, 0, .34), .024, seed=4, m='drybamboo', node=.18), lash(st, (0, 0, .11), (0, 0, 1), .024, .03, 4, 'cottoncloth', hc(st, '#8a7a58'))]; return fin(st, join(o), 80, .004, (4, 9), 3, .5, dust=.4)
@asset('BoSangUmbrella_C', G_, 'ร่มบ่อสร้างแขวน', hang=True)
def bosangc(st):
    """five umbrellas under a bamboo pole, as over the shop fronts of Bo Sang"""
    o = [bamboo(st, (-1.08, 0, -.03), (1.08, 0, -.03), .019, (0, 0, -.012), seed=9, m='drybamboo')] + [wire([(x, 0, -.045), (x, .012, -.02), (x, 0, .0)], .0022, 4, 'cottoncloth').tint((.55, .5, .42)) for x in (-.95, .95)]
    for i, (x, d, R, op, c, a) in enumerate(((-.80, .16, .30, 1., 2, 14), (-.30, .46, .36, 1., 1, -8), (.20, .12, .28, 1., 3, 5), (.62, .52, .36, 1., 0, 10), (.93, .10, .24, .55, 2, -6))):
        if st.k == 'H' and i == 2: continue
        o += [wire([(x, 0, -.045), (x, 0, -.10 - d)], .0013, 4, 'cottoncloth').tint((.8, .76, .68)), saumb(st, R, op, c, R * 1.30, i, 28, fringe=.040 if i in (1, 2, 3) else 0.).rot('x', a * .8).rot('y', a * st.pick(.35, 1.6, .3)).mv(x, 0, -.15 - d)]
    return fin(st, join(o), 81, .004, (0, 3), 3, .5, drop=False, dust=0)
# ------------------------------------------------------------------ Lanna lanterns
def gcell(c, w=1): return (c % 4 / 4, 1 - c // 4 / 4 - .25, w / 4, .25)          # cell of the sheet 'goldpaper': u0, v0 (from below), width, height
def goldq(P, cell, m='goldpaper', w=1):
    """gold paper stuck on the four corners P (left-low, right-low, right-high, left-high), seen from the side they turn round counter-clockwise"""
    u, v, a, b = gcell(cell, w); return Part(A3(P, float), A3([[0, 1, 2, 3]]), A3([[(u, v), (u + a, v), (u + a, v + b), (u, v + b)]], float), np.full(1, mid(m)), np.ones((4, 3)))
def lpanel(P, m, c, hot=1.18, rim=.86, puff=.0):
    """one paper panel (3 or 4 corners, counter-clockwise from outside), brighter in the middle where the lamp stands"""
    P = A3(P, float); n = len(P); N = nz(np.cross(P[1] - P[0], P[2] - P[0])); md = (P + np.roll(P, -1, 0)) / 2; ce = P.mean(0) + N * puff; v = np.concatenate([P, md, [ce]]); f = A3([[i, n + i, 2 * n, n + (i - 1) % n] for i in range(n)]); e = nz(P[1] - P[0]); uv = np.stack([v @ e, v @ np.cross(N, e)], 1); t = np.r_[np.full(n, rim), np.full(n, (rim + hot) / 2), hot][:, None]; return Part(v, f, uv[f], np.full(n, mid(m)), np.asarray(c, float) * t)
def streamer(st, L, w, c, seed=0, fringe=False, end=0, m='cottoncloth', sway=1., gold=True, both_=True):
    """paper tail from the origin down, facing -y. end 0 point, 1 swallow tail; fringe: edges snipped into steps"""
    g = RG(seed + 900); n = (16 if fringe else 8) // (1, 2, 4)[st.lod]; t = np.linspace(0, 1, n + 1); ph = g.random() * 6; b = sway * st.pick(1, 1.8, 1); x0 = b * .05 * L * sin(t * 2.6 + ph) * t; y0 = -b * .05 * L * cos(t * 3.1 + ph * 1.7) * t; tw = b * .5 * sin(t * 2.2 + ph) * t; e = np.full(n + 1, .5)
    if fringe and st.lod < 2: e[1:-1:2] = .33
    if st.k == 'H': e = e * (1 - .35 * np.clip(vnoise(np.c_[t * 9, 0 * t, 0 * t + seed], 1, seed, 2), 0, 1)); L = L * g.uniform(.55, 1.)
    q = A3([-1, -.40, .40, 1.]) if fringe else A3([-1., 0, 1.]); X = np.where(np.abs(q) == 1, e[:, None] * q, np.minimum(e[:, None], .5) * q); Z = -t[:, None] * L + np.zeros_like(X)
    if end == 0: Z[-1] = -L - w * .55 * (1 - np.abs(q)); 
    else: Z[-1] = -L + w * .5 * (1 - np.abs(q)) 
    P = np.stack([x0[:, None] + X * w * cos(tw)[:, None], y0[:, None] + X * w * sin(tw)[:, None], Z], -1); p = grid(P, m); p = agree(p, np.broadcast_to((0, -1., 0), P.shape)).tint(np.asarray(c, float)); o = [p]
    if gold and st.lod < 2:
        for k in (.30, .55, .80):
            i = int(k * n); s = w * .17; ce = A3([x0[i], y0[i] - .0014, -k * L * (n and 1)]); ce[2] = -t[i] * L; ex = A3([cos(tw[i]), sin(tw[i]), 0]); o.append(goldq([ce - ex * s - [0, 0, s * 1.35], ce + ex * s - [0, 0, s * 1.35], ce + ex * s + [0, 0, s * 1.35], ce - ex * s + [0, 0, s * 1.35]], 3 if fringe else 0))
        if not fringe and not st.lod: o += [wire(P[:, j] - [0, .0008, 0], .0012, 3, 'plastic').tint(hc(st, '#c39a3c')) for j in (0, 2)]
    return join(o)
_s2 = 1 + math.sqrt(2)
GLOW = .38                                                                      # by day the lamp adds about a third to the light on the paper
KHC = ('#ef6fa5', '#d3202a', '#f4f1e8', '#f0561a', '#f2c21a', '#7a49b5', '#35a7d6', '#6fbf2a')   # dyed paper of the festival stalls
def satp(c, g=1.):
    """light through dyed paper: a little purer than the paper itself"""
    c = A3(c, float)
    if g == 1.: return c
    m = c.mean(); return np.clip(m + (c - m) * 1.10, .004, None) * g
def deadpaper(c, g):
    """dyed paper after years of rain with no lamp behind it: colour washed out to a grey brown, each panel its own share of dirt"""
    c = A3(c, float); d = g.uniform(.42, .72); return (c * (1 - d) + A3([.150, .128, .098]) * d) * g.uniform(.45, .85)
def khom(st, R=.18, c='#b8242a', tc=None, lit=True, seed=0, tl=2.7, fringe=False, end=0, frame_='#c39434', lost=(), motif=True, spikes=True):
    """faceted khom of Lanna: bamboo frame of a rhombicuboctahedron covered with coloured paper, gold tape on every edge, a gold star on the squares, four paper horns above and four long tails below. Centred, hangs from (0, 0, .98 R + ...)"""
    H = st.k == 'H'; k = R / _s2; s = _s2; o = []; lit = (lit and not H) or lit == 2; pm = 'lumen' if lit else 'paper'; cc = hc(st, c); gl = GLOW if lit and not H else 1.; g = RG(seed); fc = hc(st, frame_, '#4a4030'); V = lambda x, y, z: A3([x, y, z], float) * k; F = []
    for q in range(4):
        r = rotm('z', 90 * q); T = lambda *P: [r @ V(*p) for p in P]
        F += [('sq', T((-1, -s, -1), (1, -s, -1), (1, -s, 1), (-1, -s, 1))), ('sd', T((1, -s, -1), (s, -1, -1), (s, -1, 1), (1, -s, 1))), ('up', T((-1, -s, 1), (1, -s, 1), (1, -1, s), (-1, -1, s))), ('dn', T((-1, -1, -s), (1, -1, -s), (1, -s, -1), (-1, -s, -1))), ('t', T((1, -s, 1), (s, -1, 1), (1, -1, s))), ('t', T((s, -1, -1), (1, -s, -1), (1, -1, -s)))]
    E = {}
    for i, (kd, P) in enumerate(F):
        P = A3(P); n = len(P)
        for a in range(n): key = tuple(sorted((tuple(np.round(P[a], 5)), tuple(np.round(P[(a + 1) % n], 5))))); E[key] = 1
        if i in lost: continue
        ce = P.mean(0); Q = ce + (P - ce) * .985; hot = {'sq': (1.22, .90), 'sd': (1.18, .88), 'up': (.98, .74), 'dn': (1.25, .95), 't': (.95, .80)}[kd]; pc = A3([.060, .0287, .0064]) * np.interp(ce[2] / R, [-1, -.3, .3, 1], [1.7, 1.35, .75, .45]) if H and lit else satp(cc, gl) if not H else deadpaper(cc, g); o.append(lpanel(Q, pm, pc, *hot, puff=.012 * R) if st.lod < 2 else lpanel(Q, pm, pc, 1, 1)); o += [o[-1].flip().sc(.97, .97, .97)] if lost else []
        if motif and st.lod < 2 and kd != 't' and not (H and g.random() < .4 and not lit): N = nz(np.cross(P[1] - P[0], P[2] - P[0])); q = ce + (P - ce) * (.74 if kd in ('sq', 'sd') else .56) + N * (.0145 * R + .0012); o.append(goldq(q, 1 if kd == 'sd' and seed % 2 else 0))
    if st.lod < 2: o += [wire([A3(a), A3(b)], .021 * R, 4 if not st.lod else 3, 'plastic', cap=False).tint(fc * (1 if st.k == 'N' else g.uniform(.7, 1.1))) for a, b in E]
    if spikes:
        for q in range(8 if st.lod < 2 else 4):                                # paper horns: a tall one over each side, a short one over each corner
            if H and q in (1, 5, 6): continue
            big = q % 2 == 0 or st.lod == 2; a = (45 if st.lod < 2 else 90) * q; h, w = ((1.05, .78) if big else (.62, .42)); r0 = 1.0 if big else 1.18; z = np.linspace(0, 1, 4 >> st.lod if st.lod else 4); ww = w * R / 2 * (1 - z ** 1.15) + .004 * R; y = -(r0 * k + .10 * R * sin(z * 2.2) - .22 * R * z ** 2 * (1 if big else -.8)); P = np.stack([np.stack([e * ww, y + (abs(e) - 1) * ww * .55, s * k + z * h * R], 1) for e in (-1, 0, 1)], 1); p = agree(grid(P, 'cottoncloth'), np.broadcast_to((0, -1., .2), P.shape)).tint(cc * .95); 
            if not st.lod: p = p + join([wire(P[:, j], .011 * R, 3, 'plastic', cap=False).tint(fc) for j in (0, 2)])
            o.append(p.rot('z', a))
    tc = tc or [c] * 4
    for q in range(4):
        if H and q == 2: continue
        o.append(streamer(st, tl * R * (1 + .06 * g.normal()), .72 * R, hc(st, tc[q % len(tc)]) * .96, seed * 5 + q, fringe, end, sway=.9).mv(0, -k * 1.0, -s * k + .004).rot('z', 90 * q))
    if not st.lod: ap = A3([0, 0, s * k + 1.25 * R]); o += [wire([V(*p), ap], .0009, 3, 'cottoncloth', cap=False).tint(hc(st, '#b8b09c')) for p in ((1, 1, s), (-1, 1, s), (1, -1, s), (-1, -1, s))]
    if lit and st.lod < 2: o.append(ball(st, .13 * R, 'glow', 8).mv(0, 0, 0))
    return join(o)
def starlamp(st, R=.27, c='#c98a1e', c2='#b8242a', lit=True, seed=0, n=5, lost=()):
    """star lamp: two cushions of folded paper on a bamboo star, gold tape, gold flower in the middle, tails on the lower points"""
    H = st.k == 'H'; lit = (lit and not H) or lit == 2; pm = 'lumen' if lit else 'paper'; gl = GLOW if lit and not H else 1.; a = np.pi / 2 + np.arange(2 * n) * np.pi / n; r = np.where(np.arange(2 * n) % 2 == 0, R, R * .43); O = np.stack([cos(a) * r, 0 * a, sin(a) * r], 1); d = .30 * R; o = []; A, B = hc(st, c), hc(st, c2); fc = hc(st, '#c39434', '#4a4030')
    for s in (-1, 1):
        C = A3([0, s * d, 0]); 
        for i in range(2 * n):
            if (s, i) in lost: continue
            j = (i + 1) % (2 * n); tip, inn = (i, j) if i % 2 == 0 else (j, i); T = [C, O[tip], O[inn]]; N = np.cross(T[1] - T[0], T[2] - T[0]); T = T if N[1] * s > 0 else [T[0], T[2], T[1]]; pc = satp(A if (i // 2 + (i % 2)) % 2 or n % 2 else B, gl); o.append(lpanel(T, pm, pc if not H or lit else deadpaper(pc, RG(seed * 31 + i + 7 * s)), 1.20, .86)); o += [o[-1].flip().sc(.97, .94, .97)] if lost else []
        if st.lod < 2: o += [wire([C, O[i]], .0036 if i % 2 == 0 else .0030, 4 if not st.lod else 3, 'plastic', cap=False).tint(fc) for i in range(2 * n)]; q = .17 * R; o.append(goldq([(-q * -s, s * (d * .80 + .012), -q), (q * -s, s * (d * .80 + .012), -q), (q * -s, s * (d * .80 + .012), q), (-q * -s, s * (d * .80 + .012), q)], 2).mv(0, s * d * .2, 0))
    o.append(wire(O, .0045, 4 if not st.lod else 3, 'plastic', closed=True).tint(fc)) if st.lod < 2 else None
    for k, i in enumerate((4, 6, 2, 8, 0)):
        if i == 0 or (H and i in (2, 6)): continue
        for e in (0, 1): o.append(streamer(st, R * (1.5 if i in (4, 6) else 1.0) * (1 - .14 * e), .16 * R, (A, B, hc(st, '#e8dfcc'))[(k + e) % 3], seed + k * 3 + e, True, k % 2, gold=False, sway=1.6).mv(O[i, 0] * .98, .006 * (2 * e - 1), O[i, 2] + .006))
    if lit and st.lod < 2: o.append(ball(st, .10 * R, 'glow', 8))
    return join(o)
def saimu(st, R=.15, H_=.62, seed=0, cs=('#e4dccb', '#cf5a86', '#d9a43a', '#7ba14a', '#3f78a8', '#b8302e', '#7a4a90')):
    """tung sai mu: tissue paper folded, snipped from both sides and pulled out into a net that widens downwards, colours in bands; top at z=0"""
    H = st.k == 'H'; m = 12 // (1, 1, 2)[st.lod]; L = 15 // (1, 1, 2)[st.lod]; g = RG(seed + 7); o = []; t = np.linspace(0, 1, L + 1); rr_ = R * (.10 + .90 * sin(np.clip(t * 1.12, 0, 1) * pi * .62) ** .9) * (1 - .30 * np.clip(t - .75, 0, 1) * 4 * .5); z = -.03 - H_ * (t * .82 + .18 * t * t); N = [np.stack([cos(a := (np.arange(m) + .5 * (j % 2)) * 2 * pi / m) * rr_[j], sin(a) * rr_[j], np.full(m, z[j])], 1) for j in range(L + 1)]; w = .0075 * R / .15
    for j in range(L):
        c = hc(st, cs[int(j * len(cs) / L * 1.6) % len(cs)]) 
        for i in range(m):
            for e in (0, -1) if j % 2 == 0 else (0, 1):
                if H and g.random() < .22 + .35 * t[j]: continue
                a, b = N[j][i], N[j + 1][(i + e) % m]; q = (a + b) / 2 * A3([1.02, 1.02, 1]) - [0, 0, .20 * (z[j] - z[j + 1])]; P = np.stack([a, q, b]) if not st.lod else np.stack([a, b]); up = A3([0, 0, 1.]) * w; S = np.stack([P + up * .5 * (.55 if True else 1), P - up * .5], 1); o.append(grid(S, 'cottoncloth').tint(c * g.uniform(.86, 1.08)))
        if j % 3 == 0 and not st.lod: o.append(wire(N[j], .0006, 3, 'cottoncloth', closed=True).tint(c))
    for i in range(m):                                                          # snipped ends
        if H and i % 3: continue
        o.append(streamer(st, .15 * R / .15, .020 * R / .15, hc(st, cs[(i + 2) % len(cs)]), seed + i, True, i % 2, gold=False, sway=1.2).mv(*N[-1][i]))
    o += [ringt(st, R * .52, .0022, 'drybamboo', 24, 5).mv(0, 0, z[0] - .004), lathe([(R * .02, 0), (R * .16, -.012), (R * .34, -.022), (R * .54, -.036)], st.n(16, 8), 'cottoncloth', 0, False).tint(hc(st, cs[1])), wire([(0, 0, 0), (0, 0, -.02)], .0015, 4, 'cottoncloth')]; return join(o)
def cordup(st, z0, h): return wire([(0, 0, z0), (.002, 0, z0 + h * .5), (0, 0, z0 + h)], .0014, 4, 'cottoncloth').tint(hc(st, '#b8b09c'))
def hung(st, p, seed): return fin(st, p.mv(0, 0, -p.bb()[1][2]), seed, .006, (4, 5), 5, .5, drop=False, dust=0)
@asset('LannaLantern_A', G_, 'โคมดาวล้านนา', hang=True)
def lanterna(st): R = .27; return hung(st, starlamp(st, R, st.pick('#f2c21a', '#c9851c', '#c9851c'), st.pick('#d3202a', '#a8202a', '#a8202a'), True, 1, lost=((-1, 3), (-1, 4), (1, 7)) if st.k == 'H' else ()) + cordup(st, R, .20), 70)
KEPT = [False]                                                                  # scene.py: the one lantern of a lost place that somebody still looks after
@asset('LannaLantern_B', G_, 'โคมแปดเหลี่ยม', hang=True)
def lanternb(st):
    R = .185; k = st.k == 'H' and KEPT[0]; q = khom(st, R, '#d8452a' if k else st.pick('#d3202a', '#b02028', '#b02028'), st.pick(['#d3202a', '#f2c21a', '#d3202a', '#f4f1e8'], ['#b02028', '#c9851c', '#b02028', '#e4dccb'], ['#b02028', '#c9851c', '#b02028', '#e4dccb']), 2 if k else True, 2, 2.9, lost=(6, 9, 13, 20) if st.k == 'H' and not k else ()) + cordup(st, R * 2.2, .14)
    return fin(st, q.mv(0, 0, -q.bb()[1][2]), 71, .002, (1, 1), 5, .1, drop=False, dust=0) if k else hung(st, q, 71)
@asset('LannaLantern_C', G_, 'โคมตุงไส้หมู', hang=True)
def lanternc(st): return hung(st, saimu(st, .15, .62, 3) + cordup(st, 0, .12), 72)
@asset('LanternString', G_, 'สายโคมล้านนา', hang=True, module='6 m along x')
def lanternstring(st):
    """photo: khoms of one size in all colours, close together on a line, tails snipped at the edges"""
    H = st.k == 'H'; L = 6.; sag = .20 if not H else .62; n = 13; X = np.linspace(-L / 2, L / 2, 40 >> st.lod); zf = lambda x: -sag * (1 - (2 * x / L) ** 2) + (0 if not H else -.10 * sin(x * 2.1)); o = [wire(np.c_[X, 0 * X, zf(X)], .0032, st.n(6, 3), 'rubber')]; C = ('#c23a86', '#b8242a', '#e2dccd', '#d0641e', '#d6a81e', '#8a5cb0', '#3f94b4', '#6fa032', '#c9578c', '#b8242a', '#d6a81e', '#e2dccd', '#6fa032'); C = st.pick(KHC + ('#ef6fa5', '#d3202a', '#f2c21a', '#f4f1e8', '#6fbf2a'), C, C)
    for i in range(n):
        x = -L / 2 + (i + .5) * L / n; 
        if H and i in (4, 7, 11): o.append(wire([(x, 0, zf(x)), (x + .01, .01, zf(x) - .14)], .0014, 4, 'cottoncloth')); continue
        R = .128; q = khom(st, R, C[i], None, not H, i, 2.6, True, i % 2, lost=(i % 5, 7 + i % 4, 14) if H else ()).rot('z', 22.5 * (i % 2) + 9 * sin(i * 2.7)).rot('y', st.pick(1.6, 5, 0) * sin(i * 4.1)).mv(0, 0, -R * 2.2 - .035); o += [q.mv(x, 0, zf(x)), wire([(x, 0, zf(x)), (x, 0, zf(x) - .04)], .0011, 4, 'cottoncloth').tint(hc(st, '#b8b09c'))]
        if not st.lod: o.append(ringt(st, .0060, .0016, 'rubber', 8, 4, ax='y').mv(x, 0, zf(x)))
    for s in (-1, 1):                                                          # the ends: cable doubled back with two clamps round a thimble, an open steel hook, a short plumb end left over
        e, z = s * L / 2, float(zf(s * L / 2)); o.append(ringt(st, .013, .0032, 'steel', 14, 5, ax='y').mv(e + s * .012, 0, z)); o.append(wire(catmull(A3([(e + s * .018, 0, z - .012), (e + s * .040, 0, z - .006), (e + s * .046, 0, z + .014), (e + s * .030, 0, z + .032), (e + s * .030, 0, z + .070)]), 4), .0036, 6 if not st.lod else 4, 'steel'))
        if st.lod < 2: o += [bx(st, .014, .012, .016, .002, 'steel').mv(e - s * q_, 0, z + (zf(e - s * q_) - z) - .002) for q_ in (.030, .062)] + [wire(catmull(A3([(e - s * .01, .004, z), (e - s * .035, .006, z - .008), (e - s * .075, .007, zf(e - s * .075) - .010), (e - s * .088, .006, z - .06), (e - s * .084, .008, z - .20), (e - s * .095, .004, z - .245)]), 4), .0028, 5, 'rubber')]
    return fin(st, join(o), 73, 0, (0, 0), 2, .5, drop=False, dust=0)
@asset('SkyLantern', G_, 'โคมลอย')
def skylantern(st):
    """photo: tall bag of thin white rice paper, six sheets glued with upright seams, still creased from the packet, gathered at the crown, a little dented; split bamboo ring in the mouth, wire cross that
    sags under the wax cake. By day the paper is white, the flame makes the lowest part bright and yellow, upwards the light fades"""
    H = st.k == 'H'; m = ((96, 36, 18) if not H else (120, 48, 18))[st.lod]; nz_ = ((31, 11, 6) if not H else (45, 15, 6))[st.lod]; z0 = .050; pr = catmull([(.232, 0), (.243, .10), (.266, .30), (.286, .55), (.286, .74), (.262, .860), (.200, .930), (.105, .960), (.010, .966)], 8); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]; q = np.linspace(0, s[-1], nz_); R = np.interp(q, s, pr[:, 0])[:, None]; Z = np.interp(q, s, pr[:, 1])[:, None]
    a = np.linspace(0, 2 * pi, m + 1)[None]; A, z = [np.broadcast_to(q_, (nz_, m + 1)).copy() for q_ in (a, Z)]; hole = np.zeros(A.shape, bool); char = np.ones(A.shape)
    if H:                                                                       # torn places: the mesh is drawn up to the edge of the tear
        for a0_, z0_, ra, rz in ((5.02, .52, .36, .105), (.62, .30, .24, .070)): u_, v_ = (A - a0_) / ra, (z - z0_) / rz; th_ = np.arctan2(v_, u_); rh = np.hypot(u_, v_) / (1 + .22 * sin(th_ * 3 + 1) + .16 * sin(th_ * 7 + a0_) + .10 * sin(th_ * 13)); i_ = rh < 1; hole |= i_; far = (rh - 1) * np.sqrt((ra * .27 * cos(th_)) ** 2 + (rz * sin(th_)) ** 2); char = np.minimum(char, np.clip(far / (.036 + .016 * sin(th_ * 5 + a0_) + .008 * sin(th_ * 11)), 0, 1)); A = np.where(i_, a0_ + (A - a0_) / np.maximum(rh, .05), A); z = np.where(i_, z0_ + (z - z0_) / np.maximum(rh, .05), z)
        R = np.interp(z, Z[:, 0], R[:, 0]); a = A
    tri = lambda x: np.abs((x % 1) - .5) * 4 - 1; up = np.clip(z / .12, 0, 1); cr = np.clip((z - .70) / .24, 0, 1); lean = .10 * sin(z * 4.1 + 1)
    pl = tri(a * 12 / (2 * pi) / 2 + 0 * z) * .0050 * up * (1 - cr) + tri(a * 24 / (2 * pi) + lean) * .0062 * cr * np.clip(R / .1, 0, 1) + .0030 * sin(a * 19 + z * 7 + 2 * sin(a * 3)) * up * (.35 + cr)          # creases of the packet, gathers at the crown, soft wrinkles
    hz_ = .0032 * (np.exp(-((z - .335) / .012) ** 2) + np.exp(-((z - .660) / .012) ** 2)) * (1 if not st.lod else 0); r = R + pl + hz_; P = np.stack([cos(A) * r, sin(A) * r, z + 0.], -1); w = np.stack([vnoise(P.reshape(-1, 3), 4.2, k, 2) for k in range(3)], 1).reshape(P.shape) * st.pick(.013, .028, 0) * up[..., None]; P = P + w
    for ang, zc, dep in ((-1.1, .60, .030), (.35, .36, .020), (2.4, .70, .034), (4.0, .30, .018)): d = np.exp(-(((A - ang + pi) % (2 * pi) - pi) / .42) ** 2 - ((z - zc) / .13) ** 2) * dep * st.pick(1, 1.7, 0); P = P - np.stack([cos(A) * d, sin(A) * d, 0 * d], -1)
    if H: P[..., 2] -= .20 * np.exp(-((P[..., 0] - .18) ** 2 + (P[..., 1] + .1) ** 2) / .04) * (P[..., 2] > .55)
    P[..., 2] += z0 + .006 + .0035 * sin(A * 7 + 1) * (1 - up); P[:, -1] = P[:, 0]; t = z / .966
    C = np.stack([np.interp(t, [0, .06, .16, .32, .60, 1], v) for v in ((.98, .92, .62, .46, .39, .36), (.58, .56, .43, .365, .335, .325), (.20, .20, .215, .245, .265, .275))], -1) if not H else np.ones(t.shape + (3,)) * A3([.40, .36, .30])
    edge = 1 - np.abs(pl) / .0050; k = (1 - .20 * np.exp(-((((a * 12 / (2 * pi)) + .5) % 1 - .5) / .06) ** 2) * up * (1 - cr)) * (1 + 13 * np.gradient(pl, axis=1) / (2 * pi / m) * (1.35 - .5 * up)) * (1 - .10 * hz_ / .0032) * (1 + .07 * vnoise(P.reshape(-1, 3), 9, 5, 2).reshape(t.shape)); C = C * np.clip(k, .55, 1.30)[..., None]; pm = 'lumen' if not H else 'paper'; uv = np.stack([A * .27, z + 0.], -1); C = C * (A3([.045, .030, .020]) + (1 - A3([.045, .030, .020])) * (char[..., None] ** A3([1.05, 1.35, 1.7])))
    gr = grid(P, pm, uv); gr = agree(gr, P - [0, 0, .5]).tint(C.reshape(-1, 3))
    if H: gone = hole.reshape(-1)[gr.f.clip(0)].all(1); gr = gr.cp(f=gr.f[~gone], uv=gr.uv[~gone], m=gr.m[~gone])
    r0 = .232; o = [gr, gr.flip().sc(.990, .990, .996).mv(0, 0, .0004), ringt(st, r0 * .992, .0042, 'drybamboo', 48, 6).tint(st.pick((.95, .84, .62), (.6, .52, .42), 1)).mv(0, 0, z0 + .001)]
    if st.lod < 2:                                                              # glued seams: two layers of paper let less light through
        N_ = nz(P * [1, 1, 0] + 1e-9)
        for i in range(6):
            j = [(i * m // 6 + d_) % m for d_ in ((-1, 0, 1) if not st.lod else (0, 1))]; S = P[:, j] + N_[:, j] * .0018; S[:, 0], S[:, -1] = (S[:, 0] + S[:, 1]) / 2 if not st.lod else S[:, 0], (S[:, -1] + S[:, -2]) / 2 if not st.lod else (S[:, 0] * .5 + S[:, -1] * .5); o.append(agree(grid(S, pm, np.stack([A[:, j] * .27, z[:, j]], -1)), S - [0, 0, .5]).tint((C[:, j] * (.70 if not H else .82)).reshape(-1, 3)))
    if H and len(o) > 3: o = o[:3] + o[4:6]
    zc = .016; o += [wire(catmull([(-r0 * cos(b_), -r0 * sin(b_), z0), (-.12 * cos(b_), -.12 * sin(b_), z0 - .020), (-.034 * cos(b_), -.034 * sin(b_), zc), (.034 * cos(b_), .034 * sin(b_), zc), (.12 * cos(b_), .12 * sin(b_), z0 - .020), (r0 * cos(b_), r0 * sin(b_), z0)], 3 if not st.lod else 1), .0013, 5 if not st.lod else 3, 'steel') for b_ in (.35, .35 + pi / 2)]
    o.append(lathe([(.004, 0), (.036, 0), (.039, .004), (.039, .018), (.035, .022), (.004, .022)], st.n(20, 8), 'crust', 0, False).tint((1.5, 1.3, .95) if not H else (.3, .25, .2)).mv(0, 0, .002))
    if not H:
        for i in range(5 if not st.lod else 1): o.append(flame(st, .021, .125 * (1 - .14 * i)).mv(.020 * cos(i * 2.1) * (i > 0), .020 * sin(i * 2.1) * (i > 0), .022))
    return fin(st, join(o), 74, 0, (9, 12), 1, .2, dust=0)
# ------------------------------------------------------------------ flags
@asset('TungFlag', G_, 'ตุงล้านนา', hang=True)
def tungflag(st): p = A_.tung(st, st.pick(3.0, 2.9, 2.6), .34, 4).mv(0, 0, -.12) + bamboo(st, (-.26, 0, -.02), (.26, 0, -.02), .010, seed=3) + wire([(-.2, 0, -.02), (0, 0, -.0), (.2, 0, -.02)], .002, 4, 'cottoncloth').tint((.8, .75, .65)); return fin(st, sw(p, cloth='cottoncloth', gilt='oldbrass', bamboo='drybamboo', weave='cottoncloth'), 77, .01, (0, 3), 3, .5, drop=False, dust=0)
def zodflag(st, L=1.72, w=.205, c='#d98a14', seed=0, first=0):
    """one-colour cotton flag printed in gold on both sides: crown, corner ornaments, the twelve animals of the years one under the other, flame at the foot. Hangs from z = 0"""
    H = st.k == 'H'; g = RG(seed + 77); cc = hc(st, c, None) if False else hc(st, c); ph = g.random() * 6; am = st.pick(1, 1.9, 1); top = .16
    def S(x, z): t = -z; return np.stack([x * cos(am * .5 * sin(t * 1.5 + ph) * t * .35) + am * .020 * sin(t * 2.4 + ph) * t, am * .030 * sin(t * 2.9 + ph * 2) * t + x * am * .5 * sin(t * 1.5 + ph) * t * .35 + .004 * sin(x * 60 + t * 3) * t, z], -1)
    n = (26, 9, 3)[st.lod]; m = (13, 7, 3)[st.lod]; torn = H and seed % 2 == 0; X, Z = np.meshgrid(np.linspace(-w / 2, w / 2, m), np.linspace(-top, -top - L, n + 1), indexing='ij'); 
    if H: X = X * (1 - .30 * np.clip(vnoise(np.stack([0 * Z, 0 * Z, Z * 4 + seed], -1).reshape(-1, 3), 1, seed, 2), 0, 1).reshape(Z.shape)); Z = np.where((np.arange(n + 1)[None] == n) & torn, Z + .04 + .13 * np.abs(sin(X * 31 + seed)) + .05 * np.abs(sin(X * 97 + 2 * seed)), Z)
    P = S(X, Z); p = agree(grid(P, 'cottoncloth', np.stack([X, Z], -1)), np.broadcast_to((0, -1., 0), P.shape)); o = [p.tint(cc)]; q = lambda x0, x1, z0, z1, cell, dy, fx=False, fy=False, k=3, cut=1.: (lambda xx, zz, G: grid(S(xx, zz) + [0, dy, 0], 'zodgold', np.stack([G[0] + (1 - (xx - x0) / (x1 - x0) if fx else (xx - x0) / (x1 - x0)) * G[2], G[1] + (1 - (zz - z0) / (z1 - z0) if fy else (zz - z0) / (z1 - z0)) * G[3]], -1)))(*np.meshgrid(np.linspace(x0, x1, k), np.linspace(z0, z1, k), indexing='ij'), (lambda u, v, a, b: (u, v + b * (1 - cut) / 2, a, b * cut))(*gcell(cell)))
    add = lambda p_, dy: o.append(p_ if (normals(p_)[:, 1].sum() < 0) == (dy < 0) else p_.flip())
    for dy in ((-.0022, .0022) if st.lod < 2 else (-.0022,)):
        kk = 7 if not st.lod else 4; add(q(-w * .52, w * .52, -top - .01, .0, 13, dy, k=kk), dy)
        if not torn: add(q(-w * .52, w * .52, -top - L - .20, -top - L + .01, 14, dy, k=kk), dy)
        if st.lod == 2: continue
        a = .072
        for fx in (0, 1): add(q(-w / 2 + .006 if not fx else w / 2 - .006 - a, -w / 2 + .006 + a if not fx else w / 2 - .006, -top - .012 - a, -top - .012, 12, dy, bool(fx), False, kk - 2), dy); None if torn else add(q(-w / 2 + .006 if not fx else w / 2 - .006 - a, -w / 2 + .006 + a if not fx else w / 2 - .006, -top - L + .012, -top - L + .012 + a, 12, dy, bool(fx), True, kk - 2), dy)
        dz = (L - .20) / 12; h = w * .405; hv = h * .72
        for i in range(12):
            if H and g.random() < .3 or torn and i > 10: continue
            zc = -top - .10 - (i + .5) * dz; add(q(-h, h, zc - hv, zc + hv, (i + first) % 12, dy, False, False, kk, .72), dy)
    if st.lod < 2: o += [wire(S(np.linspace(-w / 2, w / 2, 5), np.full(5, z)) , .0042, 5, 'drybamboo').tint((.8, .7, .55)) for z in ((-top, -top - L) if not torn else (-top,))] + [wire([S(np.float64(0), np.float64(-.004)), (0, 0, .055)], .0012, 4, 'cottoncloth').tint((.8, .75, .65))]
    return join(o)
@asset('TungFlag_B', G_, 'ตุงปีเกิด', hang=True)
def tungflagb(st):
    """photo: flags of one colour, printed in gold with the twelve animals, side by side on a bamboo rod"""
    if st.k == 'S': from .assets import NEO; return NEO['TungFlag'](st)
    o = [bamboo(st, (-.56, 0, 0), (.56, 0, .004), .012, seed=5, m='drybamboo'), wire([(-.42, 0, .006), (0, 0, .15), (.42, 0, .006)], .0018, 4, 'cottoncloth').tint((.8, .75, .65))]
    for i, (x, c, L) in enumerate(((-.40, '#e0971c', 1.72), (-.135, '#d9683a', 1.66), (.135, '#253f6c', 1.74), (.40, '#8a2c1e', 1.68))): o.append(zodflag(st, L, .205, c, i, i * 3).mv(x, 0, -.065))
    return fin(st, join(o), 79, .008, (0, 2), 3, .5, drop=False, dust=0)
@asset('TungPole', G_, 'เสาตุง')
def tungpole(st):
    """bamboo pole set in half an oil drum full of cement, the drum wrapped in pleated cloth with a white band and a knot"""
    p = A_.tungpole(st); c = p.v[p.f.clip(0)].mean(1); pot = (np.hypot(c[:, 0], c[:, 1]) < .23) & (c[:, 2] < .30) & np.isin(p.m, [mid('teak'), mid('gilt')]); p = sw(Part(p.v, p.f[~pot], p.uv[~pot], p.m[~pot], p.c), cloth='cottoncloth', gilt='oldbrass', bamboo='drybamboo', weave='cottoncloth', teak='agedteak', bloom='bloom'); H = st.k == 'H'; g = RG(91); R, h = .285, .40
    o = [p, outward(turned(st, [(R - .012, 0), (R, .004), (R, .10), (R + .006, .105), (R, .112), (R, h - .006), (R + .009, h), (R + .002, h + .008), (R - .010, h - .002), (R - .012, h - .030)], 'metal', 0, 44)).tint(hc(st, '#3c5a78', '#4a3a30'))]; r = np.array([.002, .10, .20, R - .010]); a = np.linspace(0, 2 * pi, st.n(36, 10) + 1); Q = np.stack([np.stack([cos(a) * q, sin(a) * q, h - .026 + .006 * vnoise(np.c_[cos(a) * q * 9, sin(a) * q * 9, 0 * a], 1, 5, 2) + .012 * math.exp(-q / .07)], 1) for q in r]); Q[:, -1] = Q[:, 0]; o.append(agree(grid(Q, 'concrete', Q[..., :2]), (0, 0, 1.)).tint(hc(st, '#b9b5aa', '#6a675e'))); o.append(cyl(R - .012, R - .012, .004, st.n(30, 9), 0, 'concrete').mv(0, 0, .002).tint((.5, .5, .48)))
    n = 240 // (1, 3, 8)[st.lod]; a = np.linspace(0, 2 * pi, n + 1); k = 34; ph = a * k + 1.3 * sin(a * 5) + .8 * sin(a * 11 + 1); z = A3([.006, .10, .22, .315, .345, .372]) if not st.lod else A3([.006, .315, .372]); am = np.interp(z, [0, .30, .33, .345, .372], [.017, .008, .002, .002, .010]); ra = R + .012 + np.interp(z, [0, .33, .372], [.022, .003, .012]); w = sin(ph)[:, None] * am[None] * (st.lod < 2); low = np.where(np.arange(len(z)) == 0, 1, 0)[None] * (.012 * np.abs(sin(a * 3.5 + 1)))[:, None]; P = np.stack([cos(a)[:, None] * (ra + w), sin(a)[:, None] * (ra + w), z[None] + low], -1); P[-1] = P[0]
    if H: P[..., 2] = np.where(np.arange(len(z))[None] == 0, P[..., 2] + .10 * np.clip(vnoise(np.c_[cos(a) * 2, sin(a) * 2, 0 * a], 1, 6, 2), 0, 1)[:, None], P[..., 2])
    uv = np.stack(np.broadcast_arrays(a[:, None] * R, z[None]), -1); cl = grid(P, 'cottoncloth', uv); cl = cl if (normals(cl) * nz(cl.v * [1, 1, 0] + 1e-9)).sum() > 0 else cl.flip(); o.append(cl.tint(hc(st, '#d9921e', '#6f5a3a'))); o.append(ringt(st, R + .018, .0085, 'cottoncloth', 60, 6).sc(1, 1, 1.9).mv(0, 0, .333).tint(hc(st, '#e6e0d0', '#7f7868')))
    tl_ = [twoside(np.stack([np.stack([q * (.012 + .07 * t) + np.linspace(-1, 1, 4) * (.010 + .022 * t), -.006 + .006 * cos(np.linspace(-1, 1, 4) * 3 + t * 5), np.full(4, -.02 - .15 * t)], 1) for t in np.linspace(0, 1, 5)]), 'cottoncloth') for q in (-1, 1)]; o.append(join([ball(st, .024, 'cottoncloth', 10).sc(1.2, .8, 1)] + tl_).tint(hc(st, '#e6e0d0', '#7f7868')).mv(0, -(R + .036), .333)); return join(o)
# ------------------------------------------------------------------ temple
@asset('CandleRack', G_, 'ราวเทียน')
def candlerack(st):
    """photo Wat Phra That Doi Suthep: low wooden trough with water on turned legs, over it an arched iron bar on which a row of thin yellow candles stands; spent candles float in the trough; everything black and sticky with soot and wax"""
    H = st.k == 'H'; L, W = 1.30, .40; g = RG(61); o = []; ir = lambda p: p.tint(hc(st, '#2e2a28')); red = hc(st, '#6e2620')
    for sx in (-1, 1):
        for sy in (-1, 1): o.append(lathe([(.020, 0), (.026, .004), (.026, .05), (.019, .07), (.024, .11), (.024, .14), (.018, .16), (.026, .185), (.026, .36), (.017, .375), (.024, .395), (.012, .425), (.017, .44), (.0008, .47)], st.n(16, 8), 'raklac', 0, False).tint(lambda v: red * np.where(v[:, 2:] < .33, 1., .32)).mv(sx * L / 2, sy * W / 2, 0))
    for sy in (-1, 1): o.append(bx(st, L, .024, .15, .004, 'agedteak', False, 'x').tint((.62, .55, .5)).mv(0, sy * W / 2, .275)); o.append(bx(st, L * .96, .012, .012, .002, 'raklac').tint(red * .9).mv(0, sy * (W / 2 + .012), .235))
    for sx in (-1, 1): o.append(bx(st, .024, W, .15, .004, 'agedteak', False, 'y').tint((.62, .55, .5)).mv(sx * L / 2, 0, .275))
    o.append(bx(st, L, W, .012, 0, 'agedteak').tint((.4, .36, .33)).mv(0, 0, .215)); o.append(agree(grid(A3([[(-L / 2, -W / 2, .292), (-L / 2, W / 2, .292)], [(L / 2, -W / 2, .292), (L / 2, W / 2, .292)]]), 'glass' if not H else 'soil'), (0, 0, 1.)))
    ns = 210 // (1, 3, 8)[st.lod]; a = g.random(ns) * 180; y = np.clip(g.normal(size=ns) * .075, -.155, .155); x = g.uniform(-L / 2 + .09, L / 2 - .09, ns); l = g.uniform(.05, .13, ns) * (1 + .4 * (st.lod > 0)); cl = lathe([(.0030, -.5), (.0034, -.2), (.0028, .3), (.0010, .5)], 5, 'plastic', 0, False).rot('y', 90); C = np.where((g.random((ns, 1)) < .82), hc(st, '#cf9a2a', '#5a4f36'), hc(st, '#cfc8b4', '#6a6450')) * g.uniform(.72, 1.08, (ns, 1)); o.append(arr(cl, rots('z', a) @ rots('y', g.normal(size=ns) * 7), np.c_[x, y, .296 + g.random(ns) * .018 * np.exp(-(y / .09) ** 2)], np.c_[l, np.full(ns, 1.15), np.full(ns, 1.15)], C))
    z = lambda x: .43 + .20 * (1 - (2 * x / L) ** 2); X = np.linspace(-L / 2 + .012, L / 2 - .012, 26 >> st.lod); o.append(ir(sweep(np.c_[X, 0 * X, z(X)], rect(.030, .014, .002), 'metal', up=(0, 1, 0)))); o += [ir(wire([(s * (L / 2 - .012), 0, .43), (s * L / 2, 0, .33)], .009, 6, 'metal')) for s in (-1, 1)] + [ir(rod(st, (x_, 0, .22), (x_, 0, z(x_) - .004), .006, 'metal', 6)) for x_ in (-.22, .22)]
    n = 30 if not H else 9; xs = np.linspace(-L / 2 + .06, L / 2 - .06, 30); xv = np.linspace(-L / 2 + .09, L / 2 - .09, 13); xs = xs if not H else np.sort(g.choice((xv[1:] + xv[:-1]) / 2, n, False))          # H: burnt stumps between the 13 holders that Scene.vigil() fills with fresh candles
    cup = ir(lathe([(.0052, .010), (.0085, .012), (.0100, .030), (.0082, .0305), (.0074, .021), (.0006, .020)], st.n(10, 6), 'metal', 0, False)); o += [cup.mv(x_, 0, z(x_)) for x_ in (np.r_[xs, xv] if H else xs)] if st.lod < 2 else []          # iron cups on the bar, the candle stands 1 cm deep in them
    for i, x_ in enumerate(xs):
        h = g.uniform(.055, .15) if g.random() < .7 else g.uniform(.012, .05); s = g.uniform(.0040, .0056); c = '#d6a02a' if g.random() < .88 else '#d8d0ba'; up_ = math.degrees(math.atan2(-.8 * x_ / L * 2 / L * L, 1)) * 0; o.append(wax(st, s, h if not H else h * .5, c, i % 3 != 2, 70 + i, bend=g.normal() * .10 * (h > .06)).rot('y', g.normal() * 4 + up_).rot('x', g.normal() * 4).mv(x_, 0, z(x_) + .0195)); 
        if not st.lod:                                                          # wax that has run over the lip of the cup and set on the face of the bar: thin threads of uneven length, each with a bead at its end
            for d_ in g.normal(size=int(g.integers(0, 4))) * .0032: e = .004 + .030 * g.random() ** 2.2; q = -.0100 + .10 * d_ ** 2 / .0100; o.append(wire([(x_ + d_, q, z(x_) + .0300), (x_ + d_ * 1.1, q - .0004, z(x_) + .012), (x_ + d_ * 1.15, -.0076, z(x_) + .004), (x_ + d_ * 1.1 + .0008, -.0076, z(x_) - e * .8), (x_ + d_ * 1.1 + .0006, -.0077, z(x_) - e)], [.0011, .0010, .0013, .0009, .0017], 5, 'plastic').tint(hc(st, '#c8922a', '#5a4f36') * g.uniform(.8, 1.05)))
    return fin(st, join(o) + tuft(st, .6, 30, .22, 61).sc(1, .5, 1), 83, .004 if not H else 0, (0, 0), 2, .6)          # H stands straight: the lit candles of the scenes are set on this very bar
@asset('IncenseBurner', G_, 'กระถางธูป')
def incenseburner(st):
    """brass pot on three lion legs with upright ears, dull and stained, filled with grey ash; a forest of burnt-down red stubs and a few smoking sticks"""
    H = st.k == 'H'; g = RG(65); o = []; B = 'oldbrass'; prof = [(.02, .172), (.10, .170), (.158, .190), (.190, .232), (.198, .275), (.190, .315), (.170, .345), (.164, .358), (.176, .366), (.205, .372), (.212, .380), (.212, .394), (.204, .400), (.186, .398), (.176, .385), (.172, .36), (.17, .352), (.002, .352)]; o.append(lathe(prof[:-2], st.n(56, 12), B, .003 if not st.lod else 0, False)); o.append(lathe([(.0, 0)], 9, B) if False else cyl(.10, .10, .004, st.n(20, 8), 0, B).mv(0, 0, .168))
    if not st.lod:
        o += [ringt(st, .1965, .0035, B, 56, 6).mv(0, 0, z_) for z_ in (.252, .300)]; nb = 28; P = ringp(nb, .1985, .276); o.append(arr(ball(st, .0055, B, 8, .9), None, P)); k = K.leaf(.055, .030, .006, B, .10); m = 18; a = 360 / m * np.arange(m); T = ringp(m, .176, .200); o.append(arr(k.rot('x', 32), rots('z', a + 90), T * [1.03, 1.03, 1]))
    for i in range(3):                                                          # lion leg: knee outside, paw below
        P = catmull([(0, -.130, .205), (0, -.196, .165), (0, -.196, .105), (0, -.166, .050), (0, -.182, .018)], 4 if not st.lod else 2); q = wire(P, np.interp(np.linspace(0, 1, len(P)), [0, .22, .6, .85, 1], [.040, .036, .022, .020, .027]), st.n(12, 6), B); q = q + soft(st, .062, .070, .030, .012, m=B, base=True).mv(0, -.192, 0)
        if not st.lod: q = q + join([rod(st, (x, -.222, .012), (x * 1.05, -.229, .006), .0075, B, 7) for x in (-.018, 0, .018)] + [ringt(st, .016, .005, B, 14, 6, ax='y').mv(0, -.232, .165), ball(st, .010, B, 8).mv(0, -.232, .165)])
        o.append(q.rot('z', 120 * i + 60))
    for s in (-1, 1): E = catmull([(s * .188, .034, .385), (s * .232, .036, .42), (s * .246, .034, .475), (s * .240, .012, .502), (s * .240, -.012, .502), (s * .246, -.034, .475), (s * .232, -.036, .42), (s * .188, -.034, .385)], 4 if not st.lod else 2); o.append(sweep(E, rect(.020, .014, .004), B, up=(1, 0, 0)))
    r = np.linspace(.002, .174, 7); a = np.linspace(0, 2 * pi, st.n(28, 10) + 1); Q = np.stack([np.stack([cos(a) * q, sin(a) * q, .358 + .012 * vnoise(np.c_[cos(a) * q * 14, sin(a) * q * 14, 0 * a], 1, 3, 2) + .010 * (1 - (q / .174) ** 2)], 1) for q in r]); Q[:, -1] = Q[:, 0]; o.append(agree(grid(Q, 'soil'), (0, 0, 1.)).tint((2.3, 2.35, 2.4) if not H else (.9, .85, .8)))
    n = 150 // (1, 3, 8)[st.lod]; b = np.sqrt(g.random(n)) * .150; th = g.random(n) * 6.28; X, Y = b * cos(th), b * sin(th); l = np.where(g.random(n) < .80, g.uniform(.035, .075, n), g.uniform(.12, .30, n)); lean = A3([cos(th) * .20 * b / .15, sin(th) * .20 * b / .15]).T + g.normal(size=(n, 2)) * .07
    for i in range(n):
        d = nz(A3([lean[i, 0], lean[i, 1], 1.])); f = A3([X[i], Y[i], .355]); red = min(l[i], .075); k_ = 1 + .6 * st.lod; o.append(wire([f, f + d * red], .00085 * k_, 3 if st.lod else 4, 'plastic').tint(hc(st, '#9a2a22') * g.uniform(.7, 1.1)))
        if l[i] > .08 and not H: e = l[i]; o += [wire([f + d * red, f + d * e], .0016 * k_, 3 if st.lod else 5, 'greywood').tint((1.5, 1.2, .72) if i % 3 else (1.0, .72, .5))] + ([wire([f + d * e, f + d * (e + .010)], [.0015, .0011], 5, 'plastic').tint((.42, .41, .40)), ball(st, .0017, 'glowred', 6).mv(*(f + d * (e + .001)))] if not st.lod else [])
    for i, (x, y, h) in enumerate(((-.105, -.075, .11), (.085, -.100, .085), (.02, -.125, .05))): o.append(wax(st, .0072, h if not H else h * .4, ('#a8241c', '#a8241c', '#d6a02a')[i], i != 2, 90 + i, bend=(.05, -.03, 0)[i]).mv(x, y, .356))
    p = join(o); v = p.v; on = np.zeros(len(v), bool); f = p.f[p.m == mid(B)]; on[np.unique(f[f >= 0])] = True; rr = np.hypot(v[:, 0], v[:, 1]); n = vnoise(np.c_[v[:, :2] * 16, v[:, 2:] * 5], 1, 9, 3); soot = on * np.clip(np.interp(v[:, 2], [.30, .37, .392, .42], [0, .35, .85, .25]) * (rr < .23) * (.55 + 1.1 * n), 0, .9); ash = on * (rr > .165) * (rr < .222) * (v[:, 2] > .378) * np.clip(vnoise(v * [13, 13, 5], 1, 12, 3) * 2.2 - .25, 0, 1); c = p.c * np.where(on[:, None], A3([.90, .89, 1.02]), 1); c = c * (1 - soot[:, None] * A3([.74, .76, .74])); c = c * (1 - ash[:, None]) + ash[:, None] * A3([1.15, 1.35, 1.9]) * (.8 if st.k == 'N' else .45); p = p.cp(c=c)
    return fin(st, p + tuft(st, .32, 24, .18, 62), 84, .004, (3, 2), 3, .8)
# ------------------------------------------------------------------ craft
def turned(st, prof, m, tile=0., n=40, sm=True, c=(1, 1, 1), ref=None):
    """body of revolution whose pattern closes round the ring: u runs a whole number of tiles, v along the profile in the same scale"""
    n = st.n(n, 10); pr = A3(prof, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]; a = np.linspace(0, 2 * pi, n + 1); R = ref or pr[:, 0].max(); k = max(1, round(2 * pi * R / tile)) * tile / (2 * pi) if tile else R; f = k / R; P = np.stack([cos(a)[:, None] * pr[None, :, 0], sin(a)[:, None] * pr[None, :, 0], np.broadcast_to(pr[None, :, 1], (n + 1, len(pr)))], -1); uv = np.stack(np.broadcast_arrays(a[:, None] * k, s[None] * f), -1); p = grid(P, m, uv); d = np.diff(pr, axis=0); q = np.repeat(d[None], n, 0).reshape(-1, 2); return p.tint(c)
def outward(p, inside=False):
    """turns a body of revolution so that its surface looks away from the axis (profile given from the bottom up)"""
    return p if ((normals(p) * nz(p.v * [1, 1, 0] + [0, 0, 1e-6])).sum() > 0) != inside else p.flip()
def worn(p, lo, hi, axis=2, z0=None, z1=None):
    v = p.v[:, axis]; a, b = v.min() if z0 is None else z0, v.max() if z1 is None else z1; t = np.clip((v - a) / max(b - a, 1e-6), 0, 1)[:, None]; return p.tint(A3(lo) * (1 - t) + A3(hi) * t)
def salung(st, R=.135, H_=.115, seed=0):
    """Wualai repousse bowl: rounded, lotus petals raised below, band of scrolls and stars, plain rolled rim; bright silver with dark only in the hollows"""
    n = st.n(84, 12); z = A3([0, .03, .08, .15, .23, .31, .39, .44, .47]) if not st.lod else A3([0, .1, .28, .47]); rf = lambda t: R * np.interp(t, [0, .04, .16, .42, .72, .92, 1.], [.44, .52, .80, .985, 1.02, .965, .985]); a = np.linspace(0, 2 * pi, n + 1); L = 14; q = np.abs(((a * L / (2 * pi)) % 1) * 2 - 1)[None]; lo = np.clip(z / .46, 0, 1)[:, None]; env = sin(pi * np.clip(lo, .02, .98)) ** .7; bump = env * np.clip(1 - (q / np.maximum(1.02 - lo * .85, .05)) ** 2, 0, 1) ** .5 * .035 * R * (st.lod < 1); r = rf(z)[:, None] + bump; P = np.stack([r * cos(a), r * sin(a), np.broadcast_to(z[:, None] * H_, r.shape)], -1); C = .70 + .38 * np.clip(bump / (.035 * R) * 1.2, 0, 1) if not st.lod else np.ones(r.shape); o = [agree(grid(P, 'silverplain'), P * [1, 1, 0]).tint(np.repeat(C.reshape(-1, 1), 3, 1))] if not st.lod else [agree(grid(P, 'silverplain'), P * [1, 1, 0])]
    zz_ = np.linspace(.49, .90, 7 if not st.lod else 3); o += [outward(turned(st, [(float(rf(t)), t * H_) for t in zz_], 'wualai', .30 if R > .1 else .15, 72)), outward(turned(st, [(float(rf(t)) * .975, t * H_) for t in np.linspace(.02, 1, 9 if not st.lod else 4)], 'silverplain', 0, 48), True).tint((.95, .95, .96)), cyl(R * .45, R * .44, H_ * .025, st.n(28, 9), 0, 'silverplain')]
    o += [ringt(st, float(rf(t)) + .0004, R * w, 'silverplain', 60, 5).mv(0, 0, t * H_) for t, w in ((.475, .014), (.905, .012), (1., .022))]
    if not st.lod: m = 64; b = ringp(m, float(rf(.945)) + .0004, .945 * H_); o.append(arr(ball(st, R * .024, 'silverplain', 6, 1., 4), None, b))
    return join(o)
@asset('Silverware', G_, 'สลุงเงินวัวลาย')
def silverware(st):
    """photo Wualai road: bright bowls with raised scrolls on a red cloth; big bowl on its foot tray, small bowl, lidded jar, dipper"""
    H = st.k == 'H'; tray = join([outward(turned(st, [(.108, 0), (.112, .006), (.104, .014), (.080, .030), (.050, .050), (.040, .070), (.044, .092), (.064, .104), (.110, .112), (.155, .122), (.162, .134)], 'silverplain', 0, 60)), outward(turned(st, [(.108, .012), (.081, .030), (.052, .049)], 'wualai', .15, 60)).sc(1.012, 1.012, 1), outward(turned(st, [(.002, .118), (.10, .119), (.152, .127), (.160, .135)], 'silverplain', 0, 48), True), ringt(st, .161, .0036, 'silverplain', 60, 6).mv(0, 0, .135), ringt(st, .112, .0036, 'silverplain', 48, 6).mv(0, 0, .004), ringt(st, .041, .0040, 'silverplain', 30, 6).mv(0, 0, .072)]); b = salung(st, .135, .115)
    o = [tray.mv(-.13, .02, 0), b.mv(-.13, .02, .121)] if not H else [tray.mv(-.13, .02, 0), rest(b.rot('x', 100).rot('z', 25)).mv(.02, -.20, 0)]; o.append(salung(st, .082, .072, 1).mv(.115, -.035, 0)); jp = [(.036, .004), (.031, .012), (.040, .026), (.052, .046), (.050, .076), (.046, .082)]; o.append(join([outward(turned(st, [(.034, 0), (.037, .003), (.031, .012)], 'silverplain', 0, 40)), outward(turned(st, spl_(jp[1:], 3), 'wualai', .15, 48)), ringt(st, .0475, .0020, 'silverplain', 40, 5).mv(0, 0, .083), outward(turned(st, [(.051, .083), (.053, .087), (.047, .104), (.030, .118), (.012, .124)], 'wualai', .15, 48)), lathe([(.012, .123), (.007, .130), (.012, .138), (.007, .148), (.0008, .158)], st.n(16, 7), 'silverplain', 0, False)]).mv(.235, .095, 0))
    dp = join([rod(st, (.026, 0, .017), (.165, 0, .034), .0030, 'silverplain', 8), outward(turned(st, [(.012, .001), (.026, .008), (.032, .021)], 'silverplain', 0, 26)), outward(turned(st, [(.002, .0015), (.012, .002), (.025, .009), (.031, .021)], 'silverplain', 0, 26), True), ringt(st, .032, .0014, 'silverplain', 28, 5).mv(0, 0, .021), ball(st, .006, 'silverplain', 8).mv(.167, 0, .034)]); o.append(dp.rot('z', -28).mv(.10, -.165, 0)); return fin(st, join(o).tint(st.pick((1, 1, 1), (.52, .47, .38), (1, 1, 1))), 88, .004, (0, 0), 6, .6, dust=.15)
def spl_(P, k=3): return catmull(A3(P, float), k)
@asset('LacquerBox', G_, 'กล่องเครื่องเขิน')
def lacquerbox(st):
    """Chiang Mai lacquer: turned bamboo boxes with fitted lids, black outside, red inside, a net of thin scratched gold lines in bands between plain rings"""
    H = st.k == 'H'; ink, red = hc(st, '#17100e'), hc(st, '#8a2a1c')
    def box(R, h, opened=False):
        n = 56; q = [outward(turned(st, [(R * .92, 0), (R * .965, .004), (R * .965, h * .09), (R, h * .115), (R, h * .175)], 'raklac', 0, n)).tint(ink), outward(turned(st, [(R * 1.001, h * .175), (R * 1.004, h * .37), (R * 1.001, h * .56)], 'khoen', .13, n)), outward(turned(st, [(R, h * .56), (R, h * .60)], 'raklac', 0, n)).tint(ink), cyl(R * .93, R * .93, .003, st.n(30, 9), 0, 'raklac').tint(ink)]
        if opened: q += [outward(turned(st, [(R * .001, h * .05), (R * .93, h * .05), (R * .95, h * .10), (R * .95, h * .60)], 'raklac', 0, n), True).tint(red), agree(grid(np.stack([ringp(41, R * .95, h * .60, 0, 369), ringp(41, R, h * .60, 0, 369)], 1), 'raklac'), (0, 0, 1.)).tint(red)]
        l = [outward(turned(st, [(R * 1.035, h * .60), (R * 1.035, h * .615)], 'raklac', 0, n)).tint(ink), outward(turned(st, [(R * 1.036, h * .615), (R * 1.036, h * .735)], 'khoen', .13, n)), outward(turned(st, [(R * 1.035, h * .735), (R * 1.01, h * .775), (R * .985, h * .785)], 'raklac', 0, n)).tint(ink)]
        a = np.linspace(0, 2 * pi, st.n(n, 10) + 1); rr2 = np.linspace(.001, .985, 7 if not st.lod else 3) * R; T = np.stack([np.stack([cos(a) * r, sin(a) * r, np.full(len(a), h * (.785 + .13 * (1 - (r / R / .985) ** 2.2)))], 1) for r in rr2]); T[:, -1] = T[:, 0]; l += [agree(grid(T, 'khoen', T[..., :2] * 1.0), (0, 0, 1.)), outward(turned(st, [(R * .002, h * .90), (R * .7, h * .85), (R * .99, h * .74), (R * 1.0, h * .60)], 'raklac', 0, n), True).tint(red), agree(grid(np.stack([ringp(41, R * 1.0, h * .60, 0, 369), ringp(41, R * 1.035, h * .60, 0, 369)], 1), 'raklac'), (0, 0, -1.)).tint(ink)]
        gl = lambda r, z: ringt(st, r, .00075, 'oldbrass', 56, 4).tint((1.35, 1.25, 1.05)).mv(0, 0, z)
        if not st.lod: q += [gl(R * 1.002, h * z) for z in (.14, .175, .56)]; l += [gl(R * 1.037, h * z) for z in (.622, .730)] + [gl(R * r, h * (.7865 + .13 * (1 - (r / .985) ** 2.2))) for r in (.93, .88, .30)]
        l += [lathe([(R * .11, h * .912), (R * .055, h * .930), (R * .085, h * .955), (R * .05, h * .985), (.0008, h * 1.0)], st.n(18, 8), 'raklac', 0, False).tint(ink)]; return join(q), join(l)
    b, l = box(.115, .125, H); b2, l2 = box(.076, .088, True); o = [b.mv(-.09, .03, 0), l.mv(-.09, .03, 0) if not H else rest(l.mv(0, 0, -.125 * .6).rot('x', -64)).mv(-.06, -.12, 0), b2.mv(.12, -.02, 0), l2.mv(0, 0, -.088 * .6).rot('x', 60).mv(.12, .096, .062) if not H else Part()]; return fin(st, join(o), 90, .002, (0, 0), 8, .7, dust=.2)
def woodskin(p, k=1., ax=1):
    """grain along one axis on a free form, in finished metres"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); V = p.v[i] * k; N = np.abs(np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1])); o = [j for j in range(3) if j != ax]; a = np.where((N[:, o[0]] > N[:, o[1]])[:, None], V[..., o[1]], V[..., o[0]]); return p.cp(uv=np.stack([V[..., ax] + .013 * V[..., o[0]], a], -1))
def facets(v, n, size, seed=0, k=.7, lim=.02):
    """cuts of a knife: every point is drawn towards the flat of the nearest cut"""
    g = RG(seed); m = int(min(len(v), 5200)); I = g.permutation(len(v))[:m]; keep = []
    for i in I:
        if not keep or np.min(((v[keep] - v[i]) ** 2).sum(1)) > size * size: keep.append(i)
    S = v[keep]; NS = n[keep]; d = np.concatenate([(((v[i:i + 4000, None] - S[None]) * [1, .62, 1]) ** 2).sum(2).argmin(1) for i in range(0, len(v), 4000)]); h = ((v - S[d]) * NS[d]).sum(1); return v - NS[d] * np.clip(h * k, -lim, lim)[:, None]
def carvedelephant(w, x, y, z, rz=0, s=.24, c=(.36, .19, .10), cc=None):
    """drop-in for `minielephant` of the village set (same arguments; cc is not used): the souvenir elephant of carved teak at the height s, knees, toes, ears and tusks cut in the wood, standing on its own feet without a board"""
    from .style import S
    k = (w.st.k, min(w.lod + (1 if s >= .36 else 2), 2)); p = _EL.get(k) or _EL.setdefault(k, woodelephant(S(*k))); b = p.bb(); h = b[1][2] - b[0][2]; m = p.c.mean(0); q = p.cp(c=p.c / m.clip(.05) * np.asarray(c, float)[:3] * 1.35)
    with w.at(x, y, z, rz): w.add(q.mv(0, 0, -b[0][2]).sc(s / h))
_EL = {}
@asset('WoodElephant', G_, 'ช้างไม้แกะสลัก')
def woodelephant(st):
    """Baan Tawai souvenir (photo of the stall in Chiang Mai): Asian elephant of honey-coloured teak, high back, head set into the shoulders, trunk hanging with a curled tip, ears lying back with a rolled edge, long white tusks, one foot forward; knife cuts left visible, dark wax in the grooves, no board"""
    H = st.k == 'H'; s = .125; mr = D.mirx; L0 = not st.lod; hv = A3
    fs = [(D.ell((0, .14, 1.24), (.47, .66, .50)), .16), (D.ell((0, .02, 1.50), (.30, .50, .31)), .22), (D.ell((0, .60, 1.20), (.40, .34, .47)), .16), (D.ell((0, -.40, 1.28), (.39, .33, .47)), .16), (D.ell((0, -.66, 1.46), (.29, .28, .34)), .16),
          (D.ell((0, -.94, 1.58), (.285, .26, .35)), .12), (mr(D.ell((.125, -.93, 1.84), (.15, .18, .15))), .10), (mr(D.ell((.165, -1.02, 1.36), (.115, .17, .15))), .08), (D.ell((0, -1.00, 1.17), (.115, .16, .10)), .08), (mr(D.chain([(.10, -1.02, 1.71), (.235, -.99, 1.62)], [.05, .045])), .06)]
    TP = A3([(0, -1.08, 1.50), (0, -1.27, 1.24), (0, -1.345, .92), (0, -1.33, .60), (0, -1.30, .34), (0, -1.36, .16), (0, -1.50, .115), (0, -1.60, .20), (0, -1.585, .30)]); TR = A3([.200, .162, .130, .106, .088, .078, .070, .060, .054]); fs.append((D.chain(TP[:3], TR[:3] * [1, .93, .55]), .10))
    legs = [([(.23, -.40, 1.12), (.262, -.44, .60), (.258, -.40, .10)], [.21, .148, .150]), ([(-.23, -.44, 1.12), (-.262, -.66, .64), (-.258, -.66, .10)], [.21, .150, .150]), ([(.24, .62, 1.06), (.272, .52, .60), (.268, .66, .10)], [.27, .160, .150]), ([(-.24, .66, 1.06), (-.272, .64, .60), (-.268, .86, .10)], [.27, .160, .150])]
    fs += [(D.chain(P, R), .12) for P, R in legs] + [(D.ell((P[2][0], P[2][1] - .02, .055), (.178, .195, .105)), .07) for P, R in legs] + [(D.chain([(0, .92, 1.40), (0, 1.04, 1.12), (.02, 1.03, .80), (.05, 1.05, .62)], [.055, .034, .026, .046]), .03)]
    U_ = D.U(fs, .1); F = lambda p: np.maximum(U_(p), -p[:, 2]); vox = .036 * (1, 2.1, 4.2)[st.lod]; q = weld(D.mesh(F, (-.75, -1.6, -.05), (.75, 1.25, 2.1), vox, 'rubteak', .0), 1e-6); v0 = q.v
    def proj(P, off=0.):
        P = A3(P, float).copy(); h = .004
        for _ in range(7):
            f0 = U_(P); G_n = np.stack([U_(P + np.eye(3)[k] * h) - U_(P - np.eye(3)[k] * h) for k in range(3)], 1) / (2 * h); G_n = nz(G_n); P = P - G_n * (f0 - off)[:, None] * .9
        return P
    lines = []                                                                  # carved grooves: knees, shoulder, flank, brow, mouth, folds of the neck
    if st.lod < 2:
        g = RG(8); ns = 13 if L0 else 6
        for P, R in legs:
            kx, ky, kz = P[1]
            for j, dz in enumerate((-.085, -.045, .0, .045, .09)): a = np.radians(np.linspace(-90 - 84 + 9 * (j % 2), -90 + 80 - 11 * (j % 2), ns)); lines.append((np.stack([kx + cos(a) * .2, ky + sin(a) * .2, kz + dz - .035 * cos(a + pi / 2) ** 2 + 0 * a], 1), .0085 - .0012 * abs(j - 2)))
            a = np.radians(np.linspace(-175, -5, ns)); lines.append((np.stack([kx + cos(a) * .2, P[2][1] + sin(a) * .2, .155 + 0 * a], 1), .0070))
        for e_ in (-1, 1):
            lines += [(catmull([(e_ * .5, -.18, 1.62), (e_ * .5, -.10, 1.36), (e_ * .5, -.14, 1.08), (e_ * .45, -.26, .90)], 5 if L0 else 2), .0100), (catmull([(e_ * .5, .34, 1.02), (e_ * .5, .30, 1.20), (e_ * .45, .38, 1.42)], 5 if L0 else 2), .0085), (catmull([(e_ * .3, -.90, 1.13), (e_ * .3, -1.06, 1.17), (e_ * .3, -1.18, 1.27)], 5 if L0 else 2), .0085)]
            lines += [(catmull([(e_ * .4, -1.13 + .02 * j, 1.665 - .02 * j), (e_ * .4, -1.02 + .02 * j, 1.72 + .028 * j), (e_ * .4, -.92 + .0 * j, 1.66 + .02 * j)], 4 if L0 else 2), .0058) for j in (0, 1.6)] + [(catmull([(e_ * .4, -1.11, 1.50 - .035 * j), (e_ * .4, -1.02, 1.475 - .035 * j), (e_ * .4, -.93, 1.50 - .03 * j)], 4 if L0 else 2), .0055) for j in range(2)]
            lines += [(catmull([(e_ * .5, .80 + .04 * j, 1.28 - .12 * j), (e_ * .5, .72 + .02 * j, 1.10 - .10 * j), (e_ * .5, .60, 1.00 - .10 * j)], 4 if L0 else 2), .0060) for j in range(2)]
    G = [(proj(P), r) for P, r in lines]; C = np.ones(len(q.v)); v = q.v
    if L0:
        n_ = normals(q); ey = np.min([((v - A3([x, -1.02, 1.585])) ** 2).sum(1) for x in (-.27, .27)], 0); w_ = np.clip((np.sqrt(ey) - .08) / .08, 0, 1) * np.clip(v[:, 2] / .06, 0, 1); fv = facets(v, n_, .150, 5, .92, .026); v = v + (fv - v) * w_[:, None]
        A = np.concatenate([g_[0] for g_ in G]); rr = np.concatenate([np.full(len(g_[0]), g_[1]) for g_ in G]); dm = np.concatenate([np.sqrt((((v0[i:i + 3000, None] - A[None]) ** 2).sum(2)).min(1)) for i in range(0, len(v0), 3000)]); dip = np.exp(-(dm / .034) ** 2); v = v - n_ * (.010 * dip * w_)[:, None]; C = 1 - .42 * np.exp(-(dm / .05) ** 2); cav = np.clip((.62 - v[:, 2]) / .3, 0, 1) * np.clip(1 - np.abs(v[:, 0]) / .16, 0, 1); C = C * (1 - .25 * cav); q = q.cp(v=v)
    o = [q.tint(np.repeat(C[:, None], 3, 1) * A3([1, 1, 1]) if L0 else (1, 1, 1))]; dark = (.34, .27, .20)
    for P, r in G: k = np.clip(np.sin(np.linspace(0, pi, len(P))), .0, 1) ** .5 * r + .0012; o.append(wire(P - 0, k * .95, 5 if L0 else 3, 'rubteak', cap=False).tint(dark))
    # trunk with its rings
    nt = (86, 26, 10)[st.lod]; kt = st.n(26, 7); T = resample(catmull(TP, 8), nt); L_ = np.r_[0, np.linalg.norm(np.diff(T, axis=0), axis=1).cumsum()]; L_ /= L_[-1]; Rm = np.interp(L_, np.r_[0, np.linalg.norm(np.diff(TP, axis=0), axis=1).cumsum()] / np.linalg.norm(np.diff(TP, axis=0), axis=1).sum(), TR); a = 2 * pi * np.arange(kt) / kt; ph = L_[:, None] * 36 + .10 * cos(a)[None] * 2; fr_ = (ph % 1.); gv = np.exp(-(np.minimum(fr_, 1 - fr_) / .17) ** 2) * np.clip((L_[:, None] - .05) / .06, 0, 1) * np.clip((.985 - L_[:, None]) / .02, 0, 1) * (.35 + .65 * (.5 - .5 * sin(a)[None] * -1)); gv = gv if L0 else gv * 0
    tg = nz(np.gradient(T, axis=0)); X_ = np.broadcast_to(A3([1., 0, 0]), tg.shape); Y_ = np.cross(tg, X_); rad = Rm[:, None] * (1 - .095 * gv) * (1 + .035 * np.sign(cos(3.5 * a))[None] * 0); rad[0] *= .5; PT = T[:, None] + (X_[:, None] * cos(a)[None, :, None] + Y_[:, None] * sin(a)[None, :, None]) * rad[..., None]
    def tube(i0, i1, end=True):
        W = PT[i0:i1]; p = grid(W, 'rubteak', wv=True); p = agree(p, W - T[i0:i1, None]) if len(p.v) == W.shape[0] * W.shape[1] else orient(p); cc = np.repeat((1 - .60 * gv[i0:i1]).reshape(-1, 1), 3, 1); p = p.tint(cc) if len(p.v) == len(cc) else p; c = [p]
        for i, sg in ((i0, -1.), (i1 - 1, 1.)):
            if i in (0,): continue
            c.append(agree(ngon(PT[i], 'rubteak'), tuple(tg[i] * sg)).tint((1.5, 1.35, 1.1) if i not in (nt - 1,) else (.55, .45, .36)))
        return join(c)
    cut = int(nt * .47); lost = Part(); o.append(tube(0, nt if not H else cut))
    # ears: ham-shaped, lying back, edge rolled over
    nu, nvv = (17, 13) if L0 else (7, 5) if st.lod == 1 else (4, 3); eu = np.linspace(0, 1, nu); ev = np.linspace(0, 1, nvv); top_ = np.interp(eu, [0, .18, .45, .75, .93, 1], [.17, .245, .235, .13, .0, -.10]); bot_ = np.interp(eu, [0, .22, .42, .62, .85, 1], [-.20, -.52, -.60, -.44, -.24, -.14]); UU, VV = np.meshgrid(eu, ev, indexing='ij'); Zz = bot_[:, None] + (top_ - bot_)[:, None] * VV; rim = np.clip((VV - .80) / .20, 0, 1) + np.clip((UU - .86) / .14, 0, 1) * (VV > .2); fold = .055 * np.clip(rim, 0, 1) ** 2; EP = np.stack([.10 * sin(UU * 2.0) + fold + .012 * np.exp(-((VV - .35 - .30 * UU) / .07) ** 2) + .010 * np.exp(-((VV - .60 - .05 * UU) / .06) ** 2) - .05 * UU ** 2, .53 * UU, Zz], -1)
    for e_ in (-1, 1):
        EQ = EP
        if H and e_ > 0: EQ = EP[:max(3, int(nu * .55))].copy(); EQ[-1, :, 1] += (np.arange(nvv) % 2 - .5) * .06
        er = join([slab(EQ, .017, 'rubteak').tint((.96, .95, .93))] + ([wire(np.concatenate([EQ[:, 0], EQ[-1, 1:-1], EQ[::-1, -1]]) + [.007, 0, 0], .0125, 6, 'rubteak', cap=True).tint((1.06, 1.04, 1.0))] if L0 and EQ is EP else [])).rot('z', -17).rot('x', 6).mv(.268, -.79, 1.60); o.append(er if e_ > 0 else er.sc(-1, 1, 1))
    for e_ in (-1, 1):
        E = proj(A3([[e_ * .4, -1.02, 1.585]]))[0]; o += [ball(st, .030, 'raklac', 12).tint((.05, .04, .035)).mv(*(E - [e_ * .013, 0, 0]))]
        if L0: o += [wire(proj(np.stack([np.full(17, E[0] + e_ * .05), E[1] + .052 * cos(np.linspace(0, 2 * pi, 17)), E[2] + .036 * sin(np.linspace(0, 2 * pi, 17))], 1), .002), .0068, 5, 'rubteak', cap=False).tint((.62, .52, .42))]
        if not (H and e_ > 0): o += [wire(catmull([(e_ * .135, -1.09, 1.285), (e_ * .185, -1.25, 1.06), (e_ * .215, -1.44, .84), (e_ * .205, -1.66, .72), (e_ * .185, -1.80, .72)], 5), np.linspace(.050, .007, 21) if True else 0, st.n(12, 5), 'plastic').tint(hc(st, '#efe6d0', '#8f8468'))] + ([wire(catmull([(e_ * .13, -1.075, 1.31), (e_ * .150, -1.135, 1.225)], 3), .066, 12, 'rubteak').tint((.80, .72, .62))] if L0 else [])
    if st.lod < 2:                                                              # toenails: four flat shells round the front of each foot
        nl = ball(st, .046, 'rubteak', 9, 1.).sc(1., .34, .86); M, T_, = [], []
        for P, R in legs:
            for an in (-150, -112, -68, -30): a_ = math.radians(an); M.append(rotm('z', an + 90)); T_.append((P[2][0] + cos(a_) * .176, P[2][1] - .02 + sin(a_) * .193, .048))
        o.append(arr(nl, np.stack(M), A3(T_)).tint((1.24, 1.18, 1.06)))
    p = join(o).sc(s, s, s)
    if H: pc = tube(cut, nt).sc(s, s, s); lost = rest(pc.mv(0, 1.35 * s, -.4 * s).rot('y', 86).rot('z', 58)).mv(.62 * s, -1.20 * s, 0)
    tone = st.pick((1.60, 1.84, 1.50), (.56, .55, .52), (1, 1, 1)); w = woodskin(p); w2 = w.m == mid('plastic'); w3 = w.m == mid('raklac'); w = w.cp(c=np.where(np.isin(np.arange(len(w.v)), np.unique(w.f[(w2 | w3)][w.f[(w2 | w3)] >= 0]))[:, None], w.c, w.c * tone)); return fin(st, join([w, woodskin(lost).tint(tone) if H else Part()]), 89, .0012, (0, 3), 12, .8, dust=.05)
# ------------------------------------------------------------------ drums, gong and offering trees: drafts of good shape, finer gold and real surfaces
def oldgold(st, p, wood='agedteak', **k): return sw(p, gilt='oldbrass', teak=wood, weave='cottoncloth', cloth='cottoncloth', **k)
def cord(P, R, m='cottoncloth', pitch=5.2, k=6, strands=3):
    """laid cord of twisted cotton strands along P"""
    P = resample(P, max(8, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (R * 1.1)))); t = nz(np.gradient(P, axis=0)); u = nz(np.cross(t, [.31, .2, .93])); w = np.cross(t, u); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()] / (R * pitch) * 2 * pi; return join([wire(P + (u * cos(L + f)[:, None] + w * sin(L + f)[:, None]) * R * .50, R * .56, k, m) for f in 2 * pi * np.arange(strands) / strands])
def gongcords(st):
    H = st.k == 'H'; R, Z = .36, 1.18; h0 = Z - R - .13; red = hc(st, '#a81e1c'); o = []; Rr = .0088; low = lambda P: wire(P, Rr, 4, 'cottoncloth')
    for s in (-1, 1):
        if H and s > 0: continue
        a = pi / 2 + s * .42; x, z = cos(a) * R * .97, h0 + sin(a) * R * .97; f = cord if st.lod == 0 else (lambda P, r: low(P)); yb = .052
        for dy in (-.010, .010): o.append(f(catmull([(x, .040 + dy * .4, z - .012), (x * .99, .020 + dy, z + .05), (x * .97, -.012 + dy, Z - .040), (x * .97, -.050 + dy, Z + .012), (x * .97, -.046 + dy, Z + .070), (x * .97, 0 + dy, Z + .086), (x * .97, .046 + dy, Z + .070), (x * .97, .050 + dy, Z + .008), (x * .985, .040 + dy, Z - .045), (x, .062 + dy * .4, z - .012)], 5 if not st.lod else 2), Rr))
        if st.lod < 2:                                                          # overhand knot under the beam with two short frayed ends
            K_ = A3([x * .975, .012, Z - .052]); t = np.linspace(0, 2 * pi, 25); k3 = np.stack([(sin(t) + 2 * sin(2 * t)) * .0105, (cos(t) - 2 * cos(2 * t)) * .0105, -sin(3 * t) * .012], 1); o.append(f(k3 @ rotm('x', 90).T + K_, Rr * .95))
            for d, L in ((-.020, .085), (.022, .070)): E = A3([K_, K_ + [d * .7, -.016, -.030], K_ + [d, -.020, -L]]); o.append(f(catmull(E, 4), Rr * .9)); o += [wire([E[2], E[2] + [q * .006, r_ * .005, -.032]], .0016, 3, 'cottoncloth') for q, r_ in ((-1, 0), (0, 1), (1, 0), (0, -1), (.5, .5))] if st.lod == 0 else []
    return join(o).tint(red)
def gongframe(st, X=.52, Z=1.18):
    """stand of a temple gong: posts turned from one piece on runners with bun feet, rounded beam and rail, one carved crest board: closed outline of kanok flames that lean to the middle, raised scrolls and tongues on both faces, thin gold edge"""
    H = st.k == 'H'; L0 = st.lod == 0; wm = 'rubteak' if not H else 'agedteak'; wt = st.pick(A3([.56, .36, .29]), A3([.80, .73, .67]), 1.); o = []; seg = (4, 2, 1)[st.lod]; b_ = .004 if st.lod < 2 else 0.
    def cutout(half, d):                                                        # half outline from the right foot to the middle, mirrored; the bevel carries the gold
        h = A3(half, float); q = np.concatenate([h, (h * [-1, 1])[::-1][1:]]) if abs(h[-1, 0]) < 1e-6 else h; q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > .002]]; p = prism(q, d, b_ * 1.3, wm); i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; ny = np.abs(nz(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))[:, 1]); g_ = (ny > .2) & (ny < .95); c = P; uv = np.stack([c[..., 0], c[..., 2]], -1); s_ = ny <= .2; uv[s_] = np.stack([c[s_][..., 0] + c[s_][..., 2], c[s_][..., 1]], -1); m_ = np.where(g_, mid('oldbrass'), p.m); col = np.ones((len(p.v), 3)) * wt; q2 = p.cp(uv=uv, c=col); gd = Part(q2.v, q2.f[g_], q2.uv[g_], m_[g_], np.ones((len(q2.v), 3)) * st.pick(1.25, .8, 1)); return Part(q2.v, q2.f[~g_], q2.uv[~g_], q2.m[~g_], q2.c) + gd
    V = A3([(.430, .000), (.380, .064), (.312, .104), (.236, .142), (.150, .178), (.062, .216)]); T = A3([(.412, .118), (.338, .176), (.256, .226), (.166, .276), (.078, .326)]); h = []
    for i in range(5): h += [*catmull([V[i], V[i] + [.018, .026], T[i] + [.021, -.042], T[i]], seg)[:-1], *catmull([T[i], T[i] + [-.004, -.046], V[i + 1]], seg)[:-1]]
    h += [*catmull([V[5], (.070, .258), (.036, .322), (0, .392)], seg)]; h[-1] = A3([0., .392]); zb = Z + .066; h = A3(h); q = np.concatenate([h, (h * [-1, 1])[::-1][1:]]); k = len(q); xm = np.minimum.accumulate(q[:, 0]); B = np.c_[xm * .82, np.zeros(k)]; tn_ = nz(np.gradient(q, axis=0)); nn_ = np.stack([-tn_[:, 1], tn_[:, 0]], 1); nn_ = nn_ * np.sign((nn_ * (B + [0, .02] - q)).sum(1, keepdims=True)); I_ = q + nn_ * .0055; I_[:, 1] = np.maximum(I_[:, 1], 0); L_ = lambda a, y: np.stack([a[:, 0], np.full(len(a), y), a[:, 1]], 1); y_ = .016; w_uv = lambda P: np.stack([P[..., 0], P[..., 2]], -1); cr = []      # crest: strips from the foot to the outline, so that every notch stays open
    for s in (-1, 1): P = np.stack([L_(B, s * y_), L_(B * .5 + I_ * .5, s * y_), L_(I_, s * y_)], 1); cr.append(agree(grid(P, wm, w_uv(P)), (0, float(s), 0)).tint(wt * .92)); P = np.stack([L_(I_, s * y_), L_(q, s * (y_ - .004))], 1); cr.append(agree(grid(P, 'oldbrass', w_uv(P)), (0, float(s), 0)).tint(st.pick(1.25, .8, 1)))
    P = np.stack([L_(q, -(y_ - .004)), L_(q, y_ - .004)], 1); cr.append(agree(grid(P, wm, np.stack(np.broadcast_arrays((q[:, 0] + q[:, 1])[:, None], A3([0, .024])), -1)), np.repeat(np.c_[-nn_[:, 0], np.zeros(k), -nn_[:, 1]][:, None], 2, 1)).tint(wt))
    def rel(P, r0, r1, y=.0165, k=6): P = catmull([(x, 0, z) for x, z in P], 3 if L0 else 1); return wire(P, np.interp(np.linspace(0, 1, len(P)), [0, .10, .30, .62, 1], [r0 * .25, r0 * .75, r0, r0 * .7 + r1 * .3, r1]), k if L0 else 4, wm).tint(wt * 1.12).sc(1, 1.25, 1).mv(0, -y, 0)
    def spiral(c, r, a0, w, sgn=1, turns=1.35, tail=None): t = np.linspace(0, 1, 9); a = a0 + sgn * t * turns * 2 * pi; q = [(c[0] + cos(b) * r * (1 - .80 * s_), c[1] + sin(b) * r * (1 - .80 * s_)) for b, s_ in zip(a, t)]; return rel(([tail] if tail is not None else []) + q, w, w * .55)
    if st.lod < 2:
        R_ = []
        for s in (1, -1):
            f = lambda q: (q[0] * s, q[1])
            for i in range(5):
                c = (V[i] + V[i + 1]) / 2; zl = V[i, 1]; R_.append(rel([f(c + [-.012, -.030]), f(c + [.004, .004]), f((c + T[i]) / 2 + [.008, .004]), f(T[i] + [-.001, -.013])], .0105, .0022))      # tongue of the flame
                if i: rr = min(.030, zl * .30); R_.append(spiral(f((c[0] + .012, max(zl * .60, .030))), rr, (0 if s > 0 else pi) + .6 * s, .0092, s, 1.35, f(c + [.022, -.004])))                       # scroll under it
                if i > 1 and L0: R_.append(rel([f(c + [-.030, -.030]), f((c[0] - .036, zl * .55)), f((c[0] - .026, .024)), f((c[0] + .018, .018))], .0085, .0030))
            for w_, z0, z1, r_ in ((.056, .030, .300, .0085), (.034, .046, .232, .0075)): R_.append(rel([(0, z0), (w_ * .8 * s, z0 + .030), (w_ * s, z0 + .085), (w_ * .55 * s, z0 + (z1 - z0) * .68), (0, z1)], r_, r_ * .7))
        R_ += [ball(st, .021, wm, 12 if L0 else 7, 1.).sc(1, .8, 2.6).tint(wt * 1.15).mv(0, -.014, .125)]; j = join(R_); cr += [j, j.rot('z', 180)] if not H else [j, j.rot('z', 180)]
    cr.append(bx(st, .905, .052, .018, .006, wm).tint(wt * .95).mv(0, 0, .006)); o.append(join(cr).mv(0, 0, zb))
    for s in (-1, 1):                                                           # beam ends: one kanok scroll each
        e_ = [(-.030, 0), (.034, 0), (.052, .030), (.050, .066), (.070, .100), (.112, .128), (.078, .134), (.040, .122), (.012, .092), (.002, .050), (-.022, .026)]; q = cutout(catmull([*e_, e_[0]], 2 if L0 else 1)[:-1], .030); q = q + (rel([(.012, .020), (.026, .050), (.024, .084), (.046, .112), (.086, .128)], .0095, .003, .0155) + rel([(.012, .020), (.026, .050), (.024, .084), (.046, .112), (.086, .128)], .0095, .003, -.0155) if st.lod < 2 else Part()); o.append((q if s > 0 else q.sc(-1, 1, 1)).mv(s * (X + .072), 0, zb - .004))
        pr = [(.026, .232), (.034, .245), (.035, .258), (.024, .275), (.0225, .292), (.032, .352), (.037, .420), (.031, .490), (.0235, .535), (.030, .548), (.030, .562), (.0225, .578), (.0245, .690), (.0245, .790), (.0220, .880), (.030, .893), (.030, .907), (.0220, .922), (.031, .970), (.0335, 1.005), (.025, 1.035), (.027, 1.052)]; pr = pr if L0 else pr[::2] + [pr[-1]] if st.lod == 1 else [pr[0], pr[6], pr[13], pr[-1]]; t = outward(turned(st, pr, wm, 0, 22)); t = t.cp(uv=t.uv[..., ::-1]).tint(wt); u = lambda w, h_, z: bx(st, w, w, h_, .007, wm, grain=2).tint(wt).mv(0, 0, z)
        ro = [(.235, .028), (.240, .050), (.215, .066), (.165, .066), (.120, .082), (.070, .100), (0, .104)]; ru = A3([*[(y, z) for y, z in ro], *[(-y, z) for y, z in ro[-2::-1]], (-.130, .028), (-.095, .046), (.095, .046), (.130, .028)]); ru = prism(ru[::1], .072, .005 if st.lod < 2 else 0, wm); ru = ru.cp(uv=boxuv(ru, 0).uv).tint(wt).rot('z', 90); bun = outward(turned(st, [(.020, 0), (.031, .006), (.034, .015), (.028, .026), (.022, .031)], wm, 0, 16)).tint(wt * .9) + agree(ngon(np.c_[cos(np.arange(12) * pi / 6) * .020, sin(np.arange(12) * pi / 6) * .020, np.zeros(12)], wm), (0, 0, -1.)).tint(wt * .7)
        o.append(join([t, u(.060, .140, .165), u(.062, .132, 1.112), ru, bun.mv(0, .195, 0), bun.mv(0, -.195, 0)]).mv(s * X, 0, 0))
    o += [bx(st, 2 * X + .23, .070, .076, .016, wm).tint(wt).mv(0, 0, Z + .030), bx(st, 2 * X - .03, .040, .054, .011, wm).tint(wt).mv(0, 0, .176)]; return join(o)
def beater(st):
    """padded stick: turned handle, head of red cloth bound with cord"""
    H = st.k == 'H'; wt = st.pick(A3([.62, .42, .33]), A3([.80, .73, .67]), 1.); t = outward(turned(st, [(.004, 0), (.012, .003), (.014, .014), (.010, .030), (.0105, .20), (.009, .34), (.011, .46)], 'rubteak' if not H else 'agedteak', 0, 12)); t = t.cp(uv=t.uv[..., ::-1]).tint(wt); a = ball(st, .048, 'cottoncloth', 16, 1.12).tint(hc(st, '#a81e1c')).mv(0, 0, .485); return join([t, a] + ([ringt(st, .0145 + .006 * k, .0022, 'cottoncloth', 14, 4).tint(hc(st, '#d9c8a0')).mv(0, 0, .434 + .003 * k) for k in range(3)] if st.lod < 2 else []))
@asset('Gong', G_, 'ฆ้อง')
def gong(st):
    A0 = A_.gong(st)
    if st.k != 'S':                                                             # the two single lines of the draft go, laid red cords with a knot come
        ce = A0.v[np.where(A0.f < 0, A0.f[:, [2]], A0.f)].mean(1); cx, cz = .0, .69; disc = (st.k != 'H') & (A0.m == mid('gilt')) & (np.hypot(ce[:, 0] - cx, ce[:, 2] - cz) < .40) & (np.abs(ce[:, 1]) < .13); rest_ = ~np.isin(A0.m, [mid(q_) for q_ in ('weave', 'gilt', 'teak', 'cloth')]) & (ce[:, 2] < .30); rp = ~(disc | rest_); A0 = Part(A0.v, A0.f[~rp], A0.uv[~rp], A0.m[~rp], A0.c); bt = beater(st); A0 = A0 + gongframe(st) + (bt.rot('y', -20).mv(.40, -.105, .20) if st.k != 'H' else rest(bt.rot('y', 88)).rot('z', -9).mv(.10, -.36, 0)); lip = lathe([(.36 * .930, -.0815), (.36 * .988, -.0750)], st.n(48, 12), 'gilt', 0, False); lip = (lip if normals(lip)[:, 2].sum() < 0 else lip.flip()).rot('x', 90).mv(0, 0, .69)
        if st.k == 'H':                                                        # the plate of the new gong, dented as one piece with its lip, hanging askew from the last cord
            D = A_.gong(type(st)('N', st.lod)); ce = D.v[np.where(D.f < 0, D.f[:, [2]], D.f)].mean(1); w = (D.m == mid('gilt')) & (np.hypot(ce[:, 0], ce[:, 2] - .69) < .40) & (np.abs(ce[:, 1]) < .13); u_, i_ = np.unique(D.f[w], return_inverse=True); i_ = i_.reshape(-1, 4); n_ = int((u_ < 0).sum()); u_ = u_[n_:]; D = Part(D.v[u_], np.where(D.f[w] < 0, -1, i_ - n_), D.uv[w], D.m[w], D.c[u_] * A3([.62, .66, .68])); lip = A_.dent(st, (D + lip.tint(.6)).mv(0, 0, -.69), .013, 5, 3).mv(0, 0, .69).rot('y', 7).mv(.026, 0, -.03)
        A0 = A0 + gongcords(st) + lip
    p = oldgold(st, A0); b = p.m == mid('oldbrass'); v = p.v; h0 = 1.18 - .36 - .13; x0 = .0 if st.k != 'H' else .110; h0 = h0 if st.k != 'H' else .655; r = np.hypot(v[:, 0] - x0, v[:, 2] - h0); on = np.zeros(len(v), bool); on[np.unique(p.f[b][p.f[b] >= 0])] = True; f = on & (r < .39) & (np.abs(v[:, 1]) < .13); k = np.interp(r, [0, .06, .085, .12, .20, .30, .345, .37], [2.1, 1.9, .75, .55, .72, .62, .95, .8])[:, None] * A3([1.05, 1., .86]); return p.cp(c=np.where(f[:, None], np.minimum(p.c * k * st.pick(1.15, .9, 1), 2.4), p.c))
@asset('DrumPuJa', G_, 'กลองปูจา')
def drumpuja(st): return oldgold(st, A_.drumpuja(st), lacquer='raklac', tint=dict(raklac=hc(st, '#7a2018')))
@asset('LongDrum', G_, 'กลองยาว')
def longdrum(st):
    """klong yao: bottle-shaped trunk of one log, laced hide head with a black paste spot, pleated skirt of red cloth with a gold hem, on a three-legged stand"""
    H = st.k == 'H'; n = 48; pr = spl_([(.118, 0), (.116, .012), (.096, .07), (.070, .16), (.054, .28), (.050, .40), (.058, .50)], 3 if not st.lod else 1); up = spl_([(.058, .53), (.092, .60), (.126, .70), (.140, .80), (.137, .87), (.124, .945)], 3 if not st.lod else 1); red = hc(st, '#6c1f18'); o = [outward(turned(st, pr, 'raklac', 0, n)).tint(red), outward(turned(st, up, 'raklac', 0, n)).tint(red), outward(turned(st, [(.100, .006), (.06, .16), (.045, .30)], 'agedteak', 0, 24), True).tint((.3, .27, .25)), agree(grid(np.stack([ringp(41, .100, .004, 0, 369), ringp(41, .118, .0, 0, 369)], 1), 'agedteak'), (0, 0, -1.))]
    for z, r in ((.012, .1165), (.03, .1115), (.25, .0565), (.42, .0505), (.50, .0590), (.515, .0640), (.53, .0590)): o.append(ringt(st, r, .0036 if abs(z - .515) > .001 else .0075, 'oldbrass' if abs(z - .515) > .001 else 'raklac', 44, 6).tint((1, 1, 1) if abs(z - .515) > .001 else red).mv(0, 0, z))
    o += [lathe([(.129, .900), (.1295, .940), (.1265, .955), (.118, .960), (.05, .9615), (.0008, .9615)], st.n(n, 10), 'paper', 0, False).tint(st.pick((.86, .72, .52), (.5, .42, .32), (1, 1, 1))), cyl(.046, .044, .0035, st.n(24, 8), .001, 'rubber').mv(0, 0, .961), ringt(st, .1295, .0042, 'cottoncloth', 48, 5).tint(hc(st, '#8a7650')).mv(0, 0, .912)]
    m_ = 24 // (1, 2, 4)[st.lod]
    for i in range(m_):
        a = 2 * pi * i / m_; b = a + pi / m_; o.append(wire([(cos(b_) * r, sin(b_) * r, z) for r, z, b_ in ((.133, .912, a), (.146, .80, a + (b - a) * .4), (.132, .70, a + (b - a) * .7), (.098, .605, b), (.066, .535, b))], .0021, 4 if not st.lod else 3, 'cottoncloth').tint(hc(st, '#b09a6a')))
    a = np.linspace(0, 2 * pi, (145 if not st.lod else 25)); P = np.stack([np.stack([cos(a) * (r + w * sin(a * 24)), sin(a) * (r + w * sin(a * 24)), z - w * .4 * cos(a * 5)], 1) for r, z, w in ((.134, .905, .0012), (.153, .84, .0045), (.166, .775, .0075), (.170, .73, .0095))], 1) if True else None
    P[..., 2] = P[..., 2]; c = grid(P, 'cottoncloth'); c = agree(c, P * [1, 1, 0]); o += [(c + c.flip().sc(.988, .988, 1)).tint(hc(st, '#9c2a22')), wire(P[:, -1], .0024, 4, 'oldbrass'), wire(P[:, 2] * A3([1.004, 1.004, 1]), .0014, 3, 'oldbrass'), ringt(st, .1345, .0030, 'oldbrass', 48, 5).mv(0, 0, .902)]
    st_ = join([beam((cos(a_) * .20, sin(a_) * .20, .0), (cos(a_) * .072, sin(a_) * .072, .46), .024, .024, .004, 'agedteak') for a_ in np.arange(3) * 2 * pi / 3 + .5] + [ringt(st, .072, .009, 'agedteak', 28, 7).mv(0, 0, .45)] + [rod(st, (cos(a_) * .150, sin(a_) * .150, .165), (cos(a_ + 2.094) * .150, sin(a_ + 2.094) * .150, .165), .007, 'agedteak', 7) for a_ in np.arange(3) * 2 * pi / 3 + .5]); p = join(o); return fin(st, p.mv(0, 0, .05) + st_ if not H else rest(p.rot('x', 90).rot('z', 35)) + rest(st_.rot('x', 101)).rot('z', -20).mv(.38, .30, 0), 84, .004, (0, 0), 3, .8)
@asset('OfferingTree', G_, 'ต้นผึ้งและต้นเงิน')
def offeringtree(st):
    """ton ngoen / ton phapa of a merit procession: every branch full of pleated paper fans in pairs (plain colours, nothing printed), paper flowers, tinsel and curled ribbons, so that the frame hardly shows; repousse bowl, candles, little tiered parasol"""
    if st.k == 'S': return oldgold(st, A_.offeringtree(st), silver='silverplain')
    H = st.k == 'H'; g = RG(331); Z = 1.55; L0 = not st.lod; o = [A_.silverbowl(st, .19, .17, 72).mv(0, 0, .09), lathe([(.002, 0), (.15, 0), (.155, .015), (.09, .035), (.07, .06), (.10, .09), (.002, .09)], st.n(28, 10), 'gilt', .002, False), cyl(.172, .172, .01, 20, 0, 'soil').tint((1.5, 1.4, 1.2)).mv(0, 0, .235), wire([(0, 0, .1), (0, 0, Z)], [.016, .010], st.n(8, 4), 'gilt')]
    pal = [hc(st, c) * st.pick(1.12, 1, 1) for c in ('#6fae54', '#cf3a2c', '#3f78c4', '#e2608c', '#eda52c', '#f2ead6', '#8a62b8')]; nk = 8 if L0 else 5 if st.lod == 1 else 3
    def fan(r, open_=150.):                                                     # pleated fan, middle bound; both sides are seen
        a = np.radians(np.linspace(-open_ / 2, open_ / 2, nk)); y = .0045 * (np.arange(nk) % 2 * 2 - 1); P = np.stack([np.stack([sin(a) * q, y * q / r, cos(a) * q], 1) for q in (.006, r)], 1); p = grid(P, 'paper'); return p + p.flip().mv(0, -.0014 if normals(p)[:, 1].sum() > 0 else .0014, 0)
    F = [fan(.057), fan(.048, 176)]; Mf, Tf, Cf, Sf = [[], []], [[], []], [[], []], [[], []]; FP, FN, FC = [], [], []; TN, RB = [], []; T_n = 7
    def seat(p, d, i, big=1.):                                                  # one bunch: two fans back to back, a flower in the middle
        c = pal[(i // 3 * 3 + 1) % 7]; c2 = c * .93
        for j, (cc, tl) in enumerate(((c, 26), (c2, -152 + 360))):
            if H and g.random() < .45: continue
            k = j; up = nz(A3([0, 0, 1.]) * (1 if j == 0 else -.55) + d * .55 + g.normal(size=3) * .16); fr = frame(nz(d + g.normal(size=3) * .22), up); M = np.stack([fr[:, 0], fr[:, 2], fr[:, 1]], 1); M = M if np.linalg.det(M) > 0 else M * [-1, 1, 1]; Mf[k].append(M); Tf[k].append(p); Cf[k].append(cc * g.uniform(.85, 1.1)); Sf[k].append(big * g.uniform(.88, 1.1))
        if not (H and g.random() < .5): FP.append(p + d * .012 + [0, 0, .006]); FN.append(d + [0, 0, .5]); FC.append(pal[(4, 5, 6, 1)[i % 4]])
    ii = 0
    for t in range(T_n):
        f = t / (T_n - 1); z = .36 + (Z - .56) * f; R = .37 - .25 * f ** .9; n = 10 - t // 2 - (2 if st.lod else 0)
        for i in range(n):
            if H and g.random() < .22: continue
            a = (i + .5 * (t % 2)) * 2 * pi / n + g.normal() * .05; d = A3([cos(a), sin(a), 0]); dz = -.10 * g.random() if H else .015 * g.normal(); B = catmull([(0, 0, z), d * R * .5 + [0, 0, z + .035], d * R + [0, 0, z + .085 + dz]], 5 if L0 else 1); o.append(wire(B, .0032, 4 if L0 else 3, 'gilt'))
            for q, sc_ in ((1., 1.), (.70, .92), (.42, .80))[:3 if R > .17 else 2]:
                x = B[int(round(q * (len(B) - 1)))]; ii += 1; seat(x, nz(d + [0, 0, .25]), ii, sc_)
            if L0:                                                              # tinsel wound round the branch, curled ribbon at its end
                m = int(R * 80); s_ = g.random(m); c_ = np.stack([np.interp(s_, np.linspace(0, 1, len(B)), B[:, k]) for k in range(3)], 1); TN.append((c_, g.normal(size=(m, 3)), np.full(m, (i + t) % 3)))
            if st.lod < 2 and i % 2 == 0 and not (H and g.random() < .5):
                k = 9 if L0 else 4; u = np.linspace(0, 1, k); e = d * R * 1.02 + [0, 0, z + .080 + dz]; ln = g.uniform(.09, .16); w = nz(np.cross(d, [0, 0, 1.])); ax_ = e + d * (.012 * sin(u * 13 + i))[:, None] + w * (.010 * cos(u * 11 + i))[:, None] - A3([0, 0, 1.]) * (u * ln)[:, None]; P = np.stack([ax_ - w * .0055, ax_ + w * .0055], 1); RB.append(grid(P, 'cottoncloth').tint(pal[(1, 4, 3, 5)[(i // 2 + t) % 4]] * 1.1))
    for k in (0, 1):
        if Mf[k]: o.append(arr(F[k], np.stack(Mf[k]), A3(Tf[k]), np.stack([A3(Sf[k])] * 3, 1), A3(Cf[k])))
    sk = 1 if L0 else 2; o.append(bloom(st, A3(FP)[::sk], A3(FN)[::sk], .019 * (1 if L0 else 1.3), 0, A3(FC)[::sk] * 1.1, 71, .7, 8, .25)); o += RB
    if TN:
        c_, r_, k_ = [np.concatenate(q) for q in zip(*TN)]; r_ = nz(r_); u_ = nz(np.cross(r_, [.2, .3, .9])) * .0014; V = np.stack([c_ - u_, c_ + u_, c_ + u_ + r_ * .021, c_ - u_ + r_ * .021], 1).reshape(-1, 3); Fq = np.arange(len(V)).reshape(-1, 4); tc = np.repeat(A3([hc(st, '#e8c878'), hc(st, '#dfe3e6'), hc(st, '#d0584e')])[k_], 4, 0); uvq = np.tile(A3([[[0, 0], [.01, 0], [.01, .04], [0, .04]]], float), (len(Fq), 1, 1)); one = Part(V, Fq, uvq, np.full(len(Fq), mid('oldbrass')), tc * 1.2); o.append(one + one.flip())
    o += [A_.chatra(st, .085, 3).mv(0, 0, Z - .04)] if not H else [A_.chatra(st, .085, 2).rot('y', 20).mv(0, 0, Z - .04)]; a = np.arange(9) * 2 * pi / 9; o.append(bloom(st, np.c_[cos(a) * .135, sin(a) * .135, np.full(9, .258)], np.c_[cos(a), sin(a), 1 + 0 * a], .032, 0, hc(st, '#dc8a1a'), 72, .8, 10, .3)); o += [A_.candle(st, .010, .12, hc(st, '#e8a21c'), i == 0 or not H, i).mv(.155 * cos(b), .155 * sin(b), .238) for i, b in enumerate((-2.2, -1.57, -.94))]
    return oldgold(st, fin(st, join(o) + tuft(st, .25, 24, .2, 68), 85, .008, (3, 7), 3, .8, dust=.3, toon=None), silver='silverplain')
