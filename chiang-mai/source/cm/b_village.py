"""Mountain villages, Lanna houses and countryside, rebuilt from photographs (December 2026). Takes the place of the drafts of a_village.py for N and H.
Workshop, boards, rails and plants come from a_village.py; what the photographs asked for and was missing stands here first."""
import numpy as np, math, json, os
from .geo import *
from . import kit as K, a_village as V, foam as F
from .assets import asset
from .a_village import *
from .a_village import W, _R, _spans
A3 = lambda *a: np.array(a, float)
DARK = (.92, .77, .68); RED = (1.12, .74, .60); GREY = (1.18, 1.16, 1.12)
# ================================================================== roofs of corrugated cement sheet, gutters, sawn bargeboards
def coverlon(w, S, m='fibrecem', t=(1, 1, 1), len_=1.18, wide=.52, pit=.130, amp=.017, mossy=.35, skin=None, over=.03):
    """corrugated cement sheets (krabueang lon): short sheets in level courses, thick lower edges, each lapped by its neighbour. skin(j, i) -> other material and tint"""
    st, g = w.st, w.g; a0, a1 = float(S.lo(S.cv[-1, 0])), float(S.hi(S.cv[-1, 0])); nc = max(1, round((a1 - a0) / wide)); wd = (a1 - a0) / nc; nr = max(1, round(S.L / len_)); ln = S.L / nr; pit = wd / max(1, round(wd / pit)); th = .007
    if w.lod:
        q = np.linspace(0, S.L, (5, 3)[w.lod - 1]); y = np.linspace(a0, a1, (max(2, round((a1 - a0) / pit) * 2) if w.lod == 1 else 2) + 1); x = S.at(q)[:, 0]; Y = np.clip(y[None], S.lo(x)[:, None], S.hi(x)[:, None]); h = amp * np.cos(np.pi * np.arange(len(y)))[None] * (w.lod == 1) + .02; G = np.stack([S.P(q, Y[:, a], np.broadcast_to(h, Y.shape)[:, a]) for a in range(len(y))], 1); p = grid(G, m, np.stack(np.broadcast_arrays(q[:, None], y[None]), -1)); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w.add(p.tint(t), p.mv(0, 0, -.03).flip().tint(np.asarray(t) * .6)); return
    up, dn, ed = [], [], []; k = max(2, round(wd / pit)) * 5 + 1
    for j in range(nc):
        for i in range(nr):
            qa, qb = max(0, i * ln - .10), (i + 1) * ln + (.02 if i == nr - 1 else 0); y0, y1 = a0 + j * wd - (.03 if j else 0), a0 + (j + 1) * wd + .02; pc = S.P(np.array([(qa + qb) / 2]), (y0 + y1) / 2)
            if S.H and (S.hole(pc[:, 0], pc[:, 1])[0] or g.random() < .05): continue
            q = np.linspace(qa, qb, 4 if S.H or len(S.cv) > 2 else 2); y = np.linspace(y0, y1, k); x = S.at(q)[:, 0]; lo, hi = S.lo(x)[:, None] - over, S.hi(x)[:, None] + over
            if (hi - lo).max() < .05 or y0 > hi.max() or y1 < lo.min(): continue
            Y = np.clip(y[None], lo, hi); s = abs(g.normal()) * st.pick(.007, .03, 0); ro = g.normal() * st.pick(.004, .02, 0); h = amp * np.cos(2 * np.pi * (Y - a0) / pit) + .005 + .004 * (j % 2) + (np.linspace(0, th * 1.7, len(q)) if nr > 1 else 0 * q)[:, None] + g.random() * st.pick(.002, .008, 0)
            if S.H and g.random() < .35: h = h + np.linspace(0, 1, len(q))[:, None] ** 2 * (.03 + .09 * g.random()) * np.clip(.5 + g.choice([-1, 1]) * (y - y.mean()) / wd, 0, 1)[None]
            Q = np.clip(q + s * (q > 0), 0, S.L + .05)[:, None] + ro * (Y - y.mean()); P = np.stack([S.P(np.clip(Q[:, a], 0, S.L + .06), Y[:, a], h[:, a]) for a in range(k)], 1); uv = np.stack([np.broadcast_to(q[:, None], Y.shape), Y], -1) + g.random(2) * 2; mm, tt = (skin(j, i) or (m, t)) if skin else (m, t); c = w.tn(1, .20, np.asarray(tt) / w.t0)[0] * (1 + .12 * vnoise(np.array([[j * .55, i * .7, S.seed]]), 1., 3, 2)[0]); c = c * (.72 if g.random() < .09 else 1) * (1.22 if st.k == 'N' and g.random() < .06 else 1)
            u = grid(P, mm, uv); u = u if normals(u)[:, 2].sum() > 0 else u.flip(); up.append(u.tint(c)); P2 = P - [0, 0, th]; d = grid(P2, mm, uv); dn.append((d.flip() if normals(d)[:, 2].sum() > 0 else d).tint(c * .62))
            e = grid(np.stack([P[-1], P2[-1]]), mm, np.stack([uv[-1], uv[-1] + [.01, 0]])); ed.append((e if normals(e)[:, 0].sum() > 0 else e.flip()).tint(c * .55))
    w.add(join(up), join(dn), join(ed))
    if mossy and w.k != 'S':                                                    # moss starts on the course edges and along the eave
        n = int(S.L * (a1 - a0) * mossy * st.pick(3., 7., 0)); q = (np.floor(g.random(n) ** .7 * nr) + .97) * ln - .05 * g.random(n); y = a0 + (a1 - a0) * g.random(n); y = np.round((y - a0) / pit - .5) * pit + a0 + pit / 2; x = S.at(q)[:, 0]; e = (S.lo(x) < y) & (S.hi(x) > y) & ~S.hole(x, y) & (vnoise(np.stack([y * .6, q * .5, 0 * q + S.seed], 1), 1., 21, 2) > .10); moss(w, S.P(q, y, -.006)[e], .075, flat=.30)
def ridgelon(w, a, b, m='fibrecem', t=(1, 1, 1), r=.20, dep=.11):
    """angular ridge caps, half a metre long, each lapping the next"""
    a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); n = max(1, round(L / (.52 * (1, 2, 9)[w.lod]))); d = (b - a) / L; X = nz(np.cross(d, (0, 0, 1.))); g = w.g; pr = np.array([[-r, -dep], [-r * .42, -.012], [-.035, .030], [.035, .030], [r * .42, -.012], [r, -dep]]); pr = np.r_[pr, (pr - [0, .012])[::-1]]
    for i in range(n):
        if w.k == 'H' and g.random() < .15: continue
        p0, p1 = a + d * (L * i / n - .02), a + d * (L * (i + 1) / n + .03); z = .010 * (i % 2) + g.random() * w.st.pick(.004, .03, 0); w.add(sweep([p0 + [0, 0, z], p1 + [0, 0, z + g.normal() * w.st.pick(.003, .02, 0)]], pr, m, up=(0, 0, 1)).tint(w.tn(1, .22, np.asarray(t) / w.t0)[0]))
def scallop(w, p0, p1, h=.17, cut=.055, pit=.17, th=.024, m=None, t=(1, 1, 1), y=0., cap=True):
    """bargeboard from the ridge p0 to the eave p1 (x, z) in the plane y: straight on top, sawn in half-round lobes below"""
    p0, p1 = A3(*p0), A3(*p1); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = max(1, round(L / pit)); k = (7, 3, 0)[w.lod]
    s = np.linspace(0, L, n * k + 1) if k else A3(0, L); f = (np.abs(np.sin(np.pi * s / (L / n))) ** .7 if k else 0 * s + .6); lo = np.c_[s, -h + cut * (1 - f)]; o = np.r_[[[0, 0]], [[L, 0]], lo[::-1]]; p = prism(o, th * w.th, .003 if not w.lod else 0, m or w.m); an = math.degrees(math.atan2(d[1], d[0]))
    w.add(p.rot('y', -an).mv(p0[0], y, p0[1]).tint(w.tn(1, .10, t)[0]))
    if cap: c = (p0 + p1) / 2; w.box((c[0], y, c[1] + .012), (L, (th + .035) * w.th, .022), rotm('y', -an), m=m, t=np.asarray(t) * .85)
def gutter(w, a, b, r=.065, down=None, zb=.1, m='metal', t=(.40, .43, .45), ends=True, out=(0, 0)):
    """half-round zinc gutter from a to b with a spout pipe at the b end down to zb"""
    a, b = A3(*a), A3(*b); an = np.linspace(0, np.pi, 9 if not w.lod else 4); pr = np.c_[np.cos(an) * r, -np.sin(an) * r]; pr = np.r_[pr, (pr * .90)[::-1]]; w.add(sweep([a, b], pr, m, up=(0, 0, 1)).tint(t))
    if w.lod < 2 and down: c = b if down == 'b' else a; d = nz((a - b if down == 'b' else b - a)); c = c + d * .12; w.add(tube(fillet(np.array([c - [0, 0, r * .8], c + [0, 0, -.22], [c[0] + out[0], c[1] + out[1], c[2] - .22 - np.hypot(*out) * .8], [c[0] + out[0], c[1] + out[1], zb]]), .05, 2), .036, 9, m).tint(np.asarray(t) * .95))
def lonroof(w, hl, hr, zr, el, er, y0, y1, m='fibrecem', t=(1, 1, 1), bt=(1, 1, 1), bm=None, purl=1.0, raf=.62, seed=3, saw=True, ends=(True, True), gut=(True, True), down=('b', 'b'), skin=None, mossy=.35, bh=.17, fas=True, gz=.1, gin=.5, giy=0.):
    """pitched roof of cement sheets, ridge along y. hl, hr: half widths left and right, el, er: eave heights. returns the height of its underside at x"""
    ridge_(w, y0, y1, max(hl, hr), min(el, er), zr); o = []
    for k, (rz, hw, e) in enumerate(((0, hr, er), (180, hl, el))):
        S = Slope(w, [(0, zr), (hw, e)], y0 if rz == 0 else -y1, y1 if rz == 0 else -y0, seed + k)
        with w.at(rz=rz):
            coverlon(w, S, m, t, skin=skin and (lambda j, i, k=k: skin(k, j, i)), mossy=mossy); d = underroof(w, S, raf, (.05, .10), bat=.59, bs=(.05, .035), off=.022, purl=np.arange(S.L - .45, .3, -purl))
            if fas: x = hw - .02; w.beam((x, y0 if rz == 0 else -y1, e - .085), (x, y1 if rz == 0 else -y0, e - .085), .022 * w.th, .14, t=bt, m=bm)
            ya, yb = (y0, y1) if rz == 0 else (-y1, -y0)
            if gut[k]: gutter(w, (hw + .055, ya + .05, e - .035), (hw + .055, yb - .05, e - .055), down=down[k], zb=gz, out=(-gin, giy * (1 if down[k] == 'a' else -1)))
            for f, on in zip((-1, 1), ends):
                if not on: continue
                yy = ya if f < 0 else yb; q0, q1 = (0, zr + .02), (hw + .03, e + .02 - .03 * (zr - e) / hw)
                if saw: scallop(w, q0, q1, bh, m=bm, t=bt, y=yy + f * .012)
                else: w.beam((q0[0], yy + f * .012, q0[1] - bh / 2), (q1[0], yy + f * .012, q1[1] - bh / 2), .024 * w.th, bh, t=bt, m=bm)
        o.append((S, d))
    ridgelon(w, (0, y0 - .03, zr + .03), (0, y1 + .03, zr + .03), m, t); w.run((0, y0 + .04, zr - .15), (0, y1 - .04, zr - .15), .07 * w.th, .14 * w.th, t=(.9, .9, .9))
    def under(x): S, d = o[0] if x >= 0 else o[1]; return float(np.interp(abs(x), S.cv[:, 0], S.cv[:, 1])) - .165
    return under
def pentlon(w, L, zh, zl, out, y=0., m='fibrecem', t=(1, 1, 1), seed=21, legs=None, zp=0., bt=(1, 1, 1), knee=False, raf=.7, x=0., skin=None, ck={}, lath=True, ps=.10, mossy=.35):
    """lean-to in a wall frame: leaves the wall at zh, reaches out to zl over -y. legs: x positions of posts; knee: struts back to the wall"""
    with w.at(x, y, 0, -90):
        S = Slope(w, [(0, zh), (out, zl)], -L / 2, L / 2, seed); coverlon(w, S, m, t, skin=skin, mossy=mossy, **{'len_': min(1.18, max(.7, S.L)), **ck})
        if lath: underroof(w, S, raf, (.045, .08), bat=.59, bs=(.045, .03), off=.022)
        xe = out - .14; ze = float(np.interp(xe, S.cv[:, 0], S.cv[:, 1])) - .15; w.beam((xe, -L / 2 + .04, ze - .05), (xe, L / 2 - .04, ze - .05), .07, .10, t=bt); w.beam((out - .015, -L / 2, zl - .055), (out - .015, L / 2, zl - .055), .022, .10, t=bt)
        for q in (legs if legs is not None else ()): w.box((xe, -q, (zp + ze - .1) / 2), (ps, ps, ze - .1 - zp), t=bt)
        if knee:
            for q in np.linspace(-L / 2 + .15, L / 2 - .15, max(2, round(L / 1.6) + 1)): w.beam((xe, q, ze - .08), (.03, q, zh - max(.55, out * .8)), .06, .07, t=bt)
# ================================================================== Lanna lanterns, cables, goods
KHOM = [(.88, .16, .10), (.50, .22, .55), (.90, .22, .16), (.93, .60, .10), (.62, .74, .16), (.94, .90, .80)]
def khom(w, x, y, z, s=.30, c=None, kind='star', drop=.10, lit=False, tail=1.):
    """northern Thai paper lantern hanging from (x, y, z). star: faceted ball with points; drum: cylinder of cut paper; both with cut-paper ribbons below. s = height of the body"""
    g = w.g; H = w.k == 'H'; c = np.array(KHOM[g.integers(0, 3)] if c is None else c, float) * (.45 if H else 1); r = s * .42; zb = z - drop; w.add(strands([[(x, y, z), (x + .002, y, z - drop * .5), (x, y, zb)]], .0025, 'rubber', 3)); go = A3(.92, .72, .28) * (.5 if H else 1); q = []; n = 8 if w.lod < 2 else 6
    if kind == 'star': pr = [(r * .42, 0), (r * .46, -s * .06), (r * .98, -s * .34), (r * .98, -s * .66), (r * .46, -s * .94), (r * .42, -s)]
    else: pr = [(r * .62, 0), (r * .66, -s * .04), (r * .66, -s * .96), (r * .62, -s)]
    b = lathe(pr[::-1], n, 'paper', cap=False); q.append(b.tint(c)); k = 1 if kind == 'star' else 3
    for a, h in ([(.985, -.34), (.985, -.66), (.47, -.06), (.47, -.94)] if kind == 'star' else [(.67, -.06), (.67, -.5), (.67, -.94)]): q.append(lathe([(r * a * .99, h * s - s * .018), (r * a * 1.03, h * s - s * .018), (r * a * 1.03, h * s + s * .018), (r * a * .99, h * s + s * .018)], n, 'paper', cap=False).tint(go))
    if w.lod < 2:
        m = 8; a = (np.arange(m) + .5) * 2 * np.pi / m; R0 = r * (.46 if kind == 'star' else .66)
        for zz, d, l in ((0, 1, .20), (-s, -1, .16)):                           # pointed crown above, points below
            P = np.stack([np.c_[np.cos(a - .36) * R0, np.sin(a - .36) * R0, 0 * a + zz], np.c_[np.cos(a + .36) * R0, np.sin(a + .36) * R0, 0 * a + zz], np.c_[np.cos(a) * R0 * 1.35, np.sin(a) * R0 * 1.35, 0 * a + zz + d * l * s]], 1); p = Part(P.reshape(-1, 3), np.c_[np.arange(m * 3).reshape(-1, 3), np.full(m, -1)], np.tile([[0, 0], [.05, 0], [.02, .05], [0, 0]], (m, 1, 1)).astype(float), mid('paper')).tint(go if d > 0 else c); q += [p, p.sc(.995).flip()]
        nt = (8, 5)[w.lod]; a = np.arange(nt) * 2 * np.pi / nt; L = s * (.95 + .25 * g.random(nt)) * tail; u = np.linspace(0, 1, 4); wd = s * .055; sw = g.normal(size=nt) * .03
        for i in range(nt):                                                     # ribbons
            if H and g.random() < .5: continue
            e = A3(-math.sin(a[i]), math.cos(a[i]), 0); o = A3(math.cos(a[i]), math.sin(a[i]), 0); C = o * (R0 * .92) + np.outer(u, [sw[i], sw[i] * .6, -L[i]]) + np.outer(np.sin(u * 5 + i) * .012, o) + [0, 0, -s * 1.0]; P = np.stack([C - e * wd * (1 - .3 * u[:, None]), C + e * wd * (1 - .3 * u[:, None])], 1); p = grid(P, 'paper'); q += [p.tint(c if i % 2 else go), p.mv(*(o * -.0015)).flip().tint(c if i % 2 else go)]
    if lit: q.append(lathe([(.001, -s * .3), (r * .22, -s * .4), (r * .22, -s * .6), (.001, -s * .7)], 8, 'glowcold' if H else 'glow', cap=False)); w.nl += 1
    w.add(join(q).rot('z', g.random() * 45).rot('x', g.normal() * w.st.pick(2, 8, 0)).rot('y', g.normal() * w.st.pick(2, 8, 0)).mv(x, y, zb))
def khomrow(w, a, b, n, s=.28, cols=None, kind='star', sag=.05, jit=.0, lit=None, tail=1.):
    """row of lanterns on a wire; lit: index of the one that burns"""
    a, b = A3(*a), A3(*b); u = np.linspace(0, 1, 9); P = a + (b - a) * u[:, None] - np.outer(4 * u * (1 - u), [0, 0, sag]); w.add(strands([P], .003, 'rubber', 3)); cols = cols or KHOM[:3]
    for i in range(n):
        if w.k == 'H' and w.g.random() < .4 and i != (lit or 0): continue
        q = (i + .5 + jit * w.g.normal()) / n; khom(w, *(a + (b - a) * q - [0, 0, sag * 4 * q * (1 - q)]), s * (.92 + .16 * w.g.random()), cols[i % len(cols)], kind, .05 + .06 * w.g.random(), lit=(i == (lit or 0)) if w.k == 'H' else False, tail=tail)
def cable(w, P, r=.009, c=(.11, .11, .11), sag=0., n=9):
    P = np.asarray(P, float)
    if len(P) == 2: u = np.linspace(0, 1, n); P = P[0] + (P[1] - P[0]) * u[:, None] - np.outer(4 * u * (1 - u), [0, 0, sag])
    if w.lod < 2: w.add(strands([P], r, 'rubber', 5 - w.lod, np.array([c]) * 1.5))
def pvc(w, P, r=.022, c=(.16, .46, .78)):
    """blue plastic water pipe with sockets at the bends: on nearly every house"""
    if w.lod > 1: return
    P = np.asarray(P, float); c = np.array(c) * w.st.pick(1, .55, 1); w.add(tube(fillet(P, .035, 2), r, 9 if not w.lod else 5, 'plastic').tint(c))
    if w.lod == 0:
        for i in range(1, len(P) - 1): w.add(*[tube([P[i] + nz(P[j] - P[i]) * .03, P[i] + nz(P[j] - P[i]) * .085], r * 1.22, 9, 'plastic').tint(c * .95) for j in (i - 1, i + 1)])
def shakes(w, x0, x1, z0, z1, ops=(), y=0., m='silverwood', t=(1, 1, 1), ex=.17, wd=.11, j=.22, top=None, lich=.0):
    """wall clad in split wooden shingles: silver-grey, curled edges, dark gaps; lich: share with yellow-green lichen near the ground"""
    g = w.g; k = (1, 1.8, 5)[w.lod]; nr = max(1, round((z1 - z0) / (ex * k))); ex = (z1 - z0) / nr; C, S, R, T = [], [], [], []
    for r in range(nr):
        n = max(1, round((x1 - x0) / (wd * k))); b = .5 + 1.0 * g.random(n); e = x0 + np.r_[0, b.cumsum()] / b.sum() * (x1 - x0); xc, wx = (e[1:] + e[:-1]) / 2, np.diff(e); z = z0 + (r + .5) * ex; q = np.ones(n, bool)
        for o in ops: q &= ~((xc > o[0] - .01) & (xc < o[1] + .01) & (z > o[2]) & (z < o[3]))
        if top: q &= np.array([z < top(a) for a in xc], bool)
        q &= g.random(n) > w.st.pick(.012, .09, 0); f = np.where(g.random(n) < .22, .55 + .2 * g.random(n), .88 + .42 * g.random(n)); c = f[:, None] * np.array([.90, .98, 1.08]) * (1 + (g.random((n, 1)) - .5) * np.array([.18, .02, -.16])); li = g.random(n) < lich * np.clip(1.25 - (z - z0) / .75, 0, 1); c[li] = c[li] * .45 + np.array([.70, .72, .28]) * .75
        C.append(np.c_[xc, y + .004 + .012 * g.random(n), z + .02 + g.normal(size=n) * .012][q]); S.append(np.c_[wx - .008 - .008 * g.random(n), np.full(n, .011), np.full(n, ex * 1.5)][q]); R.append(rots('y', g.normal(size=q.sum()) * w.st.pick(1.0, 3, 0)) @ rots('x', 2.8 + 1.5 * g.random(q.sum())) @ rots('z', g.normal(size=q.sum()) * 2.2)); T.append(c[q])
    if C: w.boxn(np.concatenate(C), np.concatenate(S), np.concatenate(R), m=m, t=np.concatenate(T) * np.asarray(t), j=j * .6, b=0)
def lattice(w, x0, x1, z0, z1, sp=.085, y=0., t=(1, 1, 1), m=None, th=.008, wd=.020, sq=True):
    """band of crossed laths: square, or on the diagonal"""
    sp = sp * (1, 2, 6)[w.lod]
    if sq:
        X = np.arange(x0 + sp / 2, x1, sp); Z = np.arange(z0 + sp / 2, z1, sp); w.boxn(np.c_[X, 0 * X + y, 0 * X + (z0 + z1) / 2], (wd, th, z1 - z0), m=m, t=t, b=0); w.boxn(np.c_[0 * Z + (x0 + x1) / 2, 0 * Z + y - th, Z], (x1 - x0, th, wd), m=m, t=t, b=0)
    for z in (z0, z1): w.box(((x0 + x1) / 2, y - .004, z), (x1 - x0, .04, .045), m=m, t=t)
def walls(w, hx, hy, z, tops, ops={}, fn=boards, t=(1, 1, 1), m=None, sides=(0, 1, 2, 3), corner=.13, sill=True, plate=True, **k):
    """four walls round a storey: tops[side] height or function of x over z; ops[side] list of (a, b, za, zb)"""
    for s in sides:
        L = hx if s in (0, 2) else hy; tp = tops[s] if isinstance(tops, (dict, list, tuple)) else tops
        with w.side(s, hx, hy, z):
            fn(w, -L, L, 0., tp, ops.get(s, ()), t=t, m=m, **k)
            if sill: [w.box(((a + b) / 2, -.004, .06), (b - a, .05, .13), t=t, m=m) for a, b in gaps(-L, L, [o for o in ops.get(s, ()) if o[2] < .05])]
            if plate and not callable(tp): w.box((0, -.004, tp - .06), (2 * L, .05, .11), t=t, m=m)
    if corner:
        for sx in (-1, 1):
            for sy in (-1, 1): h = tops[0 if sy < 0 else 2] if isinstance(tops, (dict, list, tuple)) else tops; h = h(sx * (hx - .03)) if callable(h) else h; w.box((sx * (hx - corner * .32), sy * (hy - corner * .32), z + h / 2), (corner, corner, h), t=np.asarray(t) * .92, m=m)
def gaps(a, b, ops):
    """what is left of a..b outside the openings"""
    I = [(a, b)]
    for o in ops: I = [q for lo, hi in I for q in ((lo, min(hi, o[0])), (max(lo, o[1]), hi)) if q[1] - q[0] > .03]
    return I
def sash(w, xa, xb, za, zb, n=2, bars=(1, 3), t=(1, 1, 1), m=None, open_=(), curtain=True, f=.05, glass=(.55, .60, .60), y=0.):
    """row of n glazed casements with glazing bars; open_: indices that stand open outwards"""
    frame_(w, xa, xb, za, zb, .10, .06, t=t, m=m); lw = (xb - xa) / n; h = zb - za
    for i in range(n):
        o = i in open_; hinge = xa + lw * (i + (i % 2)); sg = 1 if i % 2 == 0 else -1; a = (-(60 + 50 * w.g.random()) if o else 0) * sg
        with w.at(hinge, y - .02, za, a):
            c = sg * lw / 2; w.boxn([(sg * f / 2, 0, h / 2), (sg * (lw - f / 2), 0, h / 2)], (f, .034, h - .01), t=t, m=m); w.boxn([(c, 0, f / 2), (c, 0, h - f / 2)], (lw - 2 * f, .034, f), t=t, m=m)
            for k in range(1, bars[0] + 1): w.box((sg * (f + (lw - 2 * f) * k / (bars[0] + 1)), 0, h / 2), (.018, .024, h - 2 * f), t=t, m=m)
            for k in range(1, bars[1] + 1): w.box((c, 0, f + (h - 2 * f) * k / (bars[1] + 1)), (lw - 2 * f, .024, .018), t=t, m=m)
            if w.k != 'H' or w.g.random() < .5: w.box((c, .004, h / 2), (lw - 2 * f, .005, h - 2 * f), m='glass', t=glass, b=0, j=.05)
        if not o or w.k == 'H': pass
    warm(w, xa, xb, za, zb, .26) if curtain else None
    w.box(((xa + xb) / 2, .5, (za + zb) / 2), (xb - xa + .5, .02, h + .4), t=(.10, .09, .08), b=0)
def panes(w, xa, xb, za, zb, n, y=0., t=(1, 1, 1), m=None, cols=((.03, .12, .42), (.05, .28, .09), (.03, .12, .42), (.42, .17, .02), (.16, .30, .42))):
    """row of small coloured glass lights under the eave, one missing here and there"""
    e = np.linspace(xa, xb, n + 1); w.boxn([(a, y, (za + zb) / 2) for a in e], (.05, .06, zb - za), t=t, m=m); w.boxn([((xa + xb) / 2, y, z) for z in (za, zb)], (xb - xa + .05, .065, .045), t=t, m=m)
    for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
        if w.k == 'H' and w.g.random() < .5: w.box(((a + b) / 2, y + .3, (za + zb) / 2), (b - a, .01, zb - za), t=(.1, .1, .1), b=0); continue
        w.box(((a + b) / 2, y + .010, (za + zb) / 2), (b - a - .05, .006, zb - za - .04), m='plastic', t=np.array(cols[(i * 2 + i // 3) % len(cols)]) * w.st.pick(1, .5, 1), b=0, j=.2)
def tarp(w, P, c=(.12, .36, .70), th=.004, m='plastic'):
    """sheet through the points P (n, k, 3), seen from both sides"""
    p = grid(np.asarray(P, float), m); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); c = np.array(c) * w.st.pick(1, .5, 1); w.add(p.tint(c), p.mv(0, 0, -th).flip().tint(c * .75))
def greens(w, a, b, n, s=(.3, .6), kinds=('bush', 'fern', 'blade', 'taro'), z=0., j=.12, t=None):
    """bed of plants along a line at the foot of a wall"""
    a, b = A3(*a), A3(*b); n = n if w.lod < 2 else n // 3
    for i in range(n):
        p = a + (b - a) * (i + .5) / n + np.r_[w.g.normal(size=2) * j, 0][:len(a)]
        with w.at(p[0], p[1], (p[2] if len(p) > 2 else z), w.g.random() * 360): plant(w, kinds[w.g.integers(0, len(kinds))], s[0] + (s[1] - s[0]) * w.g.random(), t, i % 2)
def aged(w, n=26, lo=.3, L=(.3, 1.6)):
    """abandoned: creepers from the eaves, moss and dead leaves at the feet"""
    if w.k != 'H': return
    growhouse(w, n)
# ================================================================== Mae Kampong
def gabboards(w, hw, z0, top, y=0., t=(1, 1, 1), m=None, bw=.17, ops=(), batten=True):
    """vertical boards of a gable triangle from z0 up to the roof, cover strips on the joints"""
    X = np.linspace(0, hw, 80); k = np.array([top(x) > z0 + .06 for x in X]); h = X[k][-1] if k.any() else .1; boards(w, -h, h, z0, lambda x: max(top(x) - .015, z0 + .02), ops, bw, y=y, t=t, m=m, batten=batten)
def meter(w, x, z, y=0.):
    """electricity meter with its cable, on a wall"""
    if w.lod > 1: return
    w.box((x, y - .05, z), (.13, .09, .19), m='plastic', t=(.42, .44, .43)); w.add(lathe([(.001, .055), (.045, .045), (.058, .0)][::-1], 12, 'glass', cap=False).rot('x', 90).mv(x, y - .095, z + .03)); w.box((x, y - .02, z), (.24, .03, .34), t=(1.1, 1.05, 1.)); cable(w, [(x + .03, y - .03, z + .10), (x + .05, y - .03, z + .6), (x + .04, y - .03, z + 1.5)], .010)
@asset('MaeKampong_House_A', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 1')
def houseA(st):
    """Photographs: thethaiger.com guide to Mae Kampong, street views "3-1" (dark house on the left) and "3-2" (house on the right), village from above "4-1" and travelens "16_Chris" (roofs)
    - two full storeys, closed below, no stilts to be seen from the lane; gable to the street, long eave side with a gallery
    - roof: one low ridge, pitch about 27 degrees, sheets of corrugated cement gone brown-grey to black (#6b655d, streaks #36322d), ridge caps in short angular pieces, moss on the laps
    - bargeboards pale orange-brown (#9a6a3a), lower edge sawn in small lobes; eaves stand out .85 m, dark rafters under them, zinc gutter with a pipe
    - gable triangle: vertical boards with cover strips, redder (#6e3f2e) than the wall; under it a narrow pent roof of the same sheets across the whole front
    - walls: upright boards about 19 cm wide, almost black-brown (#3f2b21), single newer ones among them; wide row of glazed casements with small panes above
    - eave side: gallery about 1 m deep, rail of crossed laths, paper lanterns red and purple, orange dish
    - below: lean-to of rusty red sheet on thin posts, folding boards, bench, firewood, pots, blue water pipe, electricity meter
    - height to eave : ridge about 1 : 1.42; storeys 2.4 and 2.2 m; front 5.8 m, depth 6.8 m
    - damp foot, concrete slab with a green edge"""
    w = W(st, 101, t=DARK); g = w.g; hx, hy, z0, z1, zp = 2.9, 3.4, .16, 2.62, 4.62; xb = 1.85; sl = .51; zr = 4.98 + hx * sl; ov = .88; e = zr - (hx + ov) * sl; k = w.th; BT = A3(1.75, 1.22, .78)
    un = lonroof(w, hx + ov, hx + ov, zr, e, e, -hy - .85, hy + .7, bt=BT / 1., seed=31, down=('b', 'a'), gz=.05, gin=ov - .02, giy=.62); w.top = lambda x, y: un(x); w.hx, w.hy, w.z1, w.yf = hx, hy, z1, -hy
    w.box((0, 0, z0 / 2), (2 * hx + .3, 2 * hy + .3, z0), m='concrete', t=(.74, .72, .67), b=.02); w.box((-.05, 0, z1 - .10), (2 * hx - .1, 2 * hy - .06, .05), t=(.8, .8, .8))
    for s in range(4):                                                          # skirt boards close the depth of the floor between the storeys
        L = hx if s in (0, 2) else hy
        with w.side(s, hx, hy, z1): flooredge(w, L, t=(1.05, .98, .92))
    # upper storey: room x -hx..xb, gallery to the right of it
    F = [(-2.35, .05, .92, 1.72)]; h = zp - z1; topu = lambda x: un(x) - z1
    with w.at(0, -hy, z1):
        ops = F + [(.75, 1.45, .85, 1.72)]; boards(w, -hx, xb, 0, h + .02, ops, t=(1, 1, 1)); sash(w, *F[0], 4, (1, 3), open_=(1,), t=(1.3, 1.2, 1.1)); window(w, *ops[1], (118, 112), t=(1.15, 1.05, 1.)); w.box(((xb - hx) / 2, -.006, .07), (hx + xb, .06, .16)); w.box((0, -.004, h - .02), (2 * hx + .1, .07, .15)); gabboards(w, hx - .02, h + .06, topu, 0., (1.45, .98, .82), batten=True); pentlon(w, 2 * hx + .75, h + .42, h + .08, .78, y=-.012, bt=BT * .8, seed=33, raf=.9, mossy=.6)
        w.boxn([(0, -.02, h + .92), (0, -.02, h + .92 + .30)], (.62, .03, .03), t=(1.2, 1, .9)); w.boxn([(x, -.02, h + 1.07) for x in (-.31, 0, .31)], (.03, .03, .30), t=(1.2, 1, .9))
    with w.at(0, hy, z1, 180): Wb = [(-1.2, -.3, .85, 1.72), (1.2, 2.1, .85, 1.72)]; boards(w, -xb, hx, 0, h + .02, Wb); [window(w, *o, (100 + 40 * i, 120)) for i, o in enumerate(Wb)]; w.box((0, -.004, h - .02), (2 * hx + .1, .07, .15)); gabboards(w, hx - .02, h + .06, topu, 0., (1.05, 1, .95), batten=False); w.box(((hx - xb) / 2, -.006, .07), (hx + xb, .06, .16))
    zl = un(hx) - z1 - .01
    with w.side(3, hx, hy, z1): Wl = [(-2.2, -1.2, .85, 1.72), (1.0, 2.0, .85, 1.72)]; boards(w, -hy, hy, 0, zl, Wl); [window(w, *o, (150, 100)) for o in Wl]; w.box((0, -.006, .07), (2 * hy, .06, .16)); w.box((0, -.004, zl - .08), (2 * hy, .06, .13))
    zi = un(xb) - z1 - .01
    with w.side(1, xb, hy, z1): D_ = (-.5, .5, 0, 1.92); Wg = [(-2.5, -1.4, .85, 1.72), (1.4, 2.5, .85, 1.72)]; boards(w, -hy, hy, 0, zi, Wg + [D_], t=(1.05, 1, .95)); [window(w, *o, (155, 160)) for o in Wg]; door(w, *D_, (100, 75), 'panel', t=(1.2, 1.05, 1.))
    # gallery: joists run out, posts to the eave, crossed rail, lanterns
    xg = hx + .12; deck(w, xb, xg, -hy + .02, hy - .02, z1 + .01, .16, .03, 'y', .6, None, t=(1.1, 1.05, 1.)); zq = un(xg - .06); Y = np.linspace(-hy + .07, hy - .07, 5)
    for y in Y: w.box((xg - .06, y, (z1 + zq) / 2 - .12), (.11, .11, zq - z1 + .24)); w.beam((0, y, z1 - .16), (xg + .10, y, z1 - .16), .09, .16)
    w.beam((xg - .06, -hy - .1, zq - .07), (xg - .06, hy + .1, zq - .07), .09, .13); rail(w, (xg - .06, -hy + .07, z1), (xg - .06, hy - .07, z1), .92, 'x', 1.7, t=(1.15, .92, .86), ends=(False, False)); [rail(w, (xb, s * (hy - .07), z1), (xg - .06, s * (hy - .07), z1), .92, 'x', 1.7, t=(1.15, .92, .86), ends=(False, False)) for s in (-1, 1)]
    khomrow(w, (xg - .04, -hy + .1, zq - .14), (xg - .04, hy - .1, zq - .14), 9, .27, KHOM[:3]); pots(w, (xg + .02, -2.9), (xg + .02, -.6), 5, z1 + .945, (.24, .36)); dish(w, xg + .30, 1.75, z1 + .95, 60); w.beam((xg, 1.75, z1 + .60), (xg + .32, 1.75, z1 + .60), .04, .04, m='steel')
    washing(w, (xb + .55, .8, z1 + 1.75), (xb + .55, 3.1, z1 + 1.72), 4); bulb(w, xb + .5, 0, un(xb + .5) - .06, .3, lit=True, shade=False); sandals(w, xb + .3, -.1, z1 + .02, 90, 1)
    # ground storey: closed boards on a low cement wall, lean-to in front
    H = z1 - .26 - z0; low = .42; ops = {0: [(-2.45, -1.0, low + .45, 1.85), (-.35, .85, 0, 2.02), (1.45, 2.45, .95, 1.80)], 1: [(-2.6, -.6, 0, 2.0), (1.1, 2.1, .95, 1.75)], 2: [(-.4, .5, 0, 1.95), (1.4, 2.3, 1.0, 1.75)], 3: [(-1.6, -.6, 1.0, 1.75), (1.4, 2.4, 1.0, 1.75)]}
    for s in range(4):
        L = hx if s in (0, 2) else hy
        with w.side(s, hx, hy, z0):
            for a, b in gaps(-L, L, [o for o in ops[s] if o[2] < .05]): w.box(((a + b) / 2, .05, low / 2), (b - a, .14, low), m='concrete', t=(.70, .68, .62), b=.012); boards(w, a, b, low, H, ops[s], t=(1.02, 1, .98), bw=.21)
            for a, b, za, zb in ops[s]:
                if za < .05: boards(w, a - .02, b + .02, zb + .02, H, bw=.2)
            w.box((0, -.01, H - .03), (2 * L + .1, .10, .16))
    with w.side(0, hx, hy, z0):
        a = ops[0]; sash(w, *a[0], 3, (0, 2), t=(1.2, 1.1, 1.)); door(w, *a[1], (100, 86), 'panel', t=(1.2, 1.0, .9)); window(w, *a[2], (150, 140), 'panel'); RUST = (1.05, .62, .46)
        pentlon(w, 2 * hx + .3, H - .05, H - .55, 1.55, y=-.02, m='zinc', t=st.pick(RUST, (.8, .5, .4), RUST), seed=36, legs=(-2.75, .95, 2.8), ps=.085, bt=(1, 1, 1), zp=-.12, ck=dict(pit=.076, amp=.010, wide=.72, len_=1.7), mossy=.1); meter(w, 1.15, 1.75)
        with w.at(-1.72, -.46, -.16): firewood(w, 1.35, .82, .40)
        with w.at(1.9, -.42, 0): bench(w, 1.25); basket(w, .3, 0, .42, .15, .18, ('paper', (.9, .45, .15)))
        jar(w, -.72, -.32, -.0, .22, .46); dipper(w, -.72, -.32, .52, 30); sandals(w, .1, -.42, .0, 0, 2, .28); broom(w, (1.05, -.06, 1.3), (1.16, -.24, .02)); bulb(w, .3, -.75, H - .28, .28, lit=w.k != 'H'); [khom(w, x, -1.36, H - .62, .26, KHOM[i % 3], drop=.05) for i, x in enumerate((-2.3, -1.2, .1, 1.9))]
        pots(w, (-2.7, -1.62), (-1.4, -1.62), 4, -.16, (.34, .55)); pots(w, (1.3, -1.62), (2.75, -1.62), 4, -.16, (.34, .6))
    with w.side(1, hx, hy, z0):                                                 # half open store under the gallery
        a = ops[1]; w.box((-1.6, .9, 1.0), (2.2, .03, 2.0), t=(.35, .32, .30), b=0); frame_(w, *a[0], .12, .08, False); [w.box((x, -.03, 1.0), (.62, .035, 1.96), t=(1.05, 1, .95)) for x in (-2.9, -.28)]; window(w, *a[1], (140, 130)); [(w.box((-1.6, .44, z), (1.9, .26, .025)), rowgoods(w, -2.48, -.72, .34, z + .013, kd, sd, 2, 0)) for z, kd, sd in ((.86, ('coffee', 'honey', 'tea'), 71), (1.26, ('fruit', 'tin', 'snack'), 72), (1.66, ('tea', 'coffee', 'herb'), 73))]; w.box((-1.6, .22, .38), (1.9, .55, .06), t=(1.2, 1.1, 1.)); w.boxn([(x, .22, .18) for x in (-2.4, -.8)], (.08, .5, .34)); [basket(w, x, .2, .41, .19, .16, f) for x, f in ((-2.15, ('villeaf', (.6, .8, .5))), (-1.6, ('paper', (.85, .5, .2))), (-1.05, ('paper', (.8, .75, .5))))]
        pvc(w, [(3.15, -.05, .05), (3.15, -.05, 2.02), (.75, -.05, 2.06), (.75, -.05, 2.24)]); pvc(w, [(.75, -.05, 2.06), (-3.3, -.05, 2.12)], .018); tarp(w, [[(x, y, z + .03 * math.sin(x * 4 + y * 3)) for y, z in ((-.02, 2.02), (-.5, 1.93), (-1.0, 1.72))] for x in np.linspace(-2.75, -.45, 7)], (.12, .34, .62)); [w.beam((x, -.02, 2.0), (x, -.98, 1.68), .03, .04) for x in (-2.7, -.5)]
    with w.side(2, hx, hy, z0): door(w, *ops[2][0], (70,), 'board'); window(w, *ops[2][1], (130, 100)); jar(w, 1.2, -.35, -.16, .30, .62)
    with w.side(3, hx, hy, z0): [window(w, *o, (120, 135)) for o in ops[3]]
    greens(w, (-hx - .28, -2.9), (-hx - .28, 2.9), 8, (.25, .5)); greens(w, (hx + .25, 1.3), (hx + .25, 3.2), 4, (.25, .45)); moss(w, np.c_[g.choice([-1, 1], 40) * (hx + .13), (g.random(40) * 2 - 1) * hy, z0 - .02 - .1 * g.random(40)], .09)
    cable(w, [(hx - .2, -hy - .82, zr - 1.7), (.3, -hy - .84, zr - .55)], sag=.08); aged(w, 34); debris(w, hx + .6, -hy - 1.0, 8, .9); return finw(w, [(3.3, 4.75, .48), (1.2, 2.45, .42)], lean=(.024, -.012), sag=.20, H=6.6, col=(hx + .8, -hy - .7, 3.2, .95))
def lonroofx(w, hf, hb, zr, ef, eb, xl, xr, **k):
    """the same roof with the ridge along x: hf, hb half depths in front and behind, ef, eb eave heights, from xl to xr. returns the underside height at y"""
    with w.at(rz=90): un = lonroof(w, hf, hb, zr, ef, eb, -xr, -xl, **k)
    return un
def grainz(p):
    """picture laid along the height of an upright board: the grain runs up every picket, whatever its outline"""
    f = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[f]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); sd = np.abs(n[:, 0]) > np.abs(n[:, 1]); return p.cp(uv=np.stack([P[..., 2], np.where(sd[:, None], P[..., 1] + .31, P[..., 0])], -1))
def slats(w, x0, x1, z0, z1, sp=.115, wd=.06, y=0., t=(1, 1, 1), m=None, bent=False):
    """open band of upright slats; bent: crooked branches in place of slats"""
    sp = sp * (1, 1.7, 5)[w.lod]; n = max(1, round((x1 - x0) / sp)); x = x0 + (np.arange(n) + .5) / n * (x1 - x0); k = w.g.random(n) > w.st.pick(0, .2, 0); x = x[k]; n = len(x)
    if bent: u = np.linspace(0, 1, 5); P = np.stack([x[:, None] + w.g.normal(size=(n, 5)) * .022, y + w.g.normal(size=(n, 5)) * .01, np.broadcast_to(z0 + (z1 - z0) * u, (n, 5))], -1); w.add(strands(P, .011 + .006 * w.g.random((n, 1)), 'bark', 5, w.tn(n, .2, (1.2, 1.05, .9) / w.t0)))
    else: w.boxn(np.c_[x, 0 * x + y, 0 * x + (z0 + z1) / 2], (wd, .022, z1 - z0), t=t, m=m)
def bigbulb(w, x, y, z, r=.035):
    """clear bulb in a black holder, on a festoon"""
    if w.lod < 2: w.add(lathe([(.016, 0), (.018, -.05)][::-1], (14, 8)[w.lod], 'rubber').mv(x, y, z))
    w.add(lathe([(a, b - .046) for a, b in bulbshape(r, 2.3 * r, (7, 3, 2)[w.lod], .014 / r)], (24, 9, 5)[w.lod], 'glass' if w.k == 'H' and w.nl else 'glow', cap=False).mv(x, y, z)); w.nl += 1
def festoon(w, P, n, r=.035):
    P = resample(catmull(A3(*P), 6), 4 * n + 1); w.add(strands([P], .006, 'rubber', 4)); [bigbulb(w, *P[4 * i + 2], r) for i in range(n) if w.k != 'H' or w.g.random() < .5]
def wboard(w, t, W_, H_, lc=(1, .95, .84), bt=(1, 1, 1), m=None, th=.03):
    """sawn sign board with painted word, centred, looking to -y"""
    w.box((0, 0, 0), (W_, th, H_), t=bt, m=m, b=.006); h = min(H_ * .62, W_ * .84 / LET[t][4]); word(w, t, h, 0, 0, -th / 2 - .002, lc)
def roundsign(w, t, r=.32, c=(.92, .90, .82), lc=(.16, .30, .12), rim=(.35, .24, .16), n=28):
    """round board with a painted rim, looking to -y"""
    n = (n, 16, 10)[w.lod]; w.add(lathe([(.001, -.016), (r, -.016), (r, .016), (.001, .016)], n, 'paint', cap=False).tint(c).rot('x', 90), lathe([(r * .93, .014), (r * .93, .022), (r * 1.02, .022), (r * 1.02, -.018), (r * .98, -.018)], n, 'paint', cap=False).tint(rim).rot('x', 90)); word(w, t, min(r * .8, r * 1.5 / LET[t][4]), 0, 0, -.019, lc)
@asset('MaeKampong_House_B', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 2')
def houseB(st):
    """Photograph: travelens "11_Village" (house on the right, over the stream); heights worked out from its vanishing point
    - gable end to the stream, ridge a little off the middle, very low pitch, about 17 degrees; two storeys of 2.2 and 1.95 m at the corner, 3.1 m in the middle
    - the house stands on thin dark posts at the edge of the water; the upper storey stands out about .3 m over the lower one
    - upper storey: level overlapping boards about 15 cm, oiled teak, honey to orange (#c07a30); lower storey: the same boards with wavy sawn edges, red-brown (#8f4526)
    - verge almost without overhang, red-brown metal cap; on the right the eave stands far out on bare rafters, zinc gutter and pipe at the corner
    - the triangle above the windows is boxed out by .3 m, with a plain soffit and beam ends; two small louvred vents high up
    - one row of windows under it: frames of pale teak, clear panes, some leaves open, white curtain
    - under the jetty an open band about .45 m high: crooked branches to the left, upright slats to the right with small black cards between them
    - two little boarded shutters in the lower wall; white place name on the right-hand side
    - right side: porch roof of pale sheets on an old grey beam, festoon of clear bulbs, plants, drift wood, clay pot"""
    w = W(st, 102, t=(1, .9, .82)); g = w.g; hx, hy = 3.55, 2.95; zf, z1 = .78, 3.02; ov = .30; k = w.th; OIL = st.pick((1.48, .86, .42), (1.22, 1.08, .90), (1.22, 1.08, .90)); BR = st.pick((.86, .34, .24), (.62, .41, .39), (.62, .41, .39)); FR = st.pick((1.42, .88, .46), (1.18, 1.12, 1.0), (1.18, 1.12, 1.0)); SH = st.pick((1.22, .60, .30), (.95, .62, .48), (.95, .62, .48)); SO = st.pick((1.10, .64, .34), (.9, .8, .72), (.9, .8, .72)); sl = .32; zp = z1 + 1.98; el, er = hx + .50, hx + 1.10; zr = zp + (hx + .1) * sl + .17
    un = lonroof(w, el, er, zr, zr - el * sl, zr - er * sl, -hy - ov - .40, hy + .5, seed=41, t=(1.12, 1.12, 1.12), bt=(1.0, .62, .5), saw=False, bh=.16, gut=(False, True), down=(None, 'a'), gz=.3, gin=1.0, giy=.38, purl=1.0); w.top = lambda x, y: un(x); w.hx, w.hy, w.z1, w.yf = hx, hy, z1, -hy
    for s in (-1, 1): e = el if s < 0 else er; w.beam((0, -hy - ov - .42, zr + .045), (s * e, -hy - ov - .42, zr - e * sl + .045), .16, .035, m='metal', t=st.pick((.42, .15, .10), (.35, .16, .10), (.42, .15, .1)))   # metal cap on the verge
    for x in np.linspace(-hx + .12, hx - .12, 4):                               # posts of the lower storey, stones, floors
        for y in (-hy + .15, 0, hy - .15): post(w, x, y, 0, zf - .2, .15, t=(.6, .55, .5))
    for y in (-hy + .15, 0, hy - .15): w.beam((-hx - .05, y, zf - .16), (hx + .05, y, zf - .16), .12, .18, t=(.7, .62, .55))
    deck(w, -hx, hx, -hy, hy, zf, .17, .03, 'x', .6, None, t=(.8, .75, .7)); w.boxn([((i - 3) * (2 * hx - .1) / 7, (j - 2) * (2 * hy - .1) / 5, z1 - .12) for i in range(7) for j in range(5)], ((2 * hx - .1) / 7, (2 * hy - .1) / 5, .05), t=(.7, .65, .6), b=0, j=.04)
    band = z1 - .56 - zf; ops = {0: [(-1.75, -1.45, .95, 1.42), (.25, .95, .85, 1.45)], 1: [(-.9, .9, 0, 1.68)], 2: [(-2.4, -1.4, .7, 1.5), (.8, 1.7, 0, 1.68)], 3: [(-1.2, -.2, .7, 1.5)]}
    for s in range(4):
        L = hx if s in (0, 2) else hy; o = ops[s]
        with w.side(s, hx, hy, zf):
            lapb(w, -L, L, -.10, band, o, ex=.165, th=.022, m='oiledteak', t=BR); w.box((0, .05, z1 - zf - .20), (2 * L, .12, .16), t=(.8, .7, .6)); w.box((0, .02, band + .01), (2 * L, .08, .07), m='oiledteak', t=BR); w.box((0, .16, (z1 - zf) / 2), (2 * L - .3, .015, z1 - zf - .3), t=(.22, .19, .17), b=0)
            for x in np.linspace(-L + .05, L - .05, 5 if s % 2 == 0 else 4): w.box((x, .04, band / 2 + .25), (.11, .11, band + .45), t=(.9, .8, .7))
    with w.side(0, hx, hy, zf):
        slats(w, -hx + .1, -1.2, band + .04, band + .44, .10, bent=True); slats(w, -1.15, hx - .1, band + .04, band + .44, .24, .10, m='oiledteak', t=(.62, .42, .40)); x = np.arange(-1.0, 2.7, .24); w.boxn(np.c_[x + .02, 0 * x + .02, 0 * x + band + .24], (.13, .012, .30), m='plastic', t=(.05, .06, .06), b=0); w.boxn(np.c_[np.repeat(x + .02, 4), np.full(4 * len(x), .012), np.tile(band + .24 + (np.arange(4) - 1.5) * .055, len(x))], (.075, .004, .010), m='plastic', t=(.8, .8, .76), b=0) if w.mk(0) else None
        for a, b, za, zb in ops[0]: frame_(w, a, b, za, zb, .06, .05, t=BR, m='oiledteak')
        for x, lw, z, h, kd in ((.60, .33, .85, .58, 'panel'), (.27, .32, .85, .58, 'panel'), (-1.75, .16, .95, .46, 'board')):
            with w.at(x, -.02, z): leafd(w, lw, h, kd, t=SH, m='oiledteak')
    # upper storey on the jetty, gable to the front
    hu, hv = hx + .02, hy + ov; T = lambda x: un(x) - z1 - .02; h = T(hu); zw = (.55, 1.62); Wn = [(-2.95, -1.95, *zw), (-1.80, .20, *zw), (.35, 2.35, *zw)]; iv = inv(lambda x: T(x), 0, hu)
    with w.at(0, -hv, z1):
        w.box((0, .16, -.03), (2 * hu, .34, .05), t=(.9, .8, .7)); w.boxn([(x, .12, -.10) for x in np.linspace(-hu + .2, hu - .2, 9)], (.08, .36, .10), t=(.9, .8, .7)); lapb(w, -hu, hu, -.10, h, Wn, ex=.15, th=.018, m='oiledteak', t=OIL); lapb(w, -hu, hu, h, T(0) - .05, (), ex=.15, th=.018, m='oiledteak', t=OIL, clip=lambda z: (-iv(z), iv(z)))
        sash(w, *Wn[0], 2, (0, 1), t=FR, m='oiledteak', y=-.01); sash(w, *Wn[1], 4, (0, 1), t=FR, m='oiledteak', open_=(1, 3), y=-.01); sash(w, *Wn[2], 2, (0, 2), t=FR, m='oiledteak', open_=(0,), y=-.01)
        zb = zw[1] + .12; xl = hu - .02; lapb(w, -xl, xl, zb, h - .02, (), ex=.15, y=-.30, th=.018, m='oiledteak', t=OIL) if h - zb > .08 else None; lapb(w, -xl, xl, max(zb, h - .02), T(0) - .05, (), ex=.15, y=-.30, th=.018, m='oiledteak', t=OIL, clip=lambda z: (max(-iv(z), -xl), min(iv(z), xl))); w.box((0, -.15, zb + .012), (2 * xl, .32, .022), m='oiledteak', t=SO); w.boxn([(x, -.13, zb - .05) for x in (-3.1, -1.88, .28, 2.5, 3.3)], (.09, .30, .09), m='oiledteak', t=OIL); [w.box((s * (xl - .01), -.15, (zb + h) / 2), (.02, .30, max(.05, h - zb + .02)), m='oiledteak', t=OIL) for s in (-1, 1)]
        for x in (-.35, .25): w.box((x, -.315, T(0) - .62), (.20, .03, .28), m='oiledteak', t=(.5, .4, .35)); w.boxn([(x, -.330, T(0) - .73 + .055 * i) for i in range(5)], (.19, .012, .045), rotm('x', 35), m='oiledteak', t=SO, b=0)
        for s in (-1, 1): w.box((s * (hu - .03), -.02, h / 2), (.09, .06, h + .1), m='oiledteak', t=BR); 
        festoon(w, [(-hu, -.30, -.05), (-1.6, -.34, -.22), (.4, -.34, -.18), (2.2, -.32, -.20), (hu + .3, -.3, .0)], 8)
    for s, wn in ((1, [(-1.5, -.5, .62, 1.55), (1.2, 2.1, .62, 1.55)]), (3, [(-1.6, -.6, .62, 1.55), (.9, 1.9, .62, 1.55)])):
        a, b = (-hv, hy) if s == 1 else (-hy, hv)
        with w.side(s, hu, hy, z1):
            lapb(w, a, b, -.10, h, wn, ex=.15, th=.018, m='oiledteak', t=OIL); w.box(((a + b) / 2, .02, h - .03), (b - a, .06, .10), m='oiledteak', t=BR)
            for q in wn: window(w, *q, (100, 120), 'board', t=SH, m='oiledteak')
    with w.side(2, hu, hy, z1): Wb = [(-2.2, -1.2, .62, 1.55), (.6, 1.6, .62, 1.55)]; lapb(w, -hu, hu, -.10, h, Wb, ex=.15, th=.018, m='oiledteak', t=OIL); lapb(w, -hu, hu, h, T(0) - .05, (), ex=.15, th=.018, m='oiledteak', t=OIL, clip=lambda z: (-iv(z), iv(z))); [window(w, *q, (130, 110), 'board', t=SH, m='oiledteak') for q in Wb]
    with w.side(1, hx, hy, zf):                                                 # porch
        door(w, *ops[1][0], (20, 88), 'panel', t=(1.0, .66, .52), m='oiledteak'); slats(w, -hy + .1, hy - .1, band + .04, band + .42, .13, .05, t=(.9, .8, .7)); pentlon(w, 4.6, z1 - zf + .02, z1 - zf - .62, 1.45, y=-.02, x=.35, t=(1.25, 1.25, 1.2), seed=44, legs=(-1.9, 2.1), zp=-zf, bt=(1.35, 1.35, 1.3), mossy=.2); w.beam((-2.1, -1.38, z1 - zf - .42), (2.8, -1.38, z1 - zf - .46), .09, .22, m='silverwood', t=(1.05, 1.02, .96)); festoon(w, [(-2.2, -1.42, 1.55), (-.6, -1.45, 1.36), (1.2, -1.45, 1.40), (2.6, -1.4, 1.52)], 6)
        with w.at(-2.05, -.04, 1.12): word(w, 'แม่กำปอง', .30, 0, .12, 0, (1, 1, .97)); word(w, 'กาแฟ', .24, -.05, -.22, 0, (1, 1, .97))
        deck(w, -1.5, 2.9, -1.35, -.02, -.02, .17, .03, 'x', .6, 1.2, t=(1, .95, .9)); [w.box((x, -1.25, -zf / 2 - .05), (.11, .11, zf - .1)) for x in (-1.4, .6, 2.8)]; w.boxn([(-.2, -1.6 - .27 * i, -.20 - .20 * i) for i in range(3)], (1.2, .30, .05)); [w.beam((x, -1.36, -.10), (x, -2.35, -.76), .05, .20) for x in (-.75, .35)]
        pots(w, (-1.2, -1.15), (-.95, -.3), 2, 0, (.35, .5)); pots(w, (1.0, -1.2), (2.8, -1.2), 5, 0, (.35, .6)); jar(w, 1.35, -.35, 0, .24, .44, t=(1.1, .95, .9)); bulb(w, .3, -.7, z1 - zf - .42, .25, lit=True); sandals(w, .1, -.3, .0, 0, 2)
        with w.at(2.1, -.35, 0): bench(w, 1.2)
        for i, (x0, y0, s) in enumerate(((-2.3, -.75, 1.), (-2.05, -.55, .8))): w.add(tube(catmull([(x0, y0, -zf), (x0 + .08, y0 - .05, -.25 * s), (x0 - .15, y0 - .1, .15 * s), (x0 - .5 * s, y0 - .25, .42 * s)], 4), np.linspace(.17, .05, 13) * s, (12, 7, 5)[w.lod], 'silverwood').tint((1.1, 1.0, .88)))
        greens(w, (-2.7, -.6), (-1.6, -1.1), 5, (.5, .9), ('blade', 'fern', 'blade'), -zf)
    n = 26; a = g.random(n); C = np.c_[(a * 2 - 1) * (hx + .3), -hy - .35 + 1.3 * g.random(n), .10 + 0 * a]; stones(w, C, np.c_[.4 + .5 * g.random(n), .35 + .4 * g.random(n), .28 + .3 * g.random(n)], 'streamrock', sq=.85, n=(4, 2, 1)[w.lod]); moss(w, C + [0, 0, .16], .16); greens(w, (-hx, -hy - .25), (hx - .2, -hy - .25), 13, (.35, .75), ('fern', 'blade', 'bush', 'fern', 'taro'), .05, .2); greens(w, (hx + .3, hy), (-hx, hy + .3), 6, (.3, .6))
    pvc(w, [(-1.3, -hy - .02, .1), (-1.3, -hy - .02, zf - .12), (hx - .3, -hy - .02, zf - .14)], .02); pvc(w, [(hx - .3, hy + .06, .05), (hx - .3, hy + .06, 2.6)])
    aged(w, 30); debris(w, 1.5, -hy - 1.0, 8, .9); return fin(w, lean=(-.02, -.018), sag=.18, H=6.6, col=(-hx - .6, -hy - .8, 3.2, .9))
def lap(w, x0, x1, z0, z1, ops=(), ex=.15, th=.016, y=0., m=None, t=(1, 1, 1), clip=None, lose=None):
    """overlapping weatherboards, the lower edge of each in front of the one below (the shared helper leans them the other way). clip(z) -> (xa, xb) limits the length, for gables; the ends are cut on the slope"""
    if w.k == 'S': return V.lap(w, x0, x1, z0, z1, ops, ex, th, y, m, t, clip, lose)
    g = w.g; st = w.st; ex = ex * st.pick(1, 1, 1.5) * (1, 1.6, 4)[w.lod]; n = max(1, round((z1 - z0) / ex)); ex = (z1 - z0) / n; lose = st.pick(0, .06, 0) if lose is None else lose * st.pick(0, 1, 0); hb = ex + .025; tilt = -math.degrees(math.atan2(th * w.th * 1.05, ex)); C, S, R, X = [], [], [], []
    for i in range(n):
        zc = z0 + (i + .5) * ex + .0125; a, b = (x0, x1); ca = cb = 0.
        if clip: a, b = clip(zc); a1, b1 = clip(zc - hb / 2); a2, b2 = clip(zc + hb / 2); ca, cb = a1 - a2, b1 - b2
        if b - a < .08: continue
        I = [(a, b)]
        for o in ops:
            if o[2] < zc < o[3]: I = [q for lo, hi in I for q in ((lo, min(hi, o[0])), (max(lo, o[1]), hi)) if q[1] - q[0] > .02]
        J = []
        for lo, hi in I:                                                       # butt joints
            if hi - lo > 3.4: q = lo + (hi - lo) * (.35 + .3 * g.random()); J += [(lo, q - .002), (q + .002, hi)]
            else: J.append((lo, hi))
        for lo, hi in J:
            if g.random() < lose: continue
            r = g.normal() * st.pick(.05, .3, 0)
            if st.k == 'H' and g.random() < .05: r += g.choice([-1, 1]) * (1 + 2.5 * g.random())
            C.append(((lo + hi) / 2, y + th * w.th * .9, zc)); S.append((hb, th * w.th, hi - lo)); R.append(rotm('x', tilt) @ rotm('y', r) @ ONX); X.append((cb if hi == b else 0, ca if lo == a else 0))
    if C: w.boxn(C, S, np.array(R), m=m, t=t, cut=np.array(X), b=w.bv * .6)
def lapb(w, x0, x1, z0, z1, ops=(), ex=.15, th=.018, y=0., m=None, t=(1, 1, 1), clip=None):
    """lap boards whose lower edges stand out as clear dark lines, as on a varnished house"""
    lap(w, x0, x1, z0, z1, ops, ex, th, y, m, t, clip)
    if w.lod or w.k == 'H': return
    n = max(1, round((z1 - z0) / ex)); e = (z1 - z0) / n; C, S = [], []
    for i in range(1, n):
        z = z0 + i * e - .006; a, b = clip(z) if clip else (x0, x1); I = [(a, b)] if b - a > .08 else []
        for o in ops:
            if o[2] < z < o[3]: I = [q for lo, hi in I for q in ((lo, min(hi, o[0])), (max(lo, o[1]), hi)) if q[1] - q[0] > .02]
        C += [((lo + hi) / 2, y + th * .86, z) for lo, hi in I]; S += [(hi - lo, .006, .016) for lo, hi in I]
    if C: w.boxn(C, S, m=m, t=np.asarray(t) * .13, b=0, j=.1)
def lampwall(w, x, z, y=0.):
    """small lantern on a bracket"""
    if w.lod > 1: return
    lit = w.k != 'H' or not w.nl; w.nl += w.k == 'H' and lit
    w.beam((x, y, z + .10), (x, y - .20, z + .14), .02, .02, m='steel', t=(.4, .38, .36)); w.add(lathe([(.05, 0), (.075, .02), (.075, .15), (.055, .19), (.01, .23)], 8, 'steel').tint((.5, .47, .44)).mv(x, y - .19, z - .10), lathe([(.045, .03), (.066, .04), (.066, .13), (.045, .14)], 8, 'glow' if lit else 'glass', cap=False).sc(1.16, 1.16, 1).mv(x, y - .19, z - .10))
def hangsign(w, x, z, t, out=.55, r=.24, y=0., c=(.24, .19, .15), lc=(.92, .88, .75)):
    """round board on an iron arm that stands out from the wall, read from the lane"""
    w.beam((x, y, z + r + .10), (x, y - out - .12, z + r + .10), .022, .022, m='steel', t=(.35, .33, .32)); w.beam((x, y, z + r - .15), (x, y - .26, z + r + .09), .014, .014, m='steel', t=(.35, .33, .32)); w.add(strands([[(x, y - out + s, z + r + .10), (x, y - out + s, z + r - .02)] for s in (-.10, .10)], .005, 'steel', 4))
    for q in (90, -90):
        with w.at(x, y - out, z, q): roundsign(w, t, r, c, lc, (.62, .55, .42))
@asset('MaeKampong_House_C', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 3')
def houseC(st):
    """Photograph: thethaiger.com "Lung-Pud-Pa-Peng-Coffee" (grey house along the lane, seen from its left corner)
    - long eave side to the lane, two storeys flush, never oiled: silver-grey (#8b8781) with brown left in the lee (#6a4c3a) and white lichen crusts
    - lower storey clad in split shingles, courses about 16 cm, up to the ceiling; above them a band half a metre high of square lattice right across the front
    - upper storey: upright boards 20 to 25 cm wide; to the left a panel pierced by six upright slots; then one window with iron bars and brown shutters standing open, two more closed
    - directly under the eave a row of small glass lights: blue, green, amber, some clear
    - zinc gutter along the whole front, pipe at the left corner led round the wall; the left part of the roof sits a hand higher and further out
    - gable: same boards, slots and coloured lights; dark sawn bargeboard; below it the wall is plastered and painted orange-red (#c4522f)
    - door of grey planks half open, a square frame with a round light in blue-grey beside it, round sign on an iron arm, wooden bucket on a chain, small wall lamps
    - low cement kerb with flowers along the foot: red and purple leaves, ferns; yellow moss at the damp foot
    - wall height : front about 1 : 1 here (front 7.2 m, depth 6 m), roof pitch about 25 degrees"""
    w = W(st, 103, m='silverwood', t=(.74, .77, .82)); g = w.g; hx, hy, z0, zl, z1, h = 3.6, 3.0, .20, 2.36, 2.88, 2.12; zp = z1 + h; sl = .33; ov = .72; BRN = (.80, .60, .50)
    zr = zp + (hy + .02) * sl + .14; kw = dict(t=(1.02, 1.0, .97), bt=(.62, .48, .40), bh=.22, gz=.1); un = lonroofx(w, hy + ov, hy + ov, zr, zr - (hy + ov) * sl, zr - (hy + ov) * sl, -1.95, hx + .62, seed=51, gut=(True, True), down=(None, None), gin=ov - .08, **kw); w.top = lambda x, y: un(y); w.hx, w.hy, w.z1, w.yf = hx, hy, z1, -hy
    lonroofx(w, hy + ov + .28, hy + ov, zr + .13, zr + .13 - (hy + ov + .28) * sl, zr + .13 - (hy + ov) * sl, -hx - .72, -1.75, seed=53, gut=(False, True), down=(None, 'a'), gin=ov + .20, giy=.47, **kw)
    w.box((0, 0, z0 / 2), (2 * hx + .16, 2 * hy + .16, z0), m='concrete', t=(.72, .71, .66), b=.015); w.box((0, 0, z1 - .10), (2 * hx - .08, 2 * hy - .08, .05), t=(.7, .7, .7)); w.box((0, -hy - .36, .10), (2 * hx + .1, .10, .20), m='concrete', t=(.75, .74, .70), b=.015); w.box((.0, -hy - .20, .07), (2 * hx, .26, .12), m='soil', b=0)
    RL = (-1.55, -.65, .62, 1.52); DR = (-.48, .30, 0, 1.98); SH = (.62, 1.02, .30, 1.98); LW = (1.95, 2.85, .82, 1.68)
    with w.side(0, hx, hy):
        with w.at(0, 0, z0):
            H = zl - z0; shakes(w, -hx, hx, 0, H, [RL, DR, SH, LW], lich=.35); w.box((0, .05, H / 2), (2 * hx, .03, H), t=(.5, .46, .42), b=0) if False else None; [w.box(((a + b) / 2, .045, (c + d) / 2), (b - a, .04, d - c), t=(.55, .5, .46), b=0) for a, b, c, d in ((-hx, RL[0], 0, H), (RL[0], RL[1], 0, RL[2]), (RL[0], RL[1], RL[3], H), (RL[1], DR[0], 0, H), (DR[0], DR[1], DR[3], H), (DR[1], SH[0], 0, H), (SH[0], SH[1], 0, SH[2]), (SH[0], SH[1], SH[3], H), (SH[1], hx, 0, H))]
            a, b, c, d = RL; BG = (.42, .55, .60); xc, zc, r = (a + b) / 2, (c + d) / 2, .30; frame_(w, a, b, c, d, .08, .06, False, m='paint', t=BG); w.box((xc, .03, zc), (b - a, .006, d - c), m='glass', t=(.40, .46, .48), b=0); an = np.linspace(0, 2 * np.pi, 29)[:-1]; w.add(sweep(np.c_[xc + np.cos(an) * r, 0 * an - .012, zc + np.sin(an) * r], rect(.05, .06, .005), 'paint', up=(0, -1, 0), closed=True).tint(BG)); w.boxn([(xc + s * .355, -.012, zc + q * .355) for s in (-1, 1) for q in (-1, 1)], (.045, .03, .22), rots('y', A3(-45, 45, 45, -45) * 1. * A3(-1, -1, -1, -1)), m='paint', t=BG); w.box((xc, .40, zc), (1.4, .02, 1.3), t=(.12, .11, .10), b=0)
            with w.at(xc, -.03, zc): wboard(w, 'เปิด', .34, .17, lc=(.95, .93, .85), bt=(.40, .38, .36), th=.02)
            frame_(w, *DR, .13, .08, False, t=(.66, .44, .36), m='oiledteak'); w.box((-.1, 1.0, 1.0), (1.6, .02, 2.2), t=(.12, .10, .09), b=0)
            with w.at(DR[0], .02, .02, 72): leafd(w, .38, 1.92, 'panel', t=(1.05, 1.0, .92))
            with w.at(DR[1], .02, .02, 180 - 104): leafd(w, .38, 1.92, 'panel', t=(1.05, 1.0, .92))
            with w.at((SH[0] + SH[1]) / 2 - .2, -.03, SH[2]): leafd(w, .40, SH[3] - SH[2], 'panel', t=(.70, .50, .42), m='oiledteak')
            pot(w, .46, -.10, .52, .30, 'fern', 1); w.box((.46, -.08, .50), (.26, .20, .03)); lampwall(w, -2.55, zl - z0 + .10, -.02); lampwall(w, 2.4, zl - z0 + .10, -.02); window(w, *LW, (6, 4), 'panel', st_=(.95, .68, .55), t=(.95, .9, .85)); w.box((-.1, -.2, -.02), (.95, .5, .06), m='concrete', t=(.8, .78, .74))
        lattice(w, -hx + .02, hx - .02, zl + .03, z1 - .03, .082, -.01, t=(.96, .94, .90)); w.box((0, .07, (zl + z1) / 2), (2 * hx, .02, z1 - zl), t=(.26, .24, .22), b=0)
        with w.at(0, 0, z1):
            Sx = -3.32 + .215 * np.arange(6); SL = [(x, x + .095, .70, 1.30) for x in Sx]; W1 = [(-1.75, -.82, .66, 1.56), (2.05, 2.98, .66, 1.56)]; hh = h - .36; boards(w, -hx, hx, 0, hh, SL + W1, bw=.24, th=.026); w.box((-2.7, .30, 1.0), (1.8, .02, 1.0), t=(.12, .11, .10), b=0); [w.box((-2.73, -.014, z) , (1.36, .02, .045), t=(.9, .88, .85)) for z in (.62, 1.38)]
            [window(w, *o, sw, 'panel', bars=7, t=(.95, .9, .85), st_=(.95, .68, .55)) for o, sw in zip(W1, ((128, 150), (150, 96)))]; w.box((2.5, .45, 1.1), (1.5, .02, 1.4), t=(.10, .09, .08), b=0); w.box((-1.28, .45, 1.1), (1.5, .02, 1.4), t=(.10, .09, .08), b=0)
            for a, b in ((-.54, .06), (.32, .92)):
                frame_(w, a, b, .66, 1.56, .07, .05, t=(.95, .9, .85)); lw = (b - a) / 2
                for q in (0, 1):
                    with w.at(a + lw * q + .002, -.012, .665): leafd(w, lw - .004, .885, 'panel', t=(1.08, .92, .80))
            panes(w, -3.48, 3.48, hh + .06, h - .04, 15, .0); w.box((0, -.01, .05), (2 * hx + .04, .06, .11)); w.boxn([(x, -.02, h / 2 - .1) for x in (-hx + .04, -1.92, 1.42, hx - .04)], (.11, .06, h - .2), t=(.92, .88, .84)); lampwall(w, 1.62, .22, 0)
        hangsign(w, .18, z1 + .15, 'cup'); x = .16; w.add(strands([[(x - .30, -.42, zp + .0), (x - .30, -.42, z1 + 1.05)]], .006, 'steel', 4)); w.beam((x - .30, 0, zp - .02), (x - .30, -.5, zp + .02), .04, .05); w.add(lathe([(.10, 0), (.125, .02), (.135, .30), (.12, .32), (.115, .06)], 14, 'oldwood').mv(x - .30, -.42, z1 + .72)); pot(w, .18, -.10, z1 - .28, .22, 'fern', 1)
    for s in (1, 3):
        with w.side(s, hx, hy):
            H = z1 - .02; f = lambda q, s=s: un(q if s == 1 else -q) - z1; zz = min(f(-hy), f(hy))
            if s == 3: w.box((0, .05, (z0 + H) / 2), (2 * hy, .12, H - z0), m='paint', t=st.pick((.60, .15, .045), (.30, .12, .07), (.8, .29, .15)), b=.01); moss(w, np.c_[(g.random(20) * 2 - 1) * hy, np.full(20, -.01), z0 + .25 * g.random(20)], .06)
            else: shakes(w, -hy, hy, z0, H, [(-1.4, -.4, .95, 1.8)], lich=.35); w.boxn([(0, .05, z0 + .37), (0, .05, 2.33), (-2.2, .05, 1.37), (1.3, .05, 1.37)], [(6., .04, .75), (6., .04, 1.05), (1.6, .04, .9), (3.4, .04, .9)], t=(.55, .5, .46), b=0); window(w, -1.4, -.4, .95, 1.8, (110, 130), 'panel', st_=BRN)
            with w.at(0, 0, z1):
                Sx = -1.9 + .30 * np.arange(8); SL = [(x, x + .11, .62, 1.25) for x in Sx] if s == 3 else [(-.6, .4, .66, 1.56)]; boards(w, -hy, hy, 0, zz, SL, bw=.25, th=.026); gabboards(w, hy, zz + .06, f, 0., (.95, .92, .88), batten=False); w.boxn([(0, -.012, .05), (0, -.012, zz)], (2 * hy, .06, .12), t=(.92, .88, .84)); panes(w, -1.95, .55, 1.34, 1.62, 6, -.02) if s == 3 else window(w, *SL[0], (120, 100), 'panel', st_=BRN); w.box((-.8, .35, 1.0), (3., .02, 1.2), t=(.12, .11, .10), b=0) if s == 3 else None
    with w.side(2, hx, hy): boards(w, -hx, hx, z0, z1, [(-1.6, -.7, z0, 2.1), (.6, 1.5, 1.1, 1.9)], bw=.22); door(w, -1.6, -.7, z0, 2.1, (75,), 'board'); window(w, .6, 1.5, 1.1, 1.9, (120, 125)); lap(w, -hx, hx, z1, zp, [(-.5, .5, z1 + .7, z1 + 1.55)], ex=.17); window(w, -.5, .5, z1 + .7, z1 + 1.55, (140, 110)); w.box((0, -.01, z1), (2 * hx, .06, .12)); jar(w, 1.9, -.35, 0, .30, .62); pvc(w, [(2.2, -.06, .1), (2.2, -.06, 2.6), (.2, -.06, 2.62)])
    for sx in (-1, 1):
        for sy in (-1, 1): w.box((sx * (hx - .03), sy * (hy - .03), (z0 + zp) / 2 - .05), (.13, .13, zp - z0 - .1), t=(.9, .86, .82))
    greens(w, (-hx + .1, -hy - .2), (-1.7, -hy - .2), 10, (.28, .50), ('blade', 'fern', 'bush'), .13, .05); greens(w, (-2.5, -hy - .2), (-1.75, -hy - .2), 4, (.24, .34), ('bush',), .13, .05, (1.25, .42, .40)); greens(w, (-.85, -hy - .2), (-.58, -hy - .2), 2, (.5, .75), ('bush',), .13, .03); greens(w, (.45, -hy - .2), (hx, -hy - .2), 11, (.28, .5), z=.13, j=.04); greens(w, (-hx - .3, -hy + .3), (-hx - .3, 1.6), 5, (.35, .7), ('blade', 'taro', 'fern'))
    m = 60; moss(w, np.c_[(g.random(m) * 2 - 1) * hx, np.full(m, -hy - .02), z0 + .35 * g.random(m) ** 2], .05, t=(1.5, 1.4, .8)); meter(w, 0, 0) if False else None
    with w.at(hx + .02, 1.6, 0, 90): meter(w, 0, 1.75)
    aged(w, 26); debris(w, 1.2, -hy - 1.0, 7, .8); return fin(w, lean=(.02, -.02), sag=.18, H=6.4, col=(hx + .6, -hy - .7, 3., .9))
def ringrail(w, a, b, z, h=.88, post=1.55, t=(1, 1, 1), m=None, ends=(True, True)):
    """gallery rail of the guest houses: below a sawn board with a row of round holes, above it crossed laths"""
    a, b = A3(*a, z), A3(*b, z); L = np.linalg.norm(b - a); az = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])); g = w.g; n = max(1, round(L / post)); X = np.linspace(0, L, n + 1); zm = .46
    with w.at(*a, az):
        X_ = X[(0 if ends[0] else 1):(len(X) if ends[1] else -1)]; w.boxn(np.c_[X_, 0 * X_, 0 * X_ + h / 2 + .02], (.085, .085, h + .08), t=t, m=m); w.boxn([(L / 2, 0, q) for q in (.09, zm, h)], [(L, .045, .05), (L, .05, .055), (L + .06, .10, .05)], t=t, m=m)
        k = max(1, round(L / (.30 * (1, 1.6, 6)[w.lod]))); sp = L / k; r = min(.118, sp * .40); q = np.linspace(-np.pi / 2, np.pi / 2, 9 if not w.lod else 4); zc = (.115 + zm - .025) / 2; hh = (zm - .025 - .115) / 2
        if w.lod < 2: arc = np.c_[np.cos(q) * r, np.sin(q) * r]; o = np.r_[[[-sp / 2 + .0, -hh]], [[sp / 2, -hh]], np.c_[sp / 2 - arc[:, 0], arc[:, 1]], [[sp / 2, hh]], [[-sp / 2, hh]], np.c_[-sp / 2 + arc[::-1, 0], arc[::-1, 1]]]; u = prism(o, .020, .0, m or w.m).uvswap(); x = (np.arange(k) + .5) * sp; kp = np.ones(k, bool) if w.k != 'H' else g.random(k) > .15; x = x[kp]; w.add(arr(u, None, np.c_[x, 0 * x, 0 * x + zc], None, w.tn(len(x), .16, np.asarray(t) / w.t0 * w.t0), g.random((len(x), 2)) * 2))
        else: w.box((L / 2, 0, zc), (L, .02, 2 * hh * .8), t=t, m=m)
        z0, z1 = zm + .02, h - .02; s2 = .20 * (1, 1.5, 4)[w.lod]; N = max(1, round(L / s2)); c = (np.arange(N) + .5) / N * L
        for s in (-1, 1): ang = math.degrees(math.atan2(z1 - z0, s2)); kp = np.ones(N, bool) if w.k != 'H' else g.random(N) > .16; w.boxn(np.c_[c, np.full(N, s * .008), np.full(N, (z0 + z1) / 2)][kp], (math.hypot(z1 - z0, s2 * .9), .013, .034), rotm('y', -s * ang), t=t, m=m, b=w.bv * .4)
def breeze(w, x0, x1, z0, z1, s=.20, y=0., t=(.80, .78, .72)):
    """pierced cement blocks: a ring in a square"""
    s = s * (1, 2, 4)[w.lod]; nx, nz_ = max(1, round((x1 - x0) / s)), max(1, round((z1 - z0) / s)); sx, sz = (x1 - x0) / nx, (z1 - z0) / nz_; X = np.linspace(x0, x1, nx + 1); Z = np.linspace(z0, z1, nz_ + 1); w.boxn(np.c_[X, 0 * X + y, 0 * X + (z0 + z1) / 2], (.028, .09, z1 - z0), m='concrete', t=t, b=0); w.boxn(np.c_[0 * Z + (x0 + x1) / 2, 0 * Z + y, Z], (x1 - x0, .088, .028), m='concrete', t=t, b=0)
    if w.lod == 0: a = np.linspace(0, 2 * np.pi, 13)[:-1]; r = min(sx, sz) * .36; u = sweep(np.c_[np.cos(a) * r, 0 * a, np.sin(a) * r], rect(.022, .07, .002), 'concrete', up=(0, 1, 0), closed=True); XX, ZZ = np.meshgrid((X[1:] + X[:-1]) / 2, (Z[1:] + Z[:-1]) / 2, indexing='ij'); n = XX.size; w.add(arr(u, None, np.c_[XX.ravel(), np.full(n, y), ZZ.ravel()], None, np.tile(t, (n, 1))))
@asset('MaeKampong_ShopHouse', 'Mae Kampong', 'ร้านกาแฟแม่กำปอง')
def shophouse(st):
    """Photograph: Commons "หมู่บ้านแม่กำปอง เชียงใหม่.jpg" (house on the right of the wet lane), details from thethaiger.com "Pirunya-Coffee"
    - eave side to the lane, two storeys; low roof of corrugated cement (about 24 degrees), eave far out on dark rafters, green-grey edge board
    - upper left two thirds: gallery with a rail of big crossed laths in panels between posts, broad plank on top, eleven paper lanterns in red and violet on a wire below the eave
    - upper right third: room flush with the front, upright red-brown boards with cover strips (#6d4433), white-edged window with small panes; thick blue water pipe down the corner and along the front, orange dish
    - between the storeys a narrow roof of old cement sheets over the shop front, a rolled blue sun blind on it; at the right a wider awning of whitish flat sheet
    - shop: head board of short upright boards with small black signs; bare round posts; counter of grey weathered upright boards .9 m high, crowded with goods; inside plywood painted orange, white tiles below, one hanging lamp
    - right bay: two old panelled doors shut, bright snack bags and cards on wire racks in front of them; stone kerb with weeds
    - round cream sign with a green rim on the middle post; charcoal grill cut from a green drum on legs; stools
    - storeys 2.6 and 2.1 m, width : height to the eave about 1.55 : 1"""
    w = W(st, 104, t=(1.05, .90, .82)); g = w.g; hx, hy, z0, z1 = 3.9, 3.0, .20, 2.86; sl = .44; ov = 1.0; zp = z1 + 2.02; zr = zp + hy * sl + .16; yb = -hy + 1.25; xr = 1.35; WE = (1.28, 1.22, 1.14); WG = (.92, .80, .68); RB = (1.22, .86, .72); EB = (.74, .86, .80)
    un = lonroofx(w, hy + ov, hy + ov * .8, zr, zr - (hy + ov) * sl, zr - (hy + ov * .8) * sl, -hx - .65, hx + .55, seed=61, bt=(1.0, .9, .85), saw=False, gut=(False, True), down=(None, 'b'), gin=.78, giy=.40); w.top = lambda x, y: un(y); w.hx, w.hy, w.z1, w.yf = hx, hy, z1, yb
    w.box((0, -hy - ov - .025, zr - (hy + ov) * sl - .07), (2 * hx + 1.2, .03, .17), m='paint', t=EB); w.box((0, .1, z0 / 2), (2 * hx + .2, 2 * hy + .5, z0), m='concrete', t=(.72, .70, .65), b=.02)
    # upper storey
    for s in (1, 2, 3):
        with w.side(s, hx, hy, 0): flooredge(w, hx if s == 2 else hy, z1, t=(.9, .82, .76))
    deck(w, -hx, hx, -hy, hy, z1, .17, .03, 'x', .55, None, t=(.95, .92, .9)); Y = (-hy + .10, yb, .5, hy - .1)
    for y in Y: w.beam((-hx - .15, y, z1 - .24), (hx + .15, y, z1 - .24), .10, .20)
    f0 = un(yb) - z1 - .01; f1 = un(-hy) - z1 - .01; f2 = un(hy) - z1 - .01; wz = (.80, 1.62)
    with w.at(0, yb, z1): O = [(-3.3, -2.2, .72, 1.42), (-1.7, -.8, 0, 1.92), (-.3, .8, .72, 1.42)]; boards(w, -hx, xr, 0, f0, O, t=(.72, .66, .62)); door(w, *O[1], (95, 60), 'panel', t=(.9, .8, .75)); [sash(w, *O[i], 3, (0, 2), t=(1.9, 1.85, 1.75)) for i in (0, 2)]
    with w.at(0, -hy, z1): O = [(2.05, 3.25, .62, 1.66)]; boards(w, xr, hx, -.12, f1, O, t=RB, batten=True, bw=.2); sash(w, *O[0], 2, (1, 3), t=(1.25, 1.0, .85)); w.boxn([(2.65, -.045, z) for z in (.58, 1.36, 1.71)], (1.32, .05, .045), m='paint', t=(.86, .85, .80)); w.boxn([(x, -.045, 1.14) for x in (2.01, 3.29)], (.045, .05, 1.16), m='paint', t=(.86, .85, .80)); w.box((2.65, -.02, 1.53), (1.2, .03, .27), m='glass', t=(.62, .68, .68), b=0); w.add(sweep(np.c_[1.62 + .10 * np.cos(np.arange(16) * np.pi / 8), np.full(16, -.05), 1.42 + .10 * np.sin(np.arange(16) * np.pi / 8)], circ(.012, 5), 'rubber', up=(0, -1, 0), closed=True))
    with w.at(xr, 0, z1, -90): boards(w, -yb, hy, 0, lambda q: un(-q) - z1 - .01, t=(.8, .7, .64))
    for s in (1, 3):
        with w.side(s, hx, hy, z1):
            f = lambda q, s=s: un(q if s == 1 else -q) - z1 - .01; a, b = (-hy, hy) if s == 1 else (-hy, -yb); zz = min(f(a), f(b)); O = [(-1.5, -.5, *wz), (1.0, 2.0, *wz)] if s == 1 else [(-1.9, -.9, *wz)]; boards(w, a, b, -.1, f, O, t=RB if s == 1 else (.95, .85, .78)); [window(w, *o, (150, 110), t=(1, .9, .82)) for o in O]
    with w.side(2, hx, hy, z1): O = [(-2.4, -1.4, *wz), (1.0, 2.0, *wz)]; boards(w, -hx, hx, -.1, f2, O); [window(w, *o, (120, 140)) for o in O]
    yg = -hy + .02; [w.box((x, yg, z1 + f1 / 2 - .1), (.13, .13, f1 + .3)) for x in (-hx + .07, -2.5, -1.12, .25, xr - .05)]; w.beam((-hx - .2, yg, z1 + f1 - .05), (hx, yg, z1 + f1 - .05), .10, .16); rail(w, (-hx + .07, yg - .03, z1 - .02), (xr - .05, yg - .03, z1 - .02), .90, 'x', 1.33, t=RB, ends=(False, False)); w.box(((xr - hx) / 2, yg - .06, z1 + .915), (xr + hx + .1, .27, .055), t=(1.35, 1.05, .9)); rail(w, (-hx + .06, yg, z1 - .02), (-hx + .06, yb, z1 - .02), .90, 'x', 1.4, t=RB, ends=(False, False))
    khomrow(w, (-hx + .1, -hy - .42, un(-hy - .42) - .06), (xr + .1, -hy - .42, un(-hy - .42) - .06), 11, .29, KHOM[:3], sag=.03); pot(w, .98, yg - .06, z1 + .94, .28, 'bush', 1); bulb(w, -1.2, -hy + .7, un(-hy + .7) - .05, .25, lit=w.k != 'H', shade=False)
    pvc(w, [(xr + .13, -hy - .07, z1 + 1.95), (xr + .13, -hy - .07, z1 + .20), (hx + .08, -hy - .07, z1 + .24), (hx + .08, -hy + 1.0, z1 + .24)], .036); pvc(w, [(-hx - .02, -hy - .13, z1 + .02), (xr - .2, -hy - .13, z1 + .10), (xr + .13, -hy - .07, z1 + .30)], .030); w.beam((xr - .35, yg, z1 + .30), (xr - .42, yg - .55, z1 + .28), .03, .03, m='steel', t=(.9, .45, .25)); dish2(w, xr - .42, yg - .62, z1 + .66, 32)
    # shop front
    H = z1 - .36 - z0; xs = .95; yc = -hy - .02
    with w.at(0, yc, z0):
        pentlon(w, xs + hx + .35, H + .20, H - .17, 1.05, y=.10, x=(xs - hx) / 2 - .05, seed=64, bt=(.95, .85, .8), knee=False, raf=.6)
        with w.at(1.0 + (hx - 1.0) / 2 + .12, .06, 0, -90): S = Slope(w, [(0, H + .12), (1.62, H - .22)], -1.62, 1.62, 66); coverlon(w, S, 'metal', st.pick((.86, .86, .82), (.5, .46, .42), (.86, .86, .82)), len_=1.7, wide=.8, pit=.20, amp=.004, mossy=0); underroof(w, S, .8, (.045, .08), bat=.8, bs=(.045, .03), off=.012); w.beam((1.60, -1.62, H - .29), (1.60, 1.62, H - .29), .03, .13, t=(.95, .9, .85))
        for x in (-hx + .1, -2.35, -.75, xs): post(w, x, -.10, 0, H - .02, .17, True, False, t=WE); w.beam((x, -.10, H - .22), (x, -.75, H - .12), .06, .08)
        boards(w, -hx, xs, H - .52, H + .02, y=-.13, t=WG, m='silverwood', bw=.15); w.box(((xs - hx) / 2, -.12, H - .54), (xs + hx, .07, .07), t=WE)
        for x, t_ in ((-3.45, 'cup'), (-1.95, 'COFFEE')):
            with w.at(x, -.165, H - .28): wboard(w, t_, .40, .42, bt=(.16, .15, .15), m='paint')
        with w.at(-.15, -.18, H - .26): w.add(lathe([(.001, 0), (.20, 0), (.19, .03), (.001, .03)], 22, 'oldwood', cap=False).rot('x', 90).mv(0, .02, 0).tint((.45, .4, .38)))
        with w.at(xs + .0, -.32, 1.52): w.add(strands([[(s * .1, .02, .30), (s * .1, .0, .42)] for s in (-1, 1)], .006, 'steel', 4)); roundsign(w, 'ใบชา', .33, (.93, .92, .84), (.14, .32, .12), (.30, .48, .16))
        w.add(tube([(-2.75, -.78, H - .02), (-.35, -.78, H - .01)], .075, 10, 'cloth').tint(st.pick((.10, .36, .66), (.10, .20, .30), (.1, .36, .66)))); tarp(w, [[(x, -.80 + .02 * math.sin(x * 5), z) for z in (H - .04, H - .19 + .02 * math.sin(x * 7))] for x in np.linspace(-2.75, -.35, 9)], (.10, .36, .66)) if False else None
        with w.at(0, -.16, 0): boards(w, -hx + .1, xs, -.16, .90, bw=.14, t=WG, m='silverwood', y=0.); w.box(((xs - hx) / 2, .16, .925), (xs + hx - .05, .55, .05), m='silverwood', t=WG)
        with w.at(-1.9, -.18, .52): wboard(w, 'cup', .26, .32, bt=(.14, .13, .13), m='paint')
        # goods on the counter
        for i, (a, b_, kd) in enumerate(((-hx + .24, -2.46, ('coffee', 'honey', 'tea', 'coffee')), (-2.22, -.86, ('fruit', 'herb', 'snack', 'fruit')), (-.63, xs - .16, ('snack', 'tin', 'soap', 'coffee', 'honey')))): rowgoods(w, a, b_, -.065, .95, kd, 3 + i, 3)
        hangstrips(w, -hx + .26, -hx + .80, H - .57, -.03, 3, 2); hangstrips(w, .12, xs - .14, H - .57, -.03, 2, 7, ('snack', 'herb')); hangstrips(w, -2.15, -.95, H - .47, .46, 3, 5, ('fruit', 'snack')); hangstrips(w, -hx + .3, -2.5, H - .47, .46, 3, 9, ('snack', 'herb'))
        for z in (.86, 1.24, 1.62): w.box((-2.35, 1.20, z), (2.7, .26, .028)); rowgoods(w, -3.65, -1.05, 1.09, z + .014, (('snack', 'fruit', 'soap'), ('tea', 'coffee', 'tin'), ('coffee', 'honey', 'tea'))[int((z - .8) / .38)], int(z * 100), 2, 0)
        [w.box((x, 1.24, 1.0), (.045, .05, 2.0)) for x in (-3.68, -2.35, -1.02)]; w.add(tube([(-.62, 1.10, 2.02), (.80, 1.10, 2.02)], .012, 8, 'bamboo')); [yaam(w, x, 1.08, 2.01, m_, c, 1., r_) for x, m_, c, r_ in ((-.52, 'fabricstripe', (1.1, .9, .8), 8), (-.20, 'fabricsin', (1.0, .5, .5), -6), (.62, 'fabricstripe', (.7, .9, 1.3), 5))]; mohom(w, .20, 1.09, 1.99, rz=4); sheetboard(w, 'map', -.72, 1.30, 1.02, .40)
        basket(w, -1.02, .34, .95, .13, .10, ('villeaf', (.7, .85, .5))); [cup(w, -.72 + .02 * i, .10 + .11 * i, .95, (1, 1, 1), 1.15) for i in range(2)]
        w.box((-2.4, 1.35, 1.35), (2.9, .04, 1.7), m='paint', t=st.pick((.72, .30, .10), (.33, .16, .08), (.7, .3, .1))); w.box((.7, 1.35, 1.35), (3.0, .04, 1.7), m='paint', t=st.pick((.74, .31, .10), (.33, .16, .08), (.7, .3, .1))); w.box((-.85, 1.34, .42), (6., .04, .9), m='paint', t=st.pick((.86, .86, .82), (.45, .44, .40), (.86, .86, .82)))
        bulb(w, .25, .55, H - .06, .38, lit=True); w.box((0, 1.0, H + .03), (2 * hx - .1, 2.3, .03), t=(.5, .45, .42), b=0)
        # right bay: panelled doors with racks of goods
        xa = xs + .10; w.boxn([(xa + .03, -.02, H / 2), (hx - .06, -.02, H / 2), ((xa + hx) / 2, -.02, 2.02)], [(.12, .12, H), (.12, .12, H), (hx - xa, .1, .12)], t=WE); boards(w, xa, hx, 2.05, H, bw=.17, t=RB); lw = (hx - xa - .2) / 4
        for i in range(4):
            with w.at(xa + .10 + lw * i, .0, .06, 0): leafd(w, lw - .008, 1.92, 'panel', m='silverwood', t=WG)
        for x0, x1 in ((xa + .15, xa + 1.2), (xa + 1.35, hx - .12)): w.add(strands([[(x0 - .02, -.075, z), (x1 + .02, -.075, z)] for z in np.linspace(.90, 2.0, 12)] + [[(x, -.072, .88), (x, -.072, 2.06)] for x in np.linspace(x0, x1, 11)], .0022, 'steel', 4))
        hangstrips(w, xa + .16, xa + 1.19, 2.02, -.085, 5, 11, ('snack', 'fruit', 'snack', 'herb'), .172, False); cardrack(w, xa + 1.37, hx - .14, .92, 1.27, 8, 3, -.082, 3); [yaam(w, xa + 1.50 + .27 * i, -.125, 2.03, m_, c, .92, g.normal() * 4) for i, (m_, c) in enumerate((('fabricstripe', (1.15, .8, .7)), ('fabricsin', (.5, .7, 1.1)), ('fabricstripe', (.8, 1.0, .7)), ('fabricsin', (1.1, .65, .4)), ('fabricstripe', (.75, .75, 1.2)))[:max(2, int((hx - xa - 1.5) / .27))])]
        [bigbulb(w, x, -.72, H - .30, .032) for x in (-3.2, -1.55, .1)]
    with w.at(2.55, -hy - .62, 0): stonewall(w, 2.9, .30, .5, .26, seed=5, m='streamrock', back=False, batter=2); w.box((0, .36, .30), (2.95, .66, .08), m='concrete', t=(.76, .73, .67), b=.02); greens(w, (-1.2, .02, .20), (1.2, .02, .20), 6, (.18, .34), ('bush', 'fern'))
    with w.at(1.55, -hy - .85, 0, 8):                                           # grill cut from a drum
        an = np.linspace(np.pi, 2 * np.pi, 11); pr = np.c_[np.cos(an) * .25, np.sin(an) * .25]; pr = np.r_[pr, (pr * .95)[::-1]]; w.add(sweep([(-.45, 0, .84), (.45, 0, .84)], pr, 'paint').tint((.10, .32, .24))); w.boxn([(s * .44, 0, .74) for s in (-1, 1)], (.012, .44, .20), m='paint', t=(.10, .30, .22)); w.boxn(np.c_[np.linspace(-.42, .42, 22), np.zeros(22), np.full(22, .85)], (.008, .48, .008), m='steel', t=(.4, .38, .36), b=0); [w.beam((s * .34, q * .10, .62), (s * .44, q * .30, 0), .03, .03, m='paint', t=(.10, .30, .22)) for s in (-1, 1) for q in (-1, 1)]; w.boxn(np.c_[np.linspace(-.3, .3, 6), np.zeros(6), np.full(6, .875)], (.035, .26, .035), m='bark', t=(1.4, .8, .5))
    for x, y in ((.62, -hy - .55), (-.2, -hy - .62), (-1.1, -hy - .58)): stool(w, x, y, 0, .16, .46)
    for s in (1, 3):
        with w.side(s, hx, hy, z0): O = [(-1.3, -.2, 1.0, 1.85), (1.2, 2.1, 0, 1.98)] if s == 1 else [(.2, 1.3, 1.0, 1.85)]; boards(w, -hy, hy, 0, H + .1, O, t=(1.0, .9, .85), bw=.21); [window(w, *o, (140, 120), 'panel') if o[2] > .1 else door(w, *o, (30,), 'board') for o in O]
    with w.side(2, hx, hy, z0): O = [(-2.6, -1.6, 1.0, 1.8), (.4, 1.4, 0, 1.98)]; boards(w, -hx, hx, 0, H + .1, O, bw=.21); window(w, *O[0], (120, 140)); door(w, *O[1], (80,), 'board'); jar(w, 2.4, -.35, -.2, .30, .62); jar(w, 3.1, -.35, -.2, .26, .5)
    with w.at(hx + .02, 0, 0, 90): meter(w, .3, 1.9); firewood(w, 1.2, .8, .36) if False else None
    greens(w, (hx + .28, -2.2), (hx + .28, 2.6), 7, (.3, .55)); greens(w, (-hx - .28, -1.8), (-hx - .28, 2.6), 6, (.3, .55)); aged(w, 34); debris(w, -2.4, -hy - 1.4, 9, 1.0); return fin(w, lean=(.014, -.02), sag=.20, H=6.4, col=(hx + .8, -hy - 1.2, 3.5, 1.0))
def barrel(w, x, y, z=0., r=.27, h=.62, plant_=None):
    """stave barrel with iron hoops; plant_: (kind, size)"""
    n = (18, 10, 7)[w.lod]; w.add(lathe([(r * .84, 0), (r * .86, .01), (r * .98, h * .3), (r, h * .5), (r * .98, h * .7), (r * .86, h * .99), (r * .84, h), (r * .76, h), (r * .76, h * .9), (.001, h * .9)], n, 'silverwood').uvswap().tint(w.tn(1, .1, A3(1.05, .98, .88) / w.t0)[0]).mv(x, y, z))
    if w.lod < 2: w.add(*[lathe([(r * a, h * q - .018), (r * a + .006, h * q - .018), (r * a + .006, h * q + .018), (r * a, h * q + .018)], n, 'steel', cap=False).tint((.5, .42, .36)).mv(x, y, z) for q, a in ((.10, .915), (.32, .985), (.68, .985), (.90, .915))])
    if plant_:
        with w.at(x, y, z + h * .9): plant(w, *plant_)
def antler(w, x, y, z, s=.5):
    """staghorn fern hung from a beam: broad pale fronds upwards, forked ones hanging down"""
    g = w.g; n = (13, 8, 4)[w.lod]
    if w.k == 'H': n //= 2
    w.add(strands([[(x, y, z), (x, y, z - .15), (x, y, z - .28)]], .005, 'steel', 4)); w.add(rock(4, (3, 2, 1)[w.lod], 1, .2, 'soil', (s * .34, s * .34, s * .28)).mv(x, y, z - .38)); az = np.arange(n) * 137.5; leaves(w, np.tile([x, y, z - .36], (n, 1)), az, np.where(np.arange(n) % 3 == 0, 55, 8) + 12. * g.normal(size=n), s * (.8 + .5 * g.random(n)), leafp(1, .22, 1.7, .25, (5, 3, 1)[w.lod]), (.85, 1.0, .72))
def rubble(w, c, hx, hy, z0, z1, flare=.10, seed=1, t=(1, 1, 1)):
    """four sides of a block in rough field stone laid in mortar, from z0 down to z1, wider at the foot: round stones of 20 to 35 cm in uneven courses, deep joints, moss in the joints"""
    g = np.random.default_rng(seed); r = .16; ns, nv = (111, 45, 17)[w.lod], (31, 13, 4)[w.lod]; a = np.radians(np.linspace(0, 90, 7)); k = np.concatenate([np.stack([sx * (hx - r) + r * np.cos(a + b), sy * (hy - r) + r * np.sin(a + b)], 1) for sx, sy, b in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi))]); k = np.r_[k, k[:1]]; d = np.r_[0, np.linalg.norm(np.diff(k, axis=0), axis=1).cumsum()]; L = d[-1]; s = np.linspace(0, L, ns); xy = np.stack([np.interp(s, d, k[:, i]) for i in (0, 1)], 1); e = .02; q = lambda u: np.stack([np.interp(u % L, d, k[:, i]) for i in (0, 1)], 1); T = nz(q(s + e) - q(s - e)); N = np.stack([T[:, 1], -T[:, 0]], 1)
    h = z0 - z1; nr = max(2, round(h / .25)); sd = np.concatenate([np.stack([(np.arange(m) + .5 * (i % 2) + g.uniform(-.24, .24, m)) * L / m % L, np.full(m, (i + .5) * h / nr) + g.uniform(-.05, .05, m)], 1) for i, m in enumerate(g.integers(int(L / .34), int(L / .25) + 1, nr))]); v = np.linspace(0, h, nv); S, V = np.meshgrid(s, v, indexing='ij'); an = S / L * 2 * np.pi; nn = lambda f, i, o=2: vnoise(np.stack([np.cos(an) * L * .16, np.sin(an) * L * .16, V], -1).reshape(-1, 3), f, seed + i, o).reshape(S.shape)
    S_, V_ = S + .05 * nn(2.6, 1), V + .05 * nn(2.6, 2); dx = np.abs(S_[..., None] - sd[:, 0]); dx = np.minimum(dx, L - dx); dv = np.abs(V_[..., None] - sd[:, 1]) * 1.12; D = .55 * np.hypot(dx, dv) + .45 * np.maximum(dx, dv); i = np.argsort(D, -1)[..., :2]; f = np.take_along_axis(D, i, -1); j = f[..., 1] - f[..., 0]; b = np.clip(j / .085, 0, 1) ** .55; of = g.uniform(-.02, .045, len(sd))[i[..., 0]]; rel = -.042 + b * (.085 + of) + .012 * nn(9., 3) * (w.lod < 2); ed = np.clip(V / .03, 0, 1); o = rel * ed + flare * V / h - .05 * (1 - ed)
    P = np.stack([c[0] + xy[:, None, 0] + N[:, None, 0] * o, c[1] + xy[:, None, 1] + N[:, None, 1] * o, z0 - V], -1); P[-1] = P[0]; p = grid(P, 'riverstone', np.stack([S, V], -1)); m = normals(p).reshape(P.shape); p = p if (m[..., :2] * N[:, None]).sum() > 0 else p.flip(); jo = 1 - sstep(.012, .042, j); tone = g.uniform(.74, 1.12, len(sd))[i[..., 0]][..., None] * (1 + g.normal(0, .035, (len(sd), 3)))[i[..., 0]]; ms = np.clip(nn(1.6, 5, 3) * 1.6 + .25, 0, 1)[..., None] * w.st.pick(.45, .6, 0); col = tone * (1 - jo[..., None]) + np.array(w.st.pick((.40, .37, .33), (.42, .40, .37), (1, 1, 1))) * jo[..., None]; col = col * (1 - ms) + np.array(w.st.pick((.40, .46, .27), (.30, .32, .20), (1, 1, 1))) * ms * (.8 + .4 * tone[..., :1]); p.c = np.clip(col.reshape(-1, 3) * np.asarray(t), 0, 1.4); w.add(p)
@asset('MaeKampong_CoffeeDeck', 'Mae Kampong', 'ลานกาแฟริมห้วย')
def coffeedeck(st):
    """Photographs: travelens "08_Village_street" (roofed terrace over the stalls, right of the lane), "07_Stream" (terrace above the water), thethaiger.com "1-2" (weathered rail and planks)
    - terrace one storey up, open on three sides; its rail is at the same time a bar: a thick varnished plank about .45 m wide all round, honey-brown (#a5692f), rounded corner
    - under the plank three level rails and stout posts, no lattice; stools on the inside
    - gable roof along the front, corrugated cement in rows (#77726a), edges pale; bare round rafters, posts of squared teak; roof covers two thirds, the rest is open sky
    - lanterns of cut paper hang from the eave in turn: yellow-green, white, yellow; a big staghorn fern, an enamel lamp shade
    - large round sign before the rail, long dark sign boards below it, wooden barrel as a planter at the corner
    - below the floor a strip roof of dark tiles over the whole front, then a second one lower; stall front of dark upright boards about .95 m with painted words, red water tub
    - floor of wide silver boards; at the back of the terrace posts stand between boulders of the stream
    - stair of planks at the left; picket fence beside it
    - terrace 7.6 x 4.8 m, floor 2.35 m, plank .98 m above the floor, ridge about 5.3 m"""
    w = W(st, 105, t=(1.02, .90, .82)); g = w.g; hx, hy, z = 3.8, 2.4, 2.35; WE = (1.32, 1.26, 1.16); OL = (1.02, .92, .84); xl, xr = -2.1, 3.3; yb = 1.35
    X = np.linspace(-hx + .15, hx - .15, 4)
    for x in X:
        for y in (-hy + .14, 0., hy - .14): post(w, x, y, 0, z - .30, .20, True, t=(.85, .8, .75))
    deckb(w, -hx, hx, -hy, hy, z, .19, .035, 'y', .55, 1.9, t=(1.0, .96, .90), under=False); deck(w, -hx, hx, -hy, hy, z - .034, .19, .002, 'y', .55, 2.1, t=(.8, .75, .7), lose=0)
    # roof over the front of the terrace
    zr, ze, dv = z + 3.0, z + 2.18, 1.72; yr = -.62; sl = (zr - ze) / dv
    with w.at(0, yr, 0): un = lonroofx(w, dv, dv, zr, ze, ze, xl - .35, xr + .45, seed=71, t=(1, 1, 1), saw=False, gut=(False, False), bt=(1.5, 1.4, 1.25), raf=.7, purl=.9, bh=.14, mossy=.3)
    for x in np.linspace(xl, xr, 3):
        for y in (yr - 1.38, yr + 1.38): w.box((x, y, z + (un(1.38) - z) / 2), (.13, .13, un(1.38) - z), t=(1.1, .95, .85)); w.beam((x, y, un(1.38) - .5), (x + (.45 if x < xr else -.45), y, un(1.38) - .08), .06, .07)
        w.beam((x, yr - 1.5, un(1.38) - .09), (x, yr + 1.5, un(1.38) - .09), .10, .15); w.beam((x, yr, un(1.38) - .02), (x, yr, un(0) - .1), .09, .09)
    for y in (yr - 1.38, yr + 1.38): w.beam((xl - .3, y, un(1.38) - .04), (xr + .4, y, un(1.38) - .04), .09, .14)
    khomrow(w, (xl - .3, yr - 1.52, un(1.5) - .02), (xr + .4, yr - 1.52, un(1.5) - .02), 10, .30, [(.62, .78, .14), (.94, .90, .80), (.80, .84, .16)], 'drum', .02, tail=.75); antler(w, xr - .25, yr - 1.45, un(1.45) - .02, .52); antler(w, xl + .3, yr - 1.45, un(1.45) - .1, .40)
    # the bar along three sides
    zb = z + .98; TH = .075
    for a, b, d in (((-hx + .12, -hy + .10), (hx - .12, -hy + .10), 0), ((hx - .12, -hy + .10), (hx - .12, hy - .2), 1), ((-hx + .12, -hy + .10), (-hx + .12, .55), 1)):
        a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); n = max(1, round(L / 1.75)); c = (a + b) / 2; q = np.linspace(0, 1, n + 1)[:, None]; P = a + (b - a) * q; w.boxn(np.c_[P, np.full(n + 1, z + .45)], (.115, .115, .92), t=(1.1, .95, .85)); sz = lambda e, h: (L + .1, e, h) if d == 0 else (e, L + .1, h); w.boxn([(c[0], c[1], z + k_) for k_ in (.14, .38, .62)], sz(.05, .085), t=(1.15, .98, .86)); o = -.07 if d == 0 else .0
        for i, e in enumerate((-.125, .115)): w.box((c[0] + (e * (1 if c[0] > 0 else -1) if d else 0), c[1] + o + (0 if d else e), zb - TH / 2 + .004 * i), sz(.235, TH), m='oiledteak', t=OL, b=.012)
    [stool(w, x, -hy + .72, z, .17, .62, t=(1.2, 1.0, .85)) for x in np.arange(-1.6, 3.2, .72)]; [cup(w, x, -hy + .10, zb, (1, 1, 1), 1.2) for x in (-1.5, .2, 1.9)]; pots(w, (-3.4, -hy + .05), (-2.3, -hy + .05), 3, zb, (.26, .38)); pots(w, (hx - .16, .4), (hx - .16, 1.9), 4, zb, (.26, .40)); barrel(w, hx + .16, -hy - .10, z - .32, .27, .72, ('fern', .5)); w.box((hx + .1, -hy - .1, z - .36), (.7, .7, .07))
    with w.at(1.05, -hy - .20, z + .62): roundsign(w, 'cup', .43, (.95, .94, .90), (.30, .18, .10), (.18, .15, .13), 36)
    with w.at(2.2, -hy - .06, z + .30): wboard(w, 'แม่กำปอง', 1.5, .30, bt=(.50, .42, .38))
    with w.at(-1.2, -hy - .06, z + .30): wboard(w, 'COFFEE', 1.35, .28, bt=(.50, .42, .38))
    with w.at(1.0, yr + .35, z): table(w, 1.5, .75, .74, t=(1.2, 1, .85)); [bench(w, 1.4) for _ in ()]; [stool(w, a, b, 0, .17, .44, t=(1.1, .95, .85)) for a, b in ((-.5, -.62), (.45, -.6), (-.45, .62), (.5, .6))]; cup(w, .2, .1, .74, s=1.15); cup(w, -.35, -.05, .74, s=1.15); bulb(w, 0, 0, un(.3) - z - .06, .55, lit=True)
    with w.at(-1.55, 1.75, z): table(w, 1.1, .7, .74, t=(1.2, 1, .85)); [stool(w, a, b, 0, .17, .44, t=(1.1, .95, .85)) for a, b in ((-.75, 0), (.75, .05))]; cup(w, .1, 0, .74, s=1.15)
    with w.at(1.8, hy - .28, z): bench(w, 1.7, back=True)
    pots(w, (.2, hy - .25), (.8, hy - .25), 2, z, (.6, .8), 'taro'); w.box((-1.6, hy - .1, z + .45), (.115, .115, .92)); w.boxn([(1.1, hy - .1, z + k_) for k_ in (.14, .38, .62, .92)], (5.3, .05, .085), t=(1.15, .98, .86))
    # two strip roofs and the stalls below
    with w.at(0, -hy, 0):
        pentlon(w, 2 * hx + .3, z - .02, z - .20, .55, y=-.02, seed=74, t=(.72, .66, .62), bt=(1.2, .9, .75), mossy=.4, raf=.8); pentlon(w, 2 * hx + .1, z - .26, z - .56, 1.0, y=-.02, seed=75, t=(.85, .82, .78), bt=(1.45, 1.0, .75), knee=True, mossy=.4)
        BD = (.80, .68, .62)
        for a, b in ((-2.55, -.75), (-.65, 1.75)):
            boards(w, a, b, 0, .96, y=-.10, bw=.15, t=BD); w.box(((a + b) / 2, .10, .975), (b - a + .06, .55, .045), t=WE)
        with w.at(.78, -.105, .55): word(w, 'กาแฟ', .36, 0, 0, 0, (1, .90, .62))          # the name stands right of the stair, readable from the lane
        with w.at(2.75, -.135, .60): wboard(w, 'แม่กำปอง', 1.62, .40, lc=(1, .90, .62), bt=(.50, .42, .38))
        boards(w, 1.85, 3.65, 0, .96, y=-.10, bw=.09, t=WE, gap=.02); w.box((2.75, .06, .975), (1.86, .42, .045), t=WE); greens(w, (1.95, .02), (3.55, .02), 8, (.20, .30), ('bush', 'blade'), .99, .03); w.add(lathe([(.17, 0), (.19, .02), (.20, .36), (.21, .37), (.21, .40), (.001, .42)], 18, 'plastic').tint(st.pick((.80, .10, .08), (.38, .10, .09), (.8, .1, .08))).mv(1.35, .10, 1.0)); [glassjar(w, -2.3 + .2 * i, .05, 1.0, .075, .19, c) for i, c in enumerate(((.55, .33, .18), (.85, .6, .25), (.8, .3, .2), (.42, .5, .25)))]
        rowgoods(w, -.55, 1.12, -.08, .998, ('coffee', 'honey', 'tea', 'snack', 'tin'), 21, 3); footboard(w, 2.35, -1.05, 0, 14); espresso(w, -1.2, .12, 1.0); [bulb(w, x, .35, z - .42, .25, lit=x < 0) for x in (-1.6, 1.0, 2.8)]
        for x in (-hx + .1, -.70, 1.80, hx - .1): w.box((x, -.02, (z - .4) / 2), (.13, .13, z - .4), t=WE)
        w.box((.55, 1.75, 1.05), (6.4, .03, 2.1), t=(.55, .48, .42), b=0); boards(w, -2.6, 3.7, 0, z - .36, y=1.70, t=BD); [shelf_(w, x, 1.55) for x in (-1.6, .6, 2.6)]; w.box(*(((.5, .8, .04), (6.5, 2.1, .08)) if st.k == 'S' else ((.5, .8, -.21), (6.5, 2.1, .58))), m='concrete', t=(.74, .72, .67), b=.01)
    with w.side(1, hx, hy): boards(w, -hy, -.6, 0, z - .36, t=BD); boards(w, -.6, -.4, 0, z - .36, t=BD)
    # stair on the left, pickets, stones and plants at the back
    with w.at(-hx - .02, 1.35, 0, 0): pass
    with w.at(-3.15, -hy - 1.95, 0): stair(w, 1.0, .02, z - .02, 2.0, (True, True), 'bars', t=(1.1, .95, .85))
    if st.k != 'S':                                                            # posts go on 45 cm below the ground, the stair stands on a pad of rough concrete edged with stones that goes 1.6 m deep in field stone: no foot in the air on sloping ground; the stringers end inside the pad
        w.boxn([(x, y, -.21) for x in X for y in (-hy + .14, 0., hy - .14)], (.22, .22, .48), m='concrete', t=(.66, .64, .58), b=.02)
        with w.at(-3.15, -hy - 1.95, 0): [w.beam((q * .475, -.06, .06), (q * .475, -.28, -.175), .05 * w.th, .21 * w.th, t=(.8, .72, .66)) for q in (-1, 1)]; w.box((0, .06, -.20), (1.50, 1.10, .46), m='concrete', t=(.70, .67, .60), b=.035); rubble(w, (0, .06), .815, .615, -.050, -1.63, .10, 31); e_ = np.linspace(-.62, .62, 5); stones(w, np.r_[np.c_[e_, np.full(5, -.54), np.full(5, -.09)], [(q * .80, y_, -.08) for q in (-1, 1) for y_ in (-.35, 0., .38)]], np.r_[np.c_[np.full(5, .33), np.full(5, .24), .24 + .05 * g.random(5)], [(.24, .36, .25)] * 6], 'riverstone', (1, 1, 1), (3, 2, 1)[w.lod], .62, .26, 9, False, .13)
    n = 24; C = np.c_[(g.random(n) * 2 - 1) * hx, .4 + 2.3 * g.random(n), .10 + 0 * g.random(n)]; stones(w, C, np.c_[.4 + .6 * g.random(n), .4 + .5 * g.random(n), .3 + .4 * g.random(n)], 'streamrock', sq=.86, n=(4, 2, 1)[w.lod]); moss(w, C + [0, 0, .2], .18); greens(w, (-hx, hy - .1), (hx, hy - .1), 12, (.4, .8), ('fern', 'taro', 'blade', 'fern'), .05, .25)
    P = [(-hx + .1, -hy + .1, z + 2.3), (-2.9, -.6, z + 2.05), (-hx + .1, .9, z + 2.3), (-1.2, 2.2, z + 2.1), (2.6, hy - .1, z + 2.3)]; festoon(w, P, 14); [w.add(pole((x, y, z), (x, y, z + 2.35), .035, 8, .4, w.lod)) for x, y in ((-hx + .1, -hy + .1), (-hx + .1, .9), (2.6, hy - .1))]
    pvc(w, [(hx - .05, hy - .5, .05), (hx - .05, hy - .5, z - .5), (-.5, hy - .3, z - .5)], .024); growth(w, np.c_[(g.random(24) * 2 - 1) * hx, np.full(24, -hy - .5), np.full(24, z - .2)], (.4, 1.6)); growth(w, np.c_[xl + (g.random(16)) * (xr - xl), np.full(16, yr - dv), np.full(16, ze - .05)], (.3, 1.1)); debris(w, 1.0, -hy - .9, 7, .9); w.hx, w.hy = hx, hy
    return fin(w, lean=(.0, -.02), sag=.12, H=5.4, col=(-hx - .2, -hy - .2, 3.0, .7), floor=st.pick(-1.64, -1.64, 0.))
def shelf_(w, x, y, z0=1.0):
    """two boards of jars and bags on a back wall"""
    for z in (z0, z0 + .42): w.box((x, y, z), (1.5, .22, .03))
    rowgoods(w, x - .72, x + .72, y - .09, z0 + .016, ('coffee', 'tin', 'honey'), int(abs(x) * 10) + 31, 2, 0); rowgoods(w, x - .72, x + .72, y - .09, z0 + .436, ('tea', 'coffee', 'herb'), int(abs(x) * 10) + 47, 2, 0)
@asset('MaeKampong_Homestay', 'Mae Kampong', 'โฮมสเตย์แม่กำปอง')
def homestay(st):
    """Photograph: travelens "11_Village" (guest house at the left of the picture, high above the stream)
    - three levels: grey cement ground floor, two open galleries one above the other across the whole front, two equal gables side by side on top
    - ground floor: bare cement posts and beams (#8d8a82), above eye level panels of pierced blocks, below them white boards painted with words and a blue mountain
    - rails red-brown and varnished (#8a4128): lower half a board with a row of round holes, upper half crossed thin laths, broad plank on top
    - squared posts, each with two slanting struts under the beam; ceilings of dark boards, one lamp per bay, big clear bulbs on a wire in front
    - gables: upright dark boards, a louvred vent in the middle, plain brown bargeboards; a strip roof runs below both gables over the upper gallery
    - roof of corrugated sheets, pitch about 33 degrees, valley with a gutter between the gables, pipe down in the middle at the back
    - walls behind the galleries dark boards with doors to each room and a window beside it; bench, washing, slippers
    - trees and shrubs up to the first gallery
    - front 9.4 m, depth 6.8 m, levels 0 / 2.75 / 5.1, plate 7.15, ridge about 8.9 m: height nearly equal to the width"""
    w = W(st, 106, t=(1, .86, .76)); g = w.g; hx, hy = 4.7, 3.4; z1, z2, zp = 2.75, 5.10, 7.15; yb = -hy + 1.55; BR = (.45, .345, .36); BR2 = (.60, .47, .47); CO = (.72, .70, .66); hw = hx / 2; ov = .72; sl = .64; zr = zp + hw * sl + .17
    U = []
    for i, x in enumerate((-hw, hw)):
        L, R = (hw + ov, hw - .02) if i == 0 else (hw - .02, hw + ov)
        with w.at(x, 0, 0): U.append(lonroof(w, L, R, zr, zr - L * sl, zr - R * sl, -hy - .62, hy + .5, seed=81 + i, t=(1.0, .92, .86), bt=(.62, .42, .35), saw=False, bh=.20, gut=(i == 1 and False, False) if i == 0 else (False, False), purl=.95, fas=True, mossy=.45))
    zv = zr - hw * sl; gutter(w, (0, -hy - .6, zv - .02), (0, hy + .75, zv - .06), .11, 'b', .1, out=(0, .02)); un = lambda x: U[0](x + hw) if x < 0 else U[1](x - hw); w.top = lambda x, y: un(x); w.hx, w.hy, w.z1, w.yf = hx, hy, z1, yb
    # cement ground floor
    X = np.linspace(-hx + .14, hx - .14, 5); C = dict(m='concrete', t=CO, b=.012)
    w.boxn([(x, y, z1 / 2 - .12) for x in X for y in (-hy + .16, yb, hy - .14)], (.26, .26, z1 - .26), **C); w.boxn([(0, y, z1 - .24) for y in (-hy + .16, yb, hy - .14)], (2 * hx, .24, .24), **C); w.boxn([(x, 0, z1 - .22) for x in X], (.20, 2 * hy - .1, .20), **C); w.box((0, 0, z1 - .08), (2 * hx - .06, 2 * hy - .06, .09), **C); w.box((0, 0, .06), (2 * hx + .3, 2 * hy + .3, .12), **C)
    with w.at(0, -hy + .16, 0):
        words = [None, 'ยินดีต้อนรับ', 'โฮมสเตย์', None]
        for i in range(4):
            a, b = X[i] + .13, X[i + 1] - .13; c = (a + b) / 2
            if i == 3:                                                          # entrance bay stays open
                w.box((c, 1.4, 1.15), (b - a + .2, .03, 2.1), t=(.45, .4, .36), b=0); continue
            breeze(w, a, b, 1.78, z1 - .38, .195, 0, CO); w.box((c, 0, 1.76), (b - a, .12, .06), **C); w.box((c, .02, .93), (b - a, .09, 1.62), m='paint', t=st.pick((.88, .87, .82), (.46, .45, .40), (.9, .9, .86)), b=0); w.box((c, .30, 2.05), (b - a, .02, .7), t=(.12, .12, .11), b=0)
            if words[i]:
                with w.at(c, -.028, 1.28): word(w, words[i], min(.36, 1.7 / LET[words[i]][4]), 0, 0, 0, (.72, .22, .12) if i == 1 else (.16, .30, .46))
            M = st.pick(np.array([(.20, .36, .58), (.32, .50, .66), (.24, .42, .30)]), np.array([(.16, .20, .24), (.2, .24, .27), (.16, .2, .15)]), np.array([(.20, .36, .58), (.32, .50, .66), (.24, .42, .30)]))
            for k, (h_, q) in enumerate(((.60, 1), (.46, .3), (.24, .9))):      # painted hills
                u = np.linspace(a + .02, b - .02, (25, 9, 4)[w.lod]); zt = .16 + h_ * (.55 + .45 * np.sin(u * (2.1 + k) + i * 2 + k * 1.7)) * 1.; p = grid(np.stack([np.c_[u, np.full(len(u), -.0285 - .002 * k), np.full(len(u), .14)], np.c_[u, np.full(len(u), -.0285 - .002 * k), zt]], 1), 'paint'); w.add((p if normals(p)[:, 1].sum() < 0 else p.flip()).tint(M[k]))
    with w.at(0, 0, .12):
        for s in (1, 2, 3):
            L = hx if s == 2 else hy; O = {1: [(-1.2, .2, 1.1, 2.0), (1.2, 2.1, 0, 2.0)], 2: [(-2.6, -1.4, 1.1, 2.0), (1.4, 2.6, 1.1, 2.0)], 3: [(-.4, 1.0, 1.1, 2.0)]}[s]
            with w.side(s, hx - .12, hy - .12):
                for a, b in gaps(-L + .2, L - .2, [o for o in O if o[2] < .1]): pass
                o_ = [(a, b, c, d) for a, b, c, d in O]; Q = sorted(o_); xs = [-L + .2] + [v for o in Q for v in o[:2]] + [L - .2]
                for a, b in zip(xs[::2], xs[1::2]): w.box(((a + b) / 2, .05, 1.12), (b - a, .10, 2.24), **C)
                for a, b, c, d in Q:
                    if c > .1: w.box(((a + b) / 2, .05, c / 2), (b - a, .10, c), **C)
                    w.box(((a + b) / 2, .05, (d + 2.24) / 2), (b - a, .10, 2.24 - d), **C); (window(w, a, b, c, d, (120, 150), 'panel', t=BR2) if c > .1 else door(w, a, b, 0, d, (30,), 'panel', t=BR2))
    # two galleries
    yr = -hy + .06; XP = np.linspace(-hx + .10, hx - .10, 5)
    for lv, (z, zt) in enumerate(((z1, z2 - .30), (z2, zp - .10))):
        deck(w, -hx, hx, -hy - .04, yb + .3, z, .17, .032, 'x', .55, None, t=(.95, .85, .76)); w.box((0, (yb + hy) / 2, z - .06), (2 * hx - .1, hy - yb, .07), t=(.6, .5, .45), b=0); w.box((0, -hy - .05, z - .11), (2 * hx + .12, .035, .24), m='oiledteak', t=BR2)
        for x in XP:
            w.box((x, yr, (z + zt) / 2), (.13, .13, zt - z), m='oiledteak', t=BR2); w.beam((x, yr, zt - .08), (x, yb, zt - .08), .09, .16)
            for s in (-1, 1):
                if abs(x + s * .5) < hx: w.beam((x + s * .04, yr, zt - .62), (x + s * .46, yr, zt - .10), .055, .07, m='oiledteak', t=BR2)
        w.beam((-hx - .15, yr, zt - .02), (hx + .15, yr, zt - .02), .11, .17, m='oiledteak', t=BR); ringrail(w, (XP[0], yr - .01), (XP[-1], yr - .01), z, .90, 2.33, t=BR, m='oiledteak')
        ringrail(w, (-hx + .10, yr), (-hx + .10, yb), z, .90, 1.5, t=BR, m='oiledteak', ends=(False, False)); (ringrail(w, (hx - .10, yr), (hx - .10, yb), z, .90, 1.5, t=BR, m='oiledteak', ends=(False, False)) if lv else None)
        h = zt - z if lv == 0 else 0; f = (lambda x, h=h: h + .25) if lv == 0 else (lambda x: un(x) - zp + (zp - z) - .01); O = [(-3.95, -3.05, 0, 1.95), (-2.6, -1.5, .75, 1.6), (.75, 1.65, 0, 1.95), (2.1, 3.2, .75, 1.6)]
        with w.at(0, yb, z):
            boards(w, -hx, hx, 0, min(2.05, f(0)) if lv else h + .25, O, t=(.95, .85, .78)); [door(w, *O[i], (95, 40) if i == 0 else (88,), 'panel', t=BR2, m='oiledteak') for i in (0, 2)]; [window(w, *O[i], (150, 160), 'panel', t=BR2, m='oiledteak') for i in (1, 3)]
            with w.at(-1.0, -.32, 0): bench(w, 1.3, back=False); 
            sandals(w, -3.5, -.35, 0, 0, 2); sandals(w, 1.2, -.4, 0, 0, 1)
            for x in (-2.3, 2.3): bulb(w, x, -.7, zt - z - .06, .16, lit=st.k != 'H' or (lv == 1 and x > 0))
        w.box((0, (yr + yb) / 2, zt + .05), (2 * hx - .1, yb - yr, .025), t=(.75, .66, .6), b=0) if lv == 0 else None
        for s in (1, 3):
            with w.side(s, hx, hy, z):
                a, b = (yb, hy) if s == 1 else (-hy, -yb); top = h + .25 if lv == 0 else (zr - (hw + .02) * sl - .17 - z); O = [(.2, 1.2, .75, 1.6)] if s == 1 else [(-1.6, -.6, .75, 1.6)]; boards(w, a, b, -.12, top, O, t=(1, .9, .82)); [window(w, *o, (140, 120), 'panel', t=BR2, m='oiledteak') for o in O]
        with w.side(2, hx, hy, z): O = [(-3.3, -2.3, .75, 1.6), (1.3, 2.3, .75, 1.6)]; boards(w, -hx, hx, -.12, h + .25 if lv == 0 else zp - z, O, t=(1, .9, .82)); [window(w, *o, (120, 150), 'panel', t=BR2, m='oiledteak') for o in O]
    # gables and the strip roof below them
    for sd, yy in ((0, -hy + .05), (2, hy)):
        with w.side(sd, hx, abs(yy), zp):
            for x, i in ((-hw, 0), (hw, 1)):
                q = (i if sd == 0 else 1 - i); T = lambda v, q=q, sd=sd: U[q](v if sd == 0 else -v) - zp
                with w.at(x, 0, 0): gabboards(w, hw + .02, -.08, T, 0., (.95, .82, .74), ops=[(-.42, .42, .42, .92)]); frame_(w, -.42, .42, .42, .92, .07, .05, t=BR2, m='oiledteak'); w.boxn([(0, .0, .47 + .058 * k) for k in range(8)], (.84, .012, .060), rotm('x', 38), t=BR2, m='oiledteak', b=0); w.box((0, .12, .67), (.95, .01, .6), t=(.1, .1, .1), b=0)
            w.box((0, -.01, -.06), (2 * hx, .06, .16), m='oiledteak', t=BR)
    with w.at(0, -hy + .02, 0): pentlon(w, 2 * hx + .5, zp + .10, zp - .16, .74, seed=84, t=(.95, .85, .8), bt=(.75, .5, .42), raf=.7, mossy=.4)
    P = [(-hx - .3, -hy - .75, zp - .55), (-2.0, -hy - .8, zp - .95), (.3, -hy - .8, zp - 1.0), (2.6, -hy - .8, zp - .9), (hx + .3, -hy - .75, zp - .5)]; festoon(w, P, 9, .06)
    # stair on the right side up to the first gallery
    xs = hx + .62; w.box((hx + .56, (yr + yb) / 2 - .02, z1 - .05), (1.12, yb - yr + .1, .07)); [w.box((hx + 1.02, y, z1 / 2 - .05), (.12, .12, z1 - .1), t=(1, .9, .8)) for y in (yr + .05, yb)]; w.boxn([(hx + .56, y, z1 - .17) for y in (yr + .05, yb)], (1.1, .08, .16))
    with w.at(xs, yb + 3.55, 0, 180): stair(w, 1.0, .02, z1 - .02, 3.5, (True, True), 'bars', t=(1.05, .85, .74))
    ringrail(w, (hx + 1.04, yr + .02), (hx + 1.04, yb), z1, .90, 1.5, t=BR, m='oiledteak', ends=(True, True)); ringrail(w, (hx + .04, yr + .02), (hx + 1.04, yr + .02), z1, .90, 1.5, t=BR, m='oiledteak', ends=(False, False))
    [pots(w, (a, yr - .02), (b, yr - .02), n, z_ + .92, (.24, .36)) for a, b, n, z_ in ((-4.3, -2.7, 4, z1), (.3, 1.9, 4, z1), (-1.9, -.4, 3, z2))]; khomrow(w, (-hx + .4, yr - .25, z2 - .36), (hx - .4, yr - .25, z2 - .36), 7, .24, KHOM[:3], sag=.02); washing_ = None
    washing(w, (2.3, yb - .55, z2 + 1.6), (4.3, yb - .55, z2 + 1.6), 4)
    greens(w, (-hx, -hy - .45), (1.7, -hy - .45), 15, (.55, 1.25), ('bush', 'taro', 'fern', 'blade', 'taro'), 0, .22); greens(w, (-hx - .45, -hy + .3), (-hx - .45, hy), 8, (.5, 1.1), z=0, j=.2); greens(w, (-3, hy + .4), (3, hy + .4), 6, (.4, .8)); pots(w, (hx - .4, -hy - .35), (hx + .9, -hy - .35), 3, .0, (.5, .8)); jar(w, 2.75, -hy + .55, .12, .26, .52)
    pvc(w, [(-hx - .02, hy - .3, .1), (-hx - .02, hy - .3, z2 - .3), (-hx - .02, yb + .2, z2 - .28)], .024); dish(w, hx + .15, 1.2, zp - .25, 40)
    with w.at(hx + .02, .9, 0, 90): meter(w, 0, 1.9 + .8)
    aged(w, 40); debris(w, -1.5, -hy - 1.3, 9, 1.1); return fin(w, lean=(.012, -.016), sag=.22, H=8.8, col=(hx + .8, -hy - .9, 3.6, 1.1))
# ------------------------------------------------------------------ stream, lane, bridge: 6.2 m modules, level in themselves; the scene tilts them by the slope of the valley (6.2 cm a metre)
PIT = 6.2; FALL = .062
def pern(x, y, f=1., s=0, o=3):
    """noise that repeats every module length along y"""
    a = np.asarray(y, float) / PIT * 2 * np.pi; r = PIT / (2 * np.pi); return vnoise(np.stack([np.asarray(x, float) * f, np.cos(a) * r * f, np.sin(a) * r * f + s * 7.3], -1).reshape(-1, 3), 1., s, o).reshape(np.shape(a))
def field(w, x0, x1, fz, m, tint=None, dx=.10, dy=.12, skirt=True, y0=-PIT / 2, y1=PIT / 2, uvs=1., zs=None, xs=None, ys=None):
    """land between x0 and x1 at height fz(X, Y); tint(X, Y, Z) -> (n, 3); closed down to z = 0 at both long sides; with zs all four sides run down to zs, below the ground"""
    k = (1, 2, 5)[w.lod]; nx, ny = max(2, int((x1 - x0) / dx / k)), max(2, int((y1 - y0) / dy / k)); X, Y = np.meshgrid(np.linspace(x0, x1, nx + 1) if xs is None else xs, np.linspace(y0, y1, ny + 1) if ys is None else ys, indexing='ij'); Z = fz(X, Y); Z = np.maximum(Z, .004) if zs is None else Z; P = np.stack([X, Y, Z], -1); U = np.stack([X, Y], -1) * uvs
    if m == 'bankearth': l = np.r_[0, np.cumsum(np.hypot(np.diff(X, axis=0), np.diff(Z, axis=0)).mean(1))]; U[..., 0] = (X[:1] + l[:, None]) * uvs          # measured along the slope, so that the earth of a steep bank is not drawn out
    if zs is not None:
        P = np.pad(P, ((1, 1), (1, 1), (0, 0)), 'edge'); P[[0, -1], :, 2] = zs; P[:, [0, -1], 2] = zs; U = np.pad(U, ((1, 1), (1, 1), (0, 0)), 'edge'); d = np.maximum(np.pad(Z, 1, 'edge') - zs, .05); U[0, :, 0] -= d[0]; U[-1, :, 0] += d[-1]; U[:, 0, 1] -= d[:, 0]; U[:, -1, 1] += d[:, -1]
    elif skirt: P = np.concatenate([P[:1] * [1, 1, 0], P, P[-1:] * [1, 1, 0]]); U = np.concatenate([U[:1] - [.3, 0], U, U[-1:] + [.3, 0]])
    p = grid(P, m, U); p = p if normals(p)[:, 2].sum() > 0 else p.flip()
    if tint is not None: v = p.v; p = p.cp(c=np.asarray(tint(v[:, 0], v[:, 1], v[:, 2]), float) * np.ones((len(v), 3)))
    w.add(p); w.add(under(x0, x1, y0, y1, zs, m)) if zs is not None else None; return p
def under(x0, x1, y0, y1, z, m):
    """flat bottom of a block that is set into the ground"""
    p = grid(np.array([[(x0, y0, z), (x0, y1, z)], [(x1, y0, z), (x1, y1, z)]], float), m); return p if normals(p)[:, 2].sum() < 0 else p.flip()
def vines(w, C, L=(.3, .9), leaf=.075, out=(0, 0), t=(.80, 1.0, .62), n=9, r=.004):
    """living creepers hanging from the points C, with heart-shaped leaves; out: drift per metre"""
    g = w.g; C = np.asarray(C, float).reshape(-1, 3); C = C if w.lod == 0 else C[::(3, 8)[w.lod - 1]]
    if not len(C): return
    ln = L[0] + (L[1] - L[0]) * g.random(len(C)); u = np.linspace(0, 1, 6); wv = np.cumsum(g.normal(size=(len(C), 6, 3)) * [.035, .035, .01], 1); P = C[:, None] + ln[:, None, None] * u[None, :, None] * np.array([out[0], out[1], -1.])[None, None] + wv * (u > 0)[None, :, None]
    if w.lod < 2: w.add(strands(P, r, 'bark', 4, w.tn(len(C), .2, (.9, 1.1, .6) / w.t0)))
    m = max(2, n // (1, 1, 2)[w.lod]); q = g.random((len(C), m)); i = np.minimum((q * 5).astype(int), 4); f = q * 5 - i; a = np.arange(len(C))[:, None]; D = P[a, i] * (1 - f[..., None]) + P[a, i + 1] * f[..., None]; k = len(C) * m; leaves(w, D.reshape(-1, 3), g.random(k) * 360, g.normal(size=k) * 25 - 25, leaf * (.7 + .7 * g.random(k)) * (1, 1.6, 2.8)[w.lod], leafp(1, .82, .5, .16, (3, 2, 1)[w.lod]), np.asarray(t) * w.st.pick(1, .8, 1), .35)
SURF = lambda y: .42 - FALL * (y + PIT / 2) + .16 * sstep(1.36, 1.47, np.asarray(y, float)) + .10 * sstep(-.21, -.12, np.asarray(y, float)) + (FALL * PIT - .26) * sstep(-1.79, -1.69, np.asarray(y, float))          # three pools, each held by a low sill of stones; between them the water drops within 10 cm
def litterbank(w, fz, X, L, seed=0, n=1.):
    """what lies on an earth bank under trees: small stones half in the ground, roots that creep down the slope, dead leaves. X = strips (x0, x1), L = length along y"""
    st, g = w.st, np.random.default_rng(seed); k = (1, .4, .15)[w.lod] * n; wd = np.array([b - a for a, b in X]); pick = lambda m: (lambda i: np.array([X[j][0] for j in i]) + g.random(m) * wd[i])(g.choice(len(X), m, p=wd / wd.sum())); G = lambda x, y: fz(np.asarray(x, float), np.asarray(y, float))
    m = int(46 * k * L * wd.sum() / 7); x, y = pick(m), (g.random(m) - .5) * L; s = .022 + .075 * g.random(m) ** 2.6; stones(w, np.c_[x, y, G(x, y) + s * .10], np.c_[s * 1.3, s, s * .72], 'streamrock', st.pick((1.10, .98, .80), (.92, .88, .82), (1, 1, 1)), sq=.9, n=(2, 1, 1)[w.lod], seed=seed + 1)
    m = int(15 * k * L * wd.sum() / 7)
    for _ in range(m):                                                          # roots: down the slope and along it, now and then under the ground
        x, y = float(pick(1)[0]), (g.random() - .5) * L * .92; l = g.uniform(.25, .75); a = g.uniform(-.9, .9) + (0 if x > 0 else math.pi); q = np.linspace(0, 1, 9); a = a + np.cumsum(g.normal(size=9)) * .28; px = np.clip(x - .4 * l * math.cos(a[0]) + np.r_[0, np.cumsum(np.cos(a[1:]) * l / 8)], -2.2, 2.2); py = np.clip(y + np.r_[0, np.cumsum(np.sin(a[1:]) * l / 8)], -L / 2, L / 2); r = g.uniform(.005, .013) * (1 - .7 * q); w.add(tube(np.c_[px, py, G(px, py) + r * .4 - .035 * (q > .97) - .035 * (q < .03) + .006 * np.sin(q * 11)], r, (6, 4, 3)[w.lod], 'bark').tint(w.tn(1, .2, st.pick((1.25, 1.05, .85), (1.0, .92, .84), (1, 1, 1)))[0]))
    m = int(150 * k * L * wd.sum() / 7); x, y = pick(m), (g.random(m) - .5) * L; q = pern(x, y, 1.6, seed + 5, 2) > -.25; x, y = x[q], y[q]; m = len(x); e = .02; nx, ny = (G(x + e, y) - G(x - e, y)) / (2 * e), (G(x, y + e) - G(x, y - e)) / (2 * e); a = g.random(m) * 360; t = np.radians(a); up = np.degrees(np.arctan(nx * np.cos(t) + ny * np.sin(t)))
    leaves(w, np.c_[x, y, G(x, y) + .012], a, up + g.normal(size=m) * 7, .05 + .06 * g.random(m), leafp(1, .42, .3, .14, 2, two=False), st.pick((1.10, .74, .40), (.62, .46, .30), (1, 1, 1)), .45)
@asset('MaeKampong_StreamChannel', 'Mae Kampong', 'ลำห้วยแม่กำปอง')
def streamchannel(st):
    """Photographs: travelens "07_Stream" (three pictures: boulders in brown water; retaining wall with creepers; stream beside the lane)
    - water the colour of milky tea to ochre (#a87a3c), clear and thin over sand at the edge, in still pools between short falls
    - the bed is one polished sheet of ochre to rust-orange rock (#a8642c, #c08a4a); the water runs through it as one stream, white only on short slides of 10 to 16 cm between the stones
    - tan boulders from 15 cm to 1.1 m, blunt blocks and flat slabs in heaps that lean on each other (#9a8a6c), the wet foot dark, a few with moss
    - one bank a low dry wall of flat dark stones, completely overgrown from above: creepers with heart-shaped leaves, ferns, yellow-green tufts
    - other bank earth and gravel (#9c6f4a) with loose stones, shrubs, dead brushwood; black and blue water hoses lie along it, a piece of grey pipe
    - wood, planks and house posts come right to the edge
    - channel 2.3 m wide, banks to about .95 m on the wild side, .6 m on the side of the lane"""
    w = W(st, 108, t=(1, 1, 1)); g = w.g; H = st.k == 'H'; hw = 1.20
    BL = lambda x: .06 + .62 * sstep(hw - .10, hw + .42, x) - .30 * sstep(1.62, 1.95, x)
    def bed(X, Y): e = pern(X, Y, .9, 3) * .16; xx = X + e; return .055 + .05 * pern(X, Y, 1.6, 5) + .16 * sstep(.75, 1.25, xx) + .52 * sstep(1.15, 1.62, xx) - .80 * sstep(1.62, 2.30, X + .10 * e / .16) + .92 * sstep(1.18, 1.32, -X) - 1.10 * sstep(1.56, 2.32, -X + .12 * e / .16) + .05 * pern(X, Y, 3., 6) * (np.abs(X) > 1.0)
    top = lambda X, Y: np.maximum(bed(X, Y), np.where((X > -1.3) & (X < 1.6), bedrock(X, Y), -9))
    def bedt(x, y, z):
        s = SURF(np.clip(y, -PIT / 2, PIT / 2)); wet = 1 - sstep(.0, .10, z - s); d = 1 + .30 * pern(x, y, 2.2, 9); so = np.where((np.abs(x) > 1.35)[:, None], (.66, .86, .46), (.98, .92, .80)) if st.k == 'S' else A3(1.02, .96, .88) + (A3(.74, .86, .58) - A3(1.02, .96, .88)) * sstep(.10, .55, pern(x, y, 1.7, 77, 3) + .5 * (np.abs(x) - 1.6))[:, None]; return so * d[:, None] * (1 - .38 * wet)[:, None]
    field(w, -2.25, 2.25, bed, 'bankearth' if st.k != 'S' else 'soil', bedt, .075, .10, zs=-.6)
    k = (1, 2, 5)[w.lod]; X, Y = np.meshgrid(np.linspace(-1.32, 1.62, 84 // k + 1), np.linspace(-PIT / 2, PIT / 2, 150 // k + 1), indexing='ij'); Z = bedrock(X, Y); P = np.pad(np.stack([X, Y, Z], -1), ((0, 0), (1, 1), (0, 0)), 'edge'); P[:, [0, -1], 2] = -.3; q = orientto(grid(P, 'rustrock', np.stack([P[..., 0], P[..., 1] + .9 * P[..., 2]], -1)), (0, 0, 1)); v = q.v; dz_ = v[:, 2] - SURF(np.clip(v[:, 1], -PIT / 2, PIT / 2)); wet = 1 - sstep(.045, .15, dz_ + .05 * pern(v[:, 0], v[:, 1], 3., 25, 2)); n_ = pern(v[:, 0], v[:, 1], 1.1, 26); gn = sstep(.75, 1.35, np.abs(v[:, 0]) + .35 * n_)[:, None] * (1 - .5 * wet[:, None])
    cc = np.array(st.pick((.62, .72, .90), (.95, .95, .95), (1, 1, 1))) * (1 + .22 * n_)[:, None] * (1 - np.array([.52, .57, .60]) * wet[:, None]); w.add(q.cp(c=cc * (1 - gn * .55) + np.array([.50, .62, .50]) * gn * .55))          # wet and deep in colour at the water, green-brown towards the banks
    # water
    k = (1, 2, 5)[w.lod]; nx, ny = (92, 30, 8)[w.lod], (204, 66, 16)[w.lod]; X, Y = np.meshgrid(np.linspace(-1.36, 1.36, nx + 1), np.linspace(-PIT / 2, PIT / 2, ny + 1), indexing='ij'); rn = pern(X, Y, 2.6, 11, 2) * .012 + pern(X, Y * 1., 7., 12, 1) * .005; Z = SURF(Y) + rn; p = grid(np.stack([X, Y, Z], -1), 'brookwater', np.stack([X, Y], -1) * .62); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w.add(p.tint(st.pick((1.30, 1.02, .70), (1, 1, 1), (1, 1, 1))))
    for s in (-1, 1): y_ = s * (PIT / 2 - .004); q = np.linspace(-1.36, 1.36, 13); e = grid(np.stack([np.c_[q, 0 * q + y_, np.full(13, float(SURF(y_)) + .004)], np.c_[q, 0 * q + y_, np.full(13, -.3)]]), 'brookwater', np.stack([np.c_[q, 0 * q], np.c_[q, 0 * q + .5]])); w.add(e if normals(e)[:, 1].sum() * s > 0 else e.flip())          # the cut through the water at both ends
    zf = lambda X, Y: SURF(np.clip(Y, -PIT / 2, PIT / 2))
    for i, (x, a, b, wd, de) in enumerate(SLIDES):                             # the water leaves the pool over the lip, falls 10 to 16 cm and turns white on the way down; froth only where it lands
        ta, tb = float(SURF(a + .02)), float(SURF(b - .02)); y = np.array([a + .035, a - .005, a - .045, b - .005, b - .030]); q = np.c_[x + .012 * np.sin(y * 9 + i), y, [ta + .004, ta + .001, ta - .30 * (ta - tb), tb + .30 * (ta - tb), tb - .012]]; de = de * st.pick(1, .55, 1); fo = np.array(st.pick((1, 1, 1), (.60, .56, .52), (1, 1, 1)))
        p = F.fall(st, q, np.array([.80, .90, .96, 1., 1.06]) * wd, (1, 0, 0), 60 + i, dense=.55 * de + .15, out=(0, -1, .5)); uv = p.uv.copy(); uv[..., 1] = 1 - (1 - uv[..., 1]) * (.34 + .16 * (i % 3)); soft(w, p.cp(uv=uv).tint(fo), F.splash(st, (x, b - .055, tb + .001), wd * .46, .030 + .10 * wd * de, 70 + i, n=(4, 2, 1)[w.lod]).tint(fo))          # the sheet is long; a short fall takes only its upper part, so that the threads keep their length
        for j in range(0 if H or de < .7 else 1): l = .13 + .08 * wd; yd = b - .10 - l * .9; soft(w, F.drift(st, (float(x + (CHAN(yd) - CHAN(b)) * .8 + wd * (.20, -.24)[j] * (-1) ** i), yd, float(SURF(yd)) + .017), .030 + .05 * wd, l, 7 * (-1) ** (i + j), 80 + i * 3 + j, bool(i % 2)).tint(np.array(st.pick((.80, .75, .66), (.42, .46, .42), (1, 1, 1)))))          # thin streaks that run on from the foot
    boulders(w, [(x, y, float(SURF(y + .10)) + .028 - .36 * c, a, b, c, rz, 0) for x, y, a, b, c, rz in SILLS], lambda x, y: float(SURF(y)), (.92, .92, .92), n=(7, 4, 2)[w.lod], seed=3, spray=[(x, b, wd * .8) for x, a, b, wd, _ in SLIDES], green=.2, tones=st.pick([(1.30, 1.14, .90), (1.10, 1.02, .90), (1.45, 1.22, .88)], None, None))
    # boulders of every size, carried together by the floods and leaning on each other
    B = [(-.90, -.80, 1.05, .82, .74, 24, -6), (-1.00, -.18, .58, .48, .40, -14, 14), (-.50, -.44, .36, .30, .26, 40, -18), (-.64, -1.36, .42, .34, .30, 8, 10), (-1.04, -1.62, .52, .56, .46, 0, 0), (-.80, -.10, .22, .18, .15, 70, 0),
         (1.00, .30, 1.02, .78, .27, 78, 6), (1.06, 1.34, .84, .80, .72, 15, 5), (.70, .84, .40, .32, .28, -24, 16), (1.26, .88, .46, .40, .40, 0, -10), (.62, -.16, .24, .20, .15, 30, 0), (.76, -.42, .15, .13, .10, 0, 0),
         (-.86, 1.76, .94, .68, .56, -28, -8), (-.40, 2.20, .42, .34, .24, 35, 12), (-1.06, 2.42, .56, .52, .50, 0, 0), (-.46, 1.22, .32, .27, .22, 0, -14), (-.98, 1.10, .44, .40, .34, 20, 12), (-.70, .86, .17, .14, .11, 0, 0),
         (.98, -2.20, .96, .66, .46, 72, -7), (.56, -2.62, .44, .37, .24, -30, 14), (1.16, -1.52, .54, .48, .50, 24, 0), (.70, -1.62, .27, .23, .19, 0, 12), (.62, -2.00, .17, .15, .11, 50, 0), (.98, 2.52, .62, .50, .30, -14, 10), (.60, 2.30, .24, .20, .14, 0, 0), (-.84, -2.50, .74, .56, .40, -40, 9), (-.36, -2.36, .30, .25, .18, 14, -8), (-.52, 2.70, .20, .17, .12, 0, 0)]
    boulders(w, [(x, y, float(bedrock(np.array([x]), np.array([y]))[0]) + c * .36, a * 1.1, b * 1.1, c * 1.12, rz, tl) for x, y, a, b, c, rz, tl in B], lambda x, y: float(SURF(y)), (1, 1, 1), spray=[(.2, 1.2, .55), (.2, -.3, .45), (-.3, -1.9, .60)], green=.28, tones=st.pick([(1.62, 1.36, .98), (1.30, 1.20, 1.0), (1.85, 1.45, .92), (1.14, 1.08, .94), (1.70, 1.50, 1.18)], None, None))
    m = 70; x = (g.random(m) * 2 - 1) * 1.2; y = (g.random(m) - .5) * PIT * .96; q_ = np.abs(x - CHAN(y)) > .42; x, y = x[q_], y[q_]; m = len(x); s = .035 + .15 * g.random(m) ** 3; stones(w, np.c_[x, y, top(x, y) + s * .16], np.c_[s * 1.3, s, s * .62], 'streamrock', st.pick((1.35, 1.12, .82), (.9, .85, .8), (1, 1, 1)), sq=.9, n=(3, 2, 1)[w.lod], seed=2); m = 150 if w.lod == 0 else 30; x = .92 + .50 * g.random(m); y = -.6 + (g.random(m) - .5) * 1.1; s = .02 + .06 * g.random(m) ** 2; stones(w, np.c_[x, y, top(x, y) + s * .15], np.c_[s * 1.3, s, s * .6], 'streamrock', (1.35, 1.10, .80), sq=.9, n=(2, 1, 1)[w.lod], seed=4)
    # dry wall on the wild side
    for i in range(3):
        y = -PIT / 2 + PIT * (i + .5) / 3; z = .02
        with w.at(-1.22, y, z, 90): stonewall(w, PIT / 3, .86, .30, .21, seed=i * 2 + 41, batter=7, m='streamrock', t=(.66, .66, .58), back=False)
    q = 60; y = (g.random(q) - .5) * PIT * .97; vines(w, np.c_[-1.30 - .12 * g.random(q), y, .92 + .10 * g.random(q)], (.25, .75), .085, (.22, 0), st.pick((.72, .95, .50), (.55, .60, .36), (1, 1, 1)), 10); greens(w, (-1.45, -2.9), (-1.45, 2.9), 13, (.30, .62), ('bush', 'fern', 'bush', 'blade', 'taro'), .93, .10); greens(w, (-1.72, -2.8), (-1.72, 2.8), 9, (.35, .7), ('bush', 'fern', 'taro'), .74, .10); ferns(w, [(-1.20, y_, .42 + .25 * g.random()) for y_ in (-2.3, -.9, .4, 2.2)], .30, ('fern',))
    # lane side: earth, shrubs, hoses, brushwood, old pipe
    greens(w, (1.50, -2.9), (1.50, 2.9), 12, (.26, .52), ('fern', 'bush', 'blade', 'bush', 'taro'), .55, .12); greens(w, (1.82, -2.9), (1.82, 2.9), 10, (.24, .42), ('bush', 'fern', 'blade'), .34, .08); greens(w, (2.08, -2.8), (2.08, 2.8), 9, (.24, .40), ('fern', 'bush', 'blade'), .02, .06); greens(w, (-2.04, -2.8), (-2.04, 2.8), 10, (.30, .5), ('fern', 'bush', 'fern', 'taro'), .18, .08)
    if w.lod < 2:
        yy = np.linspace(-PIT / 2, PIT / 2, 26); hx_ = lambda o, f: 1.30 + o + .06 * np.sin(yy * 2 * np.pi / PIT * f + o * 9); zb = lambda xx: top(xx, yy) + .035
        for o, f, r, c in ((.0, 2, .020, (.07, .07, .08)), (.10, 3, .014, (.10, .22, .46)), (.05, 1, .013, (.07, .07, .08))): xx = hx_(o, f); w.add(tube(np.c_[xx, yy, zb(xx)], r, 7, 'plastic').tint(c))
        a, b = A3(1.40, -.95, .66), A3(1.52, .35, .74); w.add(tube([a, b], .055, 12, 'plastic').tint((.52, .52, .50)))
        m = 26; q = g.random(m); P0 = np.c_[1.15 + .45 * q, -2.6 + 1.5 * g.random(m), .45 + .2 * q]; D = np.c_[g.normal(size=m) * .25, g.normal(size=m) * .5, .04 + .12 * g.random(m)]; w.add(strands(P0[:, None] + D[:, None] * np.linspace(-1, 1, 4)[None, :, None] + g.normal(size=(m, 4, 3)) * .012, .006 + .008 * g.random((m, 1)), 'bark', 5, w.tn(m, .2, (1.3, 1.15, .95))))
    mo = 40; x = g.choice([-1, 1], mo) * (1.25 + .4 * g.random(mo)); y = (g.random(mo) - .5) * 5.9; moss(w, np.c_[x, y, top(x, y) + .01], .10)
    if st.k != 'S' and w.lod < 2: litterbank(w, bed, ((1.28, 1.98), (-2.05, -1.42)), PIT * .97, seed=11)
    if H: greens(w, (.9, -2.8), (1.1, 2.8), 8, (.3, .6), z=.32); u = np.linspace(-1, 1, 9); w.add(tube(np.c_[u * 1.75, .55 + .5 * u, .80 + .16 * u + .05 * np.sin(u * 6)], .11 * np.linspace(1.1, .6, 9), 10, 'bark')); debris(w, .1, -.9, 5, .7)
    phang(w, .30, .42, float(SURF(.42)) + .004, 0, True); return fin(w, wob=0, floor=-.6)
@asset('MaeKampong_LaneModule', 'Mae Kampong', 'ทางเดินในหมู่บ้านแม่กำปอง')
def lanemodule(st):
    """Photographs: Commons "หมู่บ้านแม่กำปอง เชียงใหม่.jpg" (wet main lane), travelens "07_Stream" 3 (narrow lane beside the stream), "08_Village_street" from above
    - one car wide, plain cast cement of a warm brown-grey (#a08a70 wet, #b9ab97 dry), joints across every 3 m and one along the middle, broom marks, cracks, patches of newer cement
    - damp: dark wet areas along the edges; in the hollows still puddles with a round shore and a dark wet band
    - worn white line near each edge
    - on the side of the stream a strip of weeds and a low rail of thin square steel tube on short feet, about 28 cm high, its black paint worn
    - on the side of the houses a shallow gutter with moss, then a low kerb of stones and cement with earth, ferns and red leaves behind it
    - no cobbles anywhere"""
    w = W(st, 109, t=(1, 1, 1)); g = w.g; xa, xb = -1.70, 1.62; T = .115
    c0 = lambda X, Y: T + .022 * (1 - ((X - (xa + xb) / 2) / ((xb - xa) / 2)) ** 2) + .010 * pern(X, Y, .8, 21) + .002 * pern(X, Y, 5., 22)
    PD = [(.92, -1.55, .27, .62, 5), (-1.02, .65, .21, .52, -8), (.22, 2.0, .16, .40, 12)] + ([(-.4, -2.0, .20, .40, 30), (1.0, .9, .17, .42, -10)] if st.k == 'H' else [])
    def pud(x, y, i):
        """distance in metres to the shore of puddle i, negative in the water: a thin, ragged outline with bays and small islands"""
        px, py, rx, ry, rz = PD[i]; c_, s_ = math.cos(math.radians(rz)), math.sin(math.radians(rz)); u, v = ((x - px) * c_ + (y - py) * s_) / rx, (-(x - px) * s_ + (y - py) * c_) / ry; q = np.maximum(np.hypot(u, v), 1e-6); a = np.arctan2(v, u); r = 1 + .13 * np.cos(2 * a + i * 2.1) + .08 * np.cos(3 * a + i * 1.3 + 1); return (q - r) * np.hypot(u * rx, v * ry) / q + .125 * pern(x, y, 3.6, 45 + i, 3) + .030 * pern(x, y, 15., 46, 2)
    LV = [float(c0(np.array([q_[0]]), np.array([q_[1]]))[0]) for q_ in PD]
    def cz(X, Y):
        """the lane with a very flat dip at every puddle; the water stands 3 mm below the cement round it"""
        Z = c0(X, Y)
        for i, l_ in enumerate(LV): e = pud(X, Y, i); k = sstep(.30, .08, e); Z = Z * (1 - k) + l_ * k - .012 * sstep(.045, -.135, e)
        return Z
    def damp(x, y):
        """1 at the shore of a puddle, fading out 5 to 15 cm from it"""
        o = np.zeros(len(x))
        for i in range(len(PD)): o = np.maximum(o, sstep(.10 + .06 * pern(x, y, 2.3, 44), -.01, pud(x, y, i)))
        return o
    def ct(x, y, z, wa=False):
        u_, v_ = x + .34 * pern(x, y, 1.9, 81), y + .34 * pern(x, y, 1.9, 82); d = .5 + .5 * pern(u_ * .8 + .5 * v_, v_, .9, 31) + .10 * pern(x, y, 4.3, 83); wet = sstep(.52, .80, d + .24 * sstep(.95, 1.45, np.abs(u_ + .04)) + .3 * np.exp(-((u_ - .5) / .16) ** 2) * pern(u_, v_, .5, 8)); f = 1 + .10 * pern(x, y, 3.2, 33) + .06 * pern(x, y, 9., 34); sl = (np.floor((y + PIT / 2) / (PIT / 2)) + 2 * (x > -.04)).astype(int) % 4; b = np.array([(1.16, .97, .76), (1.06, .90, .72), (1.24, 1.03, .80), (1.10, .92, .70)])[np.clip(sl, 0, 3)] * st.pick(.95, .72, 1); mo = sstep(1.38, 1.62, np.abs(x + .04)) * (.5 + .5 * pern(x, y, 2., 36)); c = b * f[:, None] * (1 - .42 * wet)[:, None]; ln_ = np.maximum(sstep(.062, .030, np.abs(x - xa - .17)), sstep(.062, .030, np.abs(x - xb + .17))) * sstep(-.35, .75, pern(np.sign(x) * 1.4, y, 2.2, 41) + .30 * pern(x, y, 11., 42)) * st.pick(.62, .26, 1) * (w.lod < 2); c = c * (1 - ln_[:, None]) + np.array([1.95, 1.86, 1.72]) * st.pick(1, .8, 1) * ln_[:, None]; c = c * (1 - st.pick(.52, .45, .5) * (1 if wa else damp(x, y)[:, None])); return (c * (1 - .55 * mo[:, None]) + np.array([.42, .52, .26]) * .55 * mo[:, None]) * LF
    LM, LF = ('slab', np.array({'N': (.916, .958, .988), 'H': (1.187, 1.269, 1.141)}[st.k])) if st.k != 'S' else ('concrete', 1.)          # the streak-free cement, as assets.level() would choose it for larger faces
    def fine(a, b, ax, inside):
        """grid lines from a to b, close together where a puddle lies"""
        t = np.linspace(a, b, 600); k = (1, 2, 4)[w.lod]; h = np.full(600, .060 * k)
        for q_ in PD:
            if inside(q_): h = np.minimum(h, np.where(np.abs(t - q_[ax]) < q_[2 + ax] * 1.25 + .10, (.019, .021)[ax] * k, 9))
        c = np.r_[0, np.cumsum((1 / h[1:] + 1 / h[:-1]) / 2 * np.diff(t))]; return np.interp(np.linspace(0, c[-1], int(c[-1]) + 2), c, t)
    for i in range(2):                                                          # four slabs with open joints
        for a, b in ((xa, -.05), (-.035, xb)): ya, yb = -PIT / 2 + i * PIT / 2 + (.008 if i else 0), -PIT / 2 + (i + 1) * PIT / 2 - (.008 if not i else 0); hit = lambda q_: a - .1 < q_[0] < b + .1 and ya - .1 < q_[1] < yb + .1; field(w, a, b, cz, LM, ct, .06, .06, True, ya, yb, xs=fine(a, b, 0, hit), ys=fine(ya, yb, 1, hit))
    w.box((-.04, 0, .05), (xb - xa - .1, PIT, .10), m='soil', t=(.4, .36, .3), b=0)
    for i, (x, y, rx, ry, rz) in enumerate(PD):                                 # still water in the dips; its shore is where the cement rises through it
        m = (27, 15, 9)[w.lod]; X, Y = np.meshgrid(x + np.linspace(-1, 1, m) * (max(rx, ry) * 1.3 + .04), y + np.linspace(-1, 1, m) * (max(rx, ry) * 1.3 + .04), indexing='ij'); q = orientto(grid(np.stack([X, Y, 0 * X + LV[i] - .003], -1), 'puddle' if st.k != 'S' else 'paddywater', np.stack([X, Y], -1)), (0, 0, 1)); e = pud(q.v[:, 0], q.v[:, 1], i); f = np.where(q.f < 0, q.f[:, [2]], q.f); k = (e[f].min(1) < .06) & (np.abs(q.v[f][..., 0] - (xa + xb) / 2).max(1) < (xb - xa) / 2 - .02); w.add(q.cp(f=q.f[k], uv=q.uv[k], m=q.m[k], c=ct(q.v[:, 0], q.v[:, 1], q.v[:, 2], True) if st.k != 'S' else np.ones((len(q.v), 3))))          # the paving seen through the water; the puddle shows only by what it mirrors
    if w.lod < 2:                                                               # cracks
        for x0, y0, dx, dy in ((-1.6, -.9, 1.5, .5), (.2, 1.0, 1.35, -.6), (-.9, 2.2, .8, .75)): u = np.linspace(0, 1, 16); X = x0 + dx * u + .05 * g.normal(size=16); Y = y0 + dy * u + .05 * g.normal(size=16); s_ = strands([np.c_[X, Y, cz(X, Y) - .001]], .0045, 'soil', 4); w.add(s_.tint((.22, .2, .17)))
    # strip along the stream
    lz = lambda X, Y: .10 + .035 * pern(X, Y, 1.7, 51) - .10 * sstep(-2.45, -2.75, X); field(w, -2.75, xa, lz, 'bankearth' if st.k != 'S' else 'soil', lambda x, y, z: np.where((pern(x, y, 1.9, 52) > -.05)[:, None], (.58, .70, .36), (.82, .74, .62)) * (1 + .2 * pern(x, y, 5., 53))[:, None], .08, .10)
    c = st.pick((.20, .17, .15), (.16, .10, .07), (.05, .05, .05)); [w.box((-1.86, y, .265), (.05, PIT / 2 - .004, .05), m='steel', t=c, b=.004) for y in (-PIT / 4, PIT / 4)]; w.boxn([(-1.86, y, .18) for y in (-2.9, -1.45, -.10, .10, 1.4, 2.85)], (.04, .04, .14), m='steel', t=c); w.boxn([(-1.86, y, .085) for y in (-2.9, -1.45, 0, 1.4, 2.85)], (.16, .20, .07), m='concrete', t=(.8, .77, .7)); C = np.c_[-1.79 + .07 * g.normal(size=150), (g.random(150) - .5) * PIT * .97, np.full(150, .10)]; turf(w, C[bald(C[:, 0] * .3, C[:, 1]) < .5], .13, st.pick((.70, .98, .50), (.52, .50, .40), (1, 1, 1)))
    greens(w, (-2.22, -2.95), (-2.22, 2.95), 15, (.18, .42), ('fern', 'bush', 'blade', 'bush', 'taro'), .10, .14); greens(w, (-2.5, -2.8), (-2.5, 2.8), 8, (.25, .5), ('fern', 'bush', 'taro'), .08, .10); blades(w, -1.80, .10, 90) if False else None
    # gutter and kerb on the side of the houses
    gx0, gx1 = xb + .02, xb + .34; gz_ = lambda X, Y: .10 - .055 * np.clip(1 - ((X - (gx0 + gx1) / 2) / .15) ** 2, 0, 1) + .003 * pern(X, Y, 6., 61); field(w, gx0, gx1, gz_, 'concrete', lambda x, y, z: np.where((pern(x, y, 2.4, 62) > .02)[:, None], (.40, .50, .26), (.60, .56, .48)) * (1 + .15 * pern(x, y, 7., 63))[:, None], .03, .12)
    yy = np.linspace(-PIT / 2, PIT / 2, (50, 20, 6)[w.lod]); q = grid(np.stack([np.c_[np.full(len(yy), x), yy, .068 + .004 * np.sin(yy * 9 * 2 * np.pi / PIT + x * 40)] for x in np.linspace(gx0 + .06, gx1 - .06, 4)]), 'brookwater'); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint((.8, .8, .8)))
    for y in (-2.1, .55, 1.0): w.box(((gx0 + gx1) / 2, y, .125), (.42, .42, .05), rotm('z', g.normal() * 3) @ rotm('y', g.normal() * 1.5), m='concrete', t=(.80, .77, .70), b=.01)
    for i in range(3):
        y = -PIT / 2 + PIT * (i + .5) / 3
        with w.at(gx1 + .05, y, 0, -90): stonewall(w, PIT / 3, .42, .30, .20, seed=i + 71, batter=5, m='streamrock', t=(.92, .88, .80), back=False)
    w.boxn([(gx1 + .20, -PIT / 2 + PIT * (i + .5) / 3, .445) for i in range(3)], (.34, PIT / 3 - .008, .065), m='concrete', t=(.76, .73, .66), b=.014); field(w, gx1 + .30, gx1 + .85, lambda X, Y: .40 + .04 * pern(X, Y, 2., 72) - .40 * sstep(gx1 + .62, gx1 + .86, X), 'bankearth' if st.k != 'S' else 'soil', lambda x, y, z: np.full((len(x), 3), (.62, .60, .42)), .08, .12)
    greens(w, (gx1 + .48, -2.9), (gx1 + .48, 2.9), 14, (.26, .52), ('fern', 'bush', 'blade', 'taro', 'fern'), .40, .08); greens(w, (gx1 + .42, -1.6), (gx1 + .42, -.6), 3, (.35, .5), ('bush',), .42, .05, (1.2, .42, .40)); m = 40; moss(w, np.c_[gx1 + .05 + .2 * g.random(m), (g.random(m) - .5) * 6, np.where(g.random(m) < .5, .475, .30 * g.random(m))], .08, flat=.35); ferns(w, [(gx1 + .02, y, .14) for y in (-2.6, -1.0, .2, 1.8, 2.7)], .22, ('fern',))
    m = (60, 24, 8)[w.lod]; x = np.where(g.random(m) < .7, g.choice([-1.62, 1.55], m) + g.normal(size=m) * .06, (g.random(m) - .5) * 3.2); y = (g.random(m) - .5) * 6.1; leaves(w, np.c_[x, y, cz(x, y) + .004], g.random(m) * 360, g.normal(size=m) * 3, .06 + .05 * g.random(m), leafp(1, .42, .3, .12, 2, two=False), (1.1, .72, .38), .4)
    if st.k == 'H': greens(w, (-1.4, -2.7), (1.4, 2.7), 14, (.12, .30), ('blade', 'fern', 'bush'), .11, .35); debris(w, .5, -.6, 5, 1.)
    phang(w, 1.25, -.8, float(cz(np.array([1.25]), np.array([-.8]))[0]), ground=cz); return fin(w, wob=0)
def inv(f, a, b, n=40):
    """x between a and b at which the falling function f has the value z"""
    X = np.linspace(a, b, n); F = -np.array([f(x) for x in X]); return lambda z: float(np.interp(-z, F, X))
# ------------------------------------------------------------------ carved scrollwork (after carve/volute of b_temple1.py, copied so that both files can change on their own)
_VC = {}
def _leafs(pts, w, h, n=5):
    q = resample(catmull(np.asarray(pts, float), 5), n); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); t = np.linspace(0, 1, n); hw = w * np.sin(np.pi * np.clip(t * .86 + .12, 0, 1)) ** .8 * .5; hw[-1] = 0; hh = h * (1 - t * .7); hh[-1] = 0
    return grid(np.stack([np.c_[q[:, 0] + N[:, 0] * hw * s, -hh * k, q[:, 1] + N[:, 1] * hw * s] for s, k in ((1, .0), (.0, 1.), (-1, .0))], 1), 'paint')
def _vol(kind=0, small=False):
    """spiral vine of radius 1 with leaves on both sides and a flower in its eye, starting at (1, 0), face to -y"""
    key = (kind, small)
    if key in _VC: return _VC[key]
    n = 11 if small else 24; t = np.linspace(0, 1, n); th = t * 2 * np.pi * ((1.05, .88) if small else (1.22, 1.02))[kind]; rad = (.78 * (1 - t) ** .85 + .18) if small else (.80 * (1 - t) ** .9 + .15); c = np.c_[rad * np.cos(th), rad * np.sin(th)]; T = nz(np.gradient(c, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); wd = (.17, .15)[not small] * (1 - t) + (.10, .07)[not small]; h = .38 * (1 - .3 * t); pr = ((-1, 0), (0, 1), (1, 0)) if small else ((-1, 0), (-.55, .8), (0, 1), (.55, .8), (1, 0)); o = [grid(np.stack([np.c_[c[:, 0] + N[:, 0] * wd * a, -h * b, c[:, 1] + N[:, 1] * wd * a] for a, b in pr], 1), 'paint')]
    for i, q in enumerate(np.linspace(0, .80, 7) if small else np.linspace(0, .86, 11 if kind == 0 else 9)):
        a = int(q * (n - 1)); p, d, e = c[a], T[a], N[a]; L = .53 * (1 - .48 * q) * (1.1 if i % 2 else .94); o.append(_leafs([p - d * .05, p + e * L * .42 + d * L * .40, p + e * L * .50 + d * L * .92, p + e * L * .26 + d * L * 1.25], .48 * (1 - .4 * q), .32, 4 if small else 5))
        if not small and i % 2 == 0 and q < .75: o.append(_leafs([p, p - e * L * .40 + d * L * .35, p - e * L * .46 + d * L * .85], .34 * (1 - .3 * q), .24, 4))
    e = c[-1] * .1
    if small: o.append(lathe([(.36, .04), (.28, .22), (.10, .34), (.002, .36)], 7, 'paint', cap=False).rot('x', 90).mv(e[0], 0, e[1]))
    else: o += [_leafs([e, e + [math.cos(a) * .20, math.sin(a) * .20], e + [math.cos(a + .2) * .36, math.sin(a + .2) * .36]], .27, .34, 4) for a in np.arange(6) * np.pi / 3]; o.append(lathe([(.12, 0), (.10, .10), (.05, .16), (.002, .17)], 8, 'paint', cap=False).rot('x', 90).mv(e[0], -.28, e[1]))
    p = join([orientto(x, (0, -1, 0)) for x in o]); _VC[key] = p; return p
def _inside(Q, poly):
    A, B = poly, np.roll(poly, -1, 0); d = B - A; L = (d ** 2).sum(1) + 1e-12; v = Q[:, None] - A[None]; t = np.clip((v * d).sum(2) / L, 0, 1); D2 = ((v - t[..., None] * d) ** 2).sum(2).min(1); c = (A[None, :, 1] > Q[:, None, 1]) != (B[None, :, 1] > Q[:, None, 1]); x = d[None, :, 0] * (Q[:, None, 1] - A[None, :, 1]) / np.where(np.abs(d[:, 1]) < 1e-12, 1e-12, d[:, 1])[None] + A[None, :, 0]; return np.sqrt(D2) * np.where((c & (Q[:, None, 0] < x)).sum(1) % 2 == 1, 1, -1)
def scrolls(w, poly, y=0., rmax=.26, rmin=.05, margin=.02, m='paint', t=(1, 1, 1), seed=0, sym=True, relief=.10, over=1.17, fine=.13, holes=(), back=(.30, .16, .12), bm='oldwood', mir=False, lost=0.):
    """panel in the x-z plane filled with spiral vines, dark board behind. mir: the same panel on the other side of x = 0"""
    poly = np.asarray(poly, float); sx = -1 if mir else 1; b = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), .035), poly[:, 1]], bm), (0, -1, 0)); bk = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), .060), poly[:, 1]], bm), (0, 1, 0)); w.add(*[p.sc(sx, 1, 1).mv(0, y, 0).tint(np.asarray(back)) for p in (b, bk)])
    if w.lod: g_ = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), .0), poly[:, 1]], 'kanok'), (0, -1, 0)); w.add(g_.sc(sx, 1, 1).mv(0, y, 0).tint(np.asarray(t) * .9)); return
    lo, hi = poly.min(0), poly.max(0); n = int(np.clip(max(hi - lo) / rmin * 1.6, 40, 120)); X, Z = np.meshgrid(np.linspace(0 if sym else lo[0], hi[0], n), np.linspace(lo[1], hi[1], n), indexing='ij'); Q = np.c_[X.ravel(), Z.ravel()]; d = _inside(Q, poly) - margin; g = np.random.default_rng(seed)
    if sym: d = np.minimum(d, Q[:, 0] - .01)
    for a, c, r in holes: d = np.minimum(d, np.hypot(Q[:, 0] - a, Q[:, 1] - c) - r)
    C = []; d = d + g.normal(size=len(d)) * rmin * .03
    while len(C) < 420:
        i = int(np.argmax(np.minimum(d, rmax) + 1e-3 * d))
        if d[i] < rmin: break
        r = min(d[i], rmax); C.append((*Q[i], r)); d = np.minimum(d, np.hypot(*(Q - Q[i]).T) - r)
    if not C: return
    C = np.array(C); ang = np.zeros(len(C)); hand = np.ones(len(C)); ang[0] = -90
    for i in range(1, len(C)): e = np.hypot(*(C[:i, :2] - C[i, :2]).T) - C[:i, 2]; j = int(np.argmin(e)); ang[i] = math.degrees(math.atan2(C[j, 1] - C[i, 1], C[j, 0] - C[i, 0])); hand[i] = -hand[j]
    for mi in ((1, -1) if sym else (1,)):
        for hd in (1, -1):
            for kd in (0, 1):
                for sm in (0, 1):
                    k = (hand == hd) & ((np.arange(len(C)) % 3 == 2) == (kd == 1)) & ((C[:, 2] < fine) == (sm == 1)) & (g.random(len(C)) >= lost)
                    if not k.any(): continue
                    u = _vol(kd, sm == 1); u = u if hd * mi > 0 else u.sc(-1, 1, 1); a = ang[k] if mi > 0 else 180 - ang[k]; a = a if hd * mi > 0 else a - 180; c = C[k]; s = c[:, 2] * over; p = arr(u, rots('y', -a), np.c_[mi * c[:, 0], np.full(len(c), .03), c[:, 1]], np.c_[s, np.minimum(s, relief / .45), s], w.tn(len(c), .13, np.asarray(t) / w.t0)); w.add(p.mat(m).sc(sx, 1, 1).mv(0, y, 0))
def curve2(segs):
    """right half of a cusped edge given as smooth pieces that meet in sharp points -> whole edge from left to right"""
    q = [catmull(np.array(s, float), 5) if len(s) > 2 else np.array(s, float) for s in segs]; r = np.concatenate([q[0]] + [x[1:] for x in q[1:]]); return np.r_[(r * [-1, 1])[::-1][:-1], r]
def ropeedge(w, P2, y, t, wd=.045, step=.055, m='paint'):
    """carved border of slanting leaves along a line in the x-z plane"""
    P2 = np.asarray(P2, float); P = np.c_[P2[:, 0], np.full(len(P2), y), P2[:, 1]]; w.add(sweep(P, rect(wd * .55, .05, .006), m, up=(0, -1, .001)).tint(np.asarray(t) * .92))
    if w.lod: return
    L = np.r_[0, np.linalg.norm(np.diff(P2, axis=0), axis=1).cumsum()]; n = max(2, int(L[-1] / step)); s = (np.arange(n) + .5) * L[-1] / n; X = np.stack([np.interp(s, L, P2[:, i]) for i in (0, 1)], 1); E = np.stack([np.interp(s + .02, L, P2[:, i]) - np.interp(s - .02, L, P2[:, i]) for i in (0, 1)], 1); u = orientto(_leafs([(-.5, -.7), (0, -.1), (.35, .75)], .62, .5, 4), (0, -1, 0)).mat(m); w.add(arr(u, rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0]))), np.c_[X[:, 0], np.full(n, y - .02), X[:, 1]], np.full((n, 3), wd * .75), w.tn(n, .12, np.asarray(t) / w.t0)))
MIR = [(.60, .17, .012), (.62, .33, .03), (.06, .24, .11), (.30, .05, .02), (.05, .20, .09)]
def mirrorbarge(w, cv, y, h=.24, face=-1, side=1, t=(.36, .20, .15), cols=(0, 1, 3), rows=2, seed=0):
    """bargeboard along the roof edge cv (x, z), inlaid with rows of small mirror triangles; side -1: left slope, face: the side that is looked at"""
    q = resample(np.asarray(cv, float), (15, 7, 3)[w.lod]); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); N = N * np.sign(N[:, 1:2]); P = np.c_[side * (q[:, 0] - N[:, 0] * h * .45), np.full(len(q), y), q[:, 1] - N[:, 1] * h * .45]; w.add(sweep(P, rect(h, .05, .006), 'oldwood', up=(0, 1, 0)).tint(t))
    if w.lod: return
    g = np.random.default_rng(seed + 5); L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; sp = .075; n = int(L[-1] / sp); s = (np.arange(n) + .5) * L[-1] / n; at = lambda V: np.stack([np.interp(s, L, V[:, i]) for i in (0, 1)], 1); X, NN, TT = at(q), at(N), at(T); an = np.degrees(np.arctan2(TT[:, 1], TT[:, 0] * side)); tri = prism([(-.5, -.45), (.5, -.45), (0, .5)], .012, 0, 'glaze')
    for r in range(rows):
        for up in (1, -1):
            k = g.random(n) > w.st.pick(.12, .55, 0); C = np.array(MIR)[np.array(cols)[(np.arange(n) + r + (up < 0)) % len(cols)]] * (.75 + .5 * g.random((n, 1))) * w.st.pick(1, .5, 1); Z = X - NN * h * (.24 + .48 * (r + .5) / rows) + TT * .5 * sp * (up < 0); m = int(k.sum()); w.add(arr(tri.sc(1, 1, up), rots('y', -an)[k], np.c_[side * Z[:, 0], np.full(n, y + face * .028), Z[:, 1]][k], np.tile([sp * .92, 1, h * .50 / rows], (m, 1)), C[k]))
def nagahook(w, x, y, z, side=1, s=1., rz=0, cols=((.60, .22, .04), (.07, .24, .12), (.48, .38, .20))):
    """naga at the foot of a bargeboard: neck swings out and up, head with open mouth and crest, mirror scales in turn"""
    if w.lod > 1: w.box((x + side * .2 * s, y, z + .1 * s), (.4 * s, .08, .3 * s), m='paint', t=cols[0]); return
    c = catmull(np.array([(-.10, .10), (.10, -.08), (.30, -.13), (.45, -.02), (.42, .16), (.36, .27), (.44, .38), (.56, .40)]) * s, 4); n = len(c); r = np.interp(np.linspace(0, 1, n), [0, .3, .75, 1], [.085, .095, .065, .055]) * s; k = np.array(w.st.pick((1, 1, 1), (.5, .48, .45), (1, 1, 1))); T = nz(np.gradient(c, axis=0))
    for i in range(n - 1): p = np.array([[x + side * c[i, 0], y, z + c[i, 1]], [x + side * c[i + 1, 0], y, z + c[i + 1, 1]]]); w.add(tube(p + (p[1] - p[0]) * [[-.08], [.08]], [r[i], r[i + 1]], 10, 'glaze').sc(1, 1, 1).tint(np.array(cols[i % 2]) * k))
    hx, hz = c[-1]; f = lambda P: np.array(P) * s * [side, 1] + [x + side * hx, z + hz]; w.add(prism(f([(-.09, -.07), (.04, -.045), (.20, .045), (.24, .10), (.17, .075), (.06, .055), (-.05, .09), (-.10, .04)])[::side], .10 * s, .012 * s, 'glaze').mv(0, y, 0).tint(np.array(cols[1]) * k), prism(f([(-.06, -.05), (.06, -.10), (.17, -.075), (.10, -.045), (.03, -.02)])[::side], .08 * s, .010 * s, 'glaze').mv(0, y, 0).tint(np.array(cols[0]) * k))
    for i in range(5): a = .1 + i * .16; w.add(prism(f([(-.04 - .035 * i, .03), (-.10 - .05 * i, .10 + .055 * (3 - abs(i - 2))), (-.085 - .035 * i, .0)])[::side], .02 * s, .003, 'glaze').mv(0, y, 0).tint(np.array(cols[0 if i % 2 else 2]) * k))
    for i in range(2, n - 3, 2): e = np.array([T[i, 1], -T[i, 0]]); p0 = c[i] + e * r[i] * .8; q = np.array([p0 - T[i] * .05 * s, p0 + e * .085 * s + T[i] * .05 * s, p0 + T[i] * .05 * s]); q = q * [side, 1] + [x, z]; w.add(prism(q[::side], .022 * s, .003, 'glaze').mv(0, y, 0).tint(np.array(cols[2 if i % 4 else 0]) * k))
    for f_ in (-1, 1): w.add(ball_(.018 * s).mv(x + side * (hx - .01 * s), y + f_ * .052 * s, z + hz + .035 * s).tint((.95, .92, .85)))
def ball_(r): return lathe([(.001, -r), (r * .7, -r * .7), (r, 0), (r * .7, r * .7), (.001, r)], 8, 'glaze', cap=False)
def baluster_(w, a, b, z, h=.62, sp=.23, t=(.70, .68, .62)):
    """low wall of turned cement balusters"""
    a, b = A3(*a, z), A3(*b, z); L = np.linalg.norm(b - a); w.beam(a + [0, 0, .05], b + [0, 0, .05], .20, .10, m='concrete', t=t); w.beam(a + [0, 0, h - .04], b + [0, 0, h - .04], .22, .09, m='concrete', t=t)
    n = max(1, round(L / (sp * (1, 1.6, 4)[w.lod]))); q = (np.arange(n) + .5) / n; r = .062; k = h - .18; u = lathe([(r, 0), (r, k * .08), (r * .5, k * .14), (r * .8, k * .28), (r * 1.1, k * .45), (r * .6, k * .70), (r * .45, k * .82), (r, k * .92), (r, k)], (10, 7, 5)[w.lod], 'concrete', cap=False); w.add(arr(u, None, a + (b - a) * q[:, None] + [0, 0, .10], None, w.tn(n, .1, np.asarray(t) / w.t0)))
def rooffern(w, S, n, s=(.16, .42), seed=0, dens=.0, band=.5):
    """an old roof grown over: ferns, small shrubs, cushions of moss and drifts of dead leaves, more towards the eave"""
    g = np.random.default_rng(seed + 9); n = n // (1, 2, 5)[w.lod]; q = S.L * np.where(g.random(n) < band, 1 - .35 * g.random(n) ** 1.4, g.random(n)); q = np.minimum(q, S.L - .02); x = S.at(q)[:, 0]; lo, hi = S.lo(x), S.hi(x); y = lo + (hi - lo) * g.random(n); k = vnoise(np.stack([y * .7, q * .7, 0 * q + seed], 1), 1., 3, 2) > dens; P = S.P(q, y, .01)[k]
    for i, p in enumerate(P):
        with w.at(*p, g.random() * 360): plant(w, ('fern', 'fern', 'bush', 'fern', 'blade')[i % 5], s[0] + (s[1] - s[0]) * g.random() ** 1.5, (.85, 1.0, .60) if i % 3 else (1.05, .95, .55), 0 if i % 6 == 0 else 1)
    m = n * 9; q = S.L * g.random(m) ** .8; x = S.at(q)[:, 0]; lo, hi = S.lo(x), S.hi(x); y = lo + (hi - lo) * g.random(m); v = vnoise(np.stack([y * .9, q * .9, 0 * q + seed + 4], 1), 1., 5, 3); moss(w, S.P(q, y, .010)[v > -.05], .13, t=(.95, 1.0, .75), flat=.32)
    if w.lod < 2: k = v < .10; leaves(w, S.P(q, y, .035)[k], g.random(k.sum()) * 360, g.normal(size=k.sum()) * 14 - 20, .06 + .06 * g.random(k.sum()), leafp(1, .40, .4, .12, 2, two=False), (1.0, .66, .36), .4)
def bamboofence(w, a, b, h=.95, sp=.16, rails=(.22, .52, .80), t=(1.05, 1.0, .82)):
    """fence of split bamboo: crossed slanting laths tied to three rails"""
    a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); d = (b - a) / L; g = w.g; nm = np.cross(d, (0, 0, 1.)); n = max(2, round(L / (sp * (1, 1.8, 4)[w.lod]))); q = (np.arange(n) + .5) / n * L
    for r in rails: bam(w, a + [0, 0, r], b + [0, 0, r + g.normal() * .02], .015, t=t)
    for s in (-1, 1):
        k = g.random(n) > w.st.pick(.04, .35, 0); P = a + d * q[:, None]; hh = h * (.90 + .22 * g.random(n)); sl = s * (.17 + .05 * g.normal(size=n)); Q = np.stack([P - d * sl[:, None] * hh[:, None] * .5 + nm * s * .016, P + d * sl[:, None] * hh[:, None] * .5 + nm * s * .016 + np.c_[np.zeros((n, 2)), hh]], 1)[k]; w.boxn(Q.mean(1), np.c_[np.full(len(Q), .020), np.full(len(Q), .008), np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)], np.stack([_zto(v[1] - v[0], nm) for v in Q]), m='bamboo', t=t, b=0)
    for x in np.linspace(0, L, max(2, round(L / 1.5) + 1)): p = a + d * x; bam(w, p, p + [0, 0, h * 1.18], .030, t=t)
def _zto(d, n):
    """rotation that turns z to d and keeps y near n"""
    z = nz(np.asarray(d, float)); y = nz(np.asarray(n, float) - z * np.dot(n, z)); return np.stack([np.cross(y, z), y, z], 1)
CRM, RDB, PLK = (.58, .46, .27), (.46, .25, .20), (1.22, 1.10, .98)
@asset('MaeKampong_ViharnWood', 'Mae Kampong', 'วิหารไม้ วัดคันธาพฤกษา')
def viharnwood(st):
    """Photographs: Commons "Wat_Khantha_Phrueksa_-_2017-07-09_(001)" and "(003)", travelens "10_Temple" (from the right, behind the fence)
    - one steep gable, about 45 degrees, no steps along the ridge; one step down at each side to a lower roof over the aisles
    - everything on the roof is grown over: ferns as big as an arm, moss, dead leaves; old small flat tiles below, hardly visible
    - bargeboards inlaid with triangles of orange and green mirror, a naga in the same mirror at each lower end, thin dark spike at the top
    - gable: cream-gold scrollwork (#cbb58a) on dark red-brown boards (#5a2f25); three fields: triangle, low frieze, large hanging arch with two curves that meet in a point; the aisles have a sloped field and a small double arch in the same work
    - red-brown frame strips; posts plain, square, grey-brown (#8d7766), about 24 cm
    - behind the open porch a wall of level grey-brown boards, red door leaves in the middle, a window with blue leaves (#5b87a3) on each side
    - cement floor .5 m high, cement balusters between the porch posts, mossy steps
    - beds of plants before it behind a low fence of crossed split bamboo
    - width : height about 1 : 1; nave 3.4 m, aisles 1.5 m; hall about 10 m long (estimated, no published size found)
    The hall is left empty and dark inside, and the small green figure in the gable is a flower here."""
    w = W(st, 110, t=(1, .92, .84)); g = w.g; H = st.k == 'H'; bh = .52; xn, xa = 1.72, 3.18; y0, y1 = -5.25, 4.95; yp = -4.62; yf = -2.55; yb = 4.35; zr = 6.75
    up = np.array([(0, zr), (.75, zr - .82), (1.55, zr - 1.62), (2.28, zr - 2.26)]); lo = np.array([(1.86, zr - 2.42), (2.7, zr - 3.24), (3.42, zr - 3.88), (3.95, zr - 4.27)]); un = lambda x: float(np.interp(abs(x), up[:, 0], up[:, 1]) if abs(x) < 1.95 else np.interp(abs(x), lo[:, 0], lo[:, 1])) - .20; w.top = lambda x, y: un(x); w.hx, w.hy, w.z1 = xa, (y1 - y0) / 2, 2.6
    ridge_(w, y0, y1, 3.95, lo[-1, 1], zr)
    for rz in (0, 180):
        for j, cv in enumerate((up, lo)):
            S = Slope(w, cv, y0 if rz == 0 else -y1, y1 if rz == 0 else -y0, 5 + j + rz // 90)
            with w.at(rz=rz): covertile(w, S, 'cementtile', (.17, .20, .016), t=(.62, .62, .52), mossy=1.2); underroof(w, S, .60, (.05, .09), .20, (.035, .025), .012, purl=[.5, 1.5, 2.6] if j == 0 else [.4, 1.5], t=RDB); rooffern(w, S, st.pick(120, 170, 60), (.16, .46), 5 + j * 3 + rz, .0); w.beam((cv[-1, 0] - .02, S.lo(0), cv[-1, 1] - .07), (cv[-1, 0] - .02, S.hi(0), cv[-1, 1] - .07), .03, .15, t=RDB)
    ridgecap(w, (0, y0 - .02, zr + .02), (0, y1 + .02, zr + .02), 'cementtile', .11, (.6, .6, .5)); moss(w, np.c_[g.normal(size=60) * .08, y0 + (y1 - y0) * g.random(60), np.full(60, zr + .10)], .16)
    for f, y in ((-1, y0 - .02), (1, y1 + .02)):                               # mirror bargeboards, nagas, spike
        for s in (-1, 1):
            mirrorbarge(w, up + [0, .05], y, .25, f, s, cols=(0, 1, 3), rows=2, seed=s + f * 3); mirrorbarge(w, lo + [0, .05], y, .22, f, s, cols=(2, 4, 2), rows=1, seed=s + f * 3 + 9)
            if not H or s > 0: nagahook(w, s * (up[-1, 0] - .04), y, up[-1, 1] - .12, s, .66)
            if not H or s < 0: nagahook(w, s * (lo[-1, 0] - .02), y, lo[-1, 1] - .12, s, .56, cols=((.08, .26, .13), (.58, .27, .05), (.46, .36, .20)))
            for q in (.5, 1.5, 2.6): S = Slope(w, up, 0, 1); p = S.at(min(q, S.L - .1)); w.box((s * p[0], y - f * .10, p[1] - .24), (.10, .34, .14), t=RDB)
        w.add(tube(catmull(np.array([(0, y, zr - .20), (0, y + f * .02, zr + .10), (0, y + f * .07, zr + .42), (0, y + f * .02, zr + .80), (0, y + f * .12, zr + 1.18)]), 4), np.interp(np.linspace(0, 1, 17), [0, .22, .30, .42, 1], [.085, .07, .10, .055, .008]), (10, 7, 5)[w.lod], 'oldwood').sc(.6, 1, 1).tint((.42, .36, .33)))
    # posts, beams
    Y = [yp, yf] + [yf + (yb - yf) * i / 4 for i in range(1, 5)]
    for y in Y:
        for s in (-1, 1):
            hn, ha = un(xn) - .02, un(xa) - .02
            for x, h in ((xn, hn), (xa, ha)): w.box((s * x, y, (bh + h) / 2), (.23, .23, h - bh), t=PLK, b=.012); w.box((s * x, y, bh + .07), (.30, .30, .14), m='concrete', t=(.7, .69, .62), b=.012)
            w.beam((s * (xn - .05), y, ha - .10), (s * (xa + .1), y, ha - .10), .12, .17, t=RDB); w.beam((s * (xa - .02), y, ha - .28), (s * (xa + .62), y, un(xa + .62) - .05), .09, .11, t=RDB)
        w.beam((-xn - .1, y, un(xn) - .16), (xn + .1, y, un(xn) - .16), .15, .20, t=RDB)
    # front: carved fields
    z1, z2, z3 = bh + 2.62, bh + 3.42, bh + 3.86; xi = xn - .16; zt = lambda x: un(x) - .10; yg = yp - .02
    for sd in (0, 1):
        with w.at(0, yg if sd == 0 else yb + .05, 0, 0 if sd == 0 else 180):
            X = np.linspace(-xi, xi, 25); tri = np.array([(xi, z3 + .06)] + [(x, zt(x)) for x in X[::-1] if zt(x) > z3 + .1] + [(-xi, z3 + .06)])
            iz = inv(zt, 0, xn)
            if sd:                                                              # back gable: plain level boards
                lap(w, -xn, xn, bh + 2.3, zt(xn), (), ex=.19, t=PLK); lap(w, -xn, xn, zt(xn), zt(0) - .02, (), ex=.19, t=PLK, clip=lambda z: (-iz(z) + .02, iz(z) - .02)); continue
            pel = curve2([[(0, z1 - .50), (.17, z1 - .22), (.42, z1 - .02), (.80, z1 + .09), (1.18, z1 - .03), (1.42, z1 - .26), (xi, z1 - .46)]]); poly = np.r_[pel, [(xi, z2 - .06), (-xi, z2 - .06)]]
            L_ = st.pick(0., .05, 0); scrolls(w, tri, 0, .20, .034, .008, t=CRM, seed=3, back=RDB, relief=.12, lost=L_); scrolls(w, [(-xi, z2 + .05), (xi, z2 + .05), (xi, z3 - .05), (-xi, z3 - .05)], 0, .125, .034, .006, t=CRM, seed=4, back=RDB, lost=L_); scrolls(w, poly, 0, .17, .032, .04, t=CRM, seed=6, back=RDB, lost=L_); ropeedge(w, pel, -.01, CRM, .06)
            for z in (z2, z3): w.box((0, -.02, z), (2 * xi, .09, .10), t=RDB)
            for s in (-1, 1): w.box((s * (xi + .03), -.02, (z1 - .5 + zt(xn)) / 2), (.08, .08, zt(xn) - z1 + .5), t=RDB)
            for s in (-1, 1):                                                   # rafters of the frame under the roof
                P = [(x * s, zt(x) + .03) for x in np.linspace(0, xi, 5)]; [w.beam((a_[0], -.02, a_[1]), (b_[0], -.02, b_[1]), .09, .11, t=RDB) for a_, b_ in zip(P[:-1], P[1:])]
            xo0, xo1 = xn + .16, xa - .14; za_ = bh + 1.98; side = np.array([(xo0, za_ + .06), (xo1, za_ + .06), (xo1, zt(xo1)), (xo0, zt(xo0))]); low = np.array(catmull(np.array([(xo0, za_ - .34), (xo0 + .10, za_ - .20), (xo0 + .30, za_ - .12), (xo0 + .48, za_ - .20), ((xo0 + xo1) / 2, za_ - .32)]), 5)); low = np.r_[low, (low * [-1, 1] + [xo0 + xo1, 0])[::-1][1:]]; sm = np.r_[low, [(xo1, za_ - .05), (xo0, za_ - .05)]]
            for mi in (False, True): scrolls(w, side, 0, .18, .034, .012, t=CRM, seed=8, sym=False, back=RDB, mir=mi, lost=L_); scrolls(w, sm, 0, .10, .028, .012, t=CRM, seed=9, sym=False, back=RDB, mir=mi, lost=L_); ropeedge(w, low * [-1 if mi else 1, 1], -.01, CRM, .045); s = -1 if mi else 1; w.box((s * (xo0 + xo1) / 2, -.02, za_), (xo1 - xo0, .08, .09), t=RDB); [w.box((s * x, -.02, (za_ - .3 + zt(x)) / 2), (.06, .07, zt(x) - za_ + .3), t=RDB) for x in (xo0 + .01, xo1 - .01)]; w.beam((s * xo0, -.02, zt(xo0) + .04), (s * xo1, -.02, zt(xo1) + .04), .08, .10, t=RDB)
    # hall
    with w.at(0, yf, bh):
        O = [(-.72, .72, 0, 2.10), (-2.72, -2.08, .72, 1.78), (2.08, 2.72, .72, 1.78)]; lap(w, -xa, xa, .02, un(xa) - bh - .1, O, ex=.20, th=.018, t=PLK); lap(w, -xn, xn, un(xa) - bh - .1, z3 - bh, (), ex=.20, th=.018, t=PLK); door(w, *O[0], (78, 40), 'panel', t=(1, .8, .7), lt=st.pick((1.35, .42, .36), (.8, .4, .36), (1.3, .5, .4)))
        for o in O[1:]:
            frame_(w, *o, .10, .07, t=RDB); w.box(((o[0] + o[1]) / 2, .25, 1.25), (1., .02, 1.4), t=(.1, .09, .08), b=0); lw = (o[1] - o[0]) / 2
            for q, an in ((0, -28), (1, -152)):
                with w.at(o[0] if q == 0 else o[1], -.03, o[2], an): leafd(w, lw, o[3] - o[2], 'panel', t=st.pick((.33, .56, .70), (.26, .34, .38), (.4, .6, .7)), m='paint')
        w.box((0, 1.6, 1.4), (2 * xa - .3, .02, 2.8), t=(.12, .10, .09), b=0)
    for s in (1, 3):
        with w.side(s, xa, 0, bh): pass
        a, b = (yf, yb); n = 4
        with w.at((xa if s == 1 else -xa), (a + b) / 2, bh, 90 if s == 1 else -90):
            hl = (b - a) / 2; h = un(xa) - bh - .08; e = np.linspace(-hl, hl, n + 1); O = [((p + q) / 2 - .34, (p + q) / 2 + .34, .75, 1.65) for p, q in zip(e[:-1], e[1:])]; lap(w, -hl, hl, .02, h, O, ex=.20, th=.018, t=PLK)
            for o in O:
                frame_(w, *o, .10, .07, t=RDB); w.box(((o[0] + o[1]) / 2, .3, 1.2), (1., .02, 1.3), t=(.1, .09, .08), b=0); lw = (o[1] - o[0]) / 2
                for q, an in ((0, 0), (1, 180)):
                    with w.at(o[0] if q == 0 else o[1], -.02, o[2], an): leafd(w, lw - .004, o[3] - o[2], 'panel', t=st.pick((.33, .56, .70), (.26, .34, .38), (.4, .6, .7)), m='paint')
    iv = inv(lambda u: un(u) - .05 - bh, 1.96, xa)
    with w.at(0, yb, bh, 180):
        lap(w, -xa, xa, .02, un(xa) - bh - .08, [(-.45, .45, 0, 2.0)], ex=.20, th=.018, t=PLK); door(w, -.45, .45, 0, 2.0, (4,), 'board', t=RDB)
        for s in (-1, 1): lap(w, *((-xa, -xn) if s < 0 else (xn, xa)), un(xa) - bh - .08, un(xn) - bh - .3, (), ex=.20, th=.018, t=PLK, clip=lambda z, s=s: (-iv(z), -xn) if s < 0 else (xn, iv(z)))
    # cement base, steps, balusters
    CT = (.74, .72, .64); w.box((0, (yp + yb) / 2, bh / 2 - .02), (2 * xa + .72, yb - yp + .72, bh - .04), m='concrete', t=CT, b=.02); w.box((0, (yp + yb) / 2, bh - .03), (2 * xa + .86, yb - yp + .86, .07), m='concrete', t=np.array(CT) * 1.06, b=.015); w.box((0, (yp + yb) / 2, .07), (2 * xa + .92, yb - yp + .92, .14), m='concrete', t=np.array(CT) * .8, b=.02)
    for i in range(3): w.box((0, yp - .42 - .30 * i, (bh - .13 * (i + 1)) / 2), (2.3, .32, bh - .13 * (i + 1)), m='concrete', t=np.array(CT) * .95, b=.018)
    for s in (-1, 1): baluster_(w, (s * (xn + .16), yp), (s * (xa - .16), yp), bh); baluster_(w, (s * xa, yp + .16), (s * xa, yf - .16), bh)
    for s in (-1, 1): moss(w, np.c_[s * (xa + .42 + .05 * g.random(50)), yp + (yb - yp) * g.random(50), bh * g.random(50)], .12); moss(w, np.c_[s * (.2 + 1.0 * g.random(16)), yp - .5 - .7 * g.random(16), .06 + 0 * g.random(16)], .10)
    lanternz = un(xn) - .3; bulb(w, 0, (yp + yf) / 2, lanternz, .3, lit=True)
    # beds and fence in front
    for s in (-1, 1):
        a, b = (s * 1.35, yp - 1.55, 0), (s * 3.75, yp - 1.30, 0); bamboofence(w, a, b); bamboofence(w, (s * 1.35, yp - 1.50, 0), (s * 1.30, yp - .55, 0)); greens(w, (s * 1.6, yp - 1.0), (s * 3.7, yp - .9), 12, (.45, .95), ('blade', 'blade', 'fern', 'taro', 'bush'), 0, .18); greens(w, (s * 1.6, yp - .62), (s * 3.6, yp - .6), 7, (.35, .8), ('blade', 'fern', 'taro'), 0, .1); greens(w, (s * (xa + .75), yp + .3), (s * (xa + .75), yb), 11, (.3, .8), ('fern', 'fern', 'bush', 'taro'), 0, .12)
    if H: m = 34; y = y0 + (y1 - y0) * g.random(m); s = g.choice([-1, 1], m); growth(w, np.c_[s * 3.9, y, np.full(m, lo[-1, 1] - .1)], (.4, 1.6)); debris(w, 3.4, -4.9, 6, .8)
    else: q = 50; y = y0 + (y1 - y0) * g.random(q); vines(w, np.c_[g.choice([-1, 1], q) * 3.94, y, np.full(q, lo[-1, 1] - .02)], (.12, .45), .07)
    return fin(w, .004 if st.k == 'N' else None, lean=(.010, -.008), sag=.20, H=6.6, col=(3.6, -4.9, 3.0, .7))
def orientto(p, d): return p if (normals(p) @ np.array(d, float)).sum() > 0 else p.flip()
def lacebarge(w, cv, y, h=.20, side=1, t=(.95, .88, .78), face=-1, tail=.42, m='silverwood'):
    """bargeboard of the teak halls: carved band with a row of leaves on its lower edge, at the foot an upright flame leaf"""
    q = resample(np.asarray(cv, float), (15, 7, 3)[w.lod]); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); N = N * np.sign(N[:, 1:2]); P = np.c_[side * (q[:, 0] - N[:, 0] * h * .38), np.full(len(q), y), q[:, 1] - N[:, 1] * h * .38]; w.add(sweep(P, rect(h, .05, .008), m, up=(0, 1, 0)).tint(np.asarray(t) * .92))
    if w.lod < 2:
        L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; sp = .085 * (1, 2)[w.lod]; n = int(L[-1] / sp); s = (np.arange(n) + .5) * L[-1] / n; at = lambda V: np.stack([np.interp(s, L, V[:, i]) for i in (0, 1)], 1); X, NN, TT = at(q), at(N), at(T); an = np.degrees(np.arctan2(TT[:, 1], TT[:, 0] * side)); u = orientto(_leafs([(-.42, .30), (-.05, -.10), (.30, -.55), (.42, -.95)], .62, .30, 5), (0, face, 0)).mat(m); u2 = orientto(_leafs([(-.5, -.15), (.0, .28), (.5, -.05)], .50, .35, 4), (0, face, 0)).mat(m); k = w.g.random(n) > w.st.pick(.01, .25, 0)
        for uu, off, sc in ((u, .62, sp * 1.25), (u2, .28, sp * 1.05)): uu = uu if side > 0 else uu.sc(-1, 1, 1); Z = X - NN * h * off; w.add(arr(uu, rots('y', -an)[k], np.c_[side * Z[:, 0], np.full(n, y + face * .026), Z[:, 1]][k], np.full((int(k.sum()), 3), sc), w.tn(int(k.sum()), .16, np.asarray(t) / w.t0)))
    if tail:
        o = np.array([(-.16, -.10), (.10, -.16), (.24, -.02), (.20, .16), (.10, .34), (.13, .58), (.20, .86), (.06, .70), (-.02, .48), (-.05, .26), (-.14, .10)]) * tail; o[:, 0] *= side; e = q[-1]; w.add(prism(o[::side] + [side * e[0], e[1] + .02], .045, .010, m).mv(0, y, 0).tint(t))
def chofa_(w, x, y, z, f=-1, s=1., t=(.80, .72, .60), m='limeold'):
    """slender white ridge end: swells, bends back and rises to a point, small beak in front"""
    c = catmull(np.array([(0, 0, -.12), (0, .02 * f, .08), (0, .10 * f, .26), (0, .07 * f, .46), (0, .10 * f, .70), (0, .20 * f, .92), (0, .24 * f, 1.10)]) * s, 4); n = len(c); w.add(tube(c, np.interp(np.linspace(0, 1, n), [0, .12, .28, .45, 1], [.085, .095, .075, .055, .006]) * s, (12, 8, 5)[w.lod], m).sc(.72, 1, 1).mv(x, y, z).tint(t)); w.add(prism(np.array([(0, .16), (.16, .30), (.05, .33), (0, .40)])[::1] * s, .05 * s, .008, m).rot('z', 90 * f).mv(x, y + .02 * f, z).tint(t)) if w.lod < 2 else None
def valance(w, a, b, h=.13, t=(.80, .68, .48), pit=.11, m='paint'):
    """pierced fringe under an eave: pointed lobes with a hole, on a thin rail"""
    a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); az = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])); pit = pit * (1, 1.7, 5)[w.lod]; n = max(1, round(L / pit)); p = L / n; an = np.linspace(0, 1, 6)
    with w.at(*a, az):
        w.box((L / 2, 0, -.012), (L, .022, .035), m=m, t=t); h_ = [(-.5, 0), (-.46, -.35), (-.30, -.66), (-.12, -.80), (0, -1.), (.12, -.80), (.30, -.66), (.46, -.35), (.5, 0)]; ho = [(-.17, 0), (-.22, -.24), (-.10, -.46), (0, -.56), (.10, -.46), (.22, -.24), (.17, 0)]
        if w.lod: o = [np.array(h_)]
        else: k = 9; H_ = np.array(h_); I_ = resample(np.array(ho), 9); o = [np.array([H_[i], H_[i + 1], I_[i + 1], I_[i]]) for i in range(8)]
        u = join([orientto(ngon(np.c_[q[:, 0], np.zeros(len(q)), q[:, 1]], m), (0, -1, 0)) for q in o]); u = u + u.mv(0, .012, 0).flip(); x = (np.arange(n) + .5) * p; kp = np.ones(n, bool) if w.k != 'H' else w.g.random(n) > .25; w.add(arr(u, None, np.c_[x, 0 * x, 0 * x][kp], np.tile([p, 1, h], (int(kp.sum()), 1)), w.tn(int(kp.sum()), .1, np.asarray(t) / w.t0)))
def lichen(w, x0, x1, z0, z1, n, t=(.52, .47, .20), ex=.165, y=0., ops=(), th=.016, flat=False):
    """thin yellow-green film of lichen: flat ragged patches that lie on the face of each overlapping board (z0, z1 as given to lap)"""
    if w.lod > 1: return
    g = w.g; n = 7 * n // (1, 3)[w.lod]; nb = max(1, round((z1 - z0) / ex)); ex = (z1 - z0) / nb; i = np.minimum((nb * g.random(n) ** 1.25).astype(int), nb - 1); x = x0 + (x1 - x0) * g.random(n); f = .18 + .62 * g.random(n); z = z0 + (i + f) * ex; q = vnoise(np.c_[x * 1.6, z * 1.1, 0 * x + x1], 1., 17, 2); k = q > -.12
    for a, b, c, d in ops: k &= ~((x > a - .13) & (x < b + .13) & (z > c - .10) & (z < d + .10))
    x, z, f = x[k], z[k], f[k]; m = len(x); hh = np.minimum(np.minimum(f, 1 - f) * ex * 1.7, .10) * (.5 + .5 * g.random(m)); ww = .03 + .30 * g.random(m) ** 2.0; tl = 0 if flat else math.degrees(math.atan2(th * w.th * 1.05, ex)); yy = np.full(m, y - .003) if flat else y + th * w.th * (.4 - .55 * (1 - 2 * f)) - .003; U = []
    for s in range(5): r = np.random.default_rng(90 + s); a = np.linspace(0, 2 * np.pi, 15)[:-1]; R = .5 * (.55 + .45 * r.random(14)); U.append(orientto(ngon(np.c_[np.cos(a) * R, 0 * a, np.sin(a) * R], 'limeold'), (0, -1, 0)))
    for s in range(5):
        j = np.arange(s, m, 5)
        if len(j): w.add(arr(U[s], np.repeat(rotm('x', tl)[None], len(j), 0), np.c_[x, yy, z][j], np.c_[ww, np.ones(m), hh][j], np.array(t) * (.7 + .6 * g.random((len(j), 1)))))
def gong(w, x, y, z, rz=0, r=.27):
    """black bossed gong between turned posts"""
    n = (22, 12, 8)[w.lod]
    with w.at(x, y, z, rz):
        for s in (-1, 1): w.add(lathe([(.045, 0), (.045, .30), (.030, .34), (.052, .40), (.030, .46), (.040, .60), (.046, .80), (.028, .86), (.050, .92), (.050, 1.02), (.028, 1.08), (.045, 1.14), (.022, 1.20), (.034, 1.25), (.002, 1.33)], (12, 8, 6)[w.lod], 'oiledteak').uvswap().mv(s * .48, 0, .06).tint((1.0, .72, .56))); w.box((s * .48, 0, .04), (.10, .62, .08), m='oiledteak', t=(.58, .45, .44)); [w.beam((s * .48, q * .28, .07), (s * .48, 0, .34), .04, .05, m='oiledteak', t=(.58, .45, .44)) for q in (-1, 1)]
        w.add(lathe([(.030, -.60), (.030, -.44), (.045, -.40), (.030, -.34), (.038, 0), (.030, .34), (.045, .40), (.030, .44), (.030, .60)], (10, 7, 5)[w.lod], 'oiledteak').rot('y', 90).mv(0, 0, 1.12).tint((1.0, .72, .56))); zc = 1.08 - .16 - r; w.add(lathe([(.001, -.085), (.045, -.080), (.062, -.045), (r * .55, -.040), (r * .90, -.030), (r, 0), (r * .98, .07), (r * .93, .07), (r * .93, .0), (.001, -.01)], n, 'steel', cap=False).rot('x', 90).mv(0, 0, zc).tint((.16, .15, .15)), strands([[(s * .12, 0, 1.10), (s * .12, 0, zc + r * .86)] for s in (-1, 1)], .008, 'cloth', 4, np.array([(.7, .1, .08)] * 2)))
def minielephant(w, x, y, z, rz=0, s=.24, c=(.90, .86, .76), cc=(.75, .16, .10)):
    """painted wooden elephant with a saddle cloth, standing guard at a door"""
    n = (12, 8, 6)[w.lod]; B = lambda r, p, q: lathe([(.001, -1), (.5, -.86), (.87, -.5), (1, 0), (.87, .5), (.5, .86), (.001, 1)], n, 'paint', cap=False).sc(*(np.array(r) * s)).mv(*(np.array(p) * s)).tint(q)
    with w.at(x, y, z, rz):
        w.add(B((.26, .36, .27), (0, .05, .58), c), B((.19, .20, .21), (0, -.36, .78), c), B((.275, .20, .20), (0, .08, .66), cc), B((.05, .13, .15), (-.20, -.30, .80), c), B((.05, .13, .15), (.20, -.30, .80), c)); w.add(tube(catmull(np.array([(0, -.50, .76), (0, -.62, .56), (0, -.62, .30), (0, -.72, .20)]) * s, 3), np.linspace(.085, .035, 10) * s, 7, 'paint').tint(c), *[tube(np.array([(a, b, 0), (a, b, .45)]) * s, .088 * s, 8, 'paint').tint(c) for a in (-.14, .14) for b in (-.17, .27)]); w.box((0, .03 * s, -.02 * s), (.5 * s, 1.1 * s, .05 * s), m='paint', t=(.7, .5, .2))
def trunkpost(w, x, y, z0, z1, r=.15, seed=0, t=(1.75, .98, .78)):
    """natural tree trunk as a post, knots and flakes of old red paint, on a white square foot"""
    n, k = (18, 10, 7)[w.lod], (22, 9, 4)[w.lod]; u = np.linspace(0, 1, k); a = np.linspace(0, 2 * np.pi, n + 1); A, U = np.meshgrid(a, u, indexing='ij'); g = np.random.default_rng(seed); q = np.stack([np.cos(A) * .9, np.sin(A) * .9, U * 3.2 + seed * 3], -1); R = r * (1.10 - .16 * U) * (1 + .16 * vnoise(q.reshape(-1, 3), 1.1, 3, 2).reshape(A.shape))
    for _ in range(3): ka, ku = g.random() * 6.28, .15 + .7 * g.random(); d = np.minimum(np.abs(A - ka), 2 * np.pi - np.abs(A - ka)); R = R + r * .30 * np.exp(-(d / .35) ** 2 - ((U - ku) / .035) ** 2)
    cx, cy = x + .035 * np.sin(U * 4 + seed), y + .025 * np.sin(U * 3.1 + seed * 2); P = np.stack([cx + np.cos(A) * R, cy + np.sin(A) * R, z0 + .24 + (z1 - z0 - .24) * U], -1); p = grid(P, 'oldwood', np.stack([U * (z1 - z0), A * r], -1)); c = P[:-1].mean((0, 1)); nn = normals(p); p = p if ((p.v[:, :2] - c[:2]) * nn[:, :2]).sum() > 0 else p.flip(); v = p.v; q = vnoise(v * [5, 5, 2.2], 1., 9, 2); w.add(p.cp(c=np.where((q > .16)[:, None], np.array([2.0, 1.72, 1.50]), np.asarray(t)) * (1 + .15 * vnoise(v * 9, 1., 4, 2))[:, None])); w.box((x, y, z0 + .13), (.40, .40, .26), m='limeold', t=(1.02, 1, .94), b=.03)
@asset('MaeKampong_WaterChapel', 'Mae Kampong', 'โบสถ์กลางน้ำ วัดคันธาพฤกษา')
def waterchapel(st):
    """Photographs: travelens "10_Temple" (three: across the water from the left, from the right, straight at the door)
    - a small teak hall on a rock terrace in the bed of the stream, brown pools (#b07a35) on both sides, water runs off between round mossy cement stepping stones
    - steep roof (about 48 degrees) in two parts along the ridge, the front part over the porch lower; each with a flatter skirt one step down; small grey-brown pointed tiles (#8c7d69), a thick roll of moss on the lower eave
    - bargeboards carved, weathered grey-brown, an upright flame leaf at each foot; slim white chofa with a beak; cream pierced fringe under every eave
    - porch on two natural tree trunks, flaking red paint (#a8583f) over pale wood, on white square feet; gable with scrollwork and two square panels with a gilt wreath
    - walls of level boards, red-brown (#96452a), covered in patches with yellow-green lichen; three tall narrow windows at each side, their lowest part a gilt panel
    - beside the door two tall dark-red panels with gilt vases and flowers round a wreath
    - white moulded cement plinth (#e6dcc6) on brick piers, open below; three broad rounded steps
    - gong on turned posts to the right of the door, two little elephants on the threshold
    - front wall 3.45 m wide, door .88 x 2.1 m (measured from the door in the picture), hall about 4.6 m long
    The altar is not shown: dark inside, flowers only."""
    w = W(st, 111, t=(1, .92, .84)); g = w.g; H = st.k == 'H'; ZW = .22; RX, RY = 5.1, 6.0; bh = 1.22; hx = 1.73; yf, yb = -.85, 3.45; yp = -2.62; zr = 5.95; WD = (.58, .445, .43); FR = (.40, .295, .31); GO = (1.0, .74, .34)
    # ---- terrace, pools, bank
    nr, na = (60, 24, 10)[w.lod], (150, 64, 28)[w.lod]; R, A = np.meshgrid(np.linspace(0, 1, nr + 1), np.linspace(0, 2 * np.pi, na + 1), indexing='ij'); X, Y = RX * R * np.cos(A), RY * R * np.sin(A)
    def isl(x, y): e = .16 * vnoise(np.stack([x * .9, y * .9, 0 * x], -1).reshape(-1, 3), 1., 6, 3).reshape(np.shape(x)); a = 1 - np.hypot(x / 2.75, (y - 1.0) / 3.55); b = 1 - np.hypot((x - .35) / 2.95, (y + 2.55) / 1.75); return np.maximum(a, b) + e
    def land(x, y):
        r = np.hypot(x / RX, y / RY); n1 = vnoise(np.stack([x, y, 0 * x], -1).reshape(-1, 3), 1.1, 8, 3).reshape(np.shape(x)); i = isl(x, y); z = .06 + .03 * n1 + (.40 + .06 * n1) * sstep(-.02, .10, i) + (.46 + .20 * n1) * sstep(.78, .87, r + .035 * n1); return np.maximum(z * (1 - sstep(.885, 1., r + .02 * n1 * (r < .97))), .003)
    Z = land(X, Y); P = np.stack([X, Y, Z], -1); p = grid(P, 'streamrock', np.stack([X, Y], -1)); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); v = p.v; r = np.hypot(v[:, 0] / RX, v[:, 1] / RY); n2 = vnoise(v * [1, 1, 0], 1.6, 12, 3); wet = 1 - sstep(.0, .10, v[:, 2] - ZW); c = np.where((r > .88)[:, None], (.72, .80, .52), (1.10, 1.07, 1.0)) * (1 + .3 * n2)[:, None]; mo = sstep(.10, .34, n2 + .3 * (1 - sstep(.0, .22, isl(v[:, 0], v[:, 1])))) * (1 - wet); c = c * (1 - mo[:, None] * .8) + np.array([.42, .58, .26]) * mo[:, None] * .8; p = p.cp(c=c * (1 - .35 * wet)[:, None]); rf = r[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); w.add(p.cp(m=np.where(rf > .885, mid('grass'), p.m), c=np.where((r > .885)[:, None], np.array([1.02, 1.0, .95]) * (1 + .15 * n2)[:, None], p.c)))
    a = np.linspace(0, 2 * np.pi, (97, 49, 25)[w.lod]); q = np.linspace(0, .875, (26, 11, 4)[w.lod]); Q, B = np.meshgrid(q, a, indexing='ij'); x, y = RX * Q * np.cos(B), RY * Q * np.sin(B); s = grid(np.stack([x, y, ZW + .010 * vnoise(np.stack([x * 1.3, y * .8, 0 * x], -1).reshape(-1, 3), 1.8, 4, 2).reshape(x.shape)], -1), 'brookwater', np.stack([x, y], -1)); w.add((s if normals(s)[:, 2].sum() > 0 else s.flip()).tint(st.pick((1.12, 1.06, .96), (1, 1, 1), (1, 1, 1))))
    n = 520; x, y = (g.random(n) * 2 - 1) * RX, (g.random(n) * 2 - 1) * RY; i = isl(x, y); k = (i > -.05) & (i < .09); x, y = x[k], y[k]; m = min(len(x), (90, 60, 26)[w.lod]); x, y = x[:m], y[:m]; s = .22 + .34 * g.random(m); stones(w, np.c_[x, y, .30 + .08 * g.random(m)], np.c_[s * 1.25, s, s * .72], 'streamrock', (1.0, .97, .86), sq=.82, n=(4, 2, 1)[w.lod], seed=3); moss(w, np.c_[x, y, .30 + s * .36 + .04], .15)   # stones along the edge of the terrace
    a = np.sort(g.random(64) * 6.28); s = .30 + .42 * g.random(64); o = np.c_[np.cos(a) * RX, np.sin(a) * RY] * (.82 + .04 * g.random(64))[:, None]; k = ~((np.abs(a - 4.95) < .12)); boulders(w, np.c_[o, .28 + 0 * a, s * 1.3, s * 1.1, s * .95, g.random(64) * 360][k], ZW, n=(5, 2, 1)[w.lod], seed=5); moss(w, np.c_[o, .28 + s * .42][k], .18)
    n = 150; x, y = .3 + 1.9 * (g.random(n) * 2 - 1), -3.35 + .85 * (g.random(n) * 2 - 1); k = isl(x, y) > .16; s = .10 + .10 * g.random(n); stones(w, np.c_[x, y, land(x, y) - .01][k], np.c_[s * 1.3, s, .05 + .02 * g.random(n)][k], 'streamrock', (1.12, 1.05, .92), sq=.85, n=(2, 1, 1)[w.lod], seed=7)
    for a_, b_, c_, d_, m_ in ((-4.65, -4.0, 1.9, 5.0, 24), (4.65, 4.0, 1.9, 5.0, 24)): pass
    th = g.random(46) * 6.28; th = th[np.abs(th - 4.95) > .35]; [ferns(w, [(math.cos(q) * RX * .89, math.sin(q) * RY * .89, .42)], .45 + .5 * g.random(), ('fern', 'bush', 'fern', 'taro', 'blade')) for q in th]; ferns(w, [(-2.0, -2.9, .42), (-1.9, -1.2, .44), (-2.4, .6, .40), (2.6, 1.6, .42), (2.3, 3.4, .42), (-2.2, 3.2, .42), (.9, -4.15, .40), (-1.0, -4.0, .42)], .55, ('blade', 'fern', 'fern', 'blade'))
    # stepping stones and the run-off
    for x, y, r_, h_ in ((1.55, -4.42, .33, .56), (1.95, -4.98, .35, .60), (1.35, -5.42, .34, .58)): w.add(lathe([(r_, 0), (r_ * 1.0, h_ * .5), (r_ * .97, h_ - .03), (r_ * .92, h_), (.001, h_ + .005)], (22, 12, 8)[w.lod], 'concrete').tint((.82, .80, .70)).mv(x, y, .02)); q = 30; a = g.random(q) * 6.28; moss(w, np.c_[x + np.cos(a) * r_ * .98, y + np.sin(a) * r_ * .98, .12 + (h_ - .1) * g.random(q)], .12); q = 14; a = g.random(q) * 6.28; moss(w, np.c_[x + np.cos(a) * r_ * .8, y + np.sin(a) * r_ * .8, np.full(q, h_ + .02)], .10)
    boulders(w, [(2.75, -4.75, .26, .95, .75, .62, 10)], ZW, seed=3); soft(w, F.splash(st, (2.35, -4.22, ZW + .02), .28, .11, 12, n=(4, 2, 1)[w.lod])) if not H else None
    # ---- brick piers, plinth, steps
    for x in (-hx + .02, hx - .02):
        for y in (yf + .1, (yf + yb) / 2 - .75, (yf + yb) / 2 + .75, yb - .1): w.box((x, y, .60), (.42, .42, .70), m='firebrick', t=st.pick((.40, .58, .84), (1.05, .9, .8), (1.05, .9, .8)), b=.008)
    PL = (1.0, .97, .88); ym = (yf + yb) / 2; [w.box((0, ym, z), (2 * hx + a, yb - yf + a, h_), m='limeold', t=np.array(PL) * k, b=.018) for z, a, h_, k in ((.885, .34, .10, .92), (.975, .16, .12, 1), (1.065, .24, .07, 1.02), (1.15, .40, .11, .97))]; w.box((0, ym, 1.21), (2 * hx, yb - yf, .03), t=(.7, .5, .42)); moss(w, np.c_[g.choice([-1, 1], 30) * (hx + .19), yf + (yb - yf) * g.random(30), np.full(30, .86)], .07)
    zp = .98; w.box((0, (yp + yf) / 2 - .02, zp / 2 + .15), (2 * hx - .1, yf - yp + .5, zp - .3), m='limeold', t=np.array(PL) * .9, b=.02); w.box((0, (yp + yf) / 2 - .02, zp - .02), (2 * hx - .16, yf - yp + .44, .05), m='whitelime', t=(.70, .66, .58), b=.006); w.boxn([(x, (yp + yf) / 2 - .02, zp + .0055) for x in np.linspace(-1.4, 1.4, 8)] , (.006, yf - yp + .42, .002), m='concrete', t=(.6, .58, .54), b=0); w.box((0, yf - .16, zp + .06), (1.5, .34, .14), m='limeold', t=PL, b=.015)
    for i in range(3):                                                          # broad rounded steps
        a = np.linspace(np.pi, 2 * np.pi, (25, 13, 7)[w.lod]); rx, ry = 1.75 + .30 * i, .62 + .34 * i; z1_ = zp - .02 - .17 * i; o = np.c_[np.cos(a) * rx, -np.sin(a) * ry]; o = np.r_[o, [(rx, -.4), (-rx, -.4)]]; w.add(prism(o[:, :], z1_ - .32, .012, 'concrete').rot('x', 90).mv(0, yp - .10, (z1_ + .32) / 2).tint(np.array((.92, .89, .80)) * (1 - .06 * i)))
    moss(w, np.c_[(g.random(26) * 2 - 1) * 2.2, yp - .9 - .5 * g.random(26), .52 + .08 * g.random(26)], .10)
    # ---- roof
    up = lambda zr: np.array([(0, zr), (.38, zr - .50), (.86, zr - 1.05), (1.46, zr - 1.62)]); lo = lambda zr: np.array([(1.20, zr - 1.80), (1.85, zr - 2.20), (2.52, zr - 2.52)]); un = lambda x, z=zr: float(np.interp(abs(x), up(z)[:, 0], up(z)[:, 1]) if abs(x) < 1.22 else np.interp(abs(x), lo(z)[:, 0], lo(z)[:, 1])) - .17; w.top = lambda x, y: un(x, zr if y > yf - .3 else zr - .58); w.hx, w.hy, w.z1 = hx, 3., 2.6
    secs = ((yf - .42, yb + .10, zr, 1), (yp - .72, yf - .10, zr - .58, 0), (yb - .15, yb + .78, zr - .52, 0)); ridge_(w, yp - .7, yb + .8, 2.5, zr - 3.1, zr); GT = (.98, .92, .82)
    for j, (a, b, z, mn) in enumerate(secs):
        for rz in (0, 180):
            for i, cv in enumerate((up(z), lo(z))):
                S = Slope(w, cv, a if rz == 0 else -b, b if rz == 0 else -a, 11 + j * 5 + i + rz // 90)
                with w.at(rz=rz):
                    covertile(w, S, 'cementtile', (.135, .15, .014), 'dia', t=(1.12, 1.0, .84), mossy=(.25, 1.6)[i]); underroof(w, S, .55, (.04, .07), .15, (.03, .022), .010, purl=[.45, 1.4] if i == 0 else [.5], t=(.95, .62, .48)); w.beam((cv[-1, 0] - .01, S.lo(0) + .02, cv[-1, 1] - .055), (cv[-1, 0] - .01, S.hi(0) - .02, cv[-1, 1] - .055), .025, .11, t=FR, m='oiledteak'); valance(w, (cv[-1, 0] + .012, S.lo(0) + .03, cv[-1, 1] - .10), (cv[-1, 0] + .012, S.hi(0) - .03, cv[-1, 1] - .10), .12)
                    if i: m = int(26 * (b - a) * st.pick(1, 1.5, 0)); y = S.lo(0) + (b - a) * g.random(m); moss(w, np.c_[cv[-1, 0] - .10 * g.random(m) ** 1.5, y, np.full(m, cv[-1, 1] + .035)], .13, t=(1.1, 1.0, .55), flat=.55)
        for f, y in ((-1, a - .015), (1, b + .015)):
            if (f > 0 and j != 2) or (f < 0 and j == 2): continue
            for s in (-1, 1): lacebarge(w, up(z) + [0, .05], y, .20, s, GT, f, .40); lacebarge(w, lo(z) + [0, .05], y, .17, s, GT, f, .34)
            chofa_(w, 0, y, z + .02, f, .92 if j else 1.05)
        w.add(tube([(0, a, z + .015), (0, b, z + .015)], .055, 8, 'limeold').tint((.74, .68, .58))) if w.lod < 2 else None
    lost = st.pick(0, .06, 0)
    # ---- gables: main hall above the porch roof, porch front, back
    def gab(y, z, f, xw, zb, full):
        with w.at(0, y, 0, 0 if f < 0 else 180):
            T = lambda x: un(x, z) - .02; iv = inv(T, 0, 1.20); X_ = np.linspace(-xw, xw, 21); tri = np.array([(xw, zb)] + [(q, T(q)) for q in X_[::-1] if T(q) > zb + .05] + [(-xw, zb)])
            if full: scrolls(w, tri, 0, .22, .040, .015, t=(.62, .39, .20), seed=int(abs(y) * 9), back=(.24, .15, .17), bm='oiledteak', lost=lost)
            else: lap(w, -1.18, 1.18, zb, T(0) - .05, (), ex=.14, m='oiledteak', t=WD, clip=lambda q: (-iv(q) + .02, iv(q) - .02))
            [w.beam((s * p0, -.02, T(p0)), (s * p1, -.02, T(p1)), .07, .09, t=FR, m='oiledteak') for s in (-1, 1) for p0, p1 in ((0, .38), (.38, .86), (.86, 1.18))]
    zpo = zr - .58; gab(yp - .30, zpo, -1, .98, zpo - 1.52, True); gab(yf - .28, zr, -1, .98, zr - 1.50, False); gab(yb + .42, zr - .52, 1, .98, zr - .52 - 1.52, False)
    # ---- porch
    zt = un(1.45, zpo) - .06; zbm = zpo - 1.66
    for s in (-1, 1):
        trunkpost(w, s * 1.42, yp + .06, zp, zt + .06, .150, 3 + s); w.beam((s * 1.42, yp - .55, zt + .02), (s * 1.42, yf, zt + .02), .11, .15, t=FR, m='oiledteak'); w.beam((s * 1.42, yp + .06, zt - .70), (s * 2.18, yp + .06, un(2.18, zpo) - .02), .07, .09, t=FR, m='oiledteak'); w.beam((s * 1.42, yp + .45, zt - .02), (s * 1.42, yp + .06, zt - .55), .06, .08, t=FR, m='oiledteak')
        with w.at(s * 1.17, yp - .30, zbm - .30):                                # square panel with a gilt wreath
            w.box((0, .02, .02), (.46, .05, .52), t=FR, m='oiledteak'); w.boxn([(0, -.015, .27), (0, -.015, -.23), (-.21, -.015, .02), (.21, -.015, .02)], [(.46, .05, .05), (.46, .05, .05), (.05, .05, .5), (.05, .05, .5)], t=np.array(FR) * 1.15, m='oiledteak')
            if w.lod < 2: a = np.linspace(0, 2 * np.pi, 21)[:-1]; w.add(sweep(np.c_[np.cos(a) * .13, 0 * a - .012, .02 + np.sin(a) * .13], rect(.03, .022, .004), 'gilt', up=(0, -1, 0), closed=True).tint(GO), _vol(0, True).mat('gilt').sc(.10, .06, .10).mv(0, -.01, .02).tint(GO)); [w.add(_vol(1, True).mat('gilt').sc(q * .05, .05, r_ * .05).mv(q * .145, -.01, .02 + r_ * .17).tint(GO)) for q in (-1, 1) for r_ in (-1, 1)]
    w.beam((-1.62, yp - .28, zbm), (1.62, yp - .28, zbm), .10, .16, t=FR, m='oiledteak'); w.beam((-1.62, yp + .06, zt - .02), (1.62, yp + .06, zt - .02), .12, .16, t=FR, m='oiledteak')
    low = curve2([[(0, zbm - .30), (.12, zbm - .17), (.34, zbm - .13), (.62, zbm - .20), (.88, zbm - .44)]]); scrolls(w, np.r_[low, [(.90, zbm - .07), (-.90, zbm - .07)]], yp - .30, .12, .035, .015, t=(.62, .39, .20), seed=5, back=(.24, .15, .17), bm='oiledteak', lost=lost); ropeedge(w, low, yp - .31, (.60, .38, .20), .035)
    w.box((0, (yp + yf) / 2, zt + .12), (2.7, yf - yp + .3, .03), t=(.50, .39, .38), m='oiledteak'); bulb(w, 0, (yp + yf) / 2, zt + .08, .18, lit=True)
    with w.at(.98, yp + .55, zp): gong(w, 0, 0, 0, 18)
    # ---- front wall
    top = un(hx) - bh - .02
    with w.at(0, yf, bh):
        D_ = (-.44, .44, 0, 2.10); PN = [(-1.42, -1.00, .32, 1.98), (1.00, 1.42, .32, 1.98)]; lap(w, -hx, hx, .02, top + .25, [D_] + [(a - .05, b + .05, c - .05, d + .05) for a, b, c, d in PN], ex=.165, m='oiledteak', t=WD); frame_(w, *D_, .12, .10, False, t=FR, m='oiledteak'); lichen(w, -hx, hx, .02, top + .25, 70, ops=[D_] + [(a - .05, b + .05, c - .05, d + .05) for a, b, c, d in PN]); w.box((0, 1.1, 1.2), (3.2, .02, 2.6), t=(.14, .09, .07), b=0); w.box((0, .55, .012), (1.4, 1.1, .02), m='cloth', t=st.pick((.05, .30, .16), (.06, .16, .10), (.05, .3, .16)), b=0)
        [w.box((s * x, -.03, top / 2 + .1), (.15, .15, top + .2), t=FR, m='oiledteak') for s in (-1, 1) for x in (.86, hx - .02)]; [lichen(w, s * x - .07, s * x + .07, .1, 2.4, 6, y=-.108, flat=True) for s in (-1, 1) for x in (.86, hx - .02)]
        for s in (-1, 1):
            with w.at(s * 1.24, -.012, 0):
                zc = 1.10; scrolls(w, [(-.21, .55), (.21, .55), (.21, 1.98), (-.21, 1.98)], 0, .085, .026, .01, m='gilt', t=GO, seed=12, back=(.24, .14, .16), bm='oiledteak', relief=.05, holes=((0, zc, .165),), lost=lost); a = np.linspace(0, 2 * np.pi, 25)[:-1]
                if w.lod < 2: w.add(sweep(np.c_[np.cos(a) * .145, 0 * a + .012, zc + np.sin(a) * .145], rect(.032, .03, .006), 'gilt', up=(0, -1, 0), closed=True).tint(GO), join([_leafs([(0, .02), (.03, .07), (0, .12)], .07, .05, 4).rot('y', q) for q in np.arange(8) * 45.]).mat('gilt').mv(0, .02, zc).tint(GO))
                for i, (q, h_) in enumerate(((.17, .05), (.13, .05), (.09, .06))): w.box((0, -.005, .36 + .05 * i), (2 * q, .035, h_ * .9), m='gilt', t=GO, b=.006)
                w.boxn([(0, -.02, .30), (0, -.02, 2.0), (-.235, -.02, 1.15), (.235, -.02, 1.15)], [(.53, .05, .05), (.53, .05, .05), (.05, .05, 1.7), (.05, .05, 1.7)], t=np.array(FR) * 1.1, m='oiledteak')
            minielephant(w, s * .60, -.17, -.06, 0, .24, (.92, .88, .78) if s > 0 else (.86, .62, .22)); w.box((s * 1.22, -.16, .13), (.62, .10, .20), m='bark', t=(1.2, 1.1, 1.))
        for s in (-1, 1): lampwall(w, s * .98, 1.72, -.06)
    # ---- sides and back
    Yw = [(-1.12, -.86, .38, 1.66), (-.13, .13, .38, 1.66), (.86, 1.12, .38, 1.66)]
    for s in (1, 3):
        with w.at((hx if s == 1 else -hx), ym, bh, 90 if s == 1 else -90):
            hl = (yb - yf) / 2; lap(w, -hl, hl, .02, top, Yw, ex=.165, m='oiledteak', t=WD); lichen(w, -hl, hl, .02, top, 74 if s == 1 else 60, ops=Yw); w.box((0, .6, 1.2), (2 * hl - .3, .02, 2.3), t=(.13, .09, .07), b=0); w.box((0, -.03, .10), (2 * hl, .07, .17), t=FR, m='oiledteak'); w.box((0, -.02, top - .05), (2 * hl, .08, .12), t=FR, m='oiledteak')
            for o in Yw: frame_(w, *o, .11, .06, t=FR, m='oiledteak'); w.box(((o[0] + o[1]) / 2, -.005, .56), (.25, .03, .34), m='goldcarve', t=GO, b=0); w.box(((o[0] + o[1]) / 2, -.01, .76), (.26, .05, .04), t=FR, m='oiledteak')
            for x in (-hl + .06, -.50, .50, hl - .06): w.box((x, -.03, top / 2), (.13, .13, top), t=FR, m='oiledteak'); w.beam((x, -.08, top - .75), (x, -.72, un(hx + .70) - bh - .02), .06, .08, t=FR, m='oiledteak')
            [w.box((x, -.12, .10), (.62, .10, .13), m='bark', t=(1.25, 1.15, 1.05)) for x in (-1.45, -.0, 1.40)]
    with w.at(0, yb, bh, 180): lap(w, -hx, hx, .02, top + .3, (), ex=.165, m='oiledteak', t=WD); lichen(w, -hx, hx, .02, top + .3, 80); [w.box((x, -.03, top / 2), (.13, .13, top), t=FR, m='oiledteak') for x in (-hx + .04, -.6, .6, hx - .04)]
    pots(w, (-.7, ym + 1.0), (.7, ym + 1.0), 3, bh + .02, (.3, .4), 'bush')
    if H: m = 30; y = -3.2 + 7.2 * g.random(m); growth(w, np.c_[g.choice([-1, 1], m) * 2.5, y, np.full(m, zr - 2.62)], (.3, 1.5)); debris(w, 2.4, -2.6, 5, .6)
    else: q = 26; y = -2.6 + 2.2 * g.random(q); vines(w, np.c_[-2.52 + .06 * g.random(q), y, np.full(q, zpo - 2.50)], (.25, 1.0), .06, n=12)
    return fin(w, .003 if st.k == 'N' else None, lean=(.012, .0), sag=.14, H=6., col=(-2.6, -3.0, 2.4, .5))
def boulder(seed, n=6, dim=(1, 1, 1), m='streamrock', cuts=5, k=22., rough=.05):
    """boulder of the mountain streams, about radius .5: a blunt block of granite or gneiss with worn edges, one or two flat broken faces, shallow cracks along the grain"""
    c = cubesphere(n); d = c.v; g = np.random.default_rng(seed); R = rotm('x', g.normal() * 9) @ rotm('y', g.normal() * 9); u = d @ R; h = .47 * np.array([1, .84 + .16 * g.random(), .82 + .18 * g.random()]); p = 3.4 + 1.8 * g.random(); r = (np.abs(u / h) ** p).sum(1) ** (-1 / p); N = nz(g.normal(size=(cuts, 3)) * [1, 1, .7]); q = .36 + .15 * g.random(cuts); b = (np.maximum(d @ N.T, 1e-3) / q) ** k; r = (b.sum(1) + (1 / r) ** k) ** (-1 / k)
    r = r * (1 + .07 * vnoise(d, 1.2, seed, 2) + rough * .5 * vnoise(d, 4.5, seed + 3, 2)); P = d * r[:, None]
    if n > 5: s = P[:, 2] * (7 + 5 * g.random()) + P[:, 0] * 2.2 * g.normal() + .5 * vnoise(P, 3., seed + 6, 2); P = P * (1 - .030 * np.exp(-((s % 1 - .5) / .10) ** 2) * (vnoise(P, 2.2, seed + 8, 2) > .05))[:, None]
    return boxuv(Part(P * np.asarray(dim), c.f, m=mid(m)), 0)
def boulders(w, L, zw=None, t=(1, 1, 1), n=None, green=.5, seed=0, spray=(), tones=None):
    """list of (x, y, z, sx, sy, sz, turn[, lean]): each its own shape; wet foot below zw + 12 cm, moss on the shaded tops. spray = [(x, y, r), ...]: white water that keeps the stones beside it dark and shining"""
    n = n or (10, 4, 2)[w.lod]
    for i, (x, y, z, a, b, c, rz, *tl) in enumerate(L):
        u = boulder(seed * 50 + i * 7 + 5, n, (a, b, c)).rot('y', tl[0] if tl else 0).rot('z', rz).mv(x, y, z); zz = zw(x, y) if callable(zw) else (zw if zw is not None else z - c); no = vnoise(u.v * 5., 1., i, 2); wet = 1 - sstep(.03, .13, u.v[:, 2] - zz + .03 * no); hh = (u.v[:, 2] - (z - c / 2)) / c; top = sstep(.62, .86, hh + .34 * vnoise(u.v * 2.4 + i, 1., 5, 3)) * (((i * 7 + seed) % 10) / 10 < green); TN = tones or [(1.0, .98, .94), (.82, .82, .80), (1.14, 1.11, 1.05), (.92, .90, .86)]; gr = TN[(i + seed) % len(TN)]
        for sx, sy, r in spray: wet = np.maximum(wet, sstep(r + .16, r - .06, np.hypot(u.v[:, 0] - sx, u.v[:, 1] - sy) + .10 * no) * sstep(.42, .10, u.v[:, 2] - zz + .08 * no))
        cc = w.tn(1, .12, np.asarray(gr) * t / w.t0)[0] * (1 - .60 * wet[:, None]); cc = cc * (1 + .20 * vnoise(u.v * 2.6, 1., i + 9, 2))[:, None]; tp = (top * (1 - .7 * wet))[:, None]; cc = cc * (1 - tp) + np.array([.44, .56, .30]) * tp; f = np.where(u.f < 0, u.f[:, [2]], u.f); w.add(u.cp(c=cc, m=np.where((wet[f].mean(1) > .45) & (w.k != 'S'), mid('villrock'), u.m)))
def sunned(w, share=(.42, .34, .14, .22), mats=('oldwood',), k=1.):
    """single wall boards bleached grey by sun and rain, most on the front and the right-hand side; works on the boards before they are joined. share: part of the boards at front, right, back, left"""
    if w.k == 'S': return
    g = np.random.default_rng(77)
    for (m, bv), L in w.B.items():
        if m not in mats: continue
        for q, (C, S, R, b, T, U, X) in enumerate(L):
            th = S.argmin(1); n = np.take_along_axis(R, th[:, None, None], 2)[..., 0]; wall = (np.abs(n[:, 2]) < .35) & (S.max(1) > .45) & (np.sort(S, 1)[:, 1] > .08) & (np.sort(S, 1)[:, 1] < .34) & (S.min(1) < .05)
            if not wall.any(): continue
            o = n[:, :2] * np.sign((n[:, :2] * C[:, :2]).sum(1))[:, None]; sd = np.where(np.abs(o[:, 1]) > np.abs(o[:, 0]), np.where(o[:, 1] < 0, 0, 2), np.where(o[:, 0] > 0, 1, 3)); p = np.array(share)[sd] * (1 + 1.3 * vnoise(np.c_[C[:, :2] * .9, C[:, 2] * .5], 1., 31, 2)); hit = wall & (g.random(len(C)) < p); a = (.35 + .65 * g.random(len(C))) * k * w.st.pick(1, .5, 0); f = np.array([1.10, 1.36, 1.62]) * (.88 + .34 * g.random((len(C), 1))); T = T.copy(); T[hit] *= (1 + (f - 1) * a[:, None])[hit]; dk = wall & ~hit & (g.random(len(C)) < .22); T[dk] *= (.62 + .22 * g.random((len(C), 1)))[dk]; L[q] = (C, S, R, b, T, U, X)
def finw(w, eaves, share=(.42, .34, .14, .22), mats=('oldwood',), k=1., **a):
    """sunned boards, then fin(), then the shade line under each eave or floor: eaves = (z where it starts, z of the eave, how dark), inside the walls plus 45 cm"""
    sunned(w, share, mats, k); p = fin(w, **a)
    if w.k == 'S': return p
    v = p.v; e = np.isin(np.arange(len(v)), np.unique(np.where(p.f < 0, p.f[:, [2]], p.f)[np.isin(p.m, [mid(m) for m in (*mats, 'concrete', 'paint')])])); f = np.ones(len(v)); q = (np.abs(v[:, 0]) < w.hx + .12) & (np.abs(v[:, 1]) < w.hy + .45) & e
    for z0, z1, d in eaves: f = np.where(q & (v[:, 2] < z1 + .5), np.minimum(f, 1 - d * sstep(z0, z1, v[:, 2]) * (v[:, 2] > z0)), f)
    return p.tint(np.stack([f, f ** 1.05, f ** 1.10], 1))
def flooredge(w, L, z=0., y=0., t=(1, 1, 1), m=None, sp=.58, h=.34, x=0.):
    """edge of an upper floor in a wall frame: closing board, sill beam and the ends of the joists. z: top of the floor"""
    w.box((x, y + .045, z - h / 2 + .02), (2 * L, .05, h + .04), t=np.asarray(t) * .9, m=m); w.box((x, y - .035, z - .235), (2 * L + .10, .11, .17), t=t, m=m); n = max(2, round(2 * L / sp)); X = x + (np.arange(n) + .5) / n * 2 * L - L; w.boxn(np.c_[X, 0 * X + y - .06, 0 * X + z - .095], (.075, .20, .115), t=np.asarray(t) * .95, m=m); w.box((x, y - .010, z + .045), (2 * L, .05, .10), t=t, m=m)
def plant(w, kind='bush', s=.4, t=None, det=0):
    """small plant at the origin of the current frame; leaves two thirds of the size in the first draft and more of them"""
    if w.lod > 1 and s < .5: return
    if w.k == 'S' or (w.k == 'H' and w.g.random() < .55): return V.plant(w, kind, s, t) if w.k == 'S' else V.plant(w, kind, s, t)
    g = w.g; t = t or GREEN[g.integers(0, 4)]; q = max(w.lod, det)
    if kind == 'bush':
        n = int((74, 26, 8)[q] * w.st.pick(1, .6, .6)); h = g.random(n); az = g.random(n) * 360; r = s * (.30 - .12 * h) * np.sqrt(g.random(n)) * 1.1; C = np.c_[np.cos(np.radians(az)) * r, np.sin(np.radians(az)) * r, s * (.10 + .84 * h)]; leaves(w, C, az, 5 + h * 60, s * (.19 + .11 * g.random(n)) * (1, 1.3, 1.6)[q], leafp(1, .50, .9, .3, (2, 1, 1)[q]), t)
        a = g.random(6) * 6.28; u = np.linspace(0, 1, 3); w.add(strands(np.stack([np.outer(np.cos(a), u) * s * .2, np.outer(np.sin(a), u) * s * .2, np.outer(np.full(6, .8), u) * s], -1), .005, 'bark', 4))
        if w.mk(0) and g.random() < .45 and w.k != 'H': n = 11; a = g.random(n) * 6.28; r = s * .32; c = [(.95, .25, .22), (.98, .72, .2), (.93, .45, .62), (1, .95, .9)][g.integers(0, 4)]; w.add(arr(rock(3, 2, 1, .05, 'paper'), None, np.c_[np.cos(a) * r * g.random(n), np.sin(a) * r * g.random(n), s * (.80 + .28 * g.random(n))], np.full((n, 3), .034), np.tile(c, (n, 1))))
    elif kind == 'fern':
        n = (9, 6, 4)[q]; m = (9, 5, 3)[q]; az = np.arange(n) * 360 / n + g.random(n) * 25; C, A, E, Z = [], [], [], []
        for a in az:
            c, d = math.cos(math.radians(a)), math.sin(math.radians(a)); L = s * (.95 + .4 * g.random()); u = np.linspace(.10, 1, m); x = L * .85 * u; z = L * (.95 * u - .95 * u * u) + .02
            for sd in (-1, 1): C.append(np.c_[c * x, d * x, z]); A.append(a + sd * (72 - 30 * u)); E.append(10 - 40 * u); Z.append(L * (.19, .26, .30)[q] * np.sin(np.pi * (u * .85 + .1)))
        leaves(w, np.concatenate(C), np.concatenate(A), np.concatenate(E), np.concatenate(Z), leafp(1, .42, .5, .15, (2, 1, 1)[q]), t)
    elif kind == 'blade':
        n = (24, 11, 5)[q]; az = g.random(n) * 360; leaves(w, np.c_[np.cos(np.radians(az)), np.sin(np.radians(az)), 0 * az] * s * .10, az, 56 + 30 * g.random(n), s * (.55 + .5 * g.random(n)), leafp(1, (.075, .10, .13)[q], .75, .35, (4, 2, 1)[q]), t)
    elif kind == 'taro':
        n = (13, 7, 3)[q]; az = np.arange(n) * 137.5; h = s * (.38 + .62 * g.random(n)); c, d = np.cos(np.radians(az)), np.sin(np.radians(az)); r = s * (.14 + .28 * g.random(n)); u = np.linspace(0, 1, 5); P = np.stack([np.outer(c * r, u ** 1.6), np.outer(d * r, u ** 1.6), np.outer(h, u ** .8)], -1); w.add(strands(P, .006 * np.linspace(1.2, .7, 5), 'villeaf', 4, np.asarray(t) * .8)); leaves(w, P[:, -1], az, -18 - 30 * g.random(n), s * (.26 + .14 * g.random(n)) * (1, 1.2, 1.5)[q], leafp(1, .74, .6, .18, (4, 3, 2)[q]), t)
def pot(w, x, y, z, s=.4, kind=None, pk=None):
    """potted plant: old can, clay pot, cement bowl or white plastic pot"""
    g = w.g; kind = kind or ('bush', 'fern', 'bush', 'blade', 'taro')[g.integers(0, 5)]; pk = g.integers(0, 4) if pk is None else pk; r = s * .27; h = s * .44; n = (16, 9, 6)[w.lod]
    with w.at(x, y, z, g.random() * 360):
        if pk == 0: q = lathe([(r * .80, 0), (r * .82, .01), (r * .82, h), (r * .74, h), (r * .74, h * .86)], n, 'metal').tint([(.70, .26, .18), (.26, .44, .52), (.66, .60, .42)][g.integers(0, 3)])
        elif pk == 1: q = lathe([(r * .62, 0), (r * .66, .01), (r * .95, h * .82), (r * 1.08, h * .84), (r * 1.08, h), (r * .92, h), (r * .88, h * .86)], n, 'clayjar').tint(w.tn(1, .2, 1 / w.t0)[0])
        elif pk == 2: q = lathe([(r * .7, 0), (r * 1.02, h * .35), (r * 1.10, h * .7), (r * 1.0, h), (r * .88, h), (r * .86, h * .86)], n, 'concrete')
        else: q = lathe([(r * .70, 0), (r * .72, .01), (r * .96, h * .93), (r * 1.04, h * .94), (r * 1.04, h), (r * .92, h), (r * .88, h * .86)], n, 'plastic').tint([(.80, .78, .72), (.16, .15, .15), (.42, .20, .13)][g.integers(0, 3)])
        w.add(q); w.add(lathe([(r * .80, h * .88), (.001, h * .90)], n, 'soil', cap=False))
        with w.at(0, 0, h * .84): plant(w, kind, s)
def pots(w, a, b, n, z, s=(.32, .5), kind=None, j=.03):
    """row of potted plants from a to b (x, y)"""
    a, b = np.array(a, float), np.array(b, float)
    for i in range(n): p = a + (b - a) * ((i + .5) / n) + w.g.normal(size=2) * j; pot(w, p[0], p[1], z, s[0] + (s[1] - s[0]) * w.g.random(), kind)
def ferns(w, C, s=.35, kinds=('fern', 'bush', 'taro')):
    for i, c in enumerate(C):
        with w.at(*c, w.g.random() * 360): plant(w, kinds[w.g.integers(0, len(kinds))], s * (.75 + .5 * w.g.random()))
def dish2(w, x, y, z, rz=0, r=.48, tilt=66, c=(.80, .34, .11)):
    """satellite dish of perforated sheet with its open face to the front, on a short arm"""
    if w.lod > 1: return
    n = (28, 14)[w.lod]; pr = np.array([(r * u, r * .30 * u * u) for u in np.linspace(.03, 1, 7)]); c = w.st.pick(c, (.42, .30, .22), c)
    with w.at(x, y, z, rz):
        w.add(pole((0, .10, -.45), (0, .10, .02), .02, 8, 0, w.lod, 'steel')); q = lathe(pr, n, 'metal', cap=False); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; rim = sweep(np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a + r * .30], circ(.010, 5), 'steel', closed=True); w.add((q + q.mv(0, 0, -.006).flip()).tint(c).rot('x', tilt), rim.tint(np.array(c) * .8).rot('x', tilt)); f = np.array([0, 0, r * .92]) @ rotm('x', tilt).T
        for v in (0, 2.1, 4.2): w.add(tube([np.array([math.cos(v) * r * .86, math.sin(v) * r * .86, r * .22]) @ rotm('x', tilt).T, f], .006, 6, 'steel'))
        w.add(box(.06, .06, .10, .01, 'plastic').rot('x', tilt).tint((.8, .78, .72)).mv(f))

CHAN = lambda y: .06 + .30 * np.sin(2 * np.pi * (np.asarray(y, float) + .25) / PIT) + .13 * np.sin(4 * np.pi * np.asarray(y, float) / PIT + 1.1)                   # middle of the running water
SLIDES = [(-.06, 1.47, 1.36, .30, .8), (.44, 1.47, 1.36, .36, 1.), (.02, -.12, -.21, .26, .6), (.42, -.12, -.21, .20, .5), (-.08, -1.69, -1.79, .38, 1.), (-.62, -1.69, -1.79, .20, .6)]                   # white water between the stones: x, y of the lip, y of the foot, width, how dense
SILLS = [(.185, 1.47, .20, .22, .24, 20), (.74, 1.48, .26, .26, .26, -30), (-.36, 1.49, .30, .25, .27, 12), (-.64, 1.47, .28, .26, .30, -20), (.235, -.13, .19, .22, .20, -15), (-.25, -.12, .28, .24, .22, 18), (-.52, -.10, .27, .24, .25, -8), (.62, -.11, .21, .23, .20, 25), (-.395, -1.70, .26, .24, .24, -14), (.235, -1.70, .25, .25, .25, 22), (.47, -1.71, .25, .24, .26, -10), (-.84, -1.70, .24, .24, .26, 8)]          # the stones between the falls: x, y, three sizes, turn. Their backs stand a few cm out of the upper pool
OUTC = ((.20, 1.24, .12, .20, .22), (.62, .92, .11, .13, .17), (-.40, -1.84, .13, .20, .21), (.10, -2.32, .13, .17, .17), (.24, -.30, .10, .15, .19), (.02, 2.42, .14, .20, .17), (-.30, .62, .13, .10, .15))                   # backs of the bed rock that split the water: x, y, half axes, height
def bedrock(X, Y):
    """the one sheet of ochre rock under the stream: a worn channel for the water, low polished backs and hollows beside it; repeats along y"""
    d = np.abs(X - CHAN(Y) - .12 * pern(X * 0, Y, 1.6, 21, 2)) - (.50 + .24 * pern(X * 0 + np.sign(X - CHAN(Y)) * 2, Y, 1.5, 22, 2)); n = pern(X, Y, 1.5, 23, 3); q = pern(X, Y, .9, 24, 2) * 3.2; led = np.floor(q) + sstep(.80, 1., q % 1)
    return SURF(Y) - .13 + .215 * sstep(-.24, .26, d) + .085 * n * sstep(-.1, .3, d) + .020 * led * sstep(-.2, .2, d) + .05 * sstep(.9, 1.3, np.abs(X)) + sum(h_ * np.exp(-((((X - x_ - .3 * (Y - y_)) / a_) ** 2 + ((Y - y_) / b_) ** 2) * (1 + .75 * pern(X, Y, 5.5, 27, 2))) ** 1.15) for x_, y_, a_, b_, h_ in OUTC) * (1 + .35 * pern(X, Y, 9., 28, 2))
# ================================================================== old Lanna houses: hand-split shingles, kalae, panelled gables
def covershk(w, S, m='silverwood', size=(.14, .185, .011), t=(1, 1, 1), pale=.17, pc=(1.45, 1.38, 1.24), mossy=.12, under=True, shape='sq'):
    """hand-split wooden shingles, narrow and of uneven width, thin dark gaps: large soft areas greyed by the weather, green film and moss mostly on the shaded slope, a few paler ones in small groups where the roof was mended"""
    if w.lod: return V.covertile(w, S, m, size, 'sq', t, under, 0)
    st, g = w.st, w.g; tw, ex, th = size; nr = max(2, round(S.L / ex)); ex = S.L / nr; Q, Y, F = [], [], []
    for r in range(nr):
        q = (r + .5) * ex; x = S.at(q)[0]; a, b = float(S.lo(x)), float(S.hi(x)); n = max(1, round((b - a) / tw))
        if b - a < .05: continue
        f = .55 + .9 * g.random(n); e = a + np.r_[0, f.cumsum()] / f.sum() * (b - a); Q.append(np.full(n, q)); Y.append((e[1:] + e[:-1]) / 2); F.append(np.diff(e) / tw)
    Q, Y, F = map(np.concatenate, (Q, Y, F)); n = len(Q); P = S.P(Q, Y); k = ~(S.hole(P[:, 0], P[:, 1]) | (g.random(n) < st.pick(.004, .05, 0))); q = Q + np.abs(g.normal(size=n)) * st.pick(.010, .030, 0); P = S.P(q, Y, g.random(n) * st.pick(.007, .016, 0)); R = S.R(q) @ rots('z', g.normal(size=n) * st.pick(1.1, 3.2, 0)) @ rots('x', g.normal(size=n) * st.pick(1.0, 2.4, 0))
    d = w.M[-1][:3, :3] @ A3(1, 0, 0); sh = float(np.clip(.5 + .6 * d[0] + .35 * d[1], .15, 1.)); no = lambda fy, fq, sd: vnoise(np.c_[Y * fy, Q * fq, 0 * Q + S.seed * 1.7], 1., sd, 3)          # sh: how much this slope lies in the shade
    t = np.asarray(t, float); c = (.72 + .40 * g.random(n))[:, None] * t * (1 + .28 * no(.5, .35, 5))[:, None]; gr = sstep(-.12, .42, no(.34, .30, 21) + .16 * sh)[:, None] * .72; lum = c.mean(1, keepdims=True); c = c * (1 - gr) + lum * A3(1.24, 1.27, 1.22) * gr
    gn = sstep(.05, .55, no(.42, .28, 33) + .45 * (Q / S.L - .55) + .30 * (sh - .5))[:, None] * st.pick(.42, .6, 0); c = c * (1 - gn) + lum * A3(.92, 1.10, .66) * gn
    area = S.L * float(S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])); ng = max(1, round(area * pale * .75)); j = g.integers(0, n, ng); hit = np.zeros(n, bool)
    for i in j: rr = .16 + .34 * g.random() ** 2; hit |= (np.hypot((Y - Y[i]) / 1.5, Q - Q[i]) < rr) & (g.random(n) < .62)
    c[hit] = (c[hit] * .35 + .65 * np.asarray(pc) * (.62 + .35 * g.random((n, 1)))[hit] * st.pick(1, .5, 1))
    w.add(arr(V.tileunit('sq', tw * .485, ex * .5, th, m, ex), R[k], P[k], np.c_[F, 1 + 0 * F, 1 + 0 * F][k], c[k], g.random((n, 2))[k] * 3))
    if under:
        a0, a1 = S.lo(S.cv[-1, 0]), S.hi(S.cv[-1, 0]); nc = max(2, round((a1 - a0) / .5)); q = np.linspace(0, S.L, max(3, nr // 3 + 1)); x = S.at(q)[:, 0]; f = np.linspace(0, 1, nc + 1); p = grid(np.stack([S.P(q, S.lo(x) + (S.hi(x) - S.lo(x)) * a, -.006) for a in f], 1), m, np.stack(np.meshgrid(q, f * (a1 - a0), indexing='ij'), -1)); p = p if normals(p)[:, 2].sum() < 0 else p.flip(); cc = p.v[p.f].mean(1); h = ~S.hole(cc[:, 0], cc[:, 1]); w.add(p.cp(f=p.f[h], uv=p.uv[h], m=p.m[h]).tint(t * .62))
    if mossy and st.k != 'S':
        n = int(area * mossy * (.4 + 1.5 * sh) * st.pick(4.5, 7., 0)); q = np.minimum((np.floor((S.L - S.L * .9 * g.random(n) ** 1.5) / ex) + .98) * ex, S.L - .01); x = S.at(q)[:, 0]; y = S.lo(x) + (S.hi(x) - S.lo(x)) * g.random(n); h = ~S.hole(x, y) & (vnoise(np.c_[y * .42, q * .28, 0 * q + S.seed * 1.7], 1., 33, 3) > -.12); moss(w, S.P(q, y, .010)[h], .055, (.95, .95, .75), flat=.20)
def covergrass(w, S, t=(1, 1, 1), thick=.13, dens=1.):
    """grass thatch: rows of overlapping bundles with loose stalks at the edge; every bundle looks outwards (in the shared draft the loose stalks turned the bundles inside out)"""
    st = w.st; g = w.g; ex = st.pick(.17, .20, .30) * (1, 1.6, 3.5)[w.lod] / dens; L = ex * st.pick(3.4, 3.0, 1.9); wd = st.pick(.085, .095, .30) * (1, 1.8, 4)[w.lod] / dens ** .5
    def tuft(seed):
        q = np.random.default_rng(seed); k = 4 if w.lod == 0 else 2; a = np.linspace(-1, 1, k); hw = wd * .72; z = .012 + thick * .16 * (1 - a * a)
        if st.k == 'S': k = 7; a = np.linspace(-1, 1, k); e = np.stack([a * hw * .98, L * (1 - .42 * np.abs(a) ** 2.2), .055 * (1 - .5 * a * a)], 1); top = np.c_[a * hw * .9, np.zeros(k), 0 * a]; md = np.c_[a * hw, np.full(k, L * .5), .05 * (1 - .4 * a * a)]; lo = e - [0, .01, .05]; P = np.stack([top, md, e, lo], 0); return grid(P, 'straw', np.stack([P[..., 1], P[..., 0]], -1)).tint((1, 1, 1))
        top = np.c_[a * hw * .8, np.zeros(k), 0 * a]; md = np.c_[a * hw, np.full(k, L * .62), z]; e = np.c_[a * hw * (1.0 + .10 * q.random(k)), L * (.90 + .16 * q.random(k)), z * .8]; P = np.stack([top, md, e], 0); p = grid(P, 'straw', np.stack([P[..., 1], P[..., 0]], -1)); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); T = []
        if w.lod == 0:
            for i in range(5): x = (q.random() * 2 - 1) * hw; l = L * (.13 + .22 * q.random()); d = (q.random() - .5) * .06; b = .006 + .006 * q.random(); T.append(Part([(x - b, L * .86, z.mean() * .9), (x + b, L * .86, z.mean() * .9), (x + d, L * .9 + l, z.mean() * (.2 + .9 * q.random()))], [[0, 1, 2, -1]], [[[0, 0], [.012, 0], [.006, l], [0, 0]]], mid('straw')))
        return join([p] + [e if normals(e)[0, 2] > 0 else e.flip() for e in T])
    U = [(lambda p: p if normals(p)[:, 2].sum() > 0 else p.flip())(tuft(i)) for i in range(4)]; nr = max(2, round((S.L - L * .55) / ex)); Q, Y, N = [], [], []; q0 = np.linspace(0, S.L - L * .93, nr)
    for r, q in enumerate(np.r_[q0, [S.L - L * .97] * (0 if w.lod or st.k == 'S' else 2)]):
        x = S.at(q + L * .6)[0]; a, b = float(S.lo(x)), float(S.hi(x)); n = max(1, round((b - a) / wd)); y = a + (np.arange(n) + .5 + (g.random(n) - .5) * st.pick(.9, 1.4, .1)) * (b - a) / n; Q.append(q + g.normal(size=n) * ex * st.pick(.13, .3, .0)); Y.append(np.clip(y, a, b)); N.append(np.full(n, .0 if r < nr else -.035 * (r - nr + 1)))
    Q, Y, N = map(np.concatenate, (Q, Y, N)); Q = np.clip(Q, 0, S.L); n = len(Q); P = S.P(Q, Y, N); x = P[:, 0]; k = ~S.hole(x, Y) if S.H else np.ones(n, bool); R = S.R(np.clip(Q + L * .4, 0, S.L)) @ rots('z', g.normal(size=n) * st.pick(4, 9, 1)) @ rots('x', 2 + g.normal(size=n) * st.pick(1.5, 4, .2)); c = w.tn(n, .24, np.asarray(t) / w.t0) * (1 + .18 * vnoise(np.stack([Y, Q * .5, 0 * Q], 1), 1.2, 6, 2))[:, None]; v = g.integers(0, 4, n)
    for i in range(4): e = k & (v == i); w.add(arr(U[i], R[e], P[e], None, c[e], g.random((n, 2))[e]))
    q = np.linspace(0, S.L - .05, 9 if not w.lod else 4); nc = max(2, round((S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])) / .45)) if S.H else 2; f = np.linspace(0, 1, nc + 1); x = S.at(q)[:, 0]
    for off, up in ((.0, True), (-thick * .35, False)):                        # body of the thatch, closed above and below
        G = np.stack([S.P(q, S.lo(x) + (S.hi(x) - S.lo(x)) * a, off) for a in f], 1); u = np.stack(np.broadcast_arrays(q[:, None], (f * 6)[None]), -1); p = grid(G, 'straw', u); p = p if (normals(p)[:, 2].sum() > 0) == up else p.flip(); c = p.v[p.f].mean(1); h = ~S.hole(c[:, 0], c[:, 1]); w.add(p.cp(f=p.f[h], uv=p.uv[h], m=p.m[h]).tint(np.asarray(t) * (.75 if up else .55)))
    for e in (0, 1):                                                           # finished gable edges: a rolled bundle
        q = np.linspace(.02, S.L - .04, 10 if not w.lod else 4); x = S.at(q)[:, 0]; y = (S.lo, S.hi)[e](x); w.add(tube(S.P(q, y + (.02 if e == 0 else -.02), -.012), thick * .30, (8, 5, 4)[w.lod], 'straw').tint(np.asarray(t) * .85))
def thk(fn, *a, **k):
    """gableroof or hipgable with my own thatch"""
    old = V.COVER['thatch']; V.COVER['thatch'] = covergrass
    try: return fn(*a, **k)
    finally: V.COVER['thatch'] = old
def shk(fn, *a, **k):
    """gableroof or hipgable, covered with hand-split shingles instead of tiles"""
    old = V.COVER['tile']; V.COVER['tile'] = covershk
    try: return fn(*a, **k)
    finally: V.COVER['tile'] = old
SHK = dict(m='silverwood', size=(.14, .185, .011), pc=(1.45, 1.38, 1.24)); BRK = (.56, .52, .49); LRD = (1.0, .66, .52); WTH = (.94, .89, .86); RLB = (.47, .40, .36)
def retone(w, p, m='agedteak', src='oldwood'):
    """real style: the smooth stained house timber in place of the dark streaky one"""
    return p if w.k != 'N' else p.cp(m=np.where(p.m == mid(src), mid(m), p.m))
def kalae2(w, x, y, z, s=1., f=-1, broken=False, t=(.80, .56, .44)):
    """kalae as on the old houses: two flat boards that cross at the ridge, lean outward and curl out again at the tip, flame leaves cut on the outer edge, scrolls carved in low relief on the face"""
    st = w.st; n = (24, 10, 5)[w.lod]
    for i, sx in enumerate((-1, 1)):
        K_ = A3((-.36, -.38), (-.10, -.11), (0, 0), (.20, .22), (.36, .46), (.44, .72), (.43, .96), (.52, 1.18), (.68, 1.30)) * s; e = resample(catmull(K_, 8), n); u = np.linspace(0, 1, n); q = u <= (.60 if broken and i else 1.); e, u = e[q] * [sx, 1], u[q]; wd = np.interp(u, [0, .28, .40, .55, .68, .80, .92, 1.], [.082, .088, .086, .102, .088, .066, .042, .006]) * s * w.st.pick(1, 1, 1.4); yy = y + f * .017 * (1 if i else -1)
        blade(w, e + [x, z], wd, wd, .026 * w.th, 'oldwood', y=yy, t=np.asarray(t) / w.t0)
        if w.lod < 2 and st.k != 'S':
            T = nz(np.gradient(e, axis=0)); N = np.c_[-T[:, 1], T[:, 0]] * -sx
            for v, r in ((.38, .12), (.50, .155), (.62, .15), (.735, .125), (.84, .095)):
                if v > u[-1]: continue
                j = min(int(np.searchsorted(u, v)), len(e) - 1); r = r * s; p0 = e[j] + N[j] * wd[j] * .62; L = np.array([p0 - T[j] * r * .35, p0 + N[j] * r * .42 + T[j] * r * .05, p0 + N[j] * r * .62 + T[j] * r * .55, p0 + N[j] * r * .40 + T[j] * r * 1.05]); h_ = A3(.46, .40, .24, .03) * r; blade(w, L + [x, z], h_, h_, .022, 'oldwood', y=yy, t=np.asarray(t) * 1.08 / w.t0)
            if not w.lod and s > .55:
                for v, r in ((.45, .052), (.555, .058), (.66, .050), (.755, .038)):
                    if v > u[-1]: continue
                    j = min(int(np.searchsorted(u, v)), len(e) - 1); vo = _vol(1, True).mat('oldwood').sc(r * s * (1 if sx > 0 else -1), .11 * s, r * s).rot('y', 40 * sx + 90 * v * sx); vo = vo if sx > 0 else vo.flip(); vo = vo if f < 0 else vo.rot('z', 180); w.add(vo.mv(x + e[j, 0], yy + f * .014, z + e[j, 1]).tint(np.asarray(t) * 1.22))
def pakon(w, hw, z0, top, y=0., cw=.66, rh=.42, t=(1, 1, 1), m=None):
    """gable of framed panels (fa pakon): rails and stiles with raised boards between them, the triangle above closed with plain boards"""
    X = np.linspace(-hw, hw, 61); Z = np.array([top(x) for x in X]); half = lambda q: float(max(0., np.abs(X)[Z < q].min() - .02)) if (Z < q).any() else hw; t = np.asarray(t, float); boards(w, -hw + .02, hw - .02, z0, lambda x: top(x) - .01, y=y + .030, bw=.24, t=t * .72, m=m); k = w.th; z = z0
    while True:
        b = half(z + .06); w.box((0, y - .012, z + .045), (2 * b, .055 * k, .09), t=t, m=m); a = half(z + rh + .05)
        if a < .20: break
        n = max(1, round(2 * a / cw)); e = np.linspace(-a, a, n + 1); w.boxn(np.c_[e, 0 * e + y - .006, 0 * e + z + rh / 2 + .045], (.075 * k, .046 * k, rh), t=t, m=m); w.boxn(np.c_[(e[1:] + e[:-1]) / 2, np.full(n, y + .010), np.full(n, z + rh / 2 + .045)], (2 * a / n - .10, .034, rh - .115), t=t * 1.10, m=m, b=.014 if not w.lod else 0); z += rh
    for s in (-1, 1): q = [x for x in (.02, hw - .03)]; w.beam((s * q[0], y - .016, top(0) - .05), (s * q[1], y - .016, top(q[1]) - .05), .05 * k, .10, t=t, m=m)
def terrail(w, a, b, h=.92, post=1.55, t=(1, 1, 1), m='greywood', ends=(True, True), rails=(.20, .55), mid=True):
    """rail of an open terrace: heavy old posts with worn rounded heads, one hand rail on top, two laths below, a slim upright in the middle of each bay"""
    a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); az = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])); n = max(1, round(L / post)); X = np.linspace(0, L, n + 1); X_ = X[(0 if ends[0] else 1):(len(X) if ends[1] else -1)]; g = w.g; k = w.th
    with w.at(*a, az):
        for x in X_: w.add(loft([(.074, -.30), (.072, h - .02), (.060, h + .05), (.030, h + .075)], 'square', b=.022, m=m, r=0).rot('z', g.normal() * 3).mv(x, 0, 0).tint(w.tn(1, .2, np.asarray(t) / w.t0)[0] / w.t0 * np.asarray(w.t0)))
        for c, d in zip(X[:-1], X[1:]): w.box(((c + d) / 2, -.005, h - .03 + g.normal() * .006), (d - c + .02, .085 * k, .050), t=t, m=m); w.boxn([((c + d) / 2, -.004, q + g.normal() * .008) for q in rails], (d - c, .032 * k, .075), t=t, m=m); w.box(((c + d) / 2, .020, h / 2), (.045 * k, .045 * k, h - .06), t=t, m=m) if mid else None
def dialat(w, x0, x1, z0, z1, sp=.115, y=0., t=(1, 1, 1), m=None):
    """panel of slanting laths, crossed, in a frame"""
    sp = sp * (1, 2, 5)[w.lod]; W_, H_ = x1 - x0, z1 - z0
    for s in (-1, 1):
        C, S, R = [], [], []
        for c in np.arange(-H_, W_, sp * 1.414):
            a, b = max(0, c), min(W_, c + H_)
            if b - a < .03: continue
            C.append((x0 + (a + b) / 2 if s > 0 else x1 - (a + b) / 2, y + s * .006, z0 + (a + b) / 2 - c)); S.append(((b - a) * 1.414, .010, .024)); R.append(rotm('y', -45 * s))
        w.boxn(C, S, np.array(R), m=m, t=t, b=0)
    w.boxn([((x0 + x1) / 2, y, z) for z in (z0, z1)], (W_ + .06, .05, .06), m=m, t=t); w.boxn([(x, y, (z0 + z1) / 2) for x in (x0, x1)], (.06, .05, H_), m=m, t=t)
def waterhut(w, wd=1.55, d=.80, t=None):
    """ran nam: the little shelf house for drinking water on the terrace, with its own shingle roof, one side of slanting laths, clay jars with lids and coconut dippers"""
    k = w.th; h = .80; H_ = 1.72; t = w.t0 if t is None else np.asarray(t)
    with w.at(rz=90): un = shk(gableroof, w, d / 2 + .42, d / 2 + .42, H_ + .72, H_ + .02, H_ + .02, -wd / 2 - .30, wd / 2 + .30, 'tile', .02, purl=0, raf=.5, h=.11, seed=9, t=np.asarray(BRK), ck=dict(SHK, mossy=0), fas=False, fin_=False)

    for x in (-wd / 2, wd / 2):
        for y in (-d / 2, d / 2): w.box((x, y, (H_ + .12) / 2), (.095 * k, .095 * k, H_ + .12), t=t / w.t0)
        w.beam((x, -d / 2 - .28, H_ + .13), (x, d / 2 + .28, H_ + .13), .07 * k, .09, t=t / w.t0)
    w.boxn([(0, y, H_ + .06) for y in (-d / 2, d / 2)], (wd + .5, .07 * k, .09), t=t / w.t0); w.boxn([(0, -d / 2 + (i + .5) * d / 4, h) for i in range(4)], (wd + .10, d / 4 - .008, .034), t=t / w.t0); w.boxn([(0, y, h - .07) for y in (-d / 2, d / 2)], (wd, .045, .11), t=t / w.t0); w.boxn([(0, d / 2, z) for z in (.32, 1.06, 1.32)], (wd, .035, .10), t=t / w.t0); w.boxn([(0, -d / 2, .32)], (wd, .035, .10), t=t / w.t0)
    with w.at(-wd / 2 - .03, 0, 0, -90): dialat(w, -d / 2 + .05, d / 2 - .05, h + .04, H_ - .02, t=t / w.t0)
    for x, r, q in ((-.45, .17, .33), (0., .19, .36), (.45, .16, .30)): jar(w, x, .02, h + .018, r, q)
    dipper(w, -.45, 0, h + .37, 40); dipper(w, .42, 0, h + .34, 110); cup(w, .22, -.24, h + .018, (.8, .8, .8), 1.)
@asset('KalaeHouse', 'Lanna Houses', 'เรือนกาแล')
def kalaehouse(st):
    """Photographs: the old kalae house from Chiang Mai that now stands in the Siam Society garden (twin gables, terrace with water shelf, underside).
    1 two equal steep gables (about 47 deg) side by side, the gutter beam between them carried through to the front.
    2 each gable closed with framed panels of dark red-brown teak set back under a wide overhang; purlin ends show under the bargeboards.
    3 slim dark kalae, not big buffalo horns: about a fifth of the gable width, narrow, curled out at the tip.
    4 below both gables one long shingle pent roof covers the open verandah; it is greyer than the main roof.
    5 roof of hand-split shingles, dark brown, sprinkled with single pale mended ones.
    6 outer walls of upright boards between sill, middle rail and plate, low (about 1.6 m at the eave) and leaning outward.
    7 wide terrace of weathered grey boards before the house, rail of heavy posts with rounded heads and three plain laths.
    8 on the terrace the water shelf under its own small roof with a side of slanting laths.
    9 carved lintels (hamyon) over the bedroom doors; many thick posts, floor about 2 m above the ground, loom and firewood below.
    10 measured houses of this kind: two bedrooms of about 4 m width each under its own gable, separate kitchen at the back."""
    w = W(st, 41, t=st.pick((.80, .60, .51), LRD, LRD)); g = w.g; k = w.th; z1 = 2.05; zT = z1 - .14; p = st.pick(1.07, 1.02, 1.24); xv = -.12; zv = z1 + 2.36; xL, xR = -2.65, 2.30; yT, yF, yW, yB = -6.4, -3.35, -.75, 4.75; q0 = np.asarray(BRK) / w.t0; gw = dict(m='silverwood', t=WTH); gr = dict(m='silverwood', t=RLB)
    zL, zR = zv + (xv - .10 - xL) * p, zv + (xR - xv - .10) * p; oL, oR = 3.02, 3.02; y0, y1 = yF - .75, yB + .75
    with w.at(xL, 0, 0): uL = shk(gableroof, w, oL, xv - .10 - xL, zL, zL - oL * p, zv, y0, y1, 'tile', .06, .85, .42, .20, 11, t=BRK, bt=(.9, .9, .9), ck=SHK, fin_=False)
    with w.at(xR, 0, 0): uR = shk(gableroof, w, xR - xv - .10, oR, zR, zv, zR - oR * p, y0, y1, 'tile', .06, .85, .42, .20, 15, t=BRK, bt=(.9, .9, .9), ck=SHK, fin_=False)
    for x, z in ((xL, zL), (xR, zR)): kalae2(w, x, y0 - .055, z + .10, 1.0, -1, st.k == 'H' and x > 0); kalae2(w, x, y1 + .055, z + .10, 1.0, 1)
    gz = zv + st.pick(.02, .02, .10); w.box((xv, (y0 + y1) / 2 - .1, gz - .13), (.36, y1 - y0 + .7, .05), b=.01); w.boxn([(xv + s * .165, (y0 + y1) / 2 - .1, gz - .04) for s in (-1, 1)], (.035, y1 - y0 + .7, .22))
    top = lambda x, y=0: uL(x - xL) if x < xv else uR(x - xR); w.top, w.hx, w.hy, w.z1, w.yf = top, 4.8, 5.5, z1, yW
    bx = (-4.72, -.62); sx_ = (.38, 4.38); xs = A3(-4.55, -2.65, -.80, .56, 2.30, 4.22); ys = A3(yF + .10, yW + .08, 1.2, 3.0, yB - .10)
    for x in xs:                                                               # many thick posts, the outer ones up to the plate
        for y in ys: edge = x in (xs[0], xs[2], xs[3], xs[5]) or y in (ys[0], ys[-1]); post(w, x, y, 0, top(x) - .03 if edge else z1 - .2, .24 if y == ys[0] else .22, True)
        for y in (yT + .12, (yT + yF) / 2): post(w, x, y, 0, zT - .28, .21, True)
        w.beam((x, yF - .05, z1 - .40), (x, yB + .15, z1 - .40), .10 * k, .17 * k)
    deck(w, -4.8, 4.5, yF, yB, z1, .21, .030, 'x', .55, None, t=(.95, .95, .95)); deckb(w, -4.8, 4.5, yT, yF - .01, zT, .18, .034, 'y', .55, None, t=(.98, .95, .92))
    for y in ys: w.beam((-5.0, y, z1 - .24 * k), (4.7, y, z1 - .24 * k), .10 * k, .20 * k)
    for y in (yT + .12, (yT + yF) / 2): w.beam((-5.0, y, zT - .24 * k), (4.7, y, zT - .24 * k), .10 * k, .20 * k)
    w.box((-.15, yT - .02, zT - .10), (9.4, .05, .26), **gw); [w.box((x, (yT + yF) / 2, zT - .10), (.05, yF - yT, .26), **gw) for x in (-4.82, 4.52)]; w.box((-.15, yF - .02, z1 - .10), (9.36, .05, .24))
    for a, b in ((xs[0], xs[2]), (xs[3], xs[5])):                              # tie beams
        for y in ys: zt = min(top(a), top(b)) - .06; w.beam((a - .15, y, zt), (b + .15, y, zt), .12 * k, .19 * k)
    for x in (xs[0], xs[2], xs[3], xs[5]): w.beam((x, y0 + .2, top(x) - .03), (x, y1 - .2, top(x) - .03), .12 * k, .16 * k)
    zg = zv + .16; zp0, zp1, dp = zg - .02, z1 + 1.80, 1.62                                           # one pent roof before both gables
    with w.at(-.17, yF + .06, 0, -90):
        S = Slope(w, curved((0, zp0), (dp, zp1), .05), -4.86, 4.86, 29); covershk(w, S, **dict(SHK, t=(1.0, .96, .93), pale=.34, pc=(1.6, 1.55, 1.45), mossy=.3)); underroof(w, S, .5, bat=.185, purl=[S.L * .5], t=(.9, .9, .9)); fascia(w, S, .10); w.beam((dp - .22, -4.7, zp1 - .10), (dp - .22, 4.7, zp1 - .10), .08 * k, .11 * k)
    for x in xs: w.beam((x, yF + .02, zp1 - .62), (x, yF - dp + .28, zp1 - .14), .07 * k, .09 * k)
    for x0_, x1_ in ((xs[0], xs[2]), (xs[3], xs[5])):                          # panelled gables
        xm, hh = (x0_ + x1_) / 2, (x1_ - x0_) / 2; xc = xL if x0_ < xv else xR
        with w.at(xc, yF + .10, 0): pakon(w, 2.34, zg - .04, lambda u, xc=xc: top(xc + np.clip(u, -2.34, 2.34)) - .02, t=(1.12, 1.08, 1.02))
        with w.at(xc, yB, 0, 180): pakon(w, 2.30, zv - .30, lambda u, xc=xc: top(xc - np.clip(u, -2.30, 2.30)) - .02, t=(1.0, 1., 1.))
        for d in (.62, 1.25, 1.88):                                            # purlin ends below the bargeboards
            for s in (-1, 1): w.beam((xc + s * d, y0 - .03, top(xc + s * d) - .13), (xc + s * d, yF + .3, top(xc + s * d) - .13), .10 * k, .13 * k)
    lean = st.pick(7.5, 7.5, 10.); tl = math.tan(math.radians(lean)); wz = (.62, 1.22)
    for (x, sd, W2) in ((bx[0], 3, [(1.0, 1.7), (3.0, 3.7)]), (sx_[1], 1, [(1.0, 1.7), (3.0, 3.7)]), (bx[1], 1, [(1.8, 2.5)]), (sx_[0], 3, [])):      # side walls, the outer ones lean out
        o = sd == 3 and x < xv or sd == 1 and x > xv; zt = top(x) - z1; h = zt - (p * tl * zt * .92 if o else 0)
        with w.at(x, 0, z1, 90 if sd == 1 else -90, lean if o else 0):
            u0, u1 = (yW, yB) if sd == 1 else (-yB, -yW); ops = [((c, d) if sd == 1 else (-d, -c)) + wz for c, d in W2]; boards(w, u0, u1, .03, h - .02, ops, bw=.25, th=.026); girts(w, u0, u1, (.08, .52, 1.32, h - .10), ops, d=.10)
            for u in np.linspace(u0 + .05, u1 - .05, 6):
                if not any(e - .1 < u < f + .1 for e, f, *_ in ops): w.box((u, -.022, h / 2), (.085 * k, .06 * k, h))
            for e, f, *_ in ops: window(w, e, f, *wz, (135, 140), 'board', 3)
    for s, x in ((3, -4.72), (1, 4.40)):                                     # half walls of the verandah: panels below, slanting laths above
        with w.at(x, 0, z1, 90 if s == 1 else -90, lean if s else 0): a, b = (yF + .12, yW) if s == 1 else (-yW, -yF - .12); h = (top(x) - z1) * (1 - p * tl * .92); boards(w, a, b, .03, .72, bw=.24); girts(w, a, b, (.08, .72), d=.09); dialat(w, a + .05, b - .05, .80, h - .22, .13)
    for x0_, x1_, xc, D_ in ((bx[0], bx[1], xL, (-.2, .75)), (sx_[0], sx_[1], xR, (-.75, .15))):     # front walls of the bedrooms
        with w.at(xc, yW, z1): tp = lambda u: top(u + xc) - z1 - .02; a, b = x0_ - xc, x1_ - xc; o = [(D_[0], D_[1], .0, 1.72)]; boards(w, a, b, .03, tp, o, bw=.26, th=.028); girts(w, a, b, (.08, 2.36), o, d=.10); door(w, D_[0], D_[1], 0, 1.72, (95, 88), 'panel'); hamyon(w, sum(D_) / 2, -.05, 1.80, D_[1] - D_[0] + .46, .46); [w.box((u, -.02, 1.2), (.09 * k, .05, 2.35)) for u in (a + .5, b - .5)]
        with w.at(xc, yB, z1, 180): o = [(-.4, .4, .7, 1.4)]; boards(w, -(x1_ - xc), xc - x0_, .03, zv - z1 - .28, o, bw=.25, th=.028); window(w, -.4, .4, .7, 1.4, (120, 130), 'board', 3); girts(w, -(x1_ - xc) + .05, xc - x0_ - .05, (.08, .56, 1.52, 2.0), o)
    terrail(w, (-4.68, yT + .08, zT), (1.95, yT + .08, zT), **gr); terrail(w, (3.45, yT + .08, zT), (4.40, yT + .08, zT), **gr); terrail(w, (-4.68, yT + .08, zT), (-4.68, yF - .1, zT), ends=(False, True), **gr); terrail(w, (4.40, yT + .08, zT), (4.40, yF - .1, zT), ends=(False, True), **gr)
    with w.at(2.70, yT - 2.05, 0): stair(w, 1.30, .03, zT, 2.05, (True, True), 'bars', **gw); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.5, .75, .20)).mv(0, -.40, .07))
    with w.at(-3.35, yT + .85, zT): waterhut(w)
    with w.at(-2.75, -2.05, z1): w.box((0, 0, .20), (2.0, 1.25, .05)); w.boxn([(a_ * .9, b_ * .52, .09) for a_ in (-1, 1) for b_ in (-1, 1)], (.09, .09, .18)); w.box((0, 0, .235), (1.85, 1.1, .02), m='weave', t=(1, .9, .8)); tricush(w, -.62, .25, .245, 80); cushion(w, .35, .25, .245, .42, cush(w, 0))
    w.box((1.7, -2.0, z1 + .004), (2.1, 1.7, .008), m='weave', t=(1.1, 1.1, 1.0), b=0); khantoke(w, 1.7, -2.0, z1); [cushion(w, 1.7 + a_, -2.0 + b_, z1, .42, cush(w, i), i * 20, .08) for i, (a_, b_) in enumerate(((-.68, .05), (.70, -.1), (.05, .66)))]
    if w.lod < 2:                                                              # garlic and shallots hung under the pent roof
        for x in np.linspace(-1.9, .4, 9): z = zp1 - .06; w.add(strands([[(x, yF - .9, z + .22), (x + .01, yF - .9, z - .10)]], .004, 'straw', 4)); m_ = 9; w.add(arr(lathe([(.001, 0), (.022, .008), (.028, .024), (.016, .042), (.004, .062)], 8, 'clayjar'), rots('x', 160 + 40 * g.random(m_)), np.c_[x + g.normal(size=m_) * .022, yF - .9 + g.normal(size=m_) * .022, z - .10 - .035 * g.random(m_) * 4], None, np.array((1.5, 1.25, 1.1)) * (.8 + .4 * g.random((m_, 1)))))
    lc = LAMP(w); lantern(w, xL, yF - .55, zp1 + .16, .14, w.k != 'H', lc, .35); lantern(w, xR, yF - .55, zp1 + .16, .14, True, lc, .35); bulb(w, xL, yF + 1.4, zv - .1, .6, lit=w.k != 'H'); bulb(w, xR, yF + 1.4, zv - .1, .5, lit=w.k != 'H')
    with w.at(-3.2, .4, 0): loom(w)                                          # life under the house
    with w.at(2.9, 2.9, 0): firewood(w, 1.9, 1.0, .45, .06)
    with w.at(-.1, 1.6, 0): w.box((0, 0, .42), (2.0, 1.3, .05)); w.boxn([(a_ * .85, b_ * .5, .2) for a_ in (-1, 1) for b_ in (-1, 1)], (.09, .09, .40)); basket(w, .5, .2, .445, .22, .20); basket(w, -.5, -.1, .445, .26, .16, ('straw', (1.2, 1.1, .8)))
    basket(w, 2.9, -.2, 0, .27, .36); basket(w, 3.3, .3, 0, .22, .28); jar(w, 1.55, -8.1, 0, .30, .55); dipper(w, 1.55, -8.1, .62, 20)
    if w.k != 'H': bulb(w, -1.0, -.2, z1 - .42, .35, lit=True)
    with w.at(3.9, yF + .35, z1): broom(w, (.35, -.2, 1.2), (.2, -.42, .02))
    sandals(w, 2.4, yT - 2.7, .0, 10, 3, .3); pots(w, (.2, yT + .34), (1.8, yT + .34), 4, zT, (.32, .55)); ferns(w, [(x + g.normal() * .15, yT - .30 + g.normal() * .12, 0) for x in np.linspace(-4.7, 1.4, 11)], .42, ('fern', 'bush', 'taro')); ferns(w, [(4.9, y, 0) for y in (-5.8, -4.6, -1.0, 1.8)], .45, ('bush', 'fern'))
    w.hx, w.hy = 4.9, 5.2; growhouse(w, 40); growth(w, np.c_[xv + g.normal(size=14) * .15, y0 + (y1 - y0) * g.random(14), np.full(14, zv - .1)], (.4, 1.8)); debris(w, 4.8, yT - .8, 14, 1.4); return retone(w, fin(w, lean=(-.018, .012), sag=.30, H=8.5, col=(5.0, yF - .4, 5.2, 1.7)))
@asset('TaiLueHouse', 'Lanna Houses', 'เรือนไทลื้อ')
def tailuehouse(st):
    """Photographs: the Tai Lue house of Mae Saeng Da at Chiang Kham (front with two gables, slatted wall, eave from below, stair).
    1 one large gable roof with a hipped skirt that runs round all four sides just below the gable triangle; no kalae, plain grey bargeboards.
    2 covering of split shingles, sun-bleached grey-brown, single pale ones, ragged thin edge at the eave.
    3 gable triangle closed with dark level boards.
    4 walls of wide level boards, very dark brown with grey worn edges; low under the eave, few small windows with one-board shutters.
    5 the verandah behind the front gable is open above a breast-high wall of the same level boards.
    6 stout round posts, about two metres of free height below the floor, set directly on low stones.
    7 the stair goes up at the right-hand side under the skirt, plain treads, thin hand rail.
    8 slatted partition beside the stair, light falls through the gaps.
    9 below: loom, long table and benches, baskets, bicycle rack; jars at the foot of the stair; cordyline and palm-like shrubs in front."""
    w = W(st, 42, t=st.pick((.80, .66, .60), (.86, .72, .62), (.86, .72, .62))); g = w.g; k = w.th; z1 = 2.0; ex, ey = 4.75, 5.55; ze = z1 + 1.22; xb = 3.15; zb = ze + (ex - xb) * .70; zr = zb + xb * st.pick(.98, .93, 1.15); ry = ey - 1.55; rt = A3(.80, .76, .72)
    un = shk(hipgable, w, ex, ey, zr, zb, ze, xb, ry, ry + .48, 'tile', .04, 23, t=rt, bt=(1.15, 1.2, 1.25), ck=dict(SHK, pale=.30, pc=(1.5, 1.45, 1.34), mossy=.22)); top = lambda x, y: un(x, y) - .03; hx, hy = 3.75, 4.55; w.top, w.hx, w.hy, w.z1, w.yf = top, 3.8, 4.6, z1, -2.0
    xs = np.linspace(-hx + .1, hx - .1, 5); ys = np.linspace(-hy + .1, hy - .1, 5); ya, xa, xc = -2.95, 1.35, 2.75
    for i, x in enumerate(xs):
        for j, y in enumerate(ys): inner = i in (1, 3) and j in (1, 2, 3); post(w, x, y, 0, min(top(x, y), z1 + 3.0) if (inner or i in (0, 4) or j in (0, 4)) else z1 - .2, .25 if inner else .23, True, t=(1.05, 1.0, .96))
        w.beam((x, -hy, z1 - .42), (x, hy, z1 - .42), .10 * k, .17 * k)
    for y in ys: w.beam((-hx - .2, y, z1 - .24 * k), (hx + .2, y, z1 - .24 * k), .10 * k, .20 * k)
    deck(w, -hx, hx, ya, hy, z1, .22, .030, 'x', .55, None); deck(w, -hx, xa - .02, -hy, ya - .01, z1, .22, .030, 'x', .55, None); deck(w, xc + .02, hx, -hy, ya - .01, z1, .22, .030, 'x', .55, None)
    for i in (1, 3): zt = min(z1 + 2.95, top(xs[i], 0) - .1); w.beam((xs[i], ys[1] - .3, zt), (xs[i], ys[3] + .3, zt), .12 * k, .20 * k)
    for j in (1, 2, 3): zt = min(z1 + 2.80, top(xs[1], ys[j]) - .1); w.beam((xs[1] - .3, ys[j], zt), (xs[3] + .3, ys[j], zt), .12 * k, .20 * k); w.beam((0, ys[j], zt), (0, ys[j], top(0, ys[j]) - .2), .12 * k, .12 * k, up=(0, 1, 0))
    for x in (-hx + .1, hx - .1): w.beam((x, -hy - .5, top(x, 0) - .05), (x, hy + .5, top(x, 0) - .05), .10 * k, .15 * k)
    for y in (-hy + .1, hy - .1): w.beam((-hx - .5, y, top(0, y) - .05), (hx + .5, y, top(0, y) - .05), .10 * k, .15 * k)
    with w.at((xa + xc) / 2, ya - 2.45, 0): stair(w, xc - xa - .12, .03, z1, 2.42, (True, True), 'mid', t=(1.15, 1.12, 1.1)); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.6, .75, .18)).mv(0, -.42, .06))
    bd = dict(ex=.215, th=.022)                                                 # wide level boards
    for s in (1, 3):
        with w.side(s, hx, hy, z1):
            W_ = top(hx, 0) - z1; a, b = (ya + .02, hy) if s == 1 else (-hy, -(-hy)); o = [(c, c + .62, .72, 1.34) for c in ((-.7, 2.3) if s == 1 else (-3.0, .4, 3.0))]; lap(w, a, b, .02, W_ - .02, o, **bd); [window(w, *q, (158, 20) if s == 1 else (150, 155), 'board', 3) for q in o]
            for x in np.arange(a + .06, b, 1.45): w.box((x, -.035, W_ / 2), (.10 * k, .05, W_)) if not any(q[0] - .1 < x < q[1] + .1 for q in o) else None
            w.box(((a + b) / 2, -.03, -.09), (b - a, .06, .22)); w.box(((a + b) / 2, -.045, .03), (b - a, .07, .07))
    with w.side(2, hx, hy, z1): W_ = top(0, hy) - z1; o = [(-.45, .45, .70, 1.40)]; lap(w, -hx, hx, .02, W_ - .02, o, **bd); window(w, *o[0], (150, 160), 'board', 3); [w.box((x, -.035, W_ / 2), (.10 * k, .05, W_)) for x in (-hx + .06, -1.9, 1.9, hx - .06)]; w.box((0, -.03, -.09), (2 * hx, .06, .22))
    with w.side(0, hx, hy, z1):                                                # breast-high front wall of the open verandah
        lap(w, -hx, xa - .04, .02, 1.02, **bd); lap(w, xc + .04, hx, .02, 1.02, **bd); w.box(((-hx + xa) / 2, -.02, 1.06), (hx + xa, .14, .055), t=(1.25, 1.3, 1.35)); w.box(((xc + hx) / 2, -.02, 1.06), (hx - xc, .14, .055), t=(1.25, 1.3, 1.35)); w.box(((-hx + xa) / 2, -.03, -.09), (hx + xa, .06, .22)); w.box(((hx + xc) / 2, -.03, -.09), (hx - xc, .06, .22)); [w.box((x, -.035, .52), (.10 * k, .05, 1.04)) for x in (-hx + .06, -1.9, -.1, xa - .09, xc + .09, hx - .06)]
    for x in (xa - .05, xc + .05): w.boxn([(x, y, z1 + 1.02) for y in np.arange(-hy + .12, ya, .13 * (1, 2, 5)[w.lod])], (.022, .075, 2.0 if x > 2 else 1.95), t=(1.1, 1.08, 1.05)); w.boxn([(x, (-hy + ya) / 2, z1 + z) for z in (.06, 1.02, 1.98)], (.05, ya + hy, .07))       # slatted partition of the stair well
    with w.at(0, -1.05, z1): tp = lambda x: min(top(x, -1.05), z1 + 2.9) - z1 - .02; o = [(a, b, 0, 1.80) for a, b in ((-2.0, -1.0), (1.0, 2.0))]; boards(w, -hx + .05, hx - .05, .03, tp, o, bw=.24); [door(w, a, b, 0, 1.80, (92, 92), 'board') for a, b, *_ in o]; girts(w, -hx + .1, hx - .1, (.07, 2.0), o)
    with w.at(-1.6, -2.7, z1): w.box((0, 0, .007), (2.4, 1.7, .018), m='weave', t=(.95, .82, .7), b=0); khantoke(w, 0, 0, .008); [cushion(w, a, b, .008, .42, cush(w, i), i * 25, .08) for i, (a, b) in enumerate(((-.75, 0), (.75, .1), (0, .62)))]; tricush(w, 1.05, .75, .008, 20)
    with w.at(3.25, -2.2, z1, 90): jarshelf(w, False)
    lantern(w, -1.0, -3.7, top(-1.0, -3.7) - .05, .13, w.k != 'H', LAMP(w)); lantern(w, 2.05, -4.9, top(2.05, -4.9) - .05, .13, True, LAMP(w))
    if w.k != 'H': bulb(w, -.4, -2.3, z1 + 2.1, .35, lit=True)
    if w.lod < 2:                                                              # woven cloth in the Tai Lue flowing-water pattern on a rail of the verandah
        for x, c in ((-3.0, (.60, .10, .12)), (-2.25, (.10, .12, .30))): P = A3(*[(x + a * .27, y, z) for a in (-1, 1) for y, z in ((-hy - .075, z1 + .42), (-hy - .080, z1 + 1.06), (-hy - .02, z1 + 1.098), (-hy + .06, z1 + 1.06), (-hy + .07, z1 + .62))]).reshape(2, 5, 3); p = grid(P, 'cloth'); p = p if normals(p)[0][1] < 0 else p.flip(); w.add(p.tint(c), p.mv(0, .004, 0).flip().tint(c)); [w.box((x, -hy - .082, z1 + z), (.54, .003, h_), m='cloth', t=np.array(c2), b=0) for z, h_, c2 in ((.50, .035, (.95, .85, .5)), (.58, .02, (.2, .5, .4)), (.66, .05, (.95, .9, .8)), (.75, .02, (.9, .5, .15)))]
    with w.at(-1.9, 1.4, 0, 90): loom(w)
    with w.at(2.2, 2.6, 0): firewood(w, 1.8, 1.05, .45, .06)
    with w.at(-1.4, -2.6, 0): table(w, 1.9, .75, .72); [w.add(None) for _ in ()]
    for y in (-3.25, -1.95):
        with w.at(-1.4, y, 0): bench(w, 1.8)
    basket(w, .4, .6, 0, .28, .38); basket(w, .9, 1.0, 0, .22, .28, ('straw', (1.2, 1.1, .8))); basket(w, .1, 1.2, 0, .30, .14); jar(w, 3.25, -5.15, 0, .28, .52); dipper(w, 3.25, -5.15, .58, 30); sandals(w, 1.75, -6.0, 0, 0, 3, .32)
    with w.at(-.9, -6.1, 0): bench(w, 1.7, back=True)
    ferns(w, [(x + g.normal() * .15, -5.35 + g.normal() * .15, 0) for x in np.linspace(-4.5, .6, 9)], .62, ('blade', 'blade', 'fern', 'taro')); ferns(w, [(4.3 + g.normal() * .1, y, 0) for y in (-4.4, -3.3, .4, 1.6)], .45, ('bush', 'fern')); ferns(w, [(-4.3, y, 0) for y in (-3.0, .5, 2.6)], .45, ('bush', 'fern', 'blade'))
    if st.k == 'H': m = 46; a = g.random(m); e = g.integers(0, 4, m); C = np.array([((q * 2 - 1) * ex, -ey, ze) if i == 0 else (ex, (q * 2 - 1) * ey, ze) if i == 1 else ((q * 2 - 1) * ex, ey, ze) if i == 2 else (-ex, (q * 2 - 1) * ey, ze) for q, i in zip(a, e)]); growth(w, C - [0, 0, .1], (.3, 1.7)); moss(w, np.c_[C[:, :2] * 1.0, 0 * a], .3); debris(w, -3.6, -5.6, 12, 1.4)
    return retone(w, finw(w, [(z1 + .4, ze + .7, .22)], (.30, .22, .10, .14), k=.75, lean=(.012, -.014), sag=.34, H=7.5, col=(-4.8, -5.0, 5.0, 1.35)))
def fatpost(w, x, y, z1, r=.25, lean=(0, 0), t=(1, 1, 1), z0=0.):
    """very thick old post, hewn round, worn thin at the foot, leaning inward"""
    n = (18, 10, 8)[w.lod]; h = z1 - z0; q = loft([(r * .97, 0), (r * 1.0, .10), (r * .93, .26), (r * .95, h * .5), (r * .84, h)], 'circle', n=n, m=w.m, r=0).uvswap(); v0 = x * 3.1 + y * 1.7; q = q.map(lambda v: v * [1, 1, 1] + np.c_[v[:, 2] * lean[0], v[:, 2] * lean[1], 0 * v[:, 2]] + (v * [1, 1, 0]) * (.10 * vnoise(np.c_[np.arctan2(v[:, 1], v[:, 0]) * 1.2, v[:, 2] * .8, 0 * v[:, 2] + v0], 1., 7, 3))[:, None]); w.add(q.mv(x, y, z0).tint(w.tn(1, .16, t)[0]))
def cartwheel(w, x, y, z, r=.62, rz=0, tilt=8, t=(1.25, 1.2, 1.12)):
    """old ox-cart wheel leaning against a post"""
    n = (40, 20, 10)[w.lod]
    with w.at(x, y, z, rz, tilt): a = np.linspace(0, 2 * np.pi, n + 1); [w.add(tube(np.c_[np.cos(a) * q, 0 * a + .0, np.sin(a) * q + r], s, 6 if not w.lod else 4, 'oldwood').sc(1, 1.0, 1).tint(np.asarray(t) * w.t0)) for q, s in ((r - .035, .036), (r - .11, .018))]; m = 14 if w.lod < 2 else 6; b = np.arange(m) / m * 2 * np.pi; w.boxn(np.c_[np.cos(b) * r * .54, 0 * b, np.sin(b) * r * .54 + r], (.030, .036, r * .80), rots('y', 90 - np.degrees(b)), t=t); w.add(lathe([(.001, -.14), (.055, -.14), (.085, -.07), (.10, 0), (.085, .07), (.055, .14), (.001, .14)], 14 if not w.lod else 8, 'oldwood').rot('x', 90).mv(0, 0, r).tint(np.asarray(t) * w.t0))
@asset('RiceBarn', 'Lanna Houses', 'หลองข้าว')
def ricebarn(st):
    """Photographs: the Lanna rice barn beside the Kamthieng house (long side from the garden), the same barn from the gable.
    1 the long side is the front: a steep dark shingle roof as high as everything below it, slightly hollow line, sprinkled with pale single shingles.
    2 eight huge round posts in two rows, about half a metre thick at the foot, leaning inward, free height nearly two metres.
    3 gallery all round with a rail of turned balusters, red-brown, one opening on the long side with taller newels.
    4 slim posts stand on the gallery and carry the eave.
    5 store in the middle: closed walls of wide boards behind an outer frame, one low door with loose cross boards.
    6 gables of framed panels, short dark kalae.
    7 brick paving between the posts; an old cart wheel leans at one of them; clay pots with bushes.
    8 rice pounder, winnowing baskets and a plough stand below; a loose ladder is used to get up."""
    w = W(st, 43, t=st.pick((.74, .59, .52), (.98, .72, .58), (.98, .72, .58))); g = w.g; k = w.th; z1 = 2.0; hx, hy = 1.55, 3.35; gal = .85; xo = hx + gal + .75; ze = z1 + 1.32; pz = st.pick(1.06, 1.0, 1.25); zr = ze + xo * pz; y0, y1 = -hy - gal - .55, hy + gal + .55; dk = dict(t=(.62, .66, .70)); red = dict(t=(1.12, 1.02, .95))
    with w.at(rz=90):                                                          # here the ridge runs along y; the side at -x becomes the front
        un = shk(gableroof, w, xo, xo, zr, ze, ze, y0, y1, 'tile', .22, .85, .42, .22, 31, t=(.47, .45, .43), ck=dict(SHK, pale=.10, pc=(1.5, 1.42, 1.28), mossy=.30), fin_=False); top = lambda x, y=0: un(x); [kalae2(w, 0, y, zr + .10, .74, f) for y, f in ((y0 - .055, -1), (y1 + .055, 1))]; ys = np.linspace(-hy, hy, 4)
        for x in (-hx, hx):
            for y in ys: fatpost(w, x * 1.10, y, z1 - .30, .27, (-.075 * np.sign(x), 0)); w.box((x * .97, y, (z1 + top(hx)) / 2), (.20 * k, .20 * k, top(hx) - z1 - .05), **dk)
            w.beam((x, y0 + .25, top(hx) - .08), (x, y1 - .25, top(hx) - .08), .15 * k, .21 * k); w.beam((x * .97, -hy - .5, z1 - .46), (x * .97, hy + .5, z1 - .46), .20 * k, .26 * k)
        for y in ys: w.beam((-hx - gal, y, z1 - .24), (hx + gal, y, z1 - .24), .15 * k, .22 * k); zt = top(hx) - .05; w.beam((-hx - .25, y, zt), (hx + .25, y, zt), .13 * k, .20 * k); w.box((0, y, (zt + top(0)) / 2 - .1), (.13 * k, .13 * k, top(0) - zt - .2))
        deck(w, -hx - gal + .04, hx + gal - .04, -hy - gal, hy + gal, z1, .22, .036, 'y', .6, None, jh=.12); lean = 5.; h = top(hx) - z1 - .16; X_, Y_ = hx + gal, hy + gal
        for s, L in ((1, Y_), (3, Y_)):
            with w.side(s, X_, Y_, z1): w.box((0, -.01, -.10), (2 * L, .05, .22), **red)
        for s in (0, 2):
            with w.side(s, X_, Y_, z1): w.box((0, -.01, -.10), (2 * X_, .05, .22), **red)
        for s in (1, 3):                                                       # the closed store
            with w.side(s, hx - .16, hy, z1, lean):
                o = [(-.45, .45, .12, 1.28)] if s == 3 else []; boards(w, -hy + .1, hy - .1, .02, h - .02, o, bw=.30, th=.034, **dk); girts(w, -hy + .08, hy - .08, (.08, h * .5, h - .12), o, y=-.03, d=.12, th=.06); [w.box((x, -.055, h / 2), (.10 * k, .05 * k, h)) for x in np.linspace(-hy + .15, hy - .15, 7) if abs(x) > .5 or s == 1]
                if o: frame_(w, *o[0], .12, .09, t=(1.1, 1, 1)); w.boxn([(0, .05, .12 + .165 * i + .08) for i in range(7 if w.k == 'N' else 4)], (.96, .035, .158), t=(1.15, 1.15, 1.1)); w.box((0, .5, .7), (1.2, .02, 1.3), t=(.12, .11, .10), b=0) if w.k != 'S' else None
        for f, y in ((0, -hy + .1), (180, hy - .1)):
            with w.at(0, y, z1, f): a = hx - .14; boards(w, -a, a, .02, h, bw=.28, th=.034, **dk); girts(w, -a, a, (.08, h * .5, h - .05), y=-.03, d=.12, th=.06)
        for f, y in ((0, -Y_ + .10), (180, Y_ - .10)):
            with w.at(0, y, 0, f): pakon(w, hx + .55, top(hx + .55) - .02, lambda u: top(np.clip(u, -hx - .55, hx + .55)) - .02, t=(1.05, 1.02, 1.0)); w.box((0, 0, top(hx + .55) - .06), (2 * (hx + gal), .08, .16))
        zp = top(X_ - .08) - .04                                               # slim gallery posts and turned rail
        for x in (-X_ + .08, X_ - .08):
            for y in np.linspace(-Y_ + .08, Y_ - .08, 6): w.box((x, y, (z1 + zp) / 2), (.085 * k, .085 * k, zp - z1), **red)
            w.beam((x, y0 + .2, zp), (x, y1 - .2, zp), .09 * k, .13 * k)
        rl = dict(h=.62, kind='turned', post=1.75, **red); Yg = Y_ - .08; Xg = X_ - .08
        rail(w, (Xg, -Yg, z1), (Xg, Yg, z1), **rl); rail(w, (-Xg, -Yg, z1), (-Xg, -.52, z1), **rl); rail(w, (-Xg, .52, z1), (-Xg, Yg, z1), **rl); rail(w, (-Xg, -Yg, z1), (Xg, -Yg, z1), **rl); rail(w, (-Xg, Yg, z1), (Xg, Yg, z1), **rl)
        for y in (-.52, .52): w.box((-Xg, y, z1 + .42), (.12 * k, .12 * k, .84), **red); w.add(lathe([(.05, 0), (.065, .03), (.035, .06), (.055, .11), (.001, .17)], 12 if not w.lod else 7, 'oldwood').mv(-Xg, y, z1 + .84).tint(np.array(red['t']) * w.t0))
        for i, (x, y, r) in enumerate(((.3, -1.6, .34), (-.3, -1.9, .26), (.6, -.8, .30), (.5, 1.4, .32))): basket(w, x, y, .06, r, r * 1.1, ('straw', (1.35, 1.2, .75)) if i != 2 else None, flare=1.4)
        cartwheel(w, -hx - .02, -1.75, .06, .64, 82, -9)
    w.box((0, 0, .03), (2 * hy + 1.9, 2 * hx + 1.5, .06), m='brick', t=(.80, .72, .66), b=.01)                              # paved floor below
    if w.lod < 2: n = 9; [w.box((0, s * (hx + .75 + .055), .035), (2 * hy + 1.9, .11, .08), m='brick', t=(.72, .64, .58), b=.01) for s in (-1, 1)]
    with w.at(0, -hx - gal - .95, 0): a = math.degrees(math.atan2(.92, z1 + .35)); [w.beam((s * .24, 0, 0), (s * .24, .92, z1 + .35), .055 * k, .075 * k, t=(1.35, 1.5, 1.6)) for s in (-1, 1)]; w.boxn([(0, .92 * i / 8 * (z1 / (z1 + .35)), i * z1 / 8) for i in range(1, 8)], (.52, .05 * k, .05 * k), rotm('x', -a), t=(1.35, 1.5, 1.6))      # ladder
    w.add(lathe([(.23, 0), (.26, .05), (.22, .16), (.20, .26), (.28, .46), (.30, .55), (.26, .55), (.20, .42), (.001, .36)], (20, 12, 8)[w.lod], 'oldwood', cap=False).tint(w.t0).mv(.9, -.35, .06)); w.add(pole((.85, -.35, .48), (1.2, -.60, 1.40), .035 * k, 9, 0, w.lod, 'oldwood').tint((1.3, 1.2, 1.05)))
    with w.at(-1.6, .3, .06): w.beam((-1.2, 0, .55), (.5, 0, .28), .07, .09); w.beam((.5, 0, .28), (.75, 0, 1.0), .05, .07); w.beam((.42, 0, .30), (.95, 0, .05), .08, .10); w.box((1.02, 0, .08), (.28, .12, .04), rotm('y', 25), m='steel', t=1)
    lantern(w, 1.4, -hx - gal + .15, zp - .06, .12, True, LAMP(w)); pot(w, -2.35, -2.25, 0, 1.0, 'bush'); pot(w, 2.35, -2.25, 0, 1.0, 'bush'); ferns(w, [(x + g.normal() * .2, -2.75 + g.normal() * .2, 0) for x in (-4.2, -3.6, -3.0, 3.2, 3.8, 4.4)], .5, ('taro', 'bush', 'fern')); ferns(w, [(x, 2.8, 0) for x in (-3.4, -1., 1.6, 3.6)], .45, ('bush', 'fern'))
    w.hx, w.hy = hy + .6, hx + .6
    if st.k == 'H': m = 34; a = g.random(m); growth(w, np.c_[(a - .5) * 2 * (Y_ + .4), np.where(g.random(m) < .6, -1, 1) * xo, np.full(m, ze - .05)], (.3, 1.5)); growth(w, np.c_[(g.random(20) - .5) * 2 * Y_, np.full(20, -X_ + .05), np.full(20, z1)], (.3, 1.4)); debris(w, -3.4, -3.0, 9, 1.1)
    return retone(w, finw(w, [(z1 + .35, zp + .25, .30)], (.10, .08, .05, .05), k=.5, lean=(.02, -.012), sag=.24, H=6.5, col=(4.4, -2.9, 4.8, 1.25)))
def plwall(w, x0, x1, z0, z1, ops=(), th=.16, m='plaster', t=(1, 1, 1)):
    """rendered wall, outer face at y = 0. ops: (xa, xb, za, zb, arch) with arch = True for a round head that springs below zb"""
    t = np.asarray(t, float); E = np.unique(np.r_[x0, x1, [q for o in ops for q in o[:2]]])
    for a, b in zip(E[:-1], E[1:]):
        o = [q for q in ops if q[0] <= (a + b) / 2 <= q[1]]
        for za, zb in (((z0, z1),) if not o else ((z0, o[0][2]), (o[0][3], z1))):
            if zb - za > .02: w.box(((a + b) / 2, th / 2, (za + zb) / 2), (b - a, th, zb - za), m=m, t=t, b=0, j=0)
    for o in ops:
        if len(o) > 4 and o[4]:
            c, r = (o[0] + o[1]) / 2, (o[1] - o[0]) / 2; an = np.linspace(0, np.pi, (17, 9, 5)[w.lod]); arc = np.c_[c + np.cos(an) * r, o[3] - r + np.sin(an) * r]
            for s in (0, 1): h = arc[:len(arc) // 2 + 1] if s == 0 else arc[len(arc) // 2:]; q = np.r_[h, [[c, o[3] + .004], [o[1], o[3] + .004]]] if s == 0 else np.r_[h, [[o[0], o[3] + .004], [c, o[3] + .004]]]; w.add(prism(q, th, 0, m).mv(0, th / 2, 0).tint(t))
def archdoor(w, xa, xb, za, zb, t, open_=0, ta=None, trim=(1, 1, 1), kind='louver', y=.06):
    """round-headed opening: moulded architrave, two louvred leaves and a fan of slats in the arch"""
    c, r = (xa + xb) / 2, (xb - xa) / 2; zs = zb - r; an = np.linspace(0, np.pi, (19, 9, 5)[w.lod]); P = np.r_[[[xb + .045, za]], np.c_[c + np.cos(an) * (r + .045), zs + np.sin(an) * (r + .045)], [[xa - .045, za]]]; tt = np.asarray(t, float) / w.t0; blade(w, P, .055, .055, .09, 'plaster', y=-.005, t=np.asarray(trim, float) / w.t0)
    P = np.r_[[[xb - .03, za]], np.c_[c + np.cos(an) * (r - .03), zs + np.sin(an) * (r - .03)], [[xa + .03, za]]]; blade(w, P, .032, .032, .07, 'paint', y=y, t=tt); w.box((c, y, zs), (2 * r - .04, .07, .06), m='paint', t=tt); lw = r - .055
    for i in (0, 1):
        a = open_ * (1 if i else .82) * (w.g.random() * .8 + .3 if w.k == 'H' else 1)
        with w.at(xa + .055 if i == 0 else xb - .055, y, za + .03, -a if i == 0 else 180 + a): leafd(w, lw - .003, zs - za - .06, kind, 1 if i == 0 else -1, tt, 'paint')
    if w.lod < 2:                                                             # fan light
        b = np.linspace(0, np.pi, 9)[1:-1]; w.boxn(np.c_[c + np.cos(b) * r * .55, 0 * b + y, zs + np.sin(b) * r * .55], (r * .80, .028, .030), rots('y', -np.degrees(b)), m='paint', t=tt); an = np.linspace(0, np.pi, 11); blade(w, np.c_[c + np.cos(an) * r * .30, zs + np.sin(an) * r * .30], .022, .022, .035, 'paint', y=y, t=tt)
    q = np.linspace(0, np.pi, 11); w.add(orientto(ngon(np.c_[np.r_[c + np.cos(q) * r, xa, xb], np.full(13, y + .06), np.r_[zs + np.sin(q) * r, za, za]], 'paint'), (0, -1, 0)).tint((.05, .045, .04)))
def spike(w, x, y, z, h=.75, t=(.8, .74, .66)): w.add(lathe([(.055, 0), (.055, .10), (.030, .14), (.062, .22), (.030, .30), (.018, .40), (.034, .46), (.012, .54), (.001, 1.)], (10, 7, 5)[w.lod], 'oldwood').sc(1, 1, h).mv(x, y, z).tint(t))
def rollawn(w, x0, x1, zh, zl, out, cols, m='plastic', y=0., drop=.22, n=None):
    """sun-bleached plastic awning over a shop front, on thin steel arms, its front edge hanging down with a printed band"""
    L = x1 - x0; g = w.g; k = max(2, round(L / .55)) if not w.lod else 2; X = np.linspace(x0, x1, k * 2 + 1); q = np.linspace(0, 1, 6 if not w.lod else 2); sag = .05 * np.abs(np.sin(np.arange(len(X)) * np.pi / 2))
    P = np.stack([np.stack([X, np.full(len(X), y - out * v), zh + (zl - zh) * v - sag * math.sin(v * math.pi) - .012 * g.random(len(X))], 1) for v in q] + [np.stack([X, np.full(len(X), y - out - .015 - .02 * g.random(len(X))), zl - drop + .015 * g.random(len(X))], 1)], 1); u = grid(P, m); u = u if normals(u)[:, 2].sum() > 0 else u.flip(); w.add(u.tint(cols[0]), u.mv(0, 0, -.006).flip().tint(np.asarray(cols[0]) * .55)); w.box(((x0 + x1) / 2, y - out - .040, zl - drop * .52), (L - .06, .004, drop * .55), m=m, t=np.asarray(cols[1]), b=0)
    for x in np.linspace(x0 + .1, x1 - .1, max(2, round(L / 1.8) + 1)): w.add(tube([(x, y, zh - .02), (x, y - out, zl)], .014, 6, 'steel').tint((.6, .6, .6)), tube([(x, y, zh - .75), (x, y - out * .85, zl + .02)], .011, 6, 'steel').tint((.6, .6, .6)))
@asset('TeakHouse_City', 'Lanna Houses', 'บ้านไม้สักสองชั้นในเมืองเก่า')
def teakhousecity(st):
    """Photograph: the old teak and brick house at a street corner in Chiang Mai, about 1900 to 1920, of the teak trade years (street front, slightly from the left); measured by its doors.
    1 two storeys; ground floor lost behind plastic awnings and shop signs, upper floor of ochre plaster with round-headed openings.
    2 right-hand bay: a big steep gable to the street, its triangle filled with brown fretwork, with a scalloped shingle skirt below.
    3 under the gable hangs a high wooden lattice screen that ends in three cusped arches before the balcony.
    4 left-hand part: pent roof over the balcony, above it an ochre parapet with a row of pale blue turned balusters.
    5 behind the parapet a plank wall with a second, smaller gable; at the left end a third gable looks to the side street.
    6 dark small tiles, grey weathered bargeboards, thin turned spikes on every gable.
    7 balcony along the whole front: grey unpainted posts, plank band and slender balusters.
    8 closed louvred doors in red-brown, a fan of slats in each round head; rain marks below the parapet.
    9 awnings in blue and bleached colours, bundles of cables, electric meters, a plastic stool or two: the house is in daily use."""
    w = W(st, 44, t=(.95, .86, .78)); g = w.g; k = w.th; hx, hy, yw, yb = 4.6, 4.0, -2.55, -3.85; z1, z2 = 3.45, 6.25; OCH = A3(*st.pick((1.02, .80, .50), (.50, .46, .36), (1.0, .8, .5))); PL = A3(*st.pick((.92, .88, .78), (.50, .48, .42), (1, 1, 1))); LV = A3(*st.pick((.36, .155, .085), (.17, .11, .08), (.4, .2, .1))); BL = A3(*st.pick((.50, .60, .74), (.36, .42, .46), (.5, .6, .8))); GW = A3(1.20, 1.28, 1.36); dt = dict(size=(.20, .20, .013), shape='dia', mossy=.35); rt = A3(.52, .46, .42); xg, wg = 2.05, 2.62; w.hx, w.hy, w.z1, w.yf = hx, hy, z1, yw
    bt = dict(bt=GW * .9)
    # ---- roofs: long ridge along x, big gable to the street, small gable behind the parapet
    yr, W1 = .75, 3.60; zr = z2 + 3.10; ze = zr - W1 * .86
    with w.at(0, yr, 0, 90): u1 = gableroof(w, W1, W1, zr, ze, ze, -hx - .75, hx + .75, 'tile', .06, .9, .45, .20, 33, t=rt, ck=dt, fin_=False, **bt)      # local x -> +y
    main = lambda y: u1(y - yr) - .02
    zg = zr - .14; eg = zg - wg * 1.06
    with w.at(xg, 0, 0): u2 = gableroof(w, wg, wg, zg, eg, eg, yb - .70, yr, 'tile', .04, .9, .45, .22, 35, t=rt, ck=dt, ends=(True, False), fin_=False, **bt)
    xs_, ws = -2.35, 1.62; zs = zr - .30; es = zs - ws * .92
    with w.at(xs_, 0, 0): u3 = gableroof(w, ws, ws, zs, es, es, yw - .10, yr, 'tile', .03, .9, .45, .17, 37, t=rt, ck=dt, ends=(True, False), fin_=False, **bt)
    spike(w, xg, yb - .74, zg + .05, .95); spike(w, xs_, yw - .14, zs + .05, .70); spike(w, -hx - .79, yr, zr + .05, .8); spike(w, hx + .79, yr, zr + .05, .8); w.top = lambda x, y: main(y)
    # ---- masonry
    w.box((0, (hy + yw) / 2, .10), (2 * hx + .1, hy - yw, .20), m='concrete', t=A3(.86, .84, .8), b=.02); w.box((0, (yb + yw) / 2 - .1, .075), (2 * hx + .1, yw - yb + .4, .15), m='concrete', t=A3(.80, .78, .74), b=.02)
    H0 = z1 - .30; D0 = [(-4.15, -2.05, .2, 2.62), (-1.35, .75, .2, 2.62), (1.45, 3.95, .2, 2.62)]
    with w.at(0, yw, 0): plwall(w, -hx, hx, .2, H0, D0, t=PL)
    zo, zh = z1 + .02, z1 + 2.18; U = [(-4.05, -3.05, zo, zh, True), (-2.55, -1.55, zo, zh, True), (-.95, .05, zo, zh, True), (1.30, 2.80, zo, zh + .16, True), (.62, 1.02, zo + .55, zh, True), (3.08, 3.48, zo + .55, zh, True)]
    with w.at(0, yw, 0):
        plwall(w, -hx, hx, z1 - .30, z2 + .55, U, t=OCH); [archdoor(w, *o[:4], LV, open_=0 if i != 1 or st.k == 'H' else 62, trim=OCH * 1.1) for i, o in enumerate(U)]; w.box((-hx / 2 - .1, -.03, z2 + .02), (hx + .2, .10, .10), m='plaster', t=OCH * .92); w.box((-hx / 2 - .1, -.03, z2 + .50), (hx + .2, .12, .10), m='plaster', t=OCH * 1.05)
    for s in (1, 3):
        with w.side(s, hx, hy, 0):
            a, b = (yw, hy) if s == 1 else (-hy, -yw); O = [(a + .9, a + 1.9, 1.05, 2.35, False), (b - 2.1, b - 1.1, 1.05, 2.35, False)]; plwall(w, a, b, .2, H0, O, t=PL); [window(w, *o[:4], (155, 150), 'louver', 4, m='paint', t=LV / w.t0) for o in O]; V_ = [(a + .55, a + 1.45, zo + .75, zh, True), (a + 2.75, a + 3.65, zo + .75, zh, True), (b - 1.45, b - .55, zo + .75, zh, True)]; plwall(w, a, b, z1 - .30, z2 - .02, V_, t=OCH); [archdoor(w, *o[:4], LV, trim=OCH * 1.1) for o in V_]
            w.box(((a + b) / 2, -.03, z1 - .22), (b - a, .10, .14), m='plaster', t=OCH * 1.05); c = yr if s == 1 else -yr; boards(w, a + .02, b - .02, z2 - .04, lambda q, c=c: u1(q - c) - .03, bw=.19, batten=True, t=GW * .72)          # plank gable above the side wall
            with w.at(c, -.02, 0): slats(w, -.55, .55, z2 + 1.35, z2 + 1.95, .10, .05, -.02, t=GW * .8); frame_(w, -.6, .6, z2 + 1.3, z2 + 2.0, .06, .06, t=GW * .8)
    with w.side(2, hx, hy, 0): O = [(-3.4, -2.4, 1.05, 2.35, False), (-.5, .5, .2, 2.4, False), (2.3, 3.3, 1.05, 2.35, False)]; plwall(w, -hx, hx, .2, H0, O, t=PL); [window(w, *o[:4], (150, 155), 'louver', 4, m='paint', t=LV / w.t0) for o in (O[0], O[2])]; door(w, -.5, .5, .2, 2.4, (0, 0), 'panel', m='paint', t=LV / w.t0); V_ = [(x - .45, x + .45, zo + .75, zh, True) for x in (-3.0, 0., 3.0)]; plwall(w, -hx, hx, z1 - .30, min(z2 + .1, main(hy)), V_, t=OCH); [archdoor(w, *o[:4], LV, trim=OCH * 1.1) for o in V_]; w.box((0, -.03, z1 - .22), (2 * hx, .10, .14), m='plaster', t=OCH * 1.05)
    if st.k != 'S' and w.lod < 2: n = 60; w.boxn(np.c_[(g.random(n) - .5) * 2 * hx, np.full(n, yw - .003), z2 + .42 - .30 * g.random(n)], np.c_[.02 + .05 * g.random(n), np.full(n, .004), .25 + .5 * g.random(n)], m='plaster', t=OCH * A3(.62, .60, .58), b=0) if False else None
    # ---- balcony
    deck(w, -hx, hx, yb, yw + .02, z1, .16, .032, 'y', .55, None, t=GW * .85); w.beam((-hx - .05, yb + .10, z1 - .24), (hx + .05, yb + .10, z1 - .24), .13 * k, .22 * k, t=GW * .85); w.box((0, yb - .02, z1 - .10), (2 * hx + .08, .05, .30), t=GW); [w.beam((x, yb + .02, z1 - .20), (x, yw + .1, z1 - .20), .10 * k, .16 * k, t=GW * .8) for x in np.linspace(-hx + .1, hx - .1, 8)]
    xp = [-hx + .08, -2.85, -1.10, xg - wg + .50, xg - .95, xg + .95, hx - .08]; zp = z2 - .42; rl = dict(h=.94, kind='turned', post=9., t=GW, pw=.09, low=.30)
    for a, b in zip(xp[:-1], xp[1:]): rail(w, (a, yb + .06, z1), (b, yb + .06, z1), ends=(False, False), **rl); w.box(((a + b) / 2, yb + .06, z1 + .16), (b - a, .03, .24), t=GW * .92)
    for s in (-1, 1): rail(w, (s * (hx - .08), yb + .06, z1), (s * (hx - .08), yw, z1), ends=(False, True), **rl)
    for x in xp: zt = z2 + 1.05 if abs(x - xg) < wg - .2 and x > -.6 else zp; w.box((x, yb + .06, (z1 + zt) / 2 - .1), (.12 * k, .12 * k, zt - z1 + .2), t=GW * .95)
    # ---- pent roof over the left part of the balcony, hipped at the corner, with a wooden fringe
    xl, xr = -hx - .55, xg - wg + .42
    with w.at(0, yw, 0, -90):
        out = yw - yb + .55; cv = curved((0, z2 - .02), (out, zp - .10), .03); S = Slope(w, cv, lambda x: -xr + 0 * x, lambda x: -(xl + .55) + .55 * np.clip(x / out, 0, 1) + .0 * x, 41); V.covertile(w, S, t=rt * 1.1, **dt); underroof(w, S, .5, bat=.2, purl=[S.L * .55], t=GW * .7); fascia(w, S, .12, t=GW)
    valance(w, (xl + .1, yb - .52, zp - .16), (xr, yb - .52, zp - .16), .13, t=GW * A3(.55, .40, .30), pit=.13)
    w.beam((xl + .3, yb + .06, zp - .02), (xr, yb + .06, zp - .02), .10 * k, .15 * k, t=GW * .9)
    with w.at(-hx - .02, (yw + yb) / 2, 0, -90): boards(w, -.62, .60, zp + .02, lambda q: zp + .10 + (q + .6) * .0 + .34 * (q + .62) / 1.22 * 0 + .12, bw=.2, t=GW * .8) if False else None
    # ---- ochre parapet with pale blue balusters, plank wall and small gable behind
    xq = xg - wg - .05; w.box(((-hx + xq) / 2, yw + .60, z2 + .53), (xq + hx, 1.1, .05), m='concrete', t=A3(.6, .58, .54)); u = lathe([(.05, 0), (.05, .05), (.028, .08), (.058, .20), (.052, .27), (.026, .36), (.050, .41), (.050, .46)], (9, 6, 5)[w.lod], 'plaster', cap=False); L_ = xq + hx - .3; m = round(L_ / (.165 * (1, 1.6, 4)[w.lod])); X = -hx + .15 + (np.arange(m) + .5) / m * L_; kp = np.ones(m, bool) if st.k != 'H' else g.random(m) > .2; w.add(arr(u, None, np.c_[X, 0 * X + yw + .07, 0 * X + z2 + .55][kp], None, BL * (.85 + .3 * g.random((int(kp.sum()), 1))), None)); w.box(((-hx + xq) / 2, yw + .07, z2 + 1.05), (xq + hx, .17, .09), m='plaster', t=OCH * 1.1, b=.01); [w.box((x, yw + .08, z2 + .80), (.22, .20, .56), m='plaster', t=OCH * 1.05, b=.01) for x in (-hx + .11, (-hx + xq) / 2, xq - .11)]
    with w.at(xs_, yw + .32, 0): boards(w, -ws + .10, ws - .10, z2 + .50, lambda q: u3(q) - .03, bw=.17, batten=True, t=GW * .85); frame_(w, -.42, .42, z2 + 1.15, z2 + 1.65, .06, .06, t=GW * .8); slats(w, -.40, .40, z2 + 1.16, z2 + 1.64, .085, .045, -.01, t=GW * .7)
    for s in (-1, 1): w.beam((xs_ + s * (ws - .12), yw + .30, u3(ws - .12) - .02), (xs_ + s * (ws - .12), yr, u3(ws - .12) - .02), .08 * k, .12 * k)
    # ---- the big bay: fretwork gable, scalloped skirt, lattice screen with cusped arches
    zk = z2 + 1.02; hw = (zg - zk - .22) / 1.06
    with w.at(xg, yb + .06, 0):
        P = np.array([(-hw + .05, zk + .06), (hw - .05, zk + .06), (0, zg - .34)]); boards(w, -wg + .25, wg - .25, zk - .1, lambda q: u2(q) - .03, y=.06, bw=.2, t=GW * .7); scrolls(w, P, -.02, .30, .075, .03, 'woodcarve', (1.05, .86, .70), 5, back=(.30, .22, .17)); w.beam((-hw + .02, -.05, zk), (hw - .02, -.05, zk), .08, .12, t=GW); [w.beam((s * hw, -.05, zk), (0, -.05, zg - .24), .06, .09, t=GW) for s in (-1, 1)]
    with w.at(xg, yb + .08, 0, -90):
        S = Slope(w, [(0, zk), (.62, zk - .36)], -wg + .18, wg - .18, 43); V.covertile(w, S, t=rt * 1.15, **dt); underroof(w, S, .45, bat=.2, t=GW * .7)
    valance(w, (xg - wg + .2, yb - .53, zk - .39), (xg + wg - .2, yb - .53, zk - .39), .14, t=GW * A3(.60, .44, .33), pit=.14)
    za, zc = z2 - .52, zk - .28; a0, a1 = xg - wg + .52, xg + wg - .10
    with w.at(0, yb + .05, 0):
        E = [xp[3], xp[4], xp[5], xp[6]]
        for a, b in zip(E[:-1], E[1:]):
            dialat(w, a + .07, b - .07, za + .05, zc - .05, .15, t=GW * .9); m = max(2, round((b - a) / .30)); w.boxn(np.c_[np.linspace(a + .1, b - .1, m + 1), np.full(m + 1, -.03), np.full(m + 1, (za + zc) / 2)], (.05, .035, zc - za), t=GW)
            W_ = b - a - .10; c = (a + b) / 2; q = np.linspace(0, 1, 25); lo = -.34 + .28 * np.abs(np.sin(q * np.pi * 3)) ** .6 * (1 - .25 * np.cos(q * np.pi * 2)) * 1.0; lo = lo * np.where(np.abs(q - .5) < .17, .55, 1.); o = np.r_[[[-W_ / 2, 0]], np.c_[(q - .5) * W_, lo], [[W_ / 2, 0]]]; w.add(prism(o[::-1], .035, .004, 'oldwood').mv(c, 0, za).tint(GW * w.t0))
        w.boxn([((E[0] + E[-1]) / 2, -.01, z) for z in (za, zc)], (E[-1] - E[0], .09, .11), t=GW)
    # ---- street level: folding doors, awnings, signs, meters
    for i, o in enumerate(D0):
        with w.at(0, yw, 0):
            frame_(w, *o[:4], .12, .09, False, t=GW * .8); n = 5
            for s in (-1, 1):
                for q in range(n if st.k != 'H' else 3 + s):
                    with w.at((o[0] if s < 0 else o[1]) - s * (.05 + .055 * q), -.05, .22, 90 + (9 if q % 2 else -9) * s): leafd(w, .40, 2.36, 'panel', 1, LV * 1.2 / w.t0, 'paint')
    w.box((0, yw + 2.6, 1.6), (2 * hx - .4, .04, 2.9), m='plaster', t=PL * .75, b=0); sc = [((.12, .30, .62), (.92, .92, .88)), ((.70, .74, .74), (.80, .16, .10)), ((.16, .44, .34), (.95, .80, .20))]
    for (a, b), c in zip(((-4.55, -1.72), (-1.62, 1.0), (1.10, 4.55)), sc): rollawn(w, a, b, 3.02, 2.62, 1.75, [np.array(c[0]) * st.pick(1, .5, 1), np.array(c[1]) * st.pick(1, .5, 1)], y=yw - .02)
    for x, t_, W_, bc, lc in ((-3.1, 'ร้านค้า', 1.9, (.10, .24, .52), (1, .95, .85)), (2.8, 'งานไม้แกะสลัก', 2.4, (.42, .16, .09), (1, .90, .62))):
        with w.at(x, yw - 1.86, 2.60): w.box((0, .02, 0), (W_ + .3, .05, .46), m='paint', t=np.array(bc) * st.pick(1, .5, 1), b=.004); word(w, t_, .24, 0, 0, -.012, lc)
    for i, x in enumerate((-4.2, -1.45, 1.2)):                                  # goods on low tables behind the doors
        with w.at(x + 1.2, yw + .75, .2): table(w, 1.5, .6, .72); rowgoods(w, -.70, .70, -.24, .72, (('soap', 'tin', 'tea'), ('honey', 'herb', 'coffee'), ('tea', 'soap', 'fruit'))[i], 60 + i, 3)
    if w.lod < 2:
        for i in range(8): z = 3.18 + .035 * i; cable(w, [(-hx - .3, yb - .30 - .02 * i, z), (0, yb - .24 - .03 * (i % 3), z - .10 - .03 * (i % 4)), (hx + .3, yb - .30 - .02 * i, z)], .009 + .004 * (i % 3 == 0), sag=.02)
        with w.at(0, yw, 0): meter(w, 1.10, 1.75, 0); meter(w, -1.70, 1.75, 0)
    pvc(w, [(hx + .05, yw + .2, .2), (hx + .05, yw + .2, z2 - .3)], .035, (.72, .74, .74)); [stool(w, x, y, .15, .15, .43) for x, y in ((-.9, yb + .1), (.4, yb + .25))]; pot(w, -4.35, yb + .05, .15, .55, 'bush'); pot(w, 4.35, yb + .10, .15, .6, 'bush'); lantern(w, xg, yb + .5, z2 - .5, .14, True, LAMP(w), .2)
    if st.k != 'H': bulb(w, -2.9, yw + .9, 2.9, .3, lit=True); bulb(w, 2.6, yw + .9, 2.9, .3, lit=True)
    w.hx, w.hy = hx, hy; growhouse(w, 40); debris(w, -4.8, -4.6, 10, 1.2); return finw(w, [(z2 - 1.1, z2 + .2, .18)], (.20, .30, .2, .3), k=.6, lean=(-.010, .008), sag=.24, H=9, col=(-5.1, -4.5, 5.6, 1.45))
# ================================================================== Mon Jam: flowers, split bamboo, bell tents
def bloomunit(kind, seed=0):
    """one flowering stem of about unit height. cosmos: thread leaves and a wide pink flower; salvia: leafy stem with a red spike; verbena: bare stiff stems with small violet heads; grass: arching feather plume"""
    g = np.random.default_rng(seed); o = []; u = np.linspace(0, 1, 5); wob = np.cumsum(g.normal(size=(5, 2)) * .035, 0); P = np.c_[wob - wob[0], u]
    if kind == 'cosmos':
        o.append(tube(P, .006, 4, 'villeaf').tint((.50, .74, .36))); L = []
        for i in range(11): q = P[0] + (P[-1] - P[0]) * (.08 + .74 * g.random()); a = g.random() * 6.28; r = .20 + .12 * g.random(); L += [[q, q + [math.cos(a + s) * r * .5, math.sin(a + s) * r * .5, r * .45], q + [math.cos(a + s * 1.5) * r, math.sin(a + s * 1.5) * r, r * .55]] for s in (-.28, .05, .34)]
        o.append(strands(np.array(L), .0032, 'villeaf', 3, (.55, .80, .36))); c = [(1.0, .42, .66), (1.0, .62, .78), (.92, .20, .48), (1., .92, .95)][seed % 4]; f = join([leafp(1, .62, .28, .12, 2, m='paper', two=False).rot('y', -8 - 6 * (i % 2)).rot('z', 45 * i) for i in range(8)]).sc(.085); f = f + f.mv(0, 0, -.002).flip(); f = f.tint(c) + rock(3, 2, 1, .05, 'paper', (1, 1, .55)).sc(.021).mv(0, 0, .006).tint((1., .70, .10)); o.append(f.rot('x', g.normal() * 22 + 14).rot('z', g.random() * 360).mv(*P[-1]))
    elif kind == 'salvia':
        o.append(tube(P * [1, 1, .72], .007, 4, 'villeaf').tint((.40, .52, .28))); lf = leafp(1, .55, .8, .25, 1); n = 14; h = .12 + .55 * g.random(n); a = g.random(n) * 360; o.append(arr(lf, rots('z', a) @ rots('y', -18 + 20 * g.random(n)), np.c_[0 * h, 0 * h, h], np.repeat((.13 + .07 * g.random(n))[:, None], 3, 1), np.array((.42, .62, .30)) * (.75 + .5 * g.random((n, 1)))))
        for k in range(3): m = 15; h = np.linspace(0, 1, m); a = np.arange(m) * 137.5; b = P[-1] * [1, 1, .68] + [g.normal() * .06 * (k > 0), g.normal() * .06 * (k > 0), -.06 * k]; o.append(arr(leafp(1, .52, .5, .5, 1, m='paper'), rots('z', a) @ rots('y', 10 - 45 * h), b + np.c_[0 * h, 0 * h, h * .28], np.repeat((.062 * (1.1 - .65 * h))[:, None], 3, 1), np.array((1.0, .075, .055)) * (.70 + .5 * g.random((m, 1)))))
    elif kind == 'verbena':
        o.append(tube(P, .005, 4, 'villeaf').tint((.42, .60, .34)))
        for k in range(5): a = g.random() * 6.28; b = P[3 if k > 1 else 4] + [0, 0, 0]; e = b + [math.cos(a) * .10 * (k > 0), math.sin(a) * .10 * (k > 0), .06 + .16 * g.random()]; o.append(tube([b, (b + e) / 2 + [0, 0, .01], e], .0032, 4, 'villeaf').tint((.42, .60, .34))); m = 9; q = g.normal(size=(m, 3)); q = nz(q * [1, 1, .6]) * .024; o.append(arr(rock(1, 1, 1, .1, 'paper'), None, e + q, np.full((m, 3), .012), np.array((.60, .28, .86)) * (.7 + .6 * g.random((m, 1)))))
    elif kind == 'grass':
        for k in range(16): a = g.random() * 6.28; r = .35 + .4 * g.random(); o.append(tube([[0, 0, 0], [math.cos(a) * r * .45, math.sin(a) * r * .45, .42 + .2 * g.random()], [math.cos(a) * r, math.sin(a) * r, .22 + .3 * g.random()]], np.array([.006, .005, .001]), 3, 'villeaf').tint((.62, .74, .34)))
        for k in range(5): a = g.random() * 6.28; r = .20 + .22 * g.random(); q = A3([0, 0, 0], [math.cos(a) * r * .5, math.sin(a) * r * .5, .62], [math.cos(a) * r, math.sin(a) * r, .95], [math.cos(a) * r * 1.6, math.sin(a) * r * 1.6, 1.08]); q = catmull(q, 4); o.append(tube(q, np.r_[np.full(len(q) - 5, .004), .012, .021, .023, .016, .002], 6, 'paper').tint((.80, .52, .50)))
    return join(o)
def flowerbed(w, C, kind='cosmos', h=(.5, .8), dens=1.):
    """flowering plants at the points C; in the long-abandoned set most have gone and the rest are dry"""
    C = np.asarray(C, float).reshape(-1, 3); g = w.g; w.blooms = True
    if w.lod: C = C[::(4, 14)[w.lod - 1]]
    if w.k == 'H': C = C[g.random(len(C)) < .35]
    for i in range(4 if w.lod == 0 else 1):
        q = C[i::4] if w.lod == 0 else C; n = len(q)
        if n: s = h[0] + (h[1] - h[0]) * g.random(n); w.add(arr(bloomunit(kind, i), rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 5), q, np.c_[s, s, s] * (1, 1.4, 2.2)[w.lod], (.8 + .35 * g.random((n, 1))) * np.array(w.st.pick((1, 1, 1), (.62, .52, .40), (1, 1, 1)))))
SPB = [(1.02, .96, .84), (.86, .80, .70), (.72, .67, .60), (1.12, 1.02, .82), (.94, .80, .60)]
def splitroof(w, S, row=.92, wd=.068, t=(1, 1, 1), th=.013, seed=0):
    """roof of split bamboo: halved and flattened culms side by side along the slope, in courses that lap like tiles; silver-grey where the rain runs"""
    g = w.g; nr = max(1, round(S.L / row)); ln = S.L / nr; k = (1, 1.7, 5)[w.lod]; a, b = float(S.lo(0.)), float(S.hi(0.)); n = max(2, round((b - a) / (wd * k)))
    C, D_, R_, T = [], [], [], []; y = a + (np.arange(n) + .5) / n * (b - a)
    for r in range(nr):
        q = np.full(n, (r + .5) * ln + .04) + g.normal(size=n) * .022; kp = g.random(n) > w.st.pick(.004, .10, 0); P = S.P(q, y + g.normal(size=n) * .004, .014 + .010 * g.random(n)); kp &= ~S.hole(P[:, 0], P[:, 1]); C.append(P[kp]); D_.append(np.c_[np.full(n, (b - a) / n * 1.02), np.full(n, ln + .16) + .05 * g.random(n), np.full(n, th)][kp]); R_.append((S.R(q) @ rots('x', np.full(n, -1.5)) @ rots('z', g.normal(size=n) * w.st.pick(.35, 1.4, 0)))[kp]); T.append((np.array(SPB)[g.integers(0, 5, n)] * (.80 + .30 * g.random((n, 1))) * np.asarray(t))[kp])
    w.boxn(np.concatenate(C), np.concatenate(D_), np.concatenate(R_), m='bamboo', t=np.concatenate(T), j=.08, b=.004)
def splitwall(w, x0, x1, z0, top, y=0., ops=(), wd=.075, t=(1, 1, 1)):
    """wall of flattened bamboo, upright, held by two horizontal laths"""
    boards(w, x0, x1, z0, top, ops, bw=wd, th=.012, y=y, m='bamboo', t=np.asarray(t), gap=.004)
    f = top if callable(top) else (lambda x: top)
    for z in (z0 + .25, z0 + 1.15): S_ = _spans(x0, x1, ops, z); [w.box(((a + b) / 2, y - .014, z), (b - a, .018, .045), m='bamboo', t=np.array((.80, .70, .52))) for a, b in S_]
def steelpost(w, x, y, z0, z1, s=.07, c=(.16, .18, .19)): w.box((x, y, (z0 + z1) / 2), (s, s, z1 - z0), m='steel', t=np.asarray(c), b=.006, j=.05); w.add(loft([(.15, 0), (.15, .10), (.12, .13)], 'square', b=.02, m='concrete', r=0).tint((.80, .78, .73)).mv(x, y, max(z0, 0))) if z0 < .05 else None
def steelrail(w, a, b, z, h=.88, post=1.5, c=(.13, .14, .15), bars=2, ends=(True, True)):
    """black rail of square tube round the platforms"""
    a, b = A3(*a, z), A3(*b, z); L = np.linalg.norm(b - a); n = max(1, round(L / post)); X = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]; X = X[(0 if ends[0] else 1):(len(X) if ends[1] else -1)]; c = np.asarray(c) / w.t0; w.boxn(X + [0, 0, h / 2], (.036, .036, h), m='steel', t=c, j=.05, b=.004)
    for q in np.linspace(h, .0, bars + 1)[:-1]: w.beam(a + [0, 0, q], b + [0, 0, q], .038, .038 if q == h else .024, m='steel', t=c, j=.05, b=.004)
@asset('MonJam_Tent', 'Mon Jam', 'เต็นท์กระโจมม่อนแจ่ม')
def monjamtent(st):
    """Photographs: rows of bell tents on the slope of Mon Jam (guest camp beside the ridge; camp with bathroom boxes; tents seen from above).
    1 big cotton bell tent, cream white, one centre pole about 3 m high, cone with slightly hollow panels between the guy ropes.
    2 low upright wall of about 60 cm below the cone, wrinkled, dirty at the lower edge.
    3 door like a small gable in front, both flaps tied back; dark and warm inside, bed on the floor.
    4 it stands on a deck of dark red-brown planks that hangs over the slope on thin black steel posts; guy ropes go to the edge of the deck.
    5 beside it a bathroom box clad in recycled boards of many browns, flat lid roof with overhang, small grey ventilator.
    6 black rail of square tube at the open sides, bamboo pole with a lamp.
    7 path of split bamboo laid crosswise leads to the deck.
    8 verbena, feather grass and white cutter flowers grow right up to the deck."""
    w = W(st, 24, t=(.80, .62, .54)); g = w.g; z, R, cx, cy = .62, 2.18, -.72, -.10; x0, x1, y0, y1 = -3.15, 3.25, -2.95, 2.45; H = st.k == 'H'; deckb(w, x0, x1, y0, y1, z, .142, .030, 'x', .6, None, t=(1.0, .93, .86))
    for x in np.linspace(x0 + .15, x1 - .15, 4):
        for y in np.linspace(y0 + .15, y1 - .15, 4): steelpost(w, x, y, 0, z - .15, .075)
        w.beam((x, y0 + .05, z - .19), (x, y1 - .05, z - .19), .05, .10, m='steel', t=A3(.16, .17, .18))
    for s, (a, b) in enumerate((((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))): w.beam((*a, z - .085), (*b, z - .085), .035, .19, t=(.95, .95, .95))
    # ---- the tent
    zt, zw = 2.98, .62; m = (120, 48, 20)[w.lod]; r_ = (17, 7, 3)[w.lod]; an = np.linspace(0, 2 * np.pi, m + 1); ng = 12; cv = A3(*st.pick((1.02, .985, .88), (.62, .58, .48), (1., .95, .85))); pan = np.abs(np.sin(an * ng / 2)); door_a = -np.pi / 2; hd, wd_ = 1.72, .78
    q = np.linspace(0, 1, r_); G = []
    for v in q:                                                               # from the top of the pole to the shoulder
        r = .055 + (R - .055) * v; zc = zt + (zw - zt) * (v + .055 * np.sin(np.pi * v)); sg = .085 * np.sin(np.pi * min(v * 1.05, 1)) * pan ** .8 + .03 * v * pan; dr = np.where(H & (np.abs(an - 4.0) < .5), .42 * math.sin(math.pi * v), 0); G.append(np.c_[np.cos(an) * (r - sg * .6), np.sin(an) * (r - sg * .6), zc - sg - dr])
    sh = len(G) - 1
    for v in np.linspace(0, 1, (6, 3, 2)[w.lod])[1:]: wr = .014 * np.sin(an * 37 + v * 3) * (1 - v * .3) + .012 * np.sin(an * 61); G.append(np.c_[np.cos(an) * (R - .03 - .07 * pan * (1 - v) + wr), np.sin(an) * (R - .03 - .07 * pan * (1 - v) + wr), np.full(m + 1, zw * (1 - v) + .012)])
    G = np.stack(G, 1); p = grid(G, 'cloth', np.stack(np.broadcast_arrays((an * R / 1.6)[:, None], np.linspace(0, 2.2, G.shape[1])[None]), -1)); p = p if (normals(p) * p.v).sum() > 0 else p.flip(); c = p.v[p.f].mean(1); cut = (c[:, 1] < -.2) & (np.abs(c[:, 0]) < wd_ * np.clip(1 - c[:, 2] / hd, 0, 1) + .0) & (c[:, 2] < hd); p = p.cp(f=p.f[~cut], uv=p.uv[~cut], m=p.m[~cut]); shade = (.86 + .14 * sstep(0, .5, p.v[:, 2]))[:, None] * (1 + .06 * vnoise(p.v * [1.4, 1.4, .6], 1., 4, 2))[:, None]
    p1 = p.tint(cv * shade * [1, .995, .97] ** (1 - sstep(0, .6, p.v[:, 2]))[:, None]); w.add(p1.mv(cx, cy, z), p.map(lambda v: v * [.985, .985, .992]).flip().tint(cv * A3(.72, .60, .44)).mv(cx, cy, z))
    yf = -R - .14                                                             # door gable
    for s in (-1, 1):
        n = 12 if not w.lod else 4; u = np.linspace(0, 1, n); rows = []
        for v in np.linspace(0, 1, (7, 3, 2)[w.lod]):
            X = s * wd_ * u; Z = hd * (1 - u); rc = np.interp(Z, [0, zw, zt], [R - .02, R - .02, .06]); yb_ = -np.sqrt(np.maximum(rc ** 2 - X ** 2, .0)); rows.append(np.c_[X, yf + (yb_ + .03 - yf) * v + .0 * u, Z - .03 * np.sin(np.pi * u) * math.sin(math.pi * v)])
        q = grid(np.stack(rows, 1), 'cloth'); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint(cv * .99).mv(cx, cy, z), q.mv(0, 0, -.01).flip().tint(cv * A3(.75, .64, .48)).mv(cx, cy, z)); w.add(tube([(cx + s * wd_, cy + yf + .02, z), (cx + s * .02, cy + yf + .02, z + hd - .02)], .016, 7, 'steel').tint((.7, .7, .68)))
        k = 26 if not w.lod else 8; tt = np.linspace(0, 1, 9 if not w.lod else 4); F = []                                       # flap gathered at the side and tied
        for v in tt: xc = s * wd_ * (1 - (1 - v) * .0 - v * .94) * 1.0; half = .02 + .16 * np.interp(v, [0, .30, .42, .55, 1.], [1.0, .55, .34, .55, .12]); w_ = np.linspace(-1, 1, k); F.append(np.c_[s * (abs(xc) - half * .8 + w_ * half * .9), np.full(k, yf + .03) + .035 * np.sin(np.arange(k) * 1.9) * (1 - .6 * v), np.full(k, hd * v * .97 + .01)])
        q = grid(np.stack(F, 1), 'cloth'); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); w.add(q.tint(cv * A3(.97, .94, .88)).mv(cx, cy, z), q.mv(0, .008, 0).flip().tint(cv * .75).mv(cx, cy, z))
    w.add(lathe([(.001, .10), (.018, .09), (.03, .02), (.075, -.03), (.10, -.10)], 14, 'steel', cap=False).tint((.35, .34, .32)).mv(cx, cy, z + zt)); w.add(pole((cx, cy, z), (cx, cy, z + zt - .02), .024, 9, 0, w.lod, 'steel').tint((.75, .74, .70)))
    b = (np.arange(ng) + .0) * 2 * np.pi / ng + np.pi / ng * 0; e = np.c_[cx + np.cos(b) * (R + .02), cy + np.sin(b) * (R + .02), np.full(ng, z + zw + .02)]; f = np.c_[np.clip(cx + np.cos(b) * (R + .85), x0 + .04, x1 - .04), np.clip(cy + np.sin(b) * (R + .85), y0 + .04, y1 - .04), np.full(ng, z + .015)]; kp = np.abs(b - 3 * np.pi / 2) > .2; kp &= ~((e[:, 0] > 1.2) & (e[:, 1] > .5)); w.add(strands(np.stack([e, (e + f) / 2 - [0, 0, .02], f], 1)[kp], .006, 'cloth', 4, (.95, .92, .82))) if w.lod < 2 else None; w.boxn(((e * .72 + f * .28))[kp], (.02, .02, .07), m='plastic', t=A3(.12, .12, .12)) if not w.lod else None
    with w.at(cx, cy + .55, z):                                                # bed and rug inside
        w.box((0, 0, .11), (1.7, 2.0, .20), t=(1.4, 1.4, 1.3)); w.add(rock(5, 5 if not w.lod else 3, .30, .015, 'cloth', (1.66, 1.96, .24)).tint((1.05, 1.03, .98)).mv(0, 0, .31)); w.add(rock(7, 5 if not w.lod else 3, .30, .03, 'cloth', (1.74, 1.15, .13)).tint((.30, .17, .13)).mv(0, -.42, .41)); [cushion(w, a_, .68, .41, .55, (1, .98, .94), 0, .16) for a_ in (-.40, .40)]
    w.box((cx, cy - 1.15, z + .006), (1.7, .9, .010), m='weave', t=A3(.95, .8, .65), b=0); bulb(w, cx, cy - .35, z + 2.35, .45, lit=True)
    # ---- bathroom box of recycled boards
    bx, by, bw_, bd, bh = 2.40, 1.62, 1.52, 1.46, 2.32; PAL = np.array([(1.35, 1.15, .85), (.85, .62, .42), (1.65, 1.48, 1.15), (.62, .44, .30), (1.15, .85, .55), (1.45, 1.35, 1.2)])
    for s, L in ((0, bw_), (1, bd), (2, bw_), (3, bd)):
        with w.side(s, bw_ / 2, bd / 2, 0) if False else w.at(*[(bx, by - bd / 2), (bx + bw_ / 2, by), (bx, by + bd / 2), (bx - bw_ / 2, by)][s], z, (0, 90, 180, -90)[s]):
            nr = round(bh / (.105 * (1, 1.6, 5)[w.lod])); C, S_ = [], []
            for i in range(nr):
                x = -L / 2 - .01
                while x < L / 2 - .02:
                    l = min(.35 + .8 * g.random(), L / 2 + .01 - x); l = L / 2 + .01 - x if L / 2 - x - l < .18 else l; zc = (i + .5) / nr * bh
                    if not (s == 3 and abs(x + l / 2) < .36 and zc < 1.95): C.append((x + l / 2, .010 * g.random(), zc)); S_.append((l - .004, .022, bh / nr - .004))
                    x += l
            w.boxn(C, S_, t=PAL[g.integers(0, 6, len(C))] / A3(*w.t0) * .92, j=.18)
            if s == 3: frame_(w, -.36, .36, .02, 1.93, .06, .06, False); w.box((0, .03, .97), (.70, .03, 1.9), t=(1.3, 1.25, 1.1)); w.box((.28, -.01, .95), (.03, .05, .12), m='steel', t=1)
            if s == 0: w.box((.38, -.03, 1.72), (.20, .05, .26), m='plastic', t=A3(.35, .40, .42), b=.008); w.boxn([(.38, -.06, 1.63 + .04 * i) for i in range(5)], (.17, .012, .022), rotm('x', 30), m='plastic', t=A3(.30, .34, .36), b=0)
    w.box((bx, by, z + bh + .06), (bw_ + .30, bd + .34, .13), t=(1.9, 1.75, 1.4), b=.01); w.box((bx, by, z + bh + .128), (bw_ + .24, bd + .28, .012), m='zinc', t=A3(.75, .72, .66)); pvc(w, [(bx + bw_ / 2 + .05, by + .4, 0), (bx + bw_ / 2 + .05, by + .4, z + 1.2)], .025, (.35, .50, .70))
    steelrail(w, (x0 + .05, y0 + .05), (-1.75, y0 + .05), z); steelrail(w, (x0 + .05, y0 + .05), (x0 + .05, y1 - .05), z, ends=(False, True)); steelrail(w, (1.0, y0 + .05), (x1 - .05, y0 + .05), z); steelrail(w, (x1 - .05, y0 + .05), (x1 - .05, by - bd / 2 - .05), z, ends=(False, True))
    with w.at(2.05, -1.75, z):                                                 # two chairs and a table looking at the view
        for q in (-.55, .55):
            with w.at(q, .15, 0, q * 14): w.boxn([(0, -.02, .40)], (.56, .52, .03), t=(1.6, 1.5, 1.3)); w.box((0, .26, .66), (.56, .03, .46), rotm('x', -14), t=(1.6, 1.5, 1.3)); [w.beam((a_ * .25, -.22 + .48 * b_, 0), (a_ * .25, .22 - .40 * b_, .42), .03, .03, t=(1.4, 1.3, 1.1)) for a_ in (-1, 1) for b_ in (0, 1)]
        w.add(cyl(.24, .24, .03, 20 if not w.lod else 9, .004, 'bamboo').mv(0, -.05, .46)); [w.beam((a_ * .16, b_ * .16 - .05, 0), (-a_ * .10, -b_ * .10 - .05, .46), .025, .025, m='steel', t=A3(.2, .2, .2)) for a_, b_ in ((1, 1), (-1, 1), (1, -1), (-1, -1))]; cup(w, .06, -.10, .49, (.95, .9, .8)); cup(w, -.10, .02, .49, (.95, .9, .8))
    bam(w, (x1 - .10, y0 + .12, z), (x1 - .02, y0 + .10, z + 2.35), .032); w.beam((x1 - .03, y0 + .10, z + 2.28), (x1 - .50, y0 + .10, z + 2.33), .03, .03, m='bamboo', t=1); lantern(w, x1 - .46, y0 + .10, z + 2.30, .10, True, LAMP(w), .06)
    for i, (y, zz) in enumerate(((y0 - .30, .40), (y0 - .62, .18))): w.boxn([(-.72, y + q, zz) for q in (-.13, .0, .13)], (1.25, .122, .034)); w.boxn([(-.72 + s * .5, y, zz / 2 - .01) for s in (-1, 1)], (.06, .06, zz - .03), m='steel', t=A3(.16, .17, .18))
    n = 24 if not w.lod else 7; Y = y0 - .86 - np.arange(n) / n * 1.15; w.boxn(np.c_[np.full(n, -.72) + g.normal(size=n) * .03, Y, .045 + .012 * g.random(n)], np.c_[1.05 + .16 * g.random(n), np.full(n, 1.15 / n * .94), np.full(n, .016)], rots('z', g.normal(size=n) * 1.6), m='bamboo', t=np.array(SPB)[g.integers(0, 5, n)]); w.boxn([(-.72 + s * .42, y0 - 1.42, .018) for s in (-1, 1)], (.05, 1.2, .036), m='bamboo', t=.7)
    P_ = lambda n, xa, xb, ya, yb_: np.c_[xa + (xb - xa) * g.random(n), ya + (yb_ - ya) * g.random(n), np.zeros(n)]
    flowerbed(w, P_(44, .15, 3.4, -4.0, -3.15), 'verbena', (.55, .85)); flowerbed(w, P_(10, .4, 3.4, -4.15, -3.3), 'grass', (.6, .85)); flowerbed(w, P_(34, -3.4, -1.6, -4.0, -3.15), 'cosmos', (.5, .8)); flowerbed(w, P_(20, -3.75, -3.3, -2.6, 1.6), 'verbena', (.5, .8)); ferns(w, [(x, y, 0) for x, y in P_(9, -3.3, 3.3, -3.6, -3.1)[:, :2]], .34, ('bush',)); ferns(w, [(3.5, -1.2, 0), (3.55, .4, 0), (-3.5, 2.2, 0), (-1.2, 2.75, 0), (.6, 2.8, 0)], .4, ('bush', 'fern', 'blade'))
    sandals(w, cx + .3, y0 + .25, z, 0, 2, .3); w.hx, w.hy = 3, 2.7; growth(w, np.c_[g.normal(size=(12, 2)) * .7 + [cx, cy], np.full(12, z + 1.9)], (.3, 1.2), r=.006); growth(w, np.c_[x0 + (x1 - x0) * g.random(16), np.full(16, y0), np.full(16, z)], (.2, .7)); return fin(w, .003 if st.k == 'N' else None, lean=(.0, .02), sag=.0, H=4, col=(2.6, -2.6, 1.9, .5))
@asset('MonJam_BambooHut_A', 'Mon Jam', 'กระท่อมไม้ไผ่ม่อนแจ่ม แบบ 1')
def monjamhutA(st):
    """Photograph: small bamboo guest hut at Mon Jam behind a bed of cosmos, seen from the uphill side.
    1 one single roof plane, low towards the hill, high towards the valley, with a wide overhang.
    2 roof covering of split bamboo in long courses that lap like tiles, silver-grey, dark thin joints.
    3 light sawn boards along the edges of the roof.
    4 walls of flattened bamboo set upright, pale straw colour with grey stripes.
    5 open deck on the valley side, thin floor on green-grey steel posts with raking struts.
    6 light rail of black steel tube round the deck.
    7 fence of split bamboo stakes and tall pink cosmos round it.
    8 inside: mat, mattress, low table, one bulb; the wide side to the valley is open and closed with a curtain."""
    w = W(st, 21, t=(1.15, 1.08, .98)); g = w.g; hx, y0, y1, z = 1.62, -.95, 1.75, .95; yd = -2.75; zf, zb = z + 2.62, z + 1.78; ov = .58; ya, yb = y0 - .85, y1 + .55; zr = lambda y: zf + (zb - zf) * (y - y0) / (y1 - y0); STC = (.36, .42, .38)
    deck(w, -hx, hx, yd, y1, z, .13, .024, 'x', .5, None, t=(1.35, 1.35, 1.25)); [w.beam((*a, z - .07), (*b, z - .07), .03, .15, t=(1.25, 1.2, 1.1)) for a, b in (((-hx, yd), (hx, yd)), ((hx, yd), (hx, y1)), ((-hx, yd), (-hx, y1)), ((-hx, y1), (hx, y1)))]
    for x in (-hx + .12, hx - .12):
        for y in (yd + .15, y0, y1 - .12): steelpost(w, x, y, 0, z - .13, .065, STC)
        w.beam((x, yd + .15, z - .16), (x, y1 - .1, z - .16), .05, .08, m='steel', t=np.array(STC)); w.beam((x, y0, .18), (x, yd + .30, z - .20), .04, .04, m='steel', t=np.array(STC))
    for x in (-hx + .06, 0, hx - .06):
        for y in ((y0 + .05, y1 - .05) if x else (y1 - .05,)): bam(w, (x, y, z), (x, y, zr(y) - .10), .042)
    bam(w, (-hx - .3, y0 + .05, zr(y0) - .13), (hx + .3, y0 + .05, zr(y0) - .13), .045); bam(w, (-hx - .3, y1 - .05, zr(y1) - .13), (hx + .3, y1 - .05, zr(y1) - .13), .045)
    with w.at(0, yb, 0, -90):                                                   # local x runs towards the valley, up the slope is handled by the profile
        pass
    with w.at(0, ya, 0, 90):
        S = Slope(w, [(0, zr(ya)), (yb - ya, zr(yb))], -hx - ov, hx + ov, 5, .30); splitroof(w, S, .78); q = np.linspace(-hx - ov + .1, hx + ov - .1, 6); [w.add(pole(tuple(S.P(np.array([.03]), a, -.045)[0]), tuple(S.P(np.array([S.L - .03]), a, -.045)[0]), .030, 8, .4, w.lod)) for a in q]; [w.add(pole(tuple(S.P(np.array([b]), -hx - ov + .05, -.012)[0]), tuple(S.P(np.array([b]), hx + ov - .05, -.012)[0]), .016, 6, 0, w.lod)) for b in np.linspace(.15, S.L - .1, 8)]
        for a in (-hx - ov - .012, hx + ov + .012): w.beam(tuple(S.P(np.array([-.02]), a, -.02)[0]), tuple(S.P(np.array([S.L + .02]), a, -.02)[0]), .022, .13, t=(1.55, 1.55, 1.45))
        for b in (-.012, S.L + .012): w.beam(tuple(S.P(np.array([b]), -hx - ov, -.02)[0]), tuple(S.P(np.array([b]), hx + ov, -.02)[0]), .022, .13, t=(1.55, 1.55, 1.45))
    for s in (1, 3):
        with w.at((hx - .03) * (1 if s == 1 else -1), 0, z, 90 if s == 1 else -90): u0, u1 = (y0 + .05, y1) if s == 1 else (-y1, -y0 - .05); f = (lambda u: zr(u) - z - .10) if s == 1 else (lambda u: zr(-u) - z - .10); o = [(.25, .85, .85, 1.45)] if s == 1 else []; splitwall(w, u0, u1, .02, f, 0, o); [frame_(w, *q_, .06, .045, t=(1.3, 1.3, 1.2)) for q_ in o]
    with w.at(0, y1 - .03, z, 180): o = [(-.45, .45, .02, 1.62)]; splitwall(w, -hx + .03, hx - .03, .02, zr(y1) - z - .12, 0, o); frame_(w, *o[0], .07, .05, False, t=(1.3, 1.3, 1.2)); [w.box((0, .02, .82), (.88, .018, 1.58), m='bamboo', t=A3(.9, .82, .66))]
    n = 40 if not w.lod else 10; cc = A3(*st.pick((.86, .78, .60), (.45, .41, .33), (1, .8, .6)))
    for s in (-1, 1): X = np.linspace(.60, hx - .08, n); P = np.stack([np.c_[s * (X if v < .1 else (.60 + (X - .60) * (1 - .5 * v) + .42 * v)), y0 + .08 + .040 * np.sin(np.arange(n) * 1.5), np.full(n, zr(y0) - .22 - v * (zr(y0) - .28 - z))] for v in np.linspace(0, 1, 6)], 1); p = grid(P, 'cloth'); p = p if normals(p)[:, 1].sum() < 0 else p.flip(); w.add(p.tint(cc), p.mv(0, .006, 0).flip().tint(cc * .8))
    steelrail(w, (-hx + .03, yd + .03), (hx - .03, yd + .03), z, .80); [steelrail(w, (s * (hx - .03), yd + .03), (s * (hx - .03), y0 - .05), z, .80, ends=(False, True)) for s in (-1, 1)]
    with w.at(0, .55, z): w.box((0, 0, .008), (2.5, 1.9, .012), m='weave', t=A3(.95, .8, .65), b=.002); w.add(rock(5, 5 if not w.lod else 3, .30, .015, 'cloth', (1.4, 1.85, .16)).tint((.95, .92, .86)).mv(-.2, .05, .10)); w.add(rock(7, 5 if not w.lod else 3, .30, .03, 'cloth', (1.46, 1.05, .10)).tint(cush(w, 1)).mv(-.2, -.30, .17)); [cushion(w, a_, .68, .17, .46, (1, .98, .94), 0, .14) for a_ in (-.50, .12)]
    with w.at(.45, -1.75, z): lowtable(w, .75, .5, .30); cushion(w, .60, .1, 0, .42, cush(w, 1)); cushion(w, -.60, .0, 0, .42, cush(w, 2)); cup(w, .1, .05, .30, (.9, .85, .8)); jar(w, -.18, 0, .30, .06, .12)
    bulb(w, 0, .2, zr(.2) - .15, .55, lit=True); lantern(w, hx - .15, y0 - .35, zr(y0 - .3) - .16, .11, w.k != 'H', LAMP(w)); sandals(w, .1, y1 + .55, 0, 10, 2, .3)
    with w.at(0, y1 + 1.02, 0, 180): w.boxn([(0, .30 * i, .22 + .24 * i) for i in range(3)], (.95, .28, .04), t=(1.35, 1.3, 1.2)); [w.beam((s * .42, -.12, .04), (s * .42, .85, .85), .045, .10, t=(1.2, 1.15, 1.05)) for s in (-1, 1)]
    n = 26 if not w.lod else 8
    for s in (-1, 1): Y = np.linspace(-2.3, 2.2, n); w.boxn(np.c_[np.full(n, s * 2.42) + g.normal(size=n) * .02, Y, .34 + .05 * g.normal(size=n)], np.c_[np.full(n, .014), np.full(n, .055), .72 + .12 * g.random(n)], rots('x', g.normal(size=n) * 4), m='bamboo', t=np.array(SPB)[g.integers(0, 5, n)] * .85); w.beam((s * 2.40, -2.35, .48), (s * 2.40, 2.25, .46), .02, .035, m='bamboo', t=.8)
    P_ = lambda n, xa, xb, ya_, yb_: np.c_[xa + (xb - xa) * g.random(n), ya_ + (yb_ - ya_) * g.random(n), np.zeros(n)]
    flowerbed(w, P_(60, -2.3, 2.3, -3.55, -2.85), 'cosmos', (.55, .95)); flowerbed(w, P_(34, 1.75, 2.35, -2.6, 2.0), 'cosmos', (.5, .85)); flowerbed(w, P_(22, -2.35, -1.75, -2.4, 1.6), 'salvia', (.45, .65)); ferns(w, [(-1.2, -2.95, 0), (1.3, -2.95, 0), (2.0, 1.2, 0), (-2.0, .2, 0), (-2.1, 2.1, 0)], .36, ('bush', 'fern'))
    growth(w, np.c_[g.choice([-1, 1], 18) * (hx + ov - .1), ya + (yb - ya) * g.random(18), np.full(18, z + 2.0)], (.3, 1.3), r=.007); debris(w, -1.9, -2.6, 6, .7, 'bamboo'); return fin(w, .004 if st.k == 'N' else None, lean=(.05, -.02), sag=.0, H=4.2, col=(-2.3, -2.3, 2.5, .8))
@asset('MonJam_BambooHut_B', 'Mon Jam', 'กระท่อมไม้ไผ่ม่อนแจ่ม แบบ 2')
def monjamhutB(st):
    """Photograph: inside of a barrel-shaped bamboo hut of a Mon Jam camp, looking out to the farmed hills; the outside is inferred from it.
    1 the hut is one barrel: walls and roof are a single curve that comes in at the floor, about 3.4 m wide and 2.8 m high.
    2 skin of thin whole bamboo laid lengthwise, tight side by side, varnished red-brown and glossy inside, greyed outside.
    3 dark thick half-frames carry it; a strip of clear sheet along the ridge lets light in.
    4 front end closed by ochre-yellow canvas on a round frame, opened as a tall pointed teardrop, both sides tied back with cords.
    5 deck of grey boards in front, low, without a roof.
    6 bed with a chocolate-brown blanket on a boarded base, small cabinet of old planks, lamp of white bamboo weave, bare bulbs.
    7 red salvia and cosmos at the edge of the deck, as beside the guest walks of the ridge."""
    w = W(st, 22, t=(.92, .82, .74)); g = w.g; z = .72; y0, y1 = -1.25, 2.05; hx, H_ = 1.72, 2.78; HH = st.k == 'H'
    K_ = catmull(A3((1.18, .0), (1.52, .42), (1.70, 1.02), (1.60, 1.62), (1.18, 2.22), (.62, 2.62), (.0, 2.78)), 10); K_ = np.r_[K_, (K_[:-1] * [-1, 1])[::-1]]; L = np.linalg.norm(np.diff(K_, axis=0), axis=1).sum()
    deckb(w, -hx - .05, hx + .05, y0 - 1.55, y1 + .10, z, .14, .028, 'x', .55, None, t=(1.0, .97, .93)); [w.beam((*a, z - .08), (*b, z - .08), .03, .17, t=(1.4, 1.5, 1.55)) for a, b in (((-hx - .05, y0 - 1.55), (hx + .05, y0 - 1.55)), ((hx + .05, y0 - 1.55), (hx + .05, y1 + .1)), ((-hx - .05, y0 - 1.55), (-hx - .05, y1 + .1)), ((-hx - .05, y1 + .1), (hx + .05, y1 + .1)))]; [post(w, x, y, 0, z - .15, .13, True) for x in (-1.45, 0, 1.45) for y in (y0 - 1.35, y0, .5, y1 - .1)]
    n = round(L / (.052 * (1, 1.7, 4)[w.lod])); q = resample(K_, n); T_ = nz(np.gradient(q, axis=0)); sky = np.abs(q[:, 0]) < .27; r = L / n * .52
    for i, (x, zz) in enumerate(q):
        if sky[i] and q[i, 1] > 2: continue
        if HH and g.random() < .10: continue
        j = .04 * g.normal(size=2); a, b = (x + g.normal() * .006, y0 - .10 + j[0], z + zz + g.normal() * .006), (x + g.normal() * .006, y1 + .06 + j[1], z + zz + g.normal() * .006); c = A3(*[(.66, .42, .20), (.80, .54, .28), (.52, .33, .17), (.92, .68, .40), (.70, .60, .46)][g.integers(0, 5)]) * (.85 + .3 * g.random()); c = c * (.6 + .4 * np.clip(1 - zz / 5, 0, 1)) if False else c; w.add(pole(a, b, r * (.94 + .16 * g.random()), (7, 5, 4)[w.lod], .42 if not w.lod else 0, w.lod).tint(c * st.pick(1, .55, 1)))
    if True: P = np.stack([np.c_[np.full(9, x), np.linspace(y0 - .08, y1 + .04, 9), np.full(9, z + zz + .03)] for x, zz in ((-.32, 2.72), (-.16, 2.775), (0, 2.79), (.16, 2.775), (.32, 2.72))], 1); p = grid(P, 'vilfilm'); w.add(p if normals(p)[:, 2].sum() > 0 else p.flip())
    for y in (y0 + .02, y0 + 1.12, y0 + 2.2, y1 - .06): w.add(sweep(np.c_[K_[::3 if not w.lod else 8, 0] * .955, np.full(len(K_[::3 if not w.lod else 8]), y), z + K_[::3 if not w.lod else 8, 1] * .965], circ(.045, 8 if not w.lod else 4), 'oldwood').tint((.30, .24, .20)))
    for s in (-1, 1): w.beam((s * 1.20, y0 - .10, z + .05), (s * 1.20, y1 + .06, z + .05), .09, .10, t=(.8, .8, .8))
    CAN = A3(*st.pick((.93, .66, .28), (.46, .36, .20), (1, .7, .4)))
    m = 23 if not w.lod else 9; u = np.linspace(0, 1, m); zz = z + .02 + 2.56 * u; he = np.interp(zz - z, q[:n // 2 + 1, 1], np.abs(q[:n // 2 + 1, 0])) * .955 - .03; gap = 1.02 * np.interp(u, [0, .16, .30, .45, .70, .92, 1.], [1.02, .98, .86, .66, .33, .05, .0]); gap = np.minimum(gap, he - .04)      # teardrop opening
    for s in (-1, 1):
        k = 15 if not w.lod else 4; rows = []
        for v in np.linspace(0, 1, k): fd = np.interp(u, [0, .24, .34, .5, 1], [.045, .02, .012, .030, .008]); rows.append(np.c_[s * (gap + (he - gap) * v), np.full(m, y0 + .0) - fd * np.sin(v * np.pi * 7) * (1 - .55 * v), zz])
        p = grid(np.stack(rows, 1), 'cloth', np.stack(np.broadcast_arrays(u[:, None] * 2, np.linspace(0, 1, k)[None]), -1)); p = p if normals(p)[:, 1].sum() < 0 else p.flip(); w.add(p.tint(CAN), p.mv(0, .006, 0).flip().tint(CAN * A3(.85, .72, .55)))
        w.add(tube(np.c_[s * gap, np.full(m, y0 - .02), zz], .011, 5, 'cloth').tint(CAN * .8)); i = int(m * .27); w.add(strands([[(s * gap[i], y0 - .03, zz[i]), (s * (gap[i] + .14), y0 - .05, zz[i] + .02), (s * (he[i] - .02), y0 - .02, zz[i] + .10)]], .012, 'cloth', 5, CAN * .7), strands([[(s * (gap[i] + .02), y0 - .05, zz[i]), (s * (gap[i] + .03), y0 - .055, zz[i] - .16)], [(s * (gap[i] + .05), y0 - .05, zz[i]), (s * (gap[i] + .06), y0 - .055, zz[i] - .20)]], .007, 'cloth', 4, CAN * .7))
        for v in (.35, .72): w.add(tube([(s * (g0 + (h0 - g0) * v), y0 - .012, z0) for g0, h0, z0 in zip(gap[2:-1], he[2:-1], zz[2:-1])], .006, 4, 'cloth').tint(CAN * .72))
    w.add(sweep(np.c_[q[2:-2:2, 0] * .985, np.full(len(q[2:-2:2]), y0 - .10), z + q[2:-2:2, 1] * .99], rect(.05, .09, .01), 'bamboo').tint((.62, .46, .28)))          # round front frame
    with w.at(0, y1 - .02, z, 180): tp = lambda x: max(.05, float(np.interp(abs(x), np.abs(q[:n // 2 + 1, 0])[::-1][: n // 2 + 1 - int(np.argmax(np.abs(q[:n // 2 + 1, 0])))], q[:n // 2 + 1, 1][::-1][: n // 2 + 1 - int(np.argmax(np.abs(q[:n // 2 + 1, 0])))]))) - .10; o = [(-.42, .42, .02, 1.72)]; splitwall(w, -1.55, 1.55, .02, tp, 0, o, t=(.78, .62, .44)); frame_(w, *o[0], .07, .06, False); w.box((0, .02, .86), (.82, .02, 1.68), m='bamboo', t=A3(.72, .55, .36))
    with w.at(.15, .85, z):
        w.box((0, 0, .13), (1.75, 2.0, .24), t=(1.3, 1.25, 1.1)); w.add(rock(5, 5 if not w.lod else 3, .30, .015, 'cloth', (1.66, 1.92, .22)).tint((1.0, .98, .92)).mv(0, 0, .36)); w.add(rock(7, 5 if not w.lod else 3, .30, .03, 'cloth', (1.76, 1.45, .13)).tint((.20, .095, .075)).mv(0, -.24, .45)); [cushion(w, a_, .70, .45, .55, (1, .98, .94), 0, .16) for a_ in (-.40, .40)]; [w.add(tube([(a_, -.45, .54), (a_ + .30, -.40, .545)], .055, 9, 'cloth').tint((.16, .08, .07))) for a_ in (-.32, .02)]
    with w.at(1.02, -.62, z, -90): w.box((0, 0, .25), (.55, .40, .48), t=(1.7, 1.55, 1.3)); w.boxn([(0, -.205, .13 + .12 * i) for i in range(4)], (.53, .012, .112), t=(1.9, 1.7, 1.35), j=.3); jar(w, .12, 0, .50, .06, .13); cup(w, -.12, .02, .50, (.9, .9, .88))
    w.add(lathe([(.05, .20), (.16, .17), (.25, .08), (.27, .0), (.255, .0), (.235, .07), (.15, .155), (.05, .185)], 22 if not w.lod else 10, 'weave', cap=False).tint((1.3, 1.28, 1.2)).mv(.35, .4, z + 2.12)); bulb(w, .35, .4, z + 2.62, .40, lit=True); bulb(w, -.55, -.3, z + 2.45, .30, lit=w.k != 'H'); w.box((.0, -.35, z + .006), (1.9, .75, .010), m='weave', t=A3(.9, .72, .6), b=0)
    with w.at(-1.0, y0 - .85, z, 24): w.boxn([(0, -.02, .36)], (.56, .52, .03), t=(1.7, 1.55, 1.3)); w.box((0, .26, .62), (.56, .03, .46), rotm('x', -14), t=(1.7, 1.55, 1.3)); [w.beam((a_ * .25, -.22 + .48 * b_, 0), (a_ * .25, .22 - .40 * b_, .38), .03, .03, t=(1.4, 1.3, 1.1)) for a_ in (-1, 1) for b_ in (0, 1)]
    with w.at(.95, y0 - .95, z): stool(w, 0, 0, 0, .19, .40); cup(w, .03, .02, .40, (.9, .85, .8))
    with w.at(.0, y0 - 1.55 - .55, 0): w.boxn([(0, .14 + .26 * i, .20 + .22 * i) for i in range(2)], (1.1, .26, .04), t=(1.5, 1.6, 1.7)); [w.beam((s * .48, -.05, .05), (s * .48, .52, z - .10), .045, .10, t=(1.3, 1.4, 1.45)) for s in (-1, 1)]
    P_ = lambda n, xa, xb, ya_, yb_: np.c_[xa + (xb - xa) * g.random(n), ya_ + (yb_ - ya_) * g.random(n), np.zeros(n)]
    flowerbed(w, P_(46, -2.5, -.75, -3.55, -2.95), 'salvia', (.5, .75)); flowerbed(w, P_(46, .75, 2.5, -3.55, -2.95), 'salvia', (.5, .75)); flowerbed(w, P_(24, 1.95, 2.45, -2.6, 1.6), 'salvia', (.45, .7)); flowerbed(w, P_(24, -2.45, -1.95, -2.6, 1.6), 'cosmos', (.5, .8)); ferns(w, [(-2.1, 2.2, 0), (2.1, 2.2, 0), (0, 2.5, 0)], .4, ('bush', 'fern')); sandals(w, .1, y0 - .35, z, 0, 2, .3)
    if HH: growth(w, np.c_[(g.random(26) - .5) * 2.6, y0 + (y1 - y0) * g.random(26), np.full(26, z + 2.3)], (.4, 1.7)); moss(w, np.c_[(g.random(30) - .5) * 2.4, y0 + (y1 - y0) * g.random(30), np.full(30, z + 2.45)], .14, flat=.4)
    return fin(w, .004 if st.k == 'N' else None, lean=(-.045, .02), sag=.0, H=4, col=(1.9, -1.9, 2.4, .6))
def crookrail(w, a, b, h=.98, post=1.55, c=(.40, .46, .52), rails=(.36, .66, 1.), ends=(True, True), sag=.05):
    """rail of peeled crooked branches on thin blue-grey posts"""
    a, b = A3(*a), A3(*b); L = np.linalg.norm(b - a); n = max(1, round(L / post)); X = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]; g = w.g; Q = X[(0 if ends[0] else 1):(len(X) if ends[1] else -1)]; w.boxn(Q + [0, 0, h / 2 - .1], (.062, .062, h + .26), m='paint', t=np.asarray(c), j=.12, b=.006)
    for f in rails:
        for p, q in zip(X[:-1], X[1:]):
            if w.k == 'H' and g.random() < .22: continue
            m = 7 if not w.lod else 3; u = np.linspace(-.06, 1.06, m); P = p + (q - p) * u[:, None] + [0, 0, h * f] + np.c_[g.normal(size=m) * .012, g.normal(size=m) * .012, g.normal(size=m) * .018 - sag * np.sin(np.pi * np.clip(u, 0, 1)) * .4 + g.normal() * .02]; w.add(tube(catmull(P, 3) if not w.lod else P, .021 + .007 * g.random(), (8, 5, 4)[w.lod], 'bark').tint(np.array((1.75, 1.45, 1.05)) * (.8 + .4 * g.random())))
@asset('MonJam_Terrace', 'Mon Jam', 'ลานชมวิวม่อนแจ่ม')
def monjamterrace(st):
    """Photographs: view walk on the ridge between beds of red salvia; terrace of the restaurant with bamboo screens and slatted tables.
    1 walk and platforms in short level stretches, each a hand's breadth higher than the last.
    2 floor of flattened bamboo and thin slats laid crosswise, bleached pink-grey, uneven ends.
    3 slim square posts painted blue-grey, standing free on the slope with single raking struts.
    4 rails of peeled crooked branches, three to a side, never straight, joints lapped at the posts.
    5 long tables and benches with tops of split bamboo on thin black steel legs.
    6 end screens of split bamboo set upright between bamboo poles, one of plaited strips.
    7 dense beds of red salvia run along the lower side, right up to the floor.
    8 clay pots with small flowers stand along the rail."""
    w = W(st, 23, t=(1.12, 1.05, .96)); g = w.g; hx, y0, y1 = 4.6, -1.7, 1.7; BG = A3(.40, .46, .52); Z = (1.78, 1.92, 2.06); E = (-hx, -1.55, 1.55, hx); lv = lambda x: Z[0] if x < E[1] else Z[1] if x < E[2] else Z[2]
    for a, b, z in zip(E[:-1], E[1:], Z):
        n = max(2, round((b - a) / (.062 * (1, 1.8, 6)[w.lod]))); x = a + (np.arange(n) + .5) / n * (b - a); kp = np.ones(n, bool) if st.k != 'H' else g.random(n) > .09; w.boxn(np.c_[x, g.normal(size=n) * .03, z - .010 + g.normal(size=n) * .003][kp], np.c_[np.full(n, (b - a) / n - .004), y1 - y0 + .10 + .10 * g.random(n), np.full(n, .016)][kp], rots('z', g.normal(size=n) * .5)[kp], m='bamboo', t=(np.array(SPB)[g.integers(0, 5, n)] * A3(1.08, .96, .90) * (.8 + .3 * g.random((n, 1))))[kp], b=.004)
        for y in np.linspace(y0 + .10, y1 - .10, 5): w.beam((a, y, z - .06), (b, y, z - .06), .05, .08, t=(.95, .9, .85))
        for x in (a + .10, (a + b) / 2, b - .10):
            w.beam((x, y0 - .02, z - .15), (x, y1 + .02, z - .15), .06, .10, t=(.9, .85, .8))
            for y in (y0 + .10, 0, y1 - .10): w.box((x, y, (z - .2) / 2), (.075, .075, z - .2), m='paint', t=BG, b=.006, j=.12); w.add(cyl(.13, .13, .10, 12 if not w.lod else 6, .02, 'concrete').tint((.72, .69, .63)).mv(x, y, 0))
        w.box(((a + b) / 2, y0 - .04, z - .08), (b - a, .025, .12), t=(1.4, 1.3, 1.15))
        crookrail(w, (a + .04, y0 + .02, z), (b - .04, y0 + .02, z))
    q = [(a + .10, (a + b) / 2, b - .10) for a, b in zip(E[:-1], E[1:])]
    for (xa, xb), z, yy in (((q[0][0], q[0][1]), Z[0], y0 + .10), ((q[1][1], q[1][0]), Z[1], y0 + .10), ((q[2][1], q[2][2]), Z[2], y0 + .10), ((q[0][1], q[0][0]), Z[0], y1 - .10), ((q[1][1], q[1][2]), Z[1], y1 - .10), ((q[2][2], q[2][1]), Z[2], y1 - .10)): w.beam((xa, yy, .22), (xb, yy, z - .34), .045, .045, m='paint', t=BG)   # braces: from the foot of one post to the head of the next
    crookrail(w, (-hx + .04, y0 + .05, Z[0]), (-hx + .04, y1 - .05, Z[0]), ends=(False, True)); crookrail(w, (-hx + .04, y1 - .02, Z[0]), (1.4, y1 - .02, Z[0] + .10), ends=(False, True))
    def ttable(x, y, z, L=1.7):                                                # slatted table with two benches
        with w.at(x, y, z):
            for wd_, h, yy in ((.62, .72, 0), (.26, .42, -.56), (.26, .42, .56)):
                k = round(wd_ / (.052 * (1, 2, 4)[w.lod])); q = (np.arange(k) + .5) / k * wd_ - wd_ / 2; w.boxn(np.c_[g.normal(size=k) * .012, q + yy, np.full(k, h - .01)], np.c_[np.full(k, L) + .03 * g.random(k), np.full(k, wd_ / k - .006), np.full(k, .016)], m='bamboo', t=np.array(SPB)[g.integers(0, 5, k)] * .92, b=.004); w.boxn([(s * (L / 2 - .15), yy, h - .035) for s in (-1, 1)], (.03, wd_ - .04, .03), m='steel', t=A3(.13, .13, .14)); w.boxn([(s * (L / 2 - .15), yy + q_ * (wd_ / 2 - .04), h / 2 - .02) for s in (-1, 1) for q_ in (-1, 1)], (.026, .026, h - .04), m='steel', t=A3(.13, .13, .14))
            if w.k != 'H' and w.lod < 2: jar(w, .1, .04, .72, .055, .11); [cup(w, a_, b_, .72, (.92, .88, .8)) for a_, b_ in ((-.45, -.15), (.48, .14), (-.35, .17))]
    ttable(-3.1, .10, Z[0]); ttable(0., -.35, Z[1]); ttable(3.05, -.35, Z[2])
    with w.at(hx - .06, 0, Z[2], 90):                                           # screens at the high end
        splitwall(w, y0 + .10, -.10, .02, 2.05, 0, (), .06, (.98, .92, .82)); matwall(w, .85, y1 - .10, .02, 2.0, step=.8); [bam(w, (x, -.03, -.1), (x, -.03, 2.25), .040) for x in (y0 + .08, -.08, .83, y1 - .08)]; bam(w, (y0, -.04, 2.12), (y1, -.04, 2.12), .036)
    for x in (1.62, hx - .08): bam(w, (x, y1 - .08, Z[2]), (x, y1 - .08, Z[2] + 2.35), .038); bam(w, (x, y0 + .10, Z[2]), (x, y0 + .10, Z[2] + 2.65), .038)
    with w.at((1.62 + hx) / 2, y0 - .35, 0, 90): S = Slope(w, [(0, Z[2] + 2.72), (y1 - y0 + .7, Z[2] + 2.22)], -(hx - 1.62) / 2 - .30, (hx - 1.62) / 2 + .30, 9, .3); splitroof(w, S, .85, t=(.92, .88, .80)); [w.add(pole(tuple(S.P(np.array([.03]), a, -.045)[0]), tuple(S.P(np.array([S.L - .03]), a, -.045)[0]), .030, 8, .4, w.lod)) for a in np.linspace(-1.6, 1.6, 6)]; [w.add(pole(tuple(S.P(np.array([b]), -1.72, -.09)[0]), tuple(S.P(np.array([b]), 1.72, -.09)[0]), .034, 8, .4, w.lod)) for b in (.45, S.L - .45)]
    string(w, [(-hx + .1, y0 + .1, Z[0] + 1.02), (-3.1, y0 + .1, Z[0] + 2.0), (-1.4, y0 + .1, Z[1] + 1.9), (1.6, y0 + .1, Z[2] + 2.55)], 14); bam(w, (-3.1, y0 + .06, Z[0]), (-3.1, y0 + .06, Z[0] + 2.1), .03)
    lantern(w, 3.0, y0 + .1, Z[2] + 2.55, .11, True, LAMP(w), .12)
    for x in np.linspace(-4.2, 4.2, 11): pot(w, x, y0 + .22, lv(x), .30, 'bush') if abs(x + 3.1) > .2 else None
    with w.at(2.2, y1 + .02, Z[2]): w.boxn([(0, .16 + .28 * i, -.20 - .22 * i) for i in range(3)], (1.2, .27, .035), t=(1.4, 1.3, 1.15)); [w.beam((q * .55, .0, -.12), (q * .55, .98, -.86), .05, .16) for q in (-1, 1)]; sandals(w, -.3, -.28, 0, 180, 3, .28)
    P_ = lambda n, xa, xb, ya_, yb_: np.c_[xa + (xb - xa) * g.random(n), ya_ + (yb_ - ya_) * g.random(n), np.zeros(n)]
    flowerbed(w, P_(230, -4.8, 4.8, -2.75, -1.75), 'salvia', (.65, 1.10)); flowerbed(w, P_(40, -4.6, 4.6, -1.7, -.6), 'salvia', (.5, .8)); ferns(w, np.c_[P_(12, -4.6, 4.6, -.6, 1.5)[:, :2], np.zeros(12)], .45, ('bush', 'fern', 'blade')); growth(w, np.c_[(g.random(20) - .5) * 2 * hx, np.full(20, y0), np.full(20, 1.8)], (.3, 1.4)); debris(w, 3.4, y0 - .5, 8, .9); return fin(w, .004 if st.k == 'N' else None, lean=(0, -.02), sag=.0, H=4, col=(hx + .2, y0 - .2, 3.2, .8))
# ================================================================== countryside
def ricetuft(w, C, h=.26, t=(.62, .95, .36), nb=8, wd=.0042, spread=.20, lean=5., k=3):
    """seedlings of rice in the water: slim upright blades that leave one point, only the tips bend over"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C); g = w.g
    if not n: return
    if w.lod: C = C[::(3, 9)[w.lod - 1]]; n = len(C)
    nb = (nb, 5, 3)[w.lod]; wd = wd * (1, 2.2, 5)[w.lod]; k = (k, 2, 1)[w.lod]
    def unit(sd):
        q = np.random.default_rng(sd + 40); o = []; u = np.linspace(0, 1, k + 1)
        for i in range(nb): a = i * 2.4 + q.random(); r = spread * (.35 + 1.1 * q.random()); d = np.array([math.cos(a), math.sin(a)]); b = a + 1.2 * q.normal(); s_ = np.array([math.cos(b), math.sin(b), 0]); ln = .62 + .45 * q.random(); bend = .10 + .34 * q.random(); c = np.c_[d[None] * (.02 + r * u[:, None] + bend * r * 1.6 * u[:, None] ** 3), ln * (u - bend * .5 * u ** 4)]; ww = wd * np.interp(u, [0, .35, .75, 1], [.8, 1., .72, .04])[:, None] / h; P = np.stack([c + s_ * ww, c - s_ * ww], 1); p = grid(P, 'villeaf', np.stack([np.stack([u * .9 + .05, 0 * u + .42], 1), np.stack([u * .9 + .05, 0 * u + .58], 1)], 1)); o += [p, p.flip()]
        return join(o)
    v = g.integers(0, 5, n)
    for i in range(5):
        e = v == i
        if e.any(): w.add(arr(unit(i), rots('z', g.random(n)[e] * 360) @ rots('x', g.normal(size=n)[e] * w.st.pick(lean, 18, 2)), C[e], (h * (.78 + .44 * g.random(n)))[e, None] * np.ones((1, 3)), w.tn(n, .20, np.asarray(t) / w.t0)[e]))
def bankgrass(w, C, h=.16, t=(.60, .78, .36)):
    """tufts of wild grass on an earth bank: half green, half dry"""
    C = np.asarray(C, float).reshape(-1, 3); g = w.g; k = g.random(len(C)) < w.st.pick(.62, .25, 1); ricetuft(w, C[k], h, w.st.pick(t, (.44, .46, .24), t), 9, .0036, .75, 14); ricetuft(w, C[~k], h * 1.1, w.st.pick((1.05, .90, .48), (.62, .52, .32), t), 8, .0032, .85, 18)
@asset('RiceTerrace_A', 'Countryside', 'นาขั้นบันได แบบ 1')
def riceterrace(st):
    """Photographs: Commons "Rice fields Chiang Mai", "Rice terrace at Ban Mae Klang Luang", "Rice fields near Doi Inthanon NP".
    1 low steps, about 40 cm each, that follow the hill like contour lines; no two of the same width.
    2 rice knee-high and so dense that the leaves of all plants touch: one soft light green cushion with faint rows.
    3 banks a hand and a half wide, round, trodden; short thin grass, brown mud bare in patches and on the outer face; long bends, so that a field is 80 cm wide here and 2.5 m there.
    4 still water mirrors the sky: a narrow strip behind each bank, and between the rows of the two fields that were planted last.
    5 a bamboo pipe through the bank lets a thread of water down to the next field.
    8 x 8 m rising 2.1 m towards +y in five fields. The bank lines meet at the left and right edge, so modules repeat sideways; the next row starts 2.1 m higher. All sides run 60 cm below the ground."""
    w = W(st, 61); g = w.g; S_ = 8.; nl = 5; dz = 2.1 / nl; H = st.k == 'H'; A_, B_ = (0, -.62, -1.45, -1.50, -.10), (0, .16, .30, .90, .50)
    def c(i, x): p = np.asarray(x) / S_ + .5; s1 = .5 - .5 * np.cos(2 * np.pi * p); return -S_ / 2 + S_ * i / nl + A_[i] * s1 + B_[i] * np.sin(4 * np.pi * p) * s1
    n = (84, 40, 16)[w.lod]; X, Y = np.meshgrid(np.linspace(-S_ / 2, S_ / 2, n + 1), np.linspace(-S_ / 2, S_ / 2, int(n * 2.1) + 1), indexing='ij'); ed = np.clip((S_ / 2 - np.abs(X)) / .8, 0, 1); no = vnoise(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()], 1.3, 6, 3).reshape(X.shape) * ed
    if w.lod == 0:
        for i in range(1, nl): d = Y - c(i, X); Y = Y - .50 * d * np.exp(-(d / .42) ** 2)
    f = st.pick(.21, .26, .2); lev = lambda x, y: sum(dz * sstep(-f, f * .35, y - c(i, x)) for i in range(1, nl)); bm = lambda x, y: np.maximum.reduce([np.exp(-(np.clip(np.abs(y - c(i, x) - .11) - .025, 0, 9) / .070) ** 2) for i in range(nl)]); zg = lambda x, y: .10 + lev(x, y) + .150 * bm(x, y)
    Z = .10 + lev(X, Y) + .150 * bm(X, Y) * (1 + .35 * no) + .03 * no; gr = np.maximum.reduce([sstep(-.23, -.12, Y - c(i, X)) * sstep(.28, .17, Y - c(i, X)) for i in range(nl)]) * (1 - .9 * bald(X, Y)); paddies(w, X, Y, Z, -.6, gr); zw = [.10 + dz * i + .055 for i in range(nl)]; young = (0, 3)
    xs = np.linspace(-S_ / 2, S_ / 2, (33, 17, 9)[w.lod])
    for i in range(nl):
        a = c(i, xs) + .05; b = c(i + 1, xs) - .06 if i < nl - 1 else np.full(len(xs), S_ / 2); v = np.linspace(0, 1, 5 if not w.lod else 2)[None]; P = np.stack([np.broadcast_to(xs[:, None], (len(xs), v.shape[1])), a[:, None] * (1 - v) + b[:, None] * v, 0 * v + np.full((len(xs), 1), zw[i])], -1); pondsheet(w, P, st.pick((1, 1, 1), (.8, .9, .8), (.7, 1.1, 1.2)))
        yo = i in young; sp, sq = (.125, .225) if yo else (.175, .185); gx, gj = [q_.ravel() for q_ in np.meshgrid(np.arange(-S_ / 2 + sp / 2, S_ / 2, sp), np.arange(0, 14), indexing='ij')]; y0 = c(i, gx) + .36; hi = (c(i + 1, gx) - .20 if i < nl - 1 else S_ / 2 - .05); gy = y0 + gj * sq + .06 * np.sin(gx * 1.3 + i); k = (gy < hi) & (g.random(len(gx)) > st.pick(.02, .50, 0)); m = int(k.sum()); C = np.c_[gx[k] + g.normal(size=m) * .022, gy[k] + g.normal(size=m) * .022, np.full(m, zw[i] - .02)]; ricehill(w, C, st.pick((.30, .40, .45, .28, .43)[i], .36, .4), st.pick(((1.20, 1.60, .95), (1.30, 1.72, .92), (1.18, 1.62, .95), (1.24, 1.66, .95), (1.22, 1.66, .92))[i], (.85, .66, .55), (.9, 1, 1)), *((8, .0075, .15) if yo else (13, .011, .30)), dry=st.pick(.01, .6, 0))
    m = (3000, 1500, 240)[w.lod]; j = g.integers(0, nl, m); x = (g.random(m) - .5) * S_ * .985; d = np.where(g.random(m) < .70, .02 + .20 * g.random(m), -.24 + .26 * g.random(m)); y = np.choose(j, [c(i, x) for i in range(nl)]) + d; k = (np.abs(y) < S_ / 2 - .03) & (g.random(m) > .96 * bald(x, y)); le = np.interp(d, [-.24, -.14, .0, .10, .22], [30, 44, 30, 4, -14]); x, y, le = x[k], y[k], le[k]; turf(w, np.c_[x, y, zg(x, y)], .10, lean=le)
    for i, x in ((1, -1.7), (3, -2.6), (4, .9)): spout(w, x, float(c(i, x)) - .02, zw[i] + .02, zw[i - 1]) if not H or i != 3 else None
    if H: growth(w, np.c_[(g.random(20) - .5) * S_ * .9, c(2, 0) + g.normal(size=20) * 1.6, np.full(20, 1.0)], (.2, .6))
    phang(w, 1.1, float(c(1, 1.1)) + .11, float(zg(np.array([1.1]), np.array([float(c(1, 1.1)) + .11]))[0]) + .004); return fin(w, 0, age=.6, floor=-.6)
@asset('RiceField_Bank', 'Countryside', 'คันนา')
def ricebank(st):
    """Photograph: Commons "Rice fields near Doi Inthanon NP" (flat fields south of Chiang Mai).
    1 low earth bank, hardly a foot wide on top, round; short thin grass with patches of bare mud, never straight.
    2 rice on both sides in rows a hand and a half apart that wander a little, plants thin and upright, of slightly different height.
    3 shallow still water between the rows and along the bank mirrors the sky.
    4 grey-brown wet earth (#6d5a40), pale where it dried on top.
    5 a bamboo pipe under the path lets water pass.
    4 m along x, water on both sides; the sides run 50 cm below the ground."""
    w = W(st, 62); g = w.g; L = 4.; hy = 1.5; nx, ny = ((56, 60), (18, 22), (6, 10))[w.lod]; X, Y = np.meshgrid(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(-hy, hy, ny + 1), indexing='ij'); Y = Y * (.55 + .45 * np.abs(Y / hy)) if not w.lod else Y; q_ = lambda x, y: vnoise(np.c_[np.ravel(x), np.ravel(y), 0 * np.ravel(x)], 1.5, 6, 3).reshape(np.shape(x)) * np.clip((L / 2 - np.abs(x)) / .5, 0, 1); cy = lambda x: .09 * q_(x * .8, 0 * x); zg = lambda x, y: .165 + (.275 + .05 * q_(x, y * .3)) * sstep(.27, .11, np.abs(y + cy(x))) * (1 - .08 * np.exp(-((y + cy(x)) / .06) ** 2)) + .02 * q_(x * 2, y * 2); Z = zg(X, Y); d = np.abs(Y + cy(X)); gr = sstep(.02, .08, d) * sstep(.29, .20, d) * (1 - .9 * bald(X, Y)); paddies(w, X, Y, Z, -.5, gr)
    for s in (-1, 1):
        P = np.stack([*np.meshgrid(np.linspace(-L / 2, L / 2, 9), [s * .13, s * hy], indexing='ij'), np.full((9, 2), .235)], -1); pondsheet(w, P, st.pick((1, 1, 1), (.8, .9, .8), (.7, 1.1, 1.2))); sp = .125; gx, gy = [v.ravel() for v in np.meshgrid(np.arange(-L / 2 + sp / 2, L / 2, sp), np.arange(.42, hy - .04, .23), indexing='ij')]; gy = gy + .035 * np.sin(gx * 1.9 + gy * 3 + s); k = g.random(len(gx)) > st.pick(.02, .50, 0); m = int(k.sum()); ricehill(w, np.c_[gx[k] + g.normal(size=m) * .02, s * gy[k] + g.normal(size=m) * .02, np.full(m, .21)], st.pick(.34, .34, .4), st.pick((1.22, 1.62, .95), (.85, .66, .55), (.9, 1, 1)), 9, .008, .15, dry=st.pick(.01, .6, 0))
    m = (1100, 520, 90)[w.lod]; x = (g.random(m) - .5) * L * .985; y = np.where(g.random(m) < .5, -1, 1) * (.02 + .21 * g.random(m) ** .8); k = g.random(m) > .96 * bald(x, y); x, y = x[k], y[k]; d = y; y = y - cy(x); turf(w, np.c_[x, y, zg(x, y)], .095, lean=np.where(d < 0, 1, -1) * 24. * (np.abs(d) > .12)); m = 40; litter(w, np.c_[(g.random(m) - .5) * L * .9, g.normal(size=m) * .05, np.full(m, .43)], .05)
    w.add(pole((.6, -.40, .27), (.63, .40, .31), .045, 10, .4, w.lod).tint(np.array((.92, .88, .80)) / w.t0)); stones(w, [(-1.2, .22, .28), (-1.35, .27, .24), (1.4, -.23, .26)], [(.20, .16, .13), (.14, .12, .10), (.18, .18, .12)], 'streamrock'); phang(w, .25, float(-cy(np.array([.25]))[0]), float(zg(np.array([.25]), np.array([float(-cy(np.array([.25]))[0])]))[0]) + .004); return fin(w, 0, age=.6, floor=-.5)
@asset('WaterWheel', 'Countryside', 'หลุกวิดน้ำไม้ไผ่')
def waterwheel(st):
    """No photograph of a Chiang Mai wheel was free to see; built after the usual form of the noria of the north (luk wit nam).
    1 about 4.4 m across, only bamboo and rope: crossed spokes in two planes that meet in a wooden hub.
    2 paddles of plaited bamboo between the rims.
    3 slanted bamboo tubes on the rim tip into the wide head of a high trough of half a big bamboo; it leads the water away to +x, down inside a closed bamboo, into a small basin; nothing falls through the air.
    4 frames of raking poles carry the axle, stakes guide the water below.
    5 old bamboo: silver grey above, dark and mossy where it goes through the water."""
    w = W(st, 64, t=(.90, .84, .74)); g = w.g; k = st.pick(1, 1, 1.35); R = 2.2; zc = 2.42; n = st.pick(20, 20, 12); wd = .62; ja = st.k == 'H'; miss = lambda i: ja and i in (0, 1, 2, 19, 9, 10); A = np.arange(n) * 2 * np.pi / n + .1; pt = lambda a, r, x: (x, math.cos(a) * r, zc + math.sin(a) * r)
    w.add(pole((-.95, 0, zc), (.95, 0, zc), .085 * k, 14, 0, w.lod, 'oldwood')); [w.add(lathe([(.10 * k, -.05), (.17 * k, -.04), (.17 * k, .04), (.10 * k, .05)], 14, 'oldwood').rot('y', 90).mv(x, 0, zc)) for x in (-wd / 2 + .02, wd / 2 - .02)]
    for i, a in enumerate(A):
        if miss(i): continue
        for s in (-1, 1): w.add(pole(pt(a + .22 * s, .16, s * (wd / 2 - .05)), pt(a, R + .12, s * .06), .021 * k, 7, .45, w.lod))
    for x, r in ((-.17, R * .62), (.17, R * .62), (-.30, R), (.30, R), (0, R * .985)):
        a = np.linspace(0, 2 * np.pi, 49)[:-1]
        if ja: a = np.linspace(.9, 2 * np.pi * .93, 40)
        w.add(sweep(np.c_[np.full(len(a), x), np.cos(a) * r, zc + np.sin(a) * r], circ(.019 * k, 6), 'bamboo', closed=not ja, up=(1, 0, .01)))
    for i, a in enumerate(A):
        if miss(i): continue
        T = np.array([0, -math.sin(a), math.cos(a)]); N = np.array([0, math.cos(a), math.sin(a)]); c = np.array(pt(a, R - .16, 0)); M = np.stack([[1, 0, 0], N, T], 1); [w.add(pole(c + N * q - [.40, 0, 0], c + N * q + [.40, 0, 0], .012 * k, 6, 0, w.lod)) for q in (-.20, .20)]; w.boxn([c], [(.74, .40, .014)], [M], m='weave', t=(1, .9, .75), b=.002)
        b = np.array(pt(a + .11, R + .03, 0)); d = nz(np.array([.86, 0, 0]) + T * .30 + N * .10); w.add(pole(b - d * .30, b + d * .30, .045 * k, 9, .28, w.lod))       # water tubes, open at the trough side
    for s in (-1, 1):                                                          # frames that carry the axle
        x = s * .78
        for y in (-.62, .62): bam(w, (x + s * .1236, y * 1.825, -.70), (x, y * .12, zc + .55), .062)          # every foot stands 70 cm deep: the wheel is made for water, about 35 cm over z = 0
        bam(w, (x, -1.0, .75), (x, 1.0, .75), .045); bam(w, (x - s * .12, -.45, zc - .10), (x - s * .12, .45, zc - .10), .055); lash(w, (x, 0, zc + .30), (0, 0, 1), .10); bam(w, (x + s * 1.225, .0, -.70), (x, 0, zc), .045); lash(w, (x, .35, zc - .1), (0, 0, 1), .07)
    zt = zc + R - .42; yT = -.62; [bam(w, (.55, y, -.70), (.55, y, zt + .12), .045) for y in (-1.25, .25)]; bam(w, (.55, -1.35, zt - .10), (.55, .35, zt - .10), .04); u = np.linspace(0, np.pi, 9)     # trough, half a big bamboo, leads away along +x
    for f, r in ((1, .13 * k), (-1, .115 * k)): P = np.stack([np.c_[np.full(9, x), yT + np.cos(u) * r, zt + .06 - np.sin(u) * r - (x - .4) * .06] for x in np.linspace(.40, 3.6, 5)], 1); q = grid(P, 'bamboo', np.stack(np.broadcast_arrays(np.linspace(0, 3.2, 5)[None], u[:, None] * .12), -1)); d = (normals(q) * np.c_[0 * q.v[:, :2], -np.ones(len(q.v))]).sum() * f; w.add(q if d > 0 else q.flip())
    P = np.array([[[x, yT + s * .10 * k, zt + .035 - (x - .4) * .06] for s in (-1, 1)] for x in np.linspace(.45, 3.58, 6)]); q = grid(P, 'water'); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint((1.6, 1.7, 1.7))) if not ja else None
    # wide head of the trough: boards that catch what the tubes tip out; at the far end the water goes down inside a closed bamboo into the ditch
    w.boxn([(.55, yT, zt + .035), (.55, yT - .37, zt + .10), (.55, yT + .37, zt + .10), (.375, yT, zt + .085)], [(.36, .74, .018), (.36, .018, .15), (.36, .018, .15), (.018, .74, .11)], m='oldwood', t=(1.15, 1.1, 1.0)); xe, ze = 3.60, zt + .02 - 3.2 * .06; bam(w, (xe - .05, yT, ze - .10), (xe + .33, yT + .02, .14), .072); lash(w, (xe + .02, yT, ze - .50), (.1, 0, -1), .078)
    if st.k == 'N':
        for i, a in enumerate(A):                                              # thin dribbles from the tubes that stand over the trough, straight down into it
            T = np.array([0, -math.sin(a), math.cos(a)]); N = np.array([0, math.cos(a), math.sin(a)]); M = np.array(pt(a + .11, R + .03, 0)) + nz(np.array([.86, 0, 0]) + T * .30 + N * .10) * .30
            if M[2] > zc and abs(M[1] - yT) < .36: trickle(w, [(M[0] + .01, M[1], M[2] - .03), (M[0] + .07, M[1], M[2] - .07), (M[0] + .115, M[1], M[2] - .17), (M[0] + .13, M[1], zt + .05)], .035, i, .05)
        trickle(w, [(xe + .33, yT + .02, .17), (xe + .38, yT + .02, .15), (xe + .43, yT + .02, .06)], .08, 4, .05); V.pool(w, xe + .46, yT, .52, .42, .055, 3); shore(w, xe + .46, yT, .52, .42, .055, 3); soft(w, F.splash(st, (xe + .44, yT, .06), .10, .05, 15, n=(3, 2, 1)[w.lod]))
    for x in (1.7, 3.2): bam(w, (x, yT - .545, -.70), (x, yT + .12, zt - .02), .04); bam(w, (x, yT + .545, -.70), (x, yT - .12, zt - .02), .04); lash(w, (x, yT, zt - .16), (0, 0, 1), .07)
    m = 26; C = np.c_[g.normal(size=(m, 2)) * [1.0, 1.3], .06 + .06 * g.random(m)]; s = .18 + .32 * g.random(m) ** 1.6; boulders(w, np.c_[C, s * 1.5, s * 1.25, s * .95, g.random(m) * 360], .05, n=(5, 2, 1)[w.lod], seed=3); [bam(w, (x, y - .02, -.55), (x, y + .03, .75 + .2 * g.random()), .028) for x in (-1.25, 1.25) for y in np.linspace(-2.0, 2.0, 7)]; bam(w, (-1.25, -2.1, .62), (-1.25, 2.1, .62), .022); bam(w, (1.25, -2.1, .62), (1.25, 2.1, .62), .022)
    growth(w, [pt(a, R * .9, .1 * (-1) ** i) for i, a in enumerate(A[1:9])], (.3, 1.4), r=.008); q_ = np.random.default_rng(9).random((16, 2)); moss(w, np.c_[np.cos(q_[:, 0] * 6.28) * (.5 + .9 * q_[:, 1]), np.sin(q_[:, 0] * 6.28) * (.6 + 1.1 * q_[:, 1]), np.full(16, .012)], .12); phang(w, .95, -1.9, 0); return fin(w, .004 if st.k == 'N' else None, lean=(.05, .03), H=4.6, floor=st.pick(-.72, -.72, 0.))
@asset('IrrigationSluice', 'Countryside', 'ประตูน้ำเหมืองฝาย')
def sluice(st):
    """No photograph found; built after the usual sluice of the village channels of the north (mueang fai).
    1 grey concrete piers, stained dark to the water line, sharp formwork edges, moss at the foot.
    2 board gate between steel channels, lifted by a screw with a small painted hand wheel.
    3 foot planks across, wet and dark; brown water, white where it falls through.
    4 rough stones and grass along both sides."""
    w = W(st, 65); g = w.g; k = w.th; ch = 1.5; L = 3.6; zh, zl = .62, .20; ct = (.78, .76, .70)
    for s in (-1, 1): w.box((s * (ch / 2 + .16), 0, .48), (.32, L, .96), m='concrete', t=ct, b=.02 * st.bev); w.box((s * (ch / 2 + .19), 0, .98), (.42, L + .04, .09), m='concrete', t=np.array(ct) * 1.05, b=.015 * st.bev); w.box((s * (ch / 2 + .14), 0, 1.05), (.34, .46, 2.1), m='concrete', t=ct, b=.025 * st.bev); w.box((s * (ch / 2 - .035), -.055, 1.05), (.05, .05, 1.9), m='steel'); w.box((s * (ch / 2 - .035), .085, 1.05), (.05, .05, 1.9), m='steel')
    w.box((0, 0, .04), (ch, L, .08), m='concrete', t=(.6, .6, .55), b=0); w.box((0, 0, .11), (ch, .5, .14), m='concrete', t=(.7, .7, .64), b=.01); w.boxn([(0, y, 2.14) for y in (-.13, .13)], (ch + 1.0, .10 * k, .15 * k)); w.box((0, 0, 2.225), (.42, .42, .03), m='steel')
    up = st.pick(.16, .46, .14); w.boxn([(0, .015, .18 + up + .205 * i + .10) for i in range(5)], (ch - .05, .06 * k, .198), rotm('y', st.pick(0, 3, 0)), j=.16); w.boxn([(s * .5, -.035, .18 + up + .52) for s in (-1, 1)], (.07, .03, 1.02), m='steel'); w.box((0, -.04, 1.02 + up), (ch - .1, .05, .09), m='steel'); w.add(pole((0, -.03, 1.02 + up), (0, 0, 2.72), .024, 10, 0, w.lod, 'steel')); m = 26 if not w.lod else 6; w.add(arr(lathe([(.024, -.006), (.030, 0), (.024, .006)], 10, 'steel', cap=False), None, np.c_[np.zeros((m, 2)), np.linspace(2.28, 2.7, m)]))
    a = np.linspace(0, 2 * np.pi, 29)[:-1]; w.add(sweep(np.c_[np.cos(a) * .30, np.sin(a) * .30, np.full(28, 2.52)], circ(.018 * k, 8), 'paint', closed=True).tint(st.pick((.75, .16, .12), (.36, .12, .09), tuple(TEAL)))); [w.add(pole((0, 0, 2.52), (math.cos(q) * .30, math.sin(q) * .30, 2.52), .013 * k, 7, 0, w.lod, 'paint').tint(st.pick((.75, .16, .12), (.36, .12, .09), tuple(TEAL)))) for q in (0, 2.09, 4.19)]; w.add(lathe([(.05, 2.44), (.05, 2.60)], 12, 'steel'))
    watersheet(w, -ch / 2, ch / 2, .05, L / 2, zh, 3); watersheet(w, -ch / 2, ch / 2, -L / 2, -.02, zl, 5); waterfall(w, -ch / 2 + .06, ch / 2 - .06, -.02, .40 if st.k != 'H' else .5, zl, 7, .32); n = 16; C = np.c_[(g.random(n) - .5) * ch * .9, -L / 2 + (L / 2 - .4) * g.random(n), np.full(n, .10)]; s = .12 + .16 * g.random(n); stones(w, C, np.c_[s * 1.2, s, s * .8], 'streamrock')
    for s in (-1, 1): stones(w, np.c_[s * (ch / 2 + .62 + .10 * g.random(9)), np.linspace(-L / 2 + .2, L / 2 - .2, 9), np.full(9, .18)], np.c_[.4 + .2 * g.random(9), .42 + .1 * g.random(9), .4 + .25 * g.random(9)], 'streamrock', sq=.85); m = 26; bankgrass(w, np.c_[s * (ch / 2 + .40 + .45 * g.random(m * 8)), (g.random(m * 8) - .5) * L, .10 + .25 * g.random(m * 8)], .26); moss(w, np.c_[np.full(12, s * (ch / 2 + .0)), (g.random(12) - .5) * L, .25 + .2 * g.random(12)], .08, flat=.6)
    w.boxn([(0, .62 + .20 * i, 1.06) for i in range(3)], (ch + .9, .185, .045 * k), j=.2)                 # foot planks
    w.box((ch / 2 + .30, -.26, 1.55), (.03, .02, .02)) if False else None; word(w, '1,300 m', .001, 0, 0, 0) if False else None; growth(w, np.c_[(g.random(10) - .5) * 2.2, np.full(10, -.1), np.full(10, 2.1)], (.3, 1.3), r=.008)
    if st.k == 'H': lantern(w, ch / 2 + .14, -.36, 2.02, .10, True, LAMP(w)); w.beam((ch / 2 + .14, -.1, 2.06), (ch / 2 + .14, -.42, 2.06), .04, .04)
    return fin(w, 0, lean=(.0, .0), H=0) if st.k != 'H' else fin(w, .004)
def neckcloth(w):
    """the red cotton cloth round the neck: wound loosely, knotted in front, two frayed ends hanging down on the shirt"""
    st, g = w.st, np.random.default_rng(21); c = A3(*st.pick((.80, .22, .18), (.40, .15, .125), 1)); n, m = ((46, 13), (22, 8), (12, 5))[w.lod]; a = np.linspace(0, 2 * np.pi, n + 1); b = np.linspace(0, 2 * np.pi, m + 1)
    fr = -np.sin(a); R0 = .098 + .012 * np.cos(a * 2); z0 = 1.525 - .045 * np.clip(fr, 0, 1) ** 2 + .008 * np.sin(a * 3 + 1); A_, B_ = np.meshgrid(a, b, indexing='ij'); q = np.stack([np.cos(A_) * 1.6, np.sin(A_) * 1.6, np.cos(B_) * .9 + 3 * np.sin(B_) * .9], -1); fo = 1 + .26 * np.cos(B_ * 4 + 3 * np.sin(A_ + .5)) + .22 * vnoise(q.reshape(-1, 3) * 1.6, 1., 23, 3).reshape(A_.shape); fo[-1] = fo[0]; fo[:, -1] = fo[:, 0]
    r = .026 * fo; rr = R0[:, None] + r * np.cos(B_) * .80; P = np.stack([.017 + rr * np.cos(A_) * 1.12, rr * np.sin(A_) * .92 - .012, z0[:, None] + r * np.sin(B_) * 1.25], -1); p = grid(P, 'cloth', np.stack([A_ * .10, B_ * .03], -1)); C0 = np.repeat(np.stack([.017 + R0 * np.cos(a) * 1.12, R0 * np.sin(a) * .92 - .012, z0], -1)[:, None], m + 1, 1).reshape(-1, 3); p = p if (normals(p) * (p.v - C0)).sum() > 0 else p.flip(); d = (1 - .45 * np.clip(-(fo - 1) * 2.6, 0, 1)).reshape(-1); w.add(p.tint(c * d[:, None]))
    w.add(rock(6, (3, 2, 1)[w.lod], .92, .16, 'cloth', (.050, .034, .042)).mv(.012, -.118, 1.474).tint(c * .92))          # the knot
    if w.lod > 1: return
    for s, l in ((-1, .165), (1, .21)):                                         # the ends: flat, folded lengthwise, wider towards the hem
        i, j = (12, 9) if w.lod == 0 else (6, 5); t, u = np.meshgrid(np.linspace(0, 1, i), np.linspace(-1, 1, j), indexing='ij'); wd = .014 + .036 * t ** .7; X = .012 + s * (.012 + .050 * t) + u * wd; Y = -.128 - .052 * np.sin(np.clip(t * 1.5, 0, 1.57)) - .010 * np.cos(u * 6 + s) * t ** .5; Z = 1.468 - l * t - .012 * t * np.abs(u) + .008 * np.sin(u * 11) * (t > .99); e = grid(np.stack([X, Y, Z], -1), 'cloth', np.stack([u * .05, t * l], -1)); e = e if normals(e)[:, 1].sum() < 0 else e.flip(); h = (1 - .30 * (np.cos(u * 6 + s) < 0) * t).reshape(-1); w.add(e.tint(c * h[:, None]), e.flip().mv(0, .002, 0).tint(c * .55))
def scarehead(w):
    """head of the scarecrow: an old cotton bag stuffed with straw, pulled over the end of the pole and tied below; the hat rests on it"""
    st = w.st
    if st.k == 'S': w.add(rock(5, (5, 3, 2)[w.lod], .95, .06, 'straw', (.24, .24, .28)).mv(.02, 0, 1.66)); return
    H = st.k == 'H'; g = np.random.default_rng(12); n, m = ((28, 16), (14, 9), (8, 6))[w.lod]; a = np.linspace(0, 2 * np.pi, n + 1); v = np.linspace(0, 1, m); r = np.interp(v, [0, .07, .13, .19, .34, .55, .76, .90, .97, 1], [.062, .052, .036, .056, .104, .126, .118, .084, .046, .004]); z = 1.475 + .345 * v
    fold = np.exp(-((v - .13) / .09) ** 2); q = np.stack([np.cos(a)[:, None] * [1.] + 0 * v[None], np.sin(a)[:, None] + 0 * v[None], v[None] * 3 + 0 * a[:, None]], -1); k = 1 + .10 * vnoise(q.reshape(-1, 3) * 1.7, 1., 8, 3).reshape(n + 1, m) + (.17 * np.cos(a * 11 + .6)[:, None] + .08 * np.cos(a * 5)[:, None]) * fold[None]; k[-1] = k[0]
    P = np.stack([.017 + np.cos(a)[:, None] * r[None] * k * .94, np.sin(a)[:, None] * r[None] * k * 1.02, np.broadcast_to(z, (n + 1, m)) + .010 * np.cos(a * 2)[:, None] * v[None]], -1); p = grid(P, 'cloth', np.stack(np.broadcast_arrays(a[:, None] * .11, v[None] * .36), -1)); c0 = A3(.017, 0, 1.64); p = p if (normals(p) * (p.v - c0)).sum() > 0 else p.flip()
    st_ = 1 - .34 * np.clip(vnoise(p.v * [5, 5, 3], 1., 9, 3) + .25, 0, 1) - .30 * sstep(1.60, 1.50, p.v[:, 2]); w.add(p.tint(np.asarray(st.pick((1.00, .90, .72), (.58, .52, .42), 1)) * st_[:, None]))
    if w.lod > 1: return
    u = np.linspace(0, 2 * np.pi, 15); w.add(strands([np.c_[.017 + np.cos(u) * .040, np.sin(u) * .043, 1.519 + dz + .003 * np.sin(u * 2)] for dz in (-.005, .002, .008)], .0032, 'straw', 4, (.85, .7, .5)))          # string round the neck
    s = 26 if w.lod == 0 else 12; b = g.random(s) * 6.28; D = np.c_[np.cos(b), np.sin(b)]; P0 = np.c_[.017 + D[:, 0] * .040, D[:, 1] * .040, np.full(s, 1.495)]; l = .05 + .08 * g.random(s); P1 = P0 + np.c_[D * (l * .55)[:, None], -l * .55]; P2 = P0 + np.c_[D * (l * .85)[:, None] + g.normal(size=(s, 2)) * .012, -l * 1.25]; w.add(strands(np.stack([P0, P1, P2], 1), .0028 * w.th, 'straw', 3))          # straw that comes out below the string
    if H: s = 15; b = -2.2 + g.normal(size=s) * .22; h = 1.655 + g.normal(size=s) * .018; D = np.c_[np.cos(b), np.sin(b)]; P0 = np.c_[.017 + D * .108, h]; l = .04 + .07 * g.random(s); w.add(strands(np.stack([P0, P0 + np.c_[D * (l * .7)[:, None] + g.normal(size=(s, 2)) * .008, -l * .12], P0 + np.c_[D * l[:, None] + g.normal(size=(s, 2)) * .014, -l * .7]], 1), .0026, 'straw', 3, w.tn(s, .3, (2.0, 1.8, 1.4))))          # a tear in the cheek
@asset('ScarecrowBamboo', 'Countryside', 'หุ่นไล่กาไม้ไผ่')
def scarecrow(st):
    """No photograph of a Chiang Mai scarecrow found; built from what farmers there use.
    1 cross of two bamboo poles with a prop; old blue farm shirt (mo hom) with frayed sleeves, straw at the cuffs.
    2 the hat of the north (kup): woven, very wide and nearly flat, low crown; red checked cloth at the neck.
    3 tins on strings that knock in the wind.
    4 cloth sun-bleached on the shoulders, stands in a tuft of rice."""
    w = W(st, 63); g = w.g; k = w.th; bam(w, (0, 0, 0), (.02, 0, 1.92), .028); bam(w, (-.78, 0, 1.38), (.78, .02, 1.42), .020); lash(w, (.015, 0, 1.40), (.7, 0, .7), .034); bam(w, (-.35, .15, 0), (0, .02, .8), .018); c = st.pick((.20, .27, .42), (.26, .28, .30), (.20, .68, .66))
    n, m = (22, 12) if not w.lod else (10, 5); a = np.linspace(0, 2 * np.pi, n + 1); v = np.linspace(0, 1, m + 1); H = st.k == 'H'; R = np.interp(v, [0, .08, .25, .6, 1], [.09, .20, .23, .20, .25]); P = np.stack([np.stack([np.cos(a) * r * 1.15, np.sin(a) * r * .62, np.full(n + 1, 1.50 - .72 * u) + (.03 * np.sin(a * 5) + (.10 * np.abs(np.sin(a * 7)) if H else 0)) * u ** 4], 1) + np.array([.03 * math.sin(u * 5), 0, 0]) for u, r in zip(v, R)], 1); P[..., 0] += .018 * np.sin(a * 4)[:, None] * v[None]; q = grid(P, 'cloth', np.stack(np.broadcast_arrays(a[:, None] * .2, v[None] * .8), -1)); q = q if (normals(q) * np.c_[q.v[:, :2], 0 * q.v[:, 0]]).sum() > 0 else q.flip(); w.add(q.tint(c), q.sc(.985, .985, 1).flip().tint(np.asarray(c) * .7))
    for s in (-1, 1): u = np.linspace(0, 1, 8); w.add(tube(np.c_[s * (.16 + .50 * u), 0 * u, 1.45 - .06 * u - .10 * u ** 2], np.linspace(.095, .080, 8) * (1 + .08 * np.sin(u * 14)), (12, 8, 6)[w.lod], 'cloth').tint(c)); q = np.c_[np.full(9, s * .68), (g.random(9) - .5) * .10, 1.32 + (g.random(9) - .5) * .06]; w.add(strands(np.stack([q, q + np.c_[np.full(9, s * .12), g.normal(size=(9, 2)) * .03], q + np.c_[np.full(9, s * .22), g.normal(size=9) * .05, -.05 - .10 * g.random(9)]], 1), .007 * k, 'straw', 4))
    w.boxn([(.0, -.150, 1.38 - .13 * i) for i in range(4)], (.018, .006, .018), m='plastic', t=(.95, .92, .85), b=.003); scarehead(w); w.add(*[(p.rot('y', 6) if st.k == 'S' else p.mv(-.02, 0, -1.76).rot('x', st.pick(-3, -5, 0)).rot('y', st.pick(5, 10, 0)).mv(.02, 0, 1.76)).tint(t_) for p, t_ in ((lathe([(.34 * 1.25, 1.70), (.33 * 1.25, 1.715), (.16, 1.83), (.05, 1.92), (.001, 1.94)] if st.k == 'S' else [(.415, 1.752), (.418, 1.758), (.405, 1.767), (.30, 1.800), (.18, 1.838), (.125, 1.862), (.110, 1.882), (.05, 1.900), (.001, 1.904)], (24, 14, 8)[w.lod] if st.k == 'S' else (28, 16, 9)[w.lod], 'weave', cap=False), (1.15, 1., .8)), (lathe([(.001, 1.92), (.05, 1.90), (.16, 1.81), (.335 * 1.25, 1.70)] if st.k == 'S' else [(.001, 1.892), (.10, 1.870), (.13, 1.846), (.30, 1.790), (.412, 1.752)], (24, 14, 8)[w.lod] if st.k == 'S' else (28, 16, 9)[w.lod], 'weave', cap=False), (.6, .5, .4)))]); w.add(tube(catmull(np.array([(-.17, -.10, 1.56), (0, -.17, 1.50), (.18, -.10, 1.56), (.12, -.17, 1.40)]), 5), .026 * k, 7, 'cloth').tint((1., .48, .40))) if st.k == 'S' else neckcloth(w)
    for s, z in ((-1, 1.38), (1, 1.42)): w.add(strands([[(s * .74, 0, z), (s * .74, .0, z - .42)]], .003, 'straw', 3)); w.add(lathe([(.034, 0), (.036, .003), (.036, .10), (.034, .103), (.031, .10), (.031, .01), (.001, .01)], 12, 'metal').mv(s * .74, 0, z - .52))
    n = 46 if not w.lod else 12; a = g.random(n) * 6.28; r = .05 + .32 * g.random(n); ricetuft(w, np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a], .34); growth(w, [(.5, 0, 1.4), (-.4, 0, 1.38), (.1, 0, 1.0)], (.2, .6), r=.006); phang(w, .28, -.45, 0); return fin(w, .002 if st.k == 'N' else None, lean=(.07, .03), H=2)
@asset('WaterfallDeck', 'Countryside', 'ลานไม้ชมน้ำตก')
def waterfalldeck(st):
    """Photographs: Commons "DGJ 4108 - Maesa Elephant Camp" (deck house above the boulder stream of Mae Sa), travelens "11_ChomNokChomMai" (cafe deck beside the fall of Mae Kampong), travelens "07_Stream" (rock and white water).
    1 deck of broad worn boards on round posts right over the boulders, higher than the water by a man's half.
    2 rails of peeled round wood with crossed laths, bench along the back.
    3 grey blocks of granite with rounded edges, wedged on top of each other, wet and dark at the foot, moss on the shaded side.
    4 two short falls squeeze through the gaps, white and clear, broken twice by lower blocks before they reach the pool.
    5 clear shallow pool over brown-grey stones, a lace of froth where the water lands.
    6 ferns and taro in every gap, boards green at the edges."""
    w = W(st, 67, t=(.88, .80, .72)); g = w.g; k = w.th; hx, hy, z1 = 2.6, 1.7, 1.05; H = st.k == 'H'; ZP = .14
    deckb(w, -hx, hx, -hy, hy, z1, .15, .036, 'x', .55, 1.6, t=(.92, .86, .80)); [post(w, x, y, 0, z1 - .30, .16, True) for x in np.linspace(-hx + .15, hx - .15, 4) for y in (-hy + .15, 0, hy - .15)]; lg = lambda a, b, r: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * st.pick(.010, .02, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * w.st.pick(1, 1, 1.35), (11, 7, 5)[w.lod], 'oldwood').tint(w.tn(1, .16, (1.05, 1, .95))[0]))
    for a, b in (((-hx + .1, -hy + .1), (hx - .1, -hy + .1)), ((hx - .1, -hy + .1), (hx - .1, hy - .1)), ((-hx + .1, -hy + .1), (-hx + .1, hy - .1))):
        a, b = np.array(a), np.array(b); n = round(np.linalg.norm(b - a) / 1.25); q = [a + (b - a) * i / n for i in range(n + 1)]
        for i, e in enumerate(q): lg((*e, z1 - .25), (*e, z1 + 1.02), .058)
        for i, (e, f) in enumerate(zip(q[:-1], q[1:])):
            lg((*e, z1 + .95), (*f, z1 + .95), .050); lg((*e, z1 + .16), (*f, z1 + .16), .040)
            if not (H and g.random() < .3): lg((*e, z1 + .20), (*f, z1 + .90), .032); lg((*e, z1 + .90), (*f, z1 + .20), .032)
    with w.at(.3, hy + .72, 0, 180): stair(w, 1.5, .03, z1, .72, (False, False), n=5)
    with w.at(-1.3, .55, z1, 180): bench(w, 1.7, back=True)
    with w.at(hx - .75, hy - .30, z1): [post(w, x, 0, 0, .72, .06, False, False) for x in (-.35, .35)]
    with w.at(hx - .75, hy - .36, z1 + .92, 0, -22): sign(w, 'ฟังเสียงป่า', 1.05, .34)
    # rock: a ledge of wedged blocks before the deck, lower blocks in the falls, loose ones in the pool
    R_ = [(-3.05, -1.75, .36, 1.15, 1.2, 1.00, 12), (-1.88, -2.22, .46, 1.42, 1.10, 1.12, -10), (.02, -2.30, .44, 1.02, 1.05, 1.02, 22), (1.78, -2.20, .48, 1.50, 1.15, 1.18, 7), (3.05, -1.75, .34, 1.10, 1.25, .92, -16), (-.86, -2.18, .24, .90, 1.25, .84, 4), (.86, -2.14, .24, .80, 1.25, .84, -5),
          (-2.55, -2.95, .22, 1.10, .85, .70, 26), (-1.32, -3.00, .19, .82, .68, .52, -24), (-.62, -3.02, .12, .62, .60, .44, 12), (.18, -3.16, .20, .92, .78, .56, -14), (1.06, -2.98, .13, .66, .60, .46, 30), (1.86, -3.10, .22, .98, .86, .64, -8), (2.92, -2.80, .24, 1.05, .95, .72, 34),
          (-.98, -3.62, .08, .52, .44, .30, 0), (.72, -3.72, .08, .56, .46, .32, 50), (2.10, -3.95, .10, .70, .55, .38, 20), (-2.35, -3.92, .10, .76, .60, .42, -30), (3.32, -.70, .24, .85, 1.1, .74, 8), (-3.30, -.60, .24, .80, 1.15, .72, -10)]
    boulders(w, R_, lambda x, y: .50 if (abs(abs(x) - .86) < .15 and y > -2.6) else ZP, n=(11, 4, 2)[w.lod], seed=5, green=.6, spray=[(-.86, -2.9, .55), (.86, -2.9, .55), (0, -2.95, .6)])
    zt = lambda X, Y: 0 * X + .655; q = np.linspace(-1.35, 1.35, 9); P = np.stack([*np.meshgrid(q, np.linspace(-2.32, .2, 9), indexing='ij'), np.full((9, 9), .655)], -1); s = grid(P, 'brookwater', P[..., :2]); w.add((s if normals(s)[:, 2].sum() > 0 else s.flip()).tint((.8, .8, .8)))
    F_ = ((-.86, .62, 31, -.10), (.86, .50, 47, .12))
    for x, wd, sd, dx in F_: freefall(w, x, wd, [(0, -2.05, .665, .80), (0, -2.42, .675, 1.0), (dx * .2, -2.66, .640, 1.0), (dx * .5, -2.80, .46, .96), (dx * .8, -2.88, .36, 1.05), (dx, -3.08, .335, 1.15), (dx * 1.1, -3.26, .30, 1.10), (dx * 1.2, -3.36, .17, 1.0), (dx * 1.3, -3.46, ZP - .02, 1.05)], sd, flow=st.pick(1.12, .60, 1.))
    V.pool(w, 0, -3.72, 2.95, 1.05, ZP, 6); shore(w, 0, -3.72, 2.95, 1.05, ZP, 6); zp = lambda X, Y: 0 * X + ZP + .006
    for x, y, rx, ry, rz in ((-1.08, -3.78, .055, .26, -8), (1.10, -3.76, .050, .24, 9), (-.80, -3.74, .045, .22, 12))[:3 if st.k != 'H' else 2]: soft(w, F.drift(st, (x, y, ZP + .010), rx, ry, rz, int(x * 50 + 200)).tint(np.array(st.pick((.82, .78, .70), (.62, .68, .62), (1, 1, 1)))))          # thin streaks that run on from the foot of the falls
    m = 9; s = .12 + .20 * g.random(m); stones(w, np.c_[(g.random(m) - .5) * 5, -4.1 + .9 * g.random(m), np.full(m, .09)], np.c_[s * 1.2, s, s * .7], 'streamrock')
    moss(w, [(x + g.normal() * .22, y + g.normal() * .18, z + c * .46) for x, y, z, a, b, c, _ in R_[:14] for _ in range(3)], .15, flat=.28); ferns(w, [(-2.6, -2.5, .55), (.42, -2.0, .9), (-.38, -1.95, .8), (2.45, -2.3, .7), (3.0, -1.2, .5), (-3.0, -1.0, .5), (-2.9, .6, 0), (2.95, .7, 0), (-1.9, -3.3, .3), (2.5, -3.3, .3)], .45, ('fern', 'fern', 'taro')); lantern(w, -hx + .1, -hy + .02, z1 + 1.55, .10, True, LAMP(w)); lg((-hx + .1, -hy + .1, z1 + 1.0), (-hx + .1, -hy + .1, z1 + 1.62), .035); w.beam((-hx + .1, -hy + .16, z1 + 1.58), (-hx + .1, -hy - .10, z1 + 1.58), .035, .035)
    growth(w, np.c_[(g.random(16) - .5) * 2 * hx, np.full(16, -hy), np.full(16, z1)], (.2, .8)); debris(w, 2.0, 2.6, 5, .5); p = fin(w, .004 if st.k == 'N' else None, lean=(.0, -.02), H=2.4, col=(2.8, -1.9, 1.9, .5)); return p.cp(m=np.where(p.m == mid('water'), mid('brookwater'), np.where(p.m == mid('riverstone'), mid('streamrock'), p.m)))
def deckb(w, x0, x1, y0, y1, z, bw=.17, th=.032, along='x', joist=.55, beam=1.8, jh=.11, bh=.18, t=(1, 1, 1), m='deckwood', under=True, nails=True):
    """open floor in the rain: boards of uneven width with clear dark joints, butt joints over a joist, two nail heads at every joist"""
    if w.lod: return V.deck(w, x0, x1, y0, y1, z, bw, th, along, joist, beam, jh, bh, t, m, under)
    k = w.th; ax = along == 'x'; g = w.g; u0, u1, v0, v1 = (x0, x1, y0, y1) if ax else (y0, y1, x0, x1); n = max(1, round((v1 - v0) / bw)); f = .86 + .28 * g.random(n); e = v0 + np.r_[0, f.cumsum()] / f.sum() * (v1 - v0); N = max(2, round((u1 - u0) / joist) + 1); jq = np.linspace(u0 + .06, u1 - .06, N); C, S, nl = [], [], []; sw = lambda a, b, c: (a, b, c) if ax else (b, a, c)
    for i in range(n):
        v, b = (e[i] + e[i + 1]) / 2, e[i + 1] - e[i]; L = u1 - u0; cuts = [u0, u1] if L < 2.6 else [u0, *[jq[int(round((N - 1) * q))] for q in ((.33 + .34 * ((i * .618) % 1),) if L < 5.5 else (.20 + .16 * ((i * .618) % 1), .62 + .2 * ((i * .38) % 1)))], u1]; zz = z - th * k / 2 + g.normal() * w.st.pick(.0012, .004, 0); lost = g.random() < w.st.pick(0, .05, 0)
        if lost: continue
        for a, c in zip(cuts[:-1], cuts[1:]):
            C.append(sw((a + c) / 2, v, zz)); S.append(sw(c - a - .006, b - .012 - .005 * g.random(), th * k)); nl += [sw(q + (.02 if q <= a + .03 else -.02 if q >= c - .03 else 0), v + s_ * b * .30, zz + th * k / 2 + .0008) for q in jq if a - .01 <= q <= c + .01 for s_ in (-1, 1)] if nails else []
    w.boxn(C, S, m=m, t=t, j=.14, b=.004)
    if nl: a = np.linspace(0, 2 * np.pi, 7)[:-1]; o = ngon(np.c_[np.cos(a), np.sin(a), 0 * a], 'steel'); o = o if normals(o)[:, 2].sum() > 0 else o.flip(); w.add(arr(o, None, np.array(nl) + np.c_[g.normal(size=(len(nl), 2)) * .004, 0 * np.zeros(len(nl))], np.full((len(nl), 3), .0065), np.array((.16, .12, .10)) * (.7 + .6 * g.random((len(nl), 1)))))
    if under:
        zc = z - th * k - jh * k / 2; w.boxn([sw(a, (v0 + v1) / 2, zc) for a in jq], sw(.05 * k, v1 - v0 + .04, jh * k), m=m, t=np.asarray(t) * .55)
        if beam: N = max(2, round((v1 - v0) / beam) + 1); q = np.linspace(v0 + .10, v1 - .10, N); zc = z - th * k - jh * k - bh * k / 2; w.boxn([sw((u0 + u1) / 2, a, zc) for a in q], sw(u1 - u0 + .24, .12 * k, bh * k), m=m, t=np.asarray(t) * .55)
def heap(w, x, y, z, r=.6, h=.34, t=(.66, .90, .48)):
    """hill of cabbages tipped out on the ground"""
    g = w.g; n = int((46, 20, 9)[w.lod] * (r / .6) ** 2); a = g.random(n) * 6.28; q = r * np.sqrt(g.random(n)); zz = h * np.clip(1 - (q / r) ** 1.5, 0, 1) * (.55 + .45 * g.random(n)); cabbage(w, np.c_[x + np.cos(a) * q, y + np.sin(a) * q * .8, z + zz], .20, t)
def vegbags(w, x, y, z, n=5):
    """knotted clear bags full of leaves"""
    g = w.g
    for i in range(n): u = rock(70 + i, (4, 3, 1)[w.lod], .85, .12, 'plastic', (.24, .20, .30)); c = np.array([(.42, .56, .26), (.50, .62, .34), (.62, .66, .50)][i % 3]); w.add(u.tint(c).mv(x + .24 * (i % 3) + g.normal() * .02, y - .22 * (i // 3) + g.normal() * .02, z + .13), lathe([(.050, .25), (.018, .275), (.034, .32), (.001, .325)], (9, 6, 5)[w.lod], 'plastic', cap=False).tint(c * 1.15).mv(x + .24 * (i % 3), y - .22 * (i // 3), z))
def teatray(w, x, y, z, r=.42, c=(.30, .36, .16), tilt=0, full=1.):
    """flat plaited tray with a thick layer of small wilting tea leaves"""
    n = (26, 14, 8)[w.lod]; q = lathe([(.001, .0), (r * .90, .004), (r * .98, .035), (r, .05)], n, 'weave', cap=False); q = orientto(q, (0, 0, 1)); a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; o = q + q.mv(0, 0, -.007).flip().tint((.7, .7, .7)) + sweep(np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a + .05], circ(.012 * w.th, 6), 'bamboo', closed=True)
    with w.at(x, y, z, w.g.random() * 360, tilt):
        w.add(o.tint(np.array((1.0, .92, .78)) * w.tn(1, .10, 1 / w.t0)[0] * w.t0 / w.t0)); g = w.g
        if full <= 0: return
        nr = (9, 5, 3)[w.lod]; aa = np.linspace(0, 2 * np.pi, n + 1); rr = np.linspace(.0, r * .90, nr); P = np.stack([np.stack([np.cos(aa) * q_, np.sin(aa) * q_, np.full(n + 1, .012) + .030 * (1 - (q_ / (r * .92)) ** 4)], -1) for q_ in rr], 1); P[..., 2] += .010 * vnoise(P.reshape(-1, 3) * 16, 1., 5, 2).reshape(P.shape[:2]) * (np.arange(nr) < nr - 1); d = orientto(grid(P, 'villeaf', P[..., :2] * 3), (0, 0, 1)); w.add(d.tint(np.asarray(c) * .55))
        m = int((420, 90, 20)[w.lod] * full * w.st.pick(1, .5, .3)); q_ = r * .86 * np.sqrt(g.random(m)); a = g.random(m) * 6.28; leaves(w, np.c_[np.cos(a) * q_, np.sin(a) * q_, .030 + .024 * (1 - (q_ / (r * .92)) ** 4) + .012 * g.random(m)], g.random(m) * 360, g.normal(size=m) * 26, (.040 + .030 * g.random(m)) * (1, 1.6, 2.6)[w.lod] * w.st.pick(1, 1, 1.6), leafp(1, .38, .9, .5, (2, 1, 1)[w.lod], two=False), c, .7)
@asset('MaeKampong_Footbridge', 'Mae Kampong', 'สะพานไม้ข้ามห้วยแม่กำปอง')
def footbridge(st):
    """Photo: the lane and bridges beside the stream of Mae Kampong (Commons, two street views); no photograph of a wooden bridge alone was free to see.
    1 span 5.4 m, 1.35 m wide, floor about 1 m over the water; three heavy logs, dark and wet below.
    2 floor of thick planks laid across, uneven ends, grey-brown and worn pale in the middle, nails over the logs.
    3 rails of round poles: posts bolted to the outer log, a flat worn hand rail, crossed thinner poles as on the balconies of the village.
    4 abutments of river boulders with cement, moss on the shaded side, ferns in the joints.
    5 one step of stone at each end."""
    w = W(st, 7, t=st.pick((.98, .84, .74), (1, 1, 1), (1, 1, 1))); g = w.g; H = st.k == 'H'; k = w.th; L, wd, z = 5.4, 1.35, .95; arch = lambda x: .05 * st.pick(1, -1.6, 4.) * (1 - (np.asarray(x) / (L / 2)) ** 2)
    for s in (-1, 1):
        # the logs lie on a low sill faced with stones; sill and two steps go on 35 cm below the ground, so that they disappear in any bank: no soil box
        w.box((s * (L / 2 + .43), 0, .17), (.90, wd + .30, .90), m='concrete', t=(.42, .40, .36), b=.03); hw_ = wd / 2 + .15; C, S = [], []; nz_ = (4, 3, 2)[w.lod]; hh = .92 / nz_
        for i in range(nz_):
            zc_ = .64 - hh * (i + .5); o_ = .045 * i; nf, ns_ = (6, 4, 2)[w.lod], (4, 3, 2)[w.lod]; e = np.linspace(-hw_ - .10 - o_, hw_ + .10 + o_, nf + 1) + np.r_[0, g.normal(size=nf - 1) * .035, 0]; C += [(s * (L / 2 - .035 - o_ + g.normal() * .012), (a + b) / 2, zc_ + g.normal() * .012) for a, b in zip(e[:-1], e[1:])]; S += [(.22, (b - a) * 1.08, hh * g.uniform(1.02, 1.14)) for a, b in zip(e[:-1], e[1:])]
            for q in (-1, 1): e = np.linspace(.06, .92 + o_, ns_ + 1) + np.r_[0, g.normal(size=ns_ - 1) * .03, 0]; C += [(s * (L / 2 + (a + b) / 2), q * (hw_ + .04 + o_ + g.normal() * .012), zc_ + g.normal() * .012) for a, b in zip(e[:-1], e[1:])]; S += [((b - a) * 1.08, .20, hh * g.uniform(1.02, 1.14)) for a, b in zip(e[:-1], e[1:])]
        stones(w, C, S, 'riverstone', (1, 1, 1), (2, 1, 1)[w.lod], .62, .26, 3 + s, False, .13)
        w.box((s * (L / 2 + .43), 0, .77), (.40, wd + .22, .28), m='concrete', t=(.68, .65, .58), b=.03); w.box((s * (L / 2 + .76), 0, .655), (.36, wd + .34, .11), m='concrete', t=(.70, .67, .60), b=.03)
        g2 = np.random.default_rng(91 + s); e = np.array([-.72, -.20, .30, .74]) + g2.normal(size=4) * .03; stones(w, [(s * (L / 2 + 1.03 + g2.normal() * .02), (p_ + q_) / 2, .235 + g2.normal() * .008) for p_, q_ in zip(e[:-1], e[1:])], [(.40, (q_ - p_) * 1.04, .55) for p_, q_ in zip(e[:-1], e[1:])], 'riverstone', (1.02, .98, .92), (1, 1, 1)[w.lod], .62, .16, 13 + s, False, .06)          # three flat stones: the lowest step
        C = [(s * (L / 2 + .02), -1.12, .10, .66, .60, .62, 20), (s * (L / 2 - .02), 1.16, .11, .62, .66, .66, 80), (s * (L / 2 - .40), -.74, .06, .50, .44, .36, 10), (s * (L / 2 - .46), .52, .055, .56, .42, .34, 140), (s * (L / 2 - .36), -.05, .045, .40, .36, .28, 60), (s * (L / 2 + .58), -1.14, .085, .52, .46, .50, 30), (s * (L / 2 + .60), 1.14, .08, .50, .46, .48, 100)]; boulders(w, C, .04, n=(6, 3, 1)[w.lod], seed=20 + s, green=.6)
    u = np.linspace(-L / 2 - .28, L / 2 + .28, 15 if not w.lod else 5)
    for y, r in ((-.52, .115), (.03, .10), (.52, .12)): r = r * k; w.add(tube(np.c_[u, y + .03 * np.sin(u * 1.7 + y * 5) * st.pick(1, 2, 0), z - .055 - r + arch(u)], r * np.interp(u, [-L / 2, L / 2], [1.06, .90]), (14, 8, 6)[w.lod], 'oldwood').tint(w.t0 * .62))
    bw = .19 * st.pick(1, 1, 1.5) * (1, 1.8, 5)[w.lod]; n = max(3, round((L + .5) / bw)); f = .82 + .36 * g.random(n); e = -L / 2 - .25 + np.r_[0, f.cumsum()] / f.sum() * (L + .5); x, dx = (e[1:] + e[:-1]) / 2, np.diff(e); kp = np.ones(n, bool) if not H else ~((np.abs(x - .7) < .36) | (g.random(n) < .10)); sl = -np.degrees(np.arctan(-2 * .05 * st.pick(1, -1.6, 4.) * x / (L / 2) ** 2)); yo = g.normal(size=n) * .022; wl = wd + .10 * g.random(n) - .03; th = (.045 + .012 * g.random(n)) * k; zz = z - .03 + arch(x) + g.normal(size=n) * .003
    R = rots('y', sl) @ rots('z', g.normal(size=n) * st.pick(.8, 3, 0)) @ rots('x', g.normal(size=n) * st.pick(.4, 2.5, 0)); w.boxn(np.c_[x, yo, zz][kp], np.c_[dx - .014 - .008 * g.random(n), wl, th][kp], R[kp], m='deckwood', t=(1.0, .92, .84), j=.16, b=.006)
    if w.mk(0): a = np.linspace(0, 2 * np.pi, 7)[:-1]; o = orientto(ngon(np.c_[np.cos(a), np.sin(a), 0 * a], 'steel'), (0, 0, 1)); N = np.array([(x[i] + q * dx[i] * .24, y + g.normal() * .012, zz[i] + th[i] / 2 + .001) for i in np.flatnonzero(kp) for y in (-.52, .03, .52) for q in (-1, 1)]); w.add(arr(o, None, N, np.full((len(N), 3), .0075), np.full((len(N), 3), .14) * (.7 + .6 * g.random((len(N), 1)))))
    X = np.linspace(-L / 2 + .10, L / 2 - .10, 5)
    for s in (-1, 1):                                                          # rails of round poles
        y = s * (wd / 2 + .055); lost = lambda i: H and s > 0 and i in (2,)
        for i, q in enumerate(X): w.add(pole((q, y, z - .30 + arch(q)), (q + g.normal() * .012, y + s * .015, z + .94 + arch(q)), .047 * k, (11, 7, 5)[w.lod], 0, w.lod, 'oldwood').tint(w.tn(1, .12, (1, 1, 1))[0])); w.add(cyl(.013, .013, .03, 7, .002, 'steel').rot('x', 90 * s).mv(q, y - s * .05, z - .12 + arch(q)))
        for i in range(4):
            if lost(i): continue
            a, b = X[i], X[i + 1]; za, zb = z + arch(a), z + arch(b); w.beam((a - (.16 if i == 0 else 0), y, za + .955), (b + (.16 if i == 3 else 0), y, zb + .955), .125 * k, .040 * k, m='deckwood', t=(.92, .82, .72)); [w.add(pole((a, y, za + h + g.normal() * .008), (b, y, zb + h + g.normal() * .008), .027 * k, (9, 6, 4)[w.lod], 0, w.lod, 'oldwood').tint(w.tn(1, .16, (1, 1, 1))[0])) for h in (.16, .82)]
            m = 3; d = (b - a) / m
            for j in range(m):
                for f_ in (-1, 1): p0, p1 = (a + d * (j + (0 if f_ > 0 else 1)), y - .020 * f_, za + .17), (a + d * (j + (1 if f_ > 0 else 0)), y - .020 * f_, za + .81); w.add(pole(p0, p1, .017 * k, (8, 5, 4)[w.lod], 0, w.lod, 'oldwood').tint(w.tn(1, .20, (1.05, 1.02, .98))[0]))
    moss(w, np.c_[(g.random(30) * 2 - 1) * L / 2, g.choice([-1, 1], 30) * (.52 + .16 * g.random(30)), np.zeros(30)] + np.c_[np.zeros((30, 2)), np.full(30, z - .006)] + np.c_[np.zeros((30, 2)), arch((g.random(30) * 2 - 1) * 0 + L / 2 * .6)], .07, flat=.22); ferns(w, [(s * (L / 2 - .10), y, .36) for s in (-1, 1) for y in (-.62, .95)], .34, ('fern', 'fern', 'taro')); growth(w, np.c_[(g.random(16) * 2 - 1) * L / 2, g.choice([-1, 1], 16) * .62, np.full(16, z - .08)], (.3, .8))
    phang(w, -2.2, -.30, .95 + float(arch(-2.2)) + .005); return retone(w, fin(w, sag=.0, H=3, col=(.9, -.9, 1.7, .22), floor=st.pick(-.36, -.36, 0.)), 'silverwood')
@asset('MonJam_FarmShed', 'Mon Jam', 'เพิงสวนผักม่อนแจ่ม')
def monjamshed(st):
    """Packing shed of the vegetable growers. Photo: the roofs and tunnels between the fields of Mon Jam (Commons, general views); no close photograph found.
    1 thin round posts of unpainted eucalyptus, grey from the weather; low single-pitch roof of rusty iron.
    2 the work: a hill of cabbages on a tarpaulin, stacked vegetable crates in dull farm colours, clear bags, hoes, sacks.
    3 low bamboo screen at the back, open towards the lane."""
    w = W(st, 25, t=st.pick((1.10, 1.02, .92), (1, 1, 1), (1, 1, 1))); hx, hy = 2.6, 1.75; g = w.g; zt = lambda y: 2.95 - (y + hy) * .24; w.box((0, 0, .035), (2 * hx + .2, 2 * hy + .1, .07), m='concrete', t=(.7, .67, .62), b=.015)
    for x in (-hx + .1, 0, hx - .1):
        for y in (-hy + .1, hy - .1): post(w, x, y, 0, zt(y) - .13, .13, True)
        w.beam((x, -hy - .3, zt(-hy - .3) - .10), (x, hy + .3, zt(hy + .3) - .10), .07 * w.th, .11 * w.th)
    with w.at(0, -hy - .55, 0, 90): S = Slope(w, np.array([(0, zt(-hy - .55) + .14), (2 * hy + 1.05, zt(hy + .5) + .14)]), -hx - .5, hx + .5, 6, .36); cover(w, S, 'zinc'); underroof(w, S, 1.3, (.05, .07), .8, (.06, .04)); [barge(w, S, s * (hx + .5), s, .13) for s in (-1, 1)]
    with w.side(2, hx, hy - .06, .07): matwall(w, -hx + .15, hx - .15, .05, 1.55, step=1.0)
    with w.side(3, hx - .06, hy, .07): boards(w, -hy + .15, hy - .15, .05, 1.25, bw=.16, gap=.03)
    with w.at(-.75, .35, .07): table(w, 2.0, .95, .78); cabbage(w, [(-.8 + .24 * i, .25 - .24 * j, .80) for i in range(5) for j in range(3)], .24); basket(w, .72, .0, .78, .20, .18, ('paper', (.72, .10, .05)))
    C_ = st.pick([(.46, .10, .07), (.06, .17, .36), (.07, .26, .14)], [(.5, .25, .2), (.3, .36, .42), (.34, .4, .3)], [(1., .5, .4), (.2, .7, .68), (1., .82, .4)])
    for i, (x, y, z, r) in enumerate(((1.25, .95, .07, 4), (1.85, .98, .07, -5), (1.27, .96, .36, -3), (1.86, .97, .36, 6), (1.5, .95, .65, 10), (.95, -1.25, .07, 15), (1.55, -1.35, .07, -8))): crate(w, x, y, z, r, C_[i % 3], i > 1 or i > 4)
    basket(w, -2.05, -1.15, .07, .28, .42, ('villeaf', (.6, .75, .4)), flare=1.35); basket(w, -1.4, -1.35, .07, .24, .30, ('paper', (.92, .50, .18)))
    for i in range(3): w.add(rock(20 + i, (5, 3, 2)[w.lod], .55, .10, 'cloth', (.62, .42, .24)).rot('z', i * 14 - 10).tint((.92, .88, .75) if st.k != 'H' else (.55, .5, .42)).mv(-1.95, .95, .19 + .21 * i))
    for i, x in enumerate((-.3, .0, .3)):                                       # hoes
        a, b = np.array([x + hx - .75, hy - .42, .08]), np.array([x + hx - .70, hy - .14, 1.62]); w.add(pole(b, a, .017 * w.th, 7, 0, w.lod, 'oldwood').tint((1.5, 1.35, 1.15))); w.box(a + [0, -.07, .04], (.17, .18, .012), rotm('x', 35), m='steel', b=.002) if i < 2 else [w.box(a + [q, -.10, .04], (.014, .16, .012), rotm('x', 25), m='steel', b=.002) for q in (-.06, -.02, .02, .06)]
    w.add(lathe([(.14, 0), (.15, .02), (.15, .38), (.12, .44), (.05, .46), (.05, .50)], 16, 'plastic').tint((.25, .45, .75) if st.k == 'N' else (.3, .32, .3) if st.k == 'H' else (.2, .72, .7)).sc(1.25, .85, 1).mv(.35, 1.35, .07)); w.add(tube([(.35, 1.25, .15), (.6, 1.1, .3), (.75, 1.2, .1), (1.0, 1.35, .1)], .009, 6, 'rubber'))
    heap(w, -.55, -1.15, .07, .62); tarp(w, np.array([[[-1.35, -1.72, .075], [-1.32, -.62, .075]], [[.28, -1.70, .075], [.25, -.60, .075]]]), (.07, .20, .42)); vegbags(w, .55, -.75, .07, 6); bulb(w, 0, -.3, zt(-.3) - .1, .55, lit=True); stool(w, -1.1, -.75, .07, .16, .36); sandals(w, .2, -1.45, .07, 10, 1); growth(w, np.c_[(g.random(20) - .5) * 2 * hx, np.full(20, -hy - .5), np.full(20, 3.05)], (.3, 1.6)); debris(w, -1.5, -2.3, 6, .8); return retone(w, fin(w, lean=(-.04, -.02), sag=.18, H=3.4, col=(-hx - .4, -hy - .4, 2.8, .85)), 'silverwood')
@asset('MonJam_ViewSwing', 'Mon Jam', 'ชิงช้าชมวิวม่อนแจ่ม')
def monjamswing(st):
    """Swing at the edge of the ridge. No close photograph was free to see; built after the usual swing of the viewpoints there.
    1 two A frames of peeled logs with the bark scars left, grey and cracked, one heavy beam lashed on top.
    2 plank seat on thick rope, worn; bare earth and small deck below.
    3 a thin garland of flowers wound round the beam, not a wall of them."""
    w = W(st, 26, t=st.pick((1.22, 1.08, .92), (1.2, 1.12, 1.02), (1.2, 1.12, 1.02))); g = w.g; H = 3.7; hx = 1.55; r = .085 * w.th; lg = lambda a, b, r, **k: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * .012 * st.pick(1, 2, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * np.linspace(1.1, .88, 5), (12, 8, 6)[w.lod], 'oldwood').tint(w.tn(1, .15, (1, 1, 1))[0]))
    for s in (-1, 1):
        lg((s * (hx + .30), -.95, .0), (s * hx, .10, H + .22), r); lg((s * (hx + .30), .95, .0), (s * hx, -.10, H + .22), r); lash(w, (s * hx, 0, H - .02), (0, 0, 1), r * 1.7 / w.st.pick(1, 1, 1.35)); lg((s * (hx + .22), -.70, .85), (s * (hx + .22), .70, .85), r * .6); [stones(w, [(s * (hx + .30), y, .06)], [(.42, .40, .24)], n=4) for y in (-.98, .98)]
    lg((-hx - .55, 0, H + .02), (hx + .55, 0, H + .02), r * 1.15); w.beam((-hx - .45, .0, H - .32), (-.75, 0, H - .05), .05, .05); w.beam((hx + .45, 0, H - .32), (.75, 0, H - .05), .05, .05)
    sw = np.array([.05, -.28, .52]) if st.k != 'H' else np.array([.02, .0, .55]); br = st.k == 'H'
    if st.k == 'S':                                                              # round nest seat instead of the plank
        a = np.linspace(0, 2 * np.pi, 41)[:-1]; R = .78; c = np.array([0, 0, 1.45]); w.add(sweep(np.c_[np.cos(a) * R, 0 * a, np.sin(a) * R] + c, circ(.055, 9), 'bamboo', closed=True, up=(0, 1, .01)), sweep(np.c_[np.cos(a) * R, 0 * a + .30, np.sin(a) * R * .96] + c, circ(.04, 8), 'bamboo', closed=True, up=(0, 1, .01))); 
        for q in np.linspace(-1.25, 1.25, 15): p = np.array([math.sin(q) * R * .95, 0, -math.cos(q) * R * .95]) + c; w.add(tube([p, p + [0, .14, -.05], p + [0, .32, .01]], .022, 6, 'bamboo'))
        cushion(w, 0, .14, .74, .80, cush(w, 0), 0, .14); cushion(w, .3, .3, .9, .42, cush(w, 2), 0, .3); w.add(strands([[(s * .25, .02, H - .05), (s * .22, .06, 2.9), (s * .18, .1, 2.2)] for s in (-1, 1)], .018, 'cloth', 6, (1., .93, .82)))
    else:
        for s in (-1, 1):
            e = np.array([s * .42, 0, 0]) + sw; top = np.array([s * .46, 0, H - .06]); e = e if not (br and s > 0) else np.array([.55, .1, .9]); w.add(tube(np.linspace(top, e, 3), .020, 8, 'straw').tint((1.25, 1.1, .85))); lash(w, top + [0, 0, .07], (1, 0, 0), r * 1.1); w.add(rock(3, 2, 1, .1, 'straw', (.05, .05, .07)).mv(e - [0, 0, .05]))
        if br: w.box((-.30, -.05, .32), (.95, .28, .04), rotm('y', 52))
        else: w.box(sw, (1.15, .36, .055), t=(1.25, 1.15, 1.05)); w.boxn([sw + [s * .42, 0, -.035] for s in (-1, 1)], (.05, .30, .03))
    n = 56 if w.lod == 0 else 22; u = (g.random(n) * 2 - 1); x = u * (hx + .4); a = g.random(n) * 6.28; C = np.c_[x, np.cos(a) * r * 1.3, H + .02 + np.sin(a) * r * 1.3]; leaves(w, C, g.random(n) * 360, -30 + 80 * g.random(n), .12 + .09 * g.random(n), leafp(1, .5, .9, .3, 2), GREEN[0]) if st.k != 'H' else growth(w, C[:30], (.2, 1.3), .7)
    if w.lod < 2 and st.k != 'H':
        i = g.random(n) < .40; m = i.sum(); fl = join([leafp(1, .75, .8, .3, 1, m='paper', two=False).rot('y', -28).rot('z', 72 * j) for j in range(5)]); fl = fl + fl.mv(0, 0, -.01).flip(); col = np.array([(.80, .10, .12), (.86, .34, .46), (.90, .56, .10), (.95, .92, .86)])[g.integers(0, 4, m)]; w.add(arr(fl, rots('z', g.random(m) * 360) @ rots('x', g.normal(size=m) * 50), C[i] * [1, 1.35, 1] + [0, 0, .03], np.full((m, 3), .055 * st.pick(1, 1, 1.5)), col))
    w.box((0, -.15, .05), (2.0, 1.9, .06), t=(.9, .85, .8)) if False else deckb(w, -.95, .95, -1.05, .95, .12, .15, .03, 'x', .6, None); [post(w, x, y, 0, .08, .12, False, False) for x in (-.8, .8) for y in (-.9, .8)]
    with w.at(-hx - .75, -1.05, 0): post(w, 0, 0, 0, 1.2, .08, True, False); w.M[-1] = w.M[-1] @ M4(t=(0, -.07, 1.0)); sign(w, 'ม่อนแจ่ม', .85, .30)
    ferns(w, [(-hx - .4, .9, 0), (hx + .5, -.8, 0), (hx + .4, 1.05, 0)], .5, ('bush', 'fern')); phang(w, .45, -.80, .122); return retone(w, fin(w, .004 if st.k == 'N' else None, lean=(.05, .02), H=4), 'silverwood')
@asset('MonJam_WoodCart', 'Mon Jam', 'รถไม้ฟอร์มูล่าม้ง')
def monjamcart(st):
    """The timber racing cart of the Hmong children and of the visitors at Mon Jam (รถไม้ฟอร์มูล่าม้ง). No free photograph found; built from the known form.
    1 low three-wheeler: long spine, two planks to sit on, small front wheel in a fork, two rear wheels on one square axle.
    2 all of raw wood, wheels sawn from planks, a strip of tyre nailed round them; only bolts and nails are steel.
    3 steering bar with a pull rope, a foot brake that presses rubber on the ground; smooth and dark where hands and seats rub."""
    w = W(st, 27, t=st.pick((1.20, .98, .78), (1.25, 1.12, .98), (1.25, 1.12, .98))); k = w.th; r = .165; w.beam((0, -.86, .30), (0, .72, .255), .085 * k, .10 * k); [w.beam((s * .20, -.28, .275), (s * .30, .80, .255), .06 * k, .075 * k) for s in (-1, 1)]; ya = .56
    w.box((0, ya, r + .012), (1.02, .075 * k, .075 * k)); [woodwheel(w, s * .50, ya, r, .075 * k) for s in (-1, 1)]; w.boxn([(s * .26, ya, .235) for s in (-1, 1)], (.07, .12, .07)); w.boxn([(0, y, .31) for y in (.02, .20, .38, .56, .72)], (.56, .155, .028 * k), j=.25); w.box((0, .76, .46), (.54, .028 * k, .30), rotm('x', -12)); w.box((0, -.26, .30), (.48, .06, .05))
    yf = -.80                                                                    # steering fork
    with w.at(0, yf, 0, st.pick(12, 28, 10)): woodwheel(w, 0, 0, r * .92, .07 * k); [w.box((s * .085 * k, 0, .235), (.034 * k, .075, .33)) for s in (-1, 1)]; w.box((0, 0, .405), (.26 * k, .12, .055 * k)); w.add(cyl(.016, .016, .20, 9, .003, 'steel').mv(0, 0, .30)); w.box((0, .02, .455), (.86, .055 * k, .05 * k)); [w.add(cyl(.026, .026, .15, 10, .005, 'rubber').rot('y', 90).mv(s * .36 - .075, .02, .455)) for s in (-1, 1)]; w.add(strands([[(-.40, .02, .47), (-.25, .35, .50), (0, .52, .47), (.25, .35, .50), (.40, .02, .47)]], .008, 'plastic', 5, (.95, .75, .2))) if st.k == 'S' else None
    if st.k != 'S' and w.lod < 2:                                               # pull rope: thin old hemp, tied to both ends of the steering bar; it sags and lies on the front plank, in the horror set one end is off and drags on the ground
        a = math.radians(st.pick(12, 28, 10)); h = lambda s: A3(s * .36 * math.cos(a) - .02 * math.sin(a), yf + s * .36 * math.sin(a) + .02 * math.cos(a), .455); c = st.pick((.50, .40, .28), (.40, .36, .30), 1); A, B = h(-1), h(1); ring = lambda C: [C + A3(-math.sin(a) * math.cos(q) * .036, math.cos(a) * math.cos(q) * .036, math.sin(q) * .034) + A3(math.cos(a), math.sin(a), 0) * .004 * q for q in np.linspace(0, 12, 26)]
        lay = lambda P: resample(catmull(np.array(P, float), 6), 40 if w.lod == 0 else 14); R_ = [lay([A + (0, .035, -.01), A + (.03, .16, -.085), (-.21, -.20, .350), (-.12, .00, .331), (.05, .05, .331), (.17, .00, .331), (.21, -.20, .352), B + (-.02, .16, -.08), B + (0, .035, -.01)])] if st.k == 'N' else [lay([B + (0, .036, -.01), B + (.03, .075, -.16), B + (.05, .10, -.36), (B[0] + .07, B[1] + .13, .012), (B[0] + .16, B[1] + .22, .006), (B[0] + .30, B[1] + .20, .006), (B[0] + .38, B[1] + .07, .006), (B[0] + .30, B[1] - .03, .006)])]
        [w.add(tube(np.asarray(q) + .0012 * np.random.default_rng(4).normal(size=(len(q), 3)) * [1, 1, 0], .0042, (6, 4)[w.lod], 'cottoncloth').tint(np.asarray(c) / w.t0)) for q in R_ + [ring(C) for C in (A, B)]]
    [w.beam((s * .44, ya - .30, .10), (s * .44, ya - .06, .52), .036 * k, .036 * k) for s in (-1, 1)]; [w.box((s * .47, ya - .235, .19), (.10, .05, .13), rotm('x', 25), m='rubber', b=.006) for s in (-1, 1)]; w.box((0, ya - .15, .36), (.95, .03, .03))
    with w.at(0, .795, .47, 180, 12): word(w, 'ม่อนแจ่ม', .085, 0, .02, 0, (.95, .9, .8) if st.k != 'S' else (1, .95, .8))
    if st.k == 'S': cushion(w, 0, .32, .325, .50, cush(w, 0), 0, .07)
    if st.k == 'H': moss(w, np.c_[np.clip(w.g.normal(size=(10, 2)), -1.1, 1.1) * [.2, .4], np.full(10, .33)], .09); growth(w, [(.2, .3, .3), (-.2, .1, .3), (.0, .8, .6)], (.1, .28))
    phang(w, .42, -.75, 0); return retone(w, fin(w, .001 if st.k == 'N' else None, lean=(.03, 0), H=1))
@asset('MonJam_Greenhouse', 'Mon Jam', 'โรงเรือนผักม่อนแจ่ม')
def monjamgreen(st):
    """Plastic tunnel over the salad beds. Photo: Commons 'Mon Jam' (tents and white tunnels between the fields on the slope).
    1 half-round tunnel of thin galvanised hoops, about 8 x 4.4 m; film milky from the sun, taut over the hoops with small sags between them.
    2 the foot is open to the air behind a rolled-up film, the beds show through.
    3 three raised beds, green oak, red oak and cos in staggered rows, black drip hose; crates and a can at the door.
    4 dust and splashed earth along the foot of the film."""
    w = W(st, 28); g = w.g; L, hx, H, z0 = 8., 2.2, 2.55, .85; n = 7 if st.k != 'S' else 5; a = np.linspace(0, np.pi, 25 if not w.lod else 11); ct = st.pick(1, 1, 1.25); sec = np.c_[np.cos(a) * hx, z0 + np.sin(a) * (H - z0)]; sec = np.r_[[[hx, 0]], sec, [[-hx, 0]]]; H_ = st.k == 'H'
    for i, y in enumerate(np.linspace(-L / 2, L / 2, n)):
        if H_ and i == 2: continue
        w.add(tube(np.c_[sec[:, 0], np.full(len(sec), y), sec[:, 1]], .022 * w.th, (8, 5, 4)[w.lod], 'steel' if st.k != 'S' else 'bamboo'))
    for q, z in ((0, H + .02), (hx * .72, z0 + (H - z0) * .70), (-hx * .72, z0 + (H - z0) * .70), (hx, z0), (-hx, z0)): w.add(pole((q * .985, -L / 2, z - .02), (q * .985, L / 2, z - .02), .017 * w.th, 7, 0, w.lod, 'steel' if st.k != 'S' else 'bamboo'))
    ny = 40 if not w.lod else 12; Y = np.linspace(-L / 2 - .06, L / 2 + .06, ny + 1); S = resample(sec[1:-1], 33 if not w.lod else 13); u = np.linspace(0, 1, len(S)); hp = np.abs(np.sin((Y + L / 2) / L * np.pi * (n - 1))); P = np.stack([np.stack([S[:, 0] * (1.012 - .016 * h), np.full(len(S), y), S[:, 1] * (1.012 - .016 * h) + (0 if not H_ else -.16 * h * np.sin(u * np.pi))], 1) for y, h in zip(Y, hp)], 1); uv = np.stack(np.broadcast_arrays((Y / 2.7)[None], u[:, None] * 2.), -1); p = grid(P, 'tunnelfilm', uv); nn = normals(p); p = p if (nn[:, 2]).sum() > 0 else p.flip(); w.add(p)
    for q in (-1, 1): m = ny * 2; y = np.linspace(-L / 2, L / 2, 25); w.add(tube(np.c_[np.full(25, q * (hx + .05)), y, z0 - .10 + .03 * np.sin(y * 3 + q)], .06 * w.th, 8, 'plastic').tint((.85, .92, .88) if not H_ else (.5, .52, .45))); w.box((q * (hx + .02), 0, .10), (.05, L, .22))
    for y, f in ((-L / 2, 0), (L / 2, 180)):
        with w.at(0, y, 0, f):
            for x in (-.62, .62): w.box((x, 0, (z0 + (H - z0) * .92) / 2), (.07 * w.th, .07 * w.th, z0 + (H - z0) * .92))
            w.box((0, 0, 1.98), (1.3, .06 * w.th, .07 * w.th)); 
            for s in (-1, 1):                                                 # film on both sides of the door
                x = np.linspace(.62, hx * .985, 9); top = z0 + (H - z0) * np.sqrt(np.clip(1 - (x / hx) ** 2, 0, 1)); G = np.stack([np.c_[s * x, 0 * x + .01, 0 * x + .05], np.c_[s * x, 0 * x - .01, top * .5], np.c_[s * x, 0 * x + .01, top]], 1); q = grid(G, 'tunnelfilm', np.stack([np.broadcast_to(x[:, None] / 2.7, (9, 3)), np.stack([0 * x, top / 4, top / 2], 1)], -1)); w.add(q if normals(q)[:, 1].sum() < 0 else q.flip())
            if f == 0:
                with w.at(-.58, -.05, .05, -st.pick(75, 50, 80)): w.boxn([(.03, 0, .95), (1.10, 0, .95)], (.055 * w.th, .04, 1.9)); w.boxn([(.565, 0, z) for z in (.04, .95, 1.86)], (1.08, .04, .055 * w.th)); q = grid(np.array([[[.05, .0, .05], [.05, .0, 1.85]], [[1.08, .0, .05], [1.08, .0, 1.85]]]), 'tunnelfilm', np.array([[[0, 0], [0, .7]], [[.4, 0], [.4, .7]]])); w.add(q)
    for i, x in enumerate((-1.45, 0, 1.45)):                                    # beds
        x_ = np.linspace(-.52, .52, 9); y = np.linspace(-L / 2 + .3, L / 2 - .3, 33 if not w.lod else 9); X, Yy = np.meshgrid(x_, y, indexing='ij'); Z = .24 * np.clip(1 - (np.abs(X) / .52) ** 4, 0, 1) + .02 * vnoise(np.c_[X.ravel() + i * 5, Yy.ravel(), 0 * X.ravel()], 3, 5, 2).reshape(X.shape) * (np.abs(X) < .5); q = grid(np.stack([X + x, Yy, np.maximum(Z, 0) + .002], -1), 'soil', np.stack([X, Yy], -1)); w.add(q if normals(q)[:, 2].sum() > 0 else q.flip()); sp = st.pick(.36, .36, .52); yy = np.arange(-L / 2 + .55, L / 2 - .4, sp); C = np.array([(x + s, v + (.09 if s > 0 else 0), .235) for v in yy for s in (-.24, .24)]); cabbage(w, C + g.normal(size=C.shape) * [.02, .03, .0], st.pick(.30, .30, .40), [(.72, .98, .34), (.62, .30, .30), (.55, .84, .36)][i] if st.k != 'S' else [(.7, 1., .75), (1., .62, .6), (.6, .95, .95)][i], 1); w.add(pole((x, -L / 2 + .2, .255), (x, L / 2 - .2, .255), .009, 5, 0, w.lod, 'rubber'))
    with w.at(-1.2, -L / 2 - .45, 0): crate(w, 0, 0, 0, 12, st.pick((.06, .17, .36), (.3, .34, .4), (1, .5, .4))); 
    basket(w, 1.3, -L / 2 - .5, 0, .24, .34, ('villeaf', (.6, .8, .4)), flare=1.3); w.add(lathe([(.10, 0), (.13, .01), (.14, .22), (.12, .24)], 14, 'metal').tint((.35, .6, .5)).mv(.85, -L / 2 - .3, 0)); bulb(w, 0, -1., H - .08, .3, lit=True, shade=False)
    if H_: m = 40; C = np.c_[(g.random(m) - .5) * 3.8, (g.random(m) - .5) * L, np.full(m, .05)]; leaves(w, C, g.random(m) * 360, 55 + 30 * g.random(m), .4 + .5 * g.random(m), leafp(1, .10, .8, .3, 3), (.7, .68, .45)); growth(w, np.c_[(g.random(16) - .5) * 3, (g.random(16) - .5) * L, np.full(16, 2.2)], (.4, 1.4), r=.007)
    return fin(w, .004 if st.k == 'N' else None, lean=(.05, 0), sag=.2, H=2.6, col=(1.6, 1.2, 2.2, .7))
@asset('MonJam_SignFrame', 'Mon Jam', 'กรอบชมวิวม่อนแจ่ม')
def monjamsign(st):
    """Photo frame at the viewpoint of Mon Jam: the place name in big white wooden letters over an empty timber frame. No free close photograph; the lettering is a plain hand of our own.
    1 heavy squared timber, grey and checked, iron bolts at the corners.
    2 white letters, thick, with edges you can see from the side.
    3 a low deck and a bench behind, a few flower pots, height above sea level on the lower bar."""
    w = W(st, 29, t=st.pick((1.10, .92, .78), (1.15, 1.08, 1.0), (1.15, 1.08, 1.0))); g = w.g; hx, z0, H = 1.75, .55, 2.15; k = w.th; deckb(w, -2.4, 2.4, -.85, .75, .28, .15, .032, 'x', .6, None); [post(w, x, y, 0, .15, .13, False, False) for x in np.linspace(-2.2, 2.2, 4) for y in (-.7, .6)]
    f = .20 * k; w.boxn([(s * (hx + f / 2), 0, .28 + (H + .55) / 2) for s in (-1, 1)], (f, .18 * k, H + .55), b=.012 * st.bev); w.boxn([(0, 0, z0 + f / 2 - .02), (0, 0, z0 + H + f / 2 - .22)], (2 * hx + 2 * f + .36, .16 * k, f), b=.012 * st.bev); zt = z0 + H + f - .22
    for sx in (-1, 1):
        for sz in (-1, 1): w.beam((sx * hx, 0, z0 + H / 2 - .02 + sz * (H / 2 - .62)), (sx * (hx - .42), 0, z0 + H / 2 - .02 + sz * (H / 2 - .20)), .07 * k, .09 * k, up=(0, 1, 0))
        w.beam((sx * (hx + .10), .10, zt - .9), (sx * (hx + .18), .95, .05), .07 * k, .09 * k)
        w.boxn([(sx * (hx + f / 2), -.095 * k, z) for z in (z0 + f / 2 - .02, z0 + H + f / 2 - .22)], (.05, .02, .05), m='steel', b=.006)
    bigword(w, 3.15, .11 * k, 0, zt - st.pick(.108, .118, .108), 'paint', st.pick((.96, .93, .86), (.74, .72, .64), (1., .50, .40)))
    with w.at(0, -.085 * k, z0 + f / 2 - .02): word(w, '1,350 m', .12, .95, 0, 0, (1, .95, .85)); word(w, 'MON JAM', .12, -.6, 0, 0, (1, .95, .85))
    n = 80 if w.lod == 0 else 30; u = g.random(n); C = np.where(u[:, None] < .5, np.c_[-hx - f * .5 + g.normal(size=n) * .10, -.12 + .0 * u, .3 + u * 2 * H * .95], np.c_[-hx + (u - .5) * 2 * 1.5, np.full(n, -.06), zt - .15 + g.normal(size=n) * .06])
    if st.k != 'H':
        leaves(w, C, g.random(n) * 360, -30 + 80 * g.random(n), .11 + .08 * g.random(n), leafp(1, .5, .9, .3, 2), GREEN[0]); i = g.random(n) < .35; m = i.sum(); fl = join([leafp(1, .75, .8, .3, 1, m='paper', two=False).rot('y', -28).rot('z', 72 * j) for j in range(5)]); fl = fl + fl.mv(0, 0, -.01).flip(); col = np.array([(.80, .10, .12), (.42, .18, .52), (.90, .56, .10), (.95, .92, .86)])[g.integers(0, 4, m)]; w.add(arr(fl, rots('x', 60 + g.normal(size=m) * 25) @ rots('z', g.random(m) * 72), C[i] - [0, .06, 0], np.full((m, 3), .055 * st.pick(1, 1, 1.5)), col)) if w.lod < 2 else None
    else: growth(w, C[:46], (.2, 1.2), .6)
    pots(w, (.9, -.58), (2.2, -.58), 3, .28, (.4, .6)); pots(w, (-2.2, -.58), (-1.7, -.58), 1, .28, (.45, .6))
    with w.at(0, .42, .28): bench(w, 1.8, .42, .34)
    phang(w, 1.1, -.62, .282); return retone(w, fin(w, .003 if st.k == 'N' else None, lean=(.04, .03), H=3.4), 'silverwood')
@asset('TeaDryingRack', 'Mae Kampong', 'แคร่ตากใบชา')
def tearackreal(st):
    """Withering rack for tea and miang leaves in Mae Kampong. No free photograph of the rack found; the tray (kradong) is the common one of the north.
    1 bamboo stand with two sloping shelves, joints tied with split bamboo.
    2 round plaited trays, each with a layer of small leaves: fresh green, half wilted, brown.
    3 tall baskets of picked leaves below, a broom at the end, small hand-written board.
    4 old bamboo, grey-yellow, darker at the foot."""
    w = W(st, 12, t=(.92, .86, .74)); L, D_ = 2.5, 1.05
    for x in (-L / 2, 0, L / 2):
        for y in (-D_ / 2, D_ / 2): bam(w, (x, y, 0), (x + (.0 if st.k != 'H' else .05), y, 1.32 if y > 0 else 1.12), .030)
    for h in (.62, 1.0):
        for y in (-D_ / 2, D_ / 2): z = h + (.16 if y > 0 else 0); bam(w, (-L / 2 - .15, y - .055 * np.sign(y), z), (L / 2 + .15, y - .055 * np.sign(y), z), .026); [lash(w, (x, y - .02 * np.sign(y), z), (0, .4, .9), .036) for x in (-L / 2, 0, L / 2)]
        for x in np.linspace(-L / 2 - .05, L / 2 + .05, (13, 8, 4)[w.lod] if st.k != 'S' else 9): w.add(pole((x, -D_ / 2 - .05, h + .035), (x, D_ / 2 + .05, h + .20), .013 * w.th, 5, 0, w.lod))
        for i, x in enumerate((-.78, .02, .80)):
            if st.k == 'H' and (i + (h > .8)) % 3 == 0: continue
            teatray(w, x, .0, h + .145, .41, [(.40, .50, .20), (.24, .19, .10), (.33, .40, .17)][(i + (h > .8)) % 3], tilt=9)
    basket(w, -.75, .05, 0, .24, .32, ('villeaf', (.55, .72, .35))); basket(w, .1, .1, 0, .22, .28, ('villeaf', (.5, .62, .32))); basket(w, .85, .0, 0, .20, .24)
    with w.at(L / 2 + .22, .1, 0): broom(w, (0, .15, 1.05), (.05, -.10, .02))
    with w.at(-.45, -D_ / 2 - .06, .84): sign(w, 'เมี่ยง', .52, .22)
    if st.k == 'H': teatray(w, .5, -1.0, .02, .40, full=0); moss(w, np.c_[np.clip(w.g.normal(size=(14, 2)), -1.4, 1.4) * [.9, .4], 0 * np.arange(14)], .16); growth(w, np.c_[(w.g.random(10) - .5) * L, np.full(10, -.5), np.full(10, 1.0)], (.2, .7), r=.006)
    phang(w, .65, -.85, 0); return fin(w, .003 if st.k == 'N' else None, lean=(.05, 0), H=2, col=(-1.4, -.6, 1.3, .32))
@asset('FirewoodStack', 'Mae Kampong', 'กองฟืน')
def firestackreal(st):
    """Split firewood under a small iron roof, as beside many houses of Mae Kampong. Photo: houses along the lane (Commons); no close photograph.
    1 the round and split ends look to the lane: pale heartwood, dark bark, no two alike.
    2 low lean-to of thin poles with a rusty sheet, open on all sides.
    3 chopping block with the axe, a few split pieces, a basket."""
    w = W(st, 13, t=st.pick((1.0, .90, .80), (1, 1, 1), (1, 1, 1))); L = 2.3; k = w.th
    for x in (-L / 2 - .16, L / 2 + .16):
        for y, h in ((.0, 1.62), (.62, 1.40)): post(w, x, y, 0, h, .075, True, False)
    for y, h in ((.0, 1.60), (.62, 1.38)): w.beam((-L / 2 - .4, y, h), (L / 2 + .4, y, h), .055 * k, .075 * k)
    with w.at(0, -.35, 0, 90): S = Slope(w, np.array([(0, 1.80), (1.45, 1.30)]), -L / 2 - .42, L / 2 + .42, 4, .40); cover(w, S, 'zinc', wide=.62); underroof(w, S, .9, (.04, .06), .7, (.04, .03))
    w.boxn([(0, y, .07) for y in (.12, .50)], (L, .08, .08)); 
    with w.at(0, .02, .11): firewood(w, L - .02, 1.12, .58, .062, False)
    w.add(logunit(0, 5, w.lod).rot('x', 90).sc(.46, .46, .40).mv(-.35, -.95, .20))
    if st.k != 'H': w.add(pole((-.30, -.95, .52), (.16, -1.12, .86), .017 * k, 8, 0, w.lod, 'oldwood').tint((1.5, 1.35, 1.1)), prism([(-.09, -.055), (.05, -.035), (.07, -.03), (.07, .03), (.05, .035), (-.09, .055)], .035, .006, 'steel').rot('y', 62).mv(-.31, -.95, .47))
    g = w.g; n = 9; i = g.integers(0, 3, n)
    for q in range(3): e = np.flatnonzero(i == q); w.add(arr(logunit(q, q + 3, w.lod), rots('z', g.random(n)[e] * 180) @ rots('y', g.random(n)[e] * 360), np.c_[.3 + .75 * g.random(n), -.85 + .4 * g.random(n), np.full(n, .05)][e], np.tile([.11, .42, .11], (len(e), 1)), w.tn(len(e), .25, (1, 1, 1))))
    basket(w, -1.1, -.55, 0, .20, .24); moss(w, np.c_[(g.random(14) - .5) * L, .1 + .5 * g.random(14), np.full(14, .03)], .14); growth(w, np.c_[(g.random(12) - .5) * L * 1.1, np.full(12, -.33), np.full(12, 1.70)], (.2, 1.0), r=.007); phang(w, .45, -.75, 0); return retone(w, fin(w, .003 if st.k == 'N' else None, lean=(-.05, 0), H=2, col=(1.4, .3, 1.5, .4)), 'silverwood')
@asset('WoodShop_OldTown', 'Lanna Houses', 'ร้านไม้แกะสลักเมืองเก่า')
def woodshop(st):
    """Two-storey wooden shophouse of the old trading streets (Tha Phae, Wat Ket, Wua Lai) used as a carver's shop. Photo: the rows of wooden shophouses of Chiang Khan, Loei (Commons; the same type, none of Chiang Mai was free to see); the shop name is a plain own word.
    1 ridge along the street, dark small tiles, deep eave over the upper floor.
    2 upper floor wholly of wood: lapped boards below, a band of three wide windows with louvred shutters, a strip of lattice above them for air.
    3 ground floor open to the street behind folding doors (bai fiam) that stand folded at both sides, lattice above the beam.
    4 rusty iron awning over the footpath on thin posts, wires, one meter.
    5 the goods: carved panels leaning at the front, elephants in a row, bowls, a stool with chips around it.
    6 boards brown-grey, weathered most at the foot; shutters once painted, now pale.
    7 footprint 5.5 x 7.2 m, sides are plain boards because the neighbours stand close."""
    w = W(st, 45, t=st.pick((.80, .67, .58), (1, .96, .92), (1.04, 1., .95))); g = w.g; k = w.th; hx, hy, f0, z1 = 2.75, 3.6, .22, 3.05; ze = z1 + 2.55; o1 = .95; p = .60; zr = ze + (hy) * p; SH = np.asarray(st.pick((.60, .62, .55), (.7, .7, .62), (.5, .8, .8)))
    with w.at(rz=90): un = gableroof(w, hy + o1, hy + .75, zr, ze - o1 * p, ze - .75 * p, -hx - .45, hx + .45, 'tile', .05, .85, .42, .18, 41, t=st.pick((.62, .52, .46), (.8, .74, .68), (1, 1, 1)), bt=(.9, .9, .9), ck=dict(size=(.17, .21, .014), mossy=.25), fin_=False)
    top = lambda x, y: un(y) - .03; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, -hy
    w.box((0, 0, f0 / 2), (2 * hx + .1, 2 * hy + .1, f0), m='concrete', t=(.70, .67, .62), b=.02); w.box((0, -hy - .38, .06), (2 * hx, .60, .12), m='concrete', t=(.66, .64, .59), b=.02); ys = np.linspace(-hy + .08, hy - .08, 4)
    for x in (-hx + .08, hx - .08):
        for y in ys: post(w, x, y, f0 - .02, top(x, y) - .04, .15, False, False)
    for y in ys: w.beam((-hx, y, z1 - .20), (hx, y, z1 - .20), .10 * k, .18 * k); w.beam((-hx - .35, y, top(0, y) - .07), (hx + .35, y, top(0, y) - .07), .09 * k, .14 * k)
    deck(w, -hx + .1, hx - .1, -hy + .1, hy - .1, z1, .18, .028, 'x', .6, None); zc = lambda q: top(0, -hy) - .10
    with w.at(0, -hy, 0):
        w.box((0, 0, z1 - .14), (2 * hx + .06, .13 * k, .26)); w.boxn([(s * (hx - .10), -.01, (f0 + z1) / 2) for s in (-1, 1)], (.18 * k, .13 * k, z1 - f0)); w.box((0, 0, 2.42), (2 * hx - .3, .10 * k, .10)); lattice(w, -hx + .2, hx - .2, 2.46, z1 - .28, .10, t=(.95, .9, .85))
        for s in (-1, 1):
            for i in range(4):
                with w.at(s * (hx - .24 - .070 * i), -.02, f0 + .02, 90 + (12 if i % 2 else -12) * s): leafd(w, .56, 2.12, 'panel', 1, st.pick((1.05, .74, .64), (1.05, 1., .95), (1.05, 1., .95)), None)
        O = [(-2.36, -.98, z1 + .82, z1 + 1.92), (-.69, .69, z1 + .82, z1 + 1.92), (.98, 2.36, z1 + .82, z1 + 1.92)]; lap(w, -hx, hx, z1 - .02, z1 + 2.02, O, ex=.17, **(dict(m='silverwood', t=(.62, .52, .45)) if st.k == 'N' else {}))
        for i, o in enumerate(O): window(w, *o, [(152, 158), (0, 0), (150, 96)][i] if st.k != 'H' else [(150, 40), (0, 0), (120, 90)][i], 'louver', 4, t=SH / w.t0 * 1.0, m='paint')
        w.box((0, -.05, z1 + .78), (2 * hx + .04, .11 * k, .07)); w.box((0, -.03, z1 + 1.99), (2 * hx + .04, .09 * k, .09)); lattice(w, -hx + .1, hx - .1, z1 + 2.04, zc(0), .10, t=(.95, .9, .85)); w.boxn([(x, -.035, z1 + 1.0) for x in (-hx + .06, -.835, .835, hx - .06)], (.13 * k, .07, 2.1)); [w.beam((x, -.02, zc(0) - .55), (x, -.62, zc(0) - .20 - .10), .055 * k, .075 * k) for x in (-hx + .06, -.835, .835, hx - .06)]
        leanto(w, -hx - .05, hx + .05, 2.80, 2.36, 1.30, 'zinc', True, zp=.0, bars=2.6); meter(w, hx - .28, 1.62, -.10); cable(w, [(hx - .28, -.10, 1.85), (hx - .25, -.12, 2.9), (hx + .02, -.14, z1 + .3)], .008)
        with w.at(0, -1.34, 2.50): sign(w, 'งานไม้แกะสลัก', 2.3, .40)
        with w.at(hx - .42, -.80, 1.98): sign(w, 'ไม้สัก', .62, .26); w.add(strands([[(s * .22, 0, .13), (s * .22, 0, .42)] for s in (-1, 1)], .004, 'steel', 4))
    for s in (1, 3):
        with w.side(s, hx, hy, 0): o = [(-1.4, -.5, 1.1, 2.0), (1.2, 2.1, 1.1, 2.0), (-.4, .5, z1 + .85, z1 + 1.8)]; lap(w, -hy, hy, f0, lambda q, s=s: top(0, q if s == 1 else -q) - .06, o, ex=.18) if False else boards(w, -hy, hy, f0, lambda q, s=s: un(q if s == 1 else -q) - .06, o, bw=.19, batten=True); [window(w, *q, (150, 145), 'board', 4) for q in o]; w.box((0, -.03, z1 - .10), (2 * hy, .05, .20))
    with w.side(2, hx, hy, 0): o = [(-.5, .5, f0, 2.2), (1.2, 2.0, 1.1, 1.95), (-1.9, -.9, z1 + .85, z1 + 1.8), (.9, 1.9, z1 + .85, z1 + 1.8)]; boards(w, -hx, hx, f0, lambda q: top(0, hy) - .06, o, bw=.2, batten=True); door(w, *o[0], (85, 90), 'board'); [window(w, *q, (130, 140), 'board', 4) for q in o[1:]]
    def panel(x, y, z, W_, H_, rx=0, seed=0):
        with w.at(x, y, z, 0, rx): scrolls(w, np.array([(-W_ / 2, -H_ / 2), (W_ / 2, -H_ / 2), (W_ / 2, H_ / 2), (-W_ / 2, H_ / 2)]), 0., W_ * .30, .05, .02, 'oldwood', tuple(w.t0 * 1.25), seed, back=(.30, .20, .15)); w.boxn([(0, -.02, q * H_ / 2) for q in (-1, 1)], (W_ + .06, .07, .055 * k), t=(1.1, 1.05, 1.)); w.boxn([(q * W_ / 2, -.02, 0) for q in (-1, 1)], (.055 * k, .07, H_ + .05), t=(1.1, 1.05, 1.))
    [panel(x, 1.2, z, a, b, -4, i) for i, (x, z, a, b) in enumerate(((-1.75, 1.5, .9, 1.7), (-.55, 1.45, .8, 1.3), (.5, 1.45, .8, 1.5), (1.65, 1.5, .9, 1.2)))]; panel(-1.72, -hy - .48, .80, .66, 1.20, -14, 7); panel(1.86, -hy - .44, .66, .74, .86, -14, 9)
    WD = [(.36, .19, .10), (.28, .15, .09), (.44, .27, .15), (.20, .12, .08)]; from .b_props import carvedelephant; el = lambda x, y, z, s, i, rz: carvedelephant(w, x, y, z, rz, s, np.array(WD[i % 4]) * st.pick(1, .6, 1.3), np.array(WD[(i + 1) % 4]) * st.pick(.8, .5, 1.))
    [el(-.62 + .30 * i, -hy - .62, .12, .42 - .03 * i, i, -8 + 6 * i) for i in range(5)]
    with w.at(-1.45, -1.9, f0): table(w, 1.7, .75, .74); [w.add(lathe([(r * .35, 0), (r * .8, .04), (r, .10), (r * .97, .11), (r * .7, .05), (.001, .03)], (18, 10, 7)[w.lod], 'oldwood', cap=False).tint(np.array(q)).mv(x, y, .74 + z)) for x, y, z, r, q in ((-.55, .1, 0, .19, (1.5, 1.0, .75)), (-.10, -.12, 0, .15, (1.1, .8, .62)), (-.10, -.12, .055, .14, (1.6, 1.2, .9)), (.32, .12, 0, .17, (1.2, .8, .6)), (.64, -.12, 0, .13, (1.5, 1.1, .8)))]
    with w.at(1.45, -1.8, f0): table(w, 1.5, .7, .74); [finial_(w, x, .1, .74, h) for x, h in ((-.5, .5), (-.25, .42), (0, .55), (.25, .38))]; [el(-.55 + .26 * i, -.18, .74, .20, i + 2, 10) for i in range(5)]
    with w.at(.1, -.5, f0): stool(w, 0, 0, 0, .18, .40); w.box((.55, 0, .28), (.55, .42, .50)); w.box((.55, 0, .56), (.5, .34, .045), t=(1.7, 1.3, 1.0)); w.add(pole((.42, -.1, .60), (.62, .05, .61), .011, 6, 0, w.lod, 'steel')); m = 26; litter(w, np.c_[g.normal(size=(m, 2)) * .35 + [.3, -.1], np.full(m, .006)], .05)
    w.boxn([(hx - .5 + .06 * i, .1 + .02 * i, 1.35) for i in range(5)], (.03, .22, 2.2), rots('x', g.normal(size=5) * 3 + 6), t=(1.5, 1.2, .95), j=.3)          # raw planks against the wall
    bulb(w, -1.2, -1.6, 2.6, .55, lit=True); bulb(w, 1.3, -1.6, 2.6, .55, lit=True) if w.k != 'H' else None; lantern(w, -hx + .35, -hy - .85, 2.3, .13, w.k != 'H', LAMP(w)); pots(w, (hx - .5, -hy - 1.05), (hx - .2, -hy - 1.05), 1, 0, (.4, .5)); growhouse(w, 26); debris(w, -2.2, -5.1, 7, .8)
    return retone(w, finw(w, [(ze - .75, ze, .25), (z1 - .9, z1, .30)], (.34, .30, .18, .16), k=.7, lean=(.02, .012), sag=.2, H=6.6, col=(3.4, -4.6, 3.8, .85)))
@asset('SalaRest', 'Lanna Houses', 'ศาลาริมทาง')
def salarest(st):
    """Roadside sala of the north. Photos: small open pavilions beside the lanes of Mae Kampong and in the temple yards (Commons, general views); no close picture of one alone.
    1 low platform of old brick with a worn cement floor, one step.
    2 slim turned wooden posts, benches with a sloping back on three sides, seats polished by use.
    3 steep little roof with a small gable on a hipped skirt, split shingles, moss on the shaded side.
    4 shelf with a clay water jar and a dipper for travellers (ร้านน้ำ)."""
    w = W(st, 46, t=st.pick((.84, .69, .60), (1, .94, .88), (1.08, 1.02, .96))); g = w.g; k = w.th; hx, hy, z1 = 1.95, 1.45, .42; h = 2.15; ze = z1 + h - .22; zr = ze + st.pick(1.85, 1.75, 2.3)
    with w.at(rz=90): un = shk(hipgable, w, hy + .78, hx + .78, zr, zr - .85, ze, .72, hx - .62, hx - .32, 'tile', .14, 51, t=(.62, .56, .52), bt=(.95, .92, .90), ck=dict(SHK, pale=.10, mossy=.30))
    top = lambda x, y: un(y, x) - .02; w.box((0, 0, z1 / 2 - .05), (2 * hx + .5, 2 * hy + .5, z1 - .1), m='brick', t=(.80, .72, .66), b=.02); w.box((0, 0, z1 - .05), (2 * hx + .62, 2 * hy + .62, .10), m='concrete', t=(.86, .84, .8), b=.02); w.box((0, -hy - .52, .11), (1.5, .42, .22), m='brick', b=.02)
    for x in (-hx + .1, 0, hx - .1):
        for y in (-hy + .1, hy - .1):
            if x or y > 0: tcol(w, x, y, z1, top(x, y) - z1 - .02, .085, 'concrete')
    for y in (-hy + .1, hy - .1): w.beam((-hx, y, top(0, y) - .09), (hx, y, top(0, y) - .09), .10 * k, .15 * k)
    for x in (-hx + .1, hx - .1): w.beam((x, -hy, top(x, 0) - .09), (x, hy, top(x, 0) - .09), .10 * k, .15 * k)
    for a, b in (((-hx + .1, hy - .18), (hx - .1, hy - .18)), ((-hx + .18, -hy + .1), (-hx + .18, hy - .1)), ((hx - .18, -hy + .1), (hx - .18, hy - .1))):
        a, b = np.array(a), np.array(b); c = (a + b) / 2; L = np.linalg.norm(b - a); r = 0 if abs(b[1] - a[1]) < .1 else 90 if a[0] < 0 else -90
        with w.at(c[0], c[1], z1, r): w.boxn([(0, y, .43) for y in (-.27, -.15, -.03)], (L, .112, .04 * k)); w.boxn([(x, -.15, .21) for x in np.linspace(-L / 2 + .25, L / 2 - .25, 3)], (.06 * k, .30, .42)); w.box((0, .09, .80), (L, .035 * k, .10 * k), rotm('x', -10)); w.boxn([(x, .05, .62) for x in np.linspace(-L / 2 + .25, L / 2 - .25, 4)], (.05 * k, .035, .42), rotm('x', -10))
    for x in (-hx + .1, hx - .1):
        for s in (-1, 1): w.beam((x, s * (hy - .16), top(x, hy) - .62), (x, s * (hy - .62), top(x, hy) - .10), .06 * k, .07 * k)
    with w.at(hx + .62, -.2, 0, -90): bench(w, .7, .55, .34); jar(w, 0, 0, .55, .15, .30); dipper(w, .0, .0, .87, 60); cup(w, .26, 0, .55, st.pick((.7, .8, .9), (.5, .55, .5), (1, .6, .5)), 1.2)
    with w.at(0, -hy + .06, top(0, -hy) - .34): sign(w, 'ยินดีต้อนรับ', 1.3, .28)
    lantern(w, 0, 0, top(0, 0) - .7, .14, True, LAMP(w)); w.add(strands([[(0, 0, top(0, 0) - .1), (0, 0, top(0, 0) - .72)]], .005, 'steel', 4)); ferns(w, [(-hx - .42, -hy - .3, 0), (hx + .40, hy + .2, 0), (-hx - .40, hy * .4, 0), (hx * .7, -hy - .42, 0)], .34); pots(w, (hx - .3, -hy - .50), (hx + .1, -hy - .50), 1, 0, (.4, .5)); moss(w, np.c_[(g.random(26) - .5) * 2 * (hx + .3), g.choice([-1, 1], 26) * (hy + .27), .05 + .28 * g.random(26) ** 2], .10, flat=.4)
    with w.at(-hx + .55, -.4, z1): broom(w, (-.42, .0, 1.25), (-.15, -.1, .02))
    a = g.random(18); growth(w, np.c_[(a - .5) * 2 * (hx + .7), g.choice([-1, 1], 18) * (hy + .7), np.full(18, ze - .05)], (.2, 1.1)); debris(w, 1.9, -2.4, 5, .6); return silvered(w, retone(w, fin(w, lean=(.02, .01), sag=.14, H=4.3, col=(-2.7, -2.2, 2.6, .75))), .46, z0=.42)
@asset('WellSala', 'Lanna Houses', 'ศาลาบ่อน้ำ')
def wellsala(st):
    """Village well under its own small roof. No close photograph found; form after the wells in temple yards of the north.
    1 round shaft of old brick with a stone lip worn by ropes, wet floor of cement round it.
    2 four square posts, small steep roof of split shingles.
    3 wooden windlass with rope and a coopered bucket, jars waiting on the paving.
    4 moss and ferns where the water drips."""
    w = W(st, 47, t=st.pick((.74, .67, .60), (1, .94, .88), (1.06, 1.01, .95))); g = w.g; k = w.th; r = .62; h = .78; n = (40, 20, 10)[w.lod]; hx = 1.12; zr = st.pick(3.35, 3.3, 3.75); p = st.pick(.80, .78, 1.0); xo = hx + .62; un = shk(gableroof, w, xo, xo, zr, zr - xo * p, zr - xo * p, -1.55, 1.55, 'tile', .06, .8, .42, .15, 61, fin_=False, t=(.62, .56, .52), bt=(.95, .92, .90), ck=dict(SHK, pale=.10, mossy=.30)); top = lambda x: un(x) - .02
    w.box((0, 0, .06), (3.5, 3.5, .12), m='concrete', t=(.68, .66, .60), b=.03); w.box((0, 0, .15), (2.7, 2.7, .08), m='brick', t=(.85, .82, .8), b=.02); w.add(lathe([(r - .02, .06), (r - .02, h), (r + .17, h), (r + .17, .15)][::-1] if False else [(r + .17, .15), (r + .15, h - .05), (r - .0, h - .05), (r - .0, .05)], n, 'brick', cap=False)); m = st.pick(12, 11, 8); a = np.arange(m) * 360 / m; b = np.radians(a); rm = r + .085; w.boxn(np.c_[np.cos(b) * rm, np.sin(b) * rm, np.full(m, h)], (.24, 2 * np.pi * rm / m - .01, .11), rots('z', a), m='stone', b=.018 * st.bev, j=.12)
    d = np.linspace(0, 2 * np.pi, 25)[:-1]; w.add(ngon(np.c_[np.cos(d) * r, np.sin(d) * r, np.full(24, .24)], 'water').tint((.6, .65, .65)))
    for x in (-hx, hx):
        for y in (-1.02, 1.02): post(w, x, y, .11, top(hx) - .03, .13, st.k == 'S', True)
        w.beam((x, -1.45, top(hx) - .05), (x, 1.45, top(hx) - .05), .09 * k, .13 * k); w.box((x * .86, 0, .95), (.11 * k, .13 * k, 1.75)); [w.beam((x * .86, s * .42, .20), (x * .86, s * .05, .95), .06 * k, .06 * k) for s in (-1, 1)]
    for y in (-1.02, 1.02): w.beam((-hx - .2, y, top(hx) - .06), (hx + .2, y, top(hx) - .06), .09 * k, .13 * k); w.box((0, y, (top(0) + top(hx)) / 2 - .06), (.08 * k, .08 * k, top(0) - top(hx) - .1))
    zw = 1.66; w.add(pole((-hx - .02, 0, zw), (hx + .02, 0, zw), .062 * k, 12, 0, w.lod, 'oldwood')); w.add(tube([(hx + .02, 0, zw), (hx + .16, 0, zw), (hx + .17, 0, zw - .26), (hx + .36, 0, zw - .26)], .016 * k, 8, 'steel')); q = np.linspace(0, 1, 60 if not w.lod else 14); w.add(tube(np.c_[-.20 + .38 * q, .074 * k * np.cos(q * 45), zw + .074 * k * np.sin(q * 45)], .011, 5, 'straw')); xb = .10; w.add(strands([[(xb, -.074, zw), (xb, -.074, h + .55)]], .011, 'straw', 5))
    B = lathe([(.115, 0), (.135, .02), (.155, .27), (.150, .27), (.13, .04), (.001, .03)], (18, 10, 7)[w.lod], 'oldwood', cap=False).tint((1.3, 1.2, 1.05)); w.add(B.mv(xb, -.074, h + .06)); [w.add(lathe([(q_, z), (q_ + .006, z), (q_ + .006, z + .025), (q_, z + .025)], (18, 10, 7)[w.lod], 'steel', cap=False).mv(xb, -.074, h + .06)) for q_, z in ((.137, .04), (.153, .20))]; a = np.linspace(0, np.pi, 11); w.add(tube(np.c_[xb + np.cos(a) * .15, np.full(11, -.074), h + .32 + np.sin(a) * .20], .007, 6, 'steel'))
    w.add(B.mv(-.85, -1.25, .12)); jar(w, .95, -1.35, .12, .20, .38); dipper(w, .95, -1.35, .54, 25); jar(w, 1.35, -1.0, .12, .16, .30); lantern(w, 0, -1.40, top(.0) - .12, .11, True, LAMP(w)); ferns(w, [(1.65, .9, .1), (-1.65, 1.2, .1), (-1.6, -.4, .1)], .42, ('fern', 'taro')); moss(w, np.c_[1.36 * np.sign(g.random(20) - .5), (g.random(20) - .5) * 2.7, np.full(20, .16)], .10, flat=.3)
    growth(w, np.c_[g.choice([-1, 1], 16) * (xo - .1), (g.random(16) - .5) * 3, np.full(16, zr - xo * p)], (.2, .9)); return silvered(w, retone(w, fin(w, lean=(-.025, .01), sag=.1, H=3.4, col=(1.8, 1.6, 2.0, .6))), .88)
@asset('LannaGate', 'Lanna Houses', 'ซุ้มประตูบ้านล้านนา')
def lannagate(st):
    """Gate of a Lanna house yard. Photo: Commons, old gate with carved leaves at Wat Pha Lat and roofed yard gates of the old city; the emblem-like carvings are left out.
    1 two very heavy posts with slimmer posts before and behind them, tied by beams through mortices.
    2 small steep shingle roof along the lane; no kalae, they belong to the gables of a house.
    3 double doors of wide boards with battens, one leaf shut, the other half open, carved valance under the beam.
    4 short picket fence at both sides; the wood is grey-brown, darker under the roof."""
    w = W(st, 50, t=st.pick((.78, .62, .50), (1, .94, .88), (1.08, 1.02, .95))); g = w.g; k = w.th; hw = 1.15; H = 2.55; zr = H + st.pick(.92, .88, 1.15); xo = .92; p = st.pick(.80, .78, .95)
    with w.at(rz=90): un = shk(gableroof, w, xo, xo, zr, zr - xo * p, zr - xo * p, -hw - .85, hw + .85, 'tile', .05, 0, .42, .14, 91, fin_=False, t=(.62, .56, .52), bt=(.95, .92, .90), ck=dict(SHK, pale=.10, mossy=.30))
    top = lambda y: un(y) - .02
    for s in (-1, 1): post(w, s * hw, 0, 0, top(0) - .12, .22, st.k == 'S', True); [post(w, s * hw, y, 0, top(.52) - .05, .12, False, True) for y in (-.52, .52)]; w.beam((s * hw, -.85, top(.55) - .07), (s * hw, .85, top(.55) - .07), .10 * k, .13 * k); [w.beam((s * hw, y * .50, 1.6), (s * hw, y * .10, 2.05), .06 * k, .08 * k) for y in (-1, 1)]; [w.box((s * hw, 0, z), (.07 * k, 1.05, .10 * k)) for z in (.45, 1.25)]; kalae(w, 0, 0, 0, .01) if False else None
    for y in (-.52, .52): w.beam((-hw - .6, y, top(.52) - .04), (hw + .6, y, top(.52) - .04), .09 * k, .12 * k)
    w.beam((-hw - .75, 0, top(0) - .10), (hw + .75, 0, top(0) - .10), .11 * k, .15 * k); w.box((0, 0, 2.18), (2 * hw + .5, .13 * k, .18 * k)); w.add(K.pelmet(st, 2 * hw - .24, .34, 'woodcarve', 'oldwood', .05).tint(w.t0).mv(0, -.03, 2.08)); w.box((0, 0, .06), (2 * hw - .2, .14, .10))
    for i, (x, a) in enumerate(((-hw + .115, st.pick(7, 22, 72)), (hw - .115, 180 - st.pick(54, 95, 72)))):
        with w.at(x, 0, .13, a): leafd(w, hw - .12, 1.92, 'board', -1 if i == 0 else 1, (1.05, 1., .95), None)
    with w.at(0, -.60, 2.36): sign(w, 'ยินดีต้อนรับ', 1.38, .29, h=st.pick(.205, .205, .185))
    for s in (-1, 1): lantern(w, s * (hw - .32), -.62, top(.62) - .02, .13, s > 0 or w.k != 'H', LAMP(w)); pot(w, s * (hw + .52), -.42, 0, .55, 'bush', 1); rail(w, (s * (hw + .11), 0, 0), (s * (hw + .85), 0, 0), 1.15, 'slat', 9., ends=(False, True))
    w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.9, .8, .12)).mv(0, -.55, .04)); C_ = np.c_[(g.random(16) - .5) * 3.6, g.choice([-1, 1], 16) * .85, np.full(16, zr - .75)]; C_[(np.abs(C_[:, 0]) < .98) & (C_[:, 1] < 0), 1] = .85; growth(w, C_, (.2, .9)); return silvered(w, retone(w, fin(w, .004 if st.k == 'N' else None, lean=(.045, .02), sag=.08, H=3.4, col=(1.7, -.4, 1.6, .35))), .62)
@asset('FenceTeak', 'Lanna Houses', 'รั้วไม้สัก')
def fenceteak(st):
    """Picket fence of an old teak house. Photo: fences of the wooden houses in the Commons views of Chiang Mai (in the background only).
    1 pickets with a simple point, all a little different in height and lean, silver-grey with brown under the rails.
    2 square posts with turned knobs, two rails behind.
    3 grass and moss along the foot. Module 3 m, a post at the left end."""
    w = W(st, 51, t=st.pick((1.05, .96, .86), (1.05, 1., .95), (1.05, 1., .95))); g = w.g; k = w.th; L = 3.; h = 1.25
    for x in (-L / 2, 0): post(w, x, .03, 0, h + .08, .13, st.k == 'S', True); w.add(lathe([(.075, 0), (.085, .03), (.05, .06), (.065, .10), (.001, .17)], 10, 'oldwood').sc(k).mv(x, .03, h + .07))
    for z in (.30, .95): w.box((0, 0, z), (L, .045 * k, .085 * k))
    sp = st.pick(.125, .125, .21) * (1, 1.5, 3)[w.lod]; n = round(L / sp); x = -L / 2 + (np.arange(n) + .5) / n * L; hw = L / n * .42; kp = np.ones(n, bool) if st.k != 'H' else g.random(n) > .17; H_ = h * (1 + g.normal(size=n) * st.pick(.008, .035, 0)); u = prism([(-hw, 0), (hw, 0), (hw, .90), (hw * .55, .955), (0, 1.), (-hw * .55, .955), (-hw, .90)], .022 * k, .004, 'oldwood'); u = grainz(u); w.add(arr(u, rots('y', g.normal(size=n) * st.pick(.5, 4, 0))[kp], np.c_[x, np.full(n, -.036 * k), np.full(n, .10)][kp], np.c_[np.ones((n, 2)), H_][kp], w.tn(n, .20, (1, 1, 1))[kp], g.random((n, 2))[kp]))
    m = 12; a = (g.random(m) - .5) * L; ferns(w, [(-.9, .12, 0), (1.1, .10, 0)], .34, ('fern', 'bush')); moss(w, np.c_[a, -.04 + 0 * a, np.full(m, .11)], .07, flat=.5); growth(w, np.c_[(g.random(10) - .5) * L, np.full(10, -.05), np.full(10, h)], (.2, .9), .8, r=.007); phang(w, .55, -.35, 0); return retone(w, fin(w, .002 if st.k == 'N' else None, lean=(0, .05), H=1.4), 'silverwood')
@asset('StairWood', 'Lanna Houses', 'บันไดไม้')
def stairwood(st):
    """House stair of a raised wooden house. Photo: the stair of the kalae houses (Commons, terrace views).
    1 open treads of thick planks between two stringers, middle of the treads worn pale.
    2 square newels with a turned knob, slim turned balusters.
    3 stone at the foot, water jar with a dipper to wash the feet, sandals left on the ground."""
    w = W(st, 52, t=st.pick((.90, .77, .68), (1.06, 1., .95), (1.06, 1., .95))); z = 2.1; k = w.th
    with w.at(0, -1.55, 0): stair(w, 1.2, .03, z, 2.3, (True, True), 'turned'); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.45, .7, .18)).mv(0, -.40, .06)); [finial_(w, s * .60, .10, 1.08, .26) for s in (-1, 1)]
    deckb(w, -.75, .75, .75, 1.85, z, .16, .032, 'x', .5, None); [post(w, x, y, 0, z - .28, .16) for x in (-.62, .62) for y in (.87, 1.73)]; [w.beam((-.85, y, z - .24 * k), (.85, y, z - .24 * k), .10 * k, .18 * k) for y in (.87, 1.73)]; [rail(w, (s * .69, .80, z), (s * .69, 1.80, z), .82, 'turned', 2.) for s in (-1, 1)]
    for s in (-1, 1): w.beam((s * .62, .90, .5), (s * .62, 1.70, z - .5), .05 * k, .09 * k)
    jar(w, -.95, -1.75, 0, .21, .42); dipper(w, -.95, -1.75, .48, 40); sandals(w, .25, -2.25, 0, 5, 2, .3); pot(w, .95, -1.55, 0, .42); growth(w, [(-.6, .2, 1.5), (.6, -.3, 1.2), (.6, 1.2, 2.0), (-.5, 1.7, 1.9)], (.3, 1.2)); debris(w, .9, .2, 4, .5); phang(w, .80, -2.20, 0); return retone(w, fin(w, .003 if st.k == 'N' else None, lean=(.05, 0), H=3, col=(-.9, .3, 1.5, .3)))
@asset('WoodBridgeSmall', 'Lanna Houses', 'สะพานไม้เล็ก')
def woodbridgesmall(st):
    """Small garden bridge of sawn teak. No photograph found.
    1 two beams on stone sills, boards laid across with dark joints, a slight rise.
    2 turned balusters under a flat hand rail, posts with knobs, one arm with a paper lamp.
    3 boards grey and worn pale, rails brown."""
    w = W(st, 53, t=st.pick((.90, .77, .68), (1.06, 1., .95), (1.06, 1., .95))); g = w.g; k = w.th; L, wd, z = 3.4, 1.5, .62; ar = st.pick(.10, .02, .42); arch = lambda x: ar * (1 - (x / (L / 2)) ** 2); X = np.linspace(-L / 2, L / 2, 7)
    for y in (-.55, .55): [w.beam((a, y, z - .16 + arch(a)), (b, y, z - .16 + arch(b)), .13 * k, .22 * k, ext=.012) for a, b in zip(X[:-1], X[1:])]
    for s in (-1, 1): w.box((s * (L / 2 - .12), 0, (z - .27) / 2), (.42, wd + .25, z - .27), m='streamrock' if st.k != 'S' else 'stone', b=.03 * st.bev); w.box((s * (L / 2 + .26), 0, .13), (.5, wd, .26), m='streamrock' if st.k != 'S' else 'stone', b=.03 * st.bev)
    n = max(3, round((L + .1) / (.155 * st.pick(1, 1, 1.6) * (1, 1.8, 5)[w.lod]))); x = np.linspace(-L / 2, L / 2, n); kp = np.ones(n, bool) if st.k != 'H' else (g.random(n) > .14) & (np.abs(x + .5) > .22); w.boxn(np.c_[x, 0 * x, z - .03 + arch(x)][kp], (L / (n - 1) - .010, wd, .045 * k), rots('y', np.degrees(np.arctan(2 * ar * x / (L / 2) ** 2)))[kp] @ rots('z', g.normal(size=n)[kp] * st.pick(.4, 2.5, 0)), j=.2, m='deckwood', t=(1.0, .94, .88))
    for s in (-1, 1):
        y = s * (wd / 2 - .06); Q = np.linspace(-L / 2 + .08, L / 2 - .08, 4)
        for i in range(3): rail(w, (Q[i], y, z - .02 + arch(Q[i])), (Q[i + 1], y, z - .02 + arch(Q[i + 1])), .84, 'turned', 1.9, ends=(i == 0, True))
        for q in (0, 3): w.add(lathe([(.075, 0), (.085, .03), (.05, .06), (.065, .10), (.001, .17)], 10, 'oldwood').sc(k).mv(Q[q], y, z + .86 + arch(Q[q])))
    with w.at(-L / 2 + .08, -wd / 2 + .06, z + .88): w.add(pole((0, 0, 0), (0, 0, .75), .028 * k, 9, 0, w.lod, 'oldwood')); w.beam((0, 0, .72), (0, -.34, .72), .035 * k, .045 * k); lantern(w, 0, -.32, .70, .10, True, LAMP(w), .05)
    ferns(w, [(s * (L / 2 + .1), y, .02) for s in (-1, 1) for y in (-1.0, .98)], .42, ('fern', 'taro')); growth(w, np.c_[(g.random(12) - .5) * L, g.choice([-1, 1], 12) * .7, np.full(12, z)], (.2, .55)); moss(w, np.c_[(g.random(14) - .5) * L, g.choice([-1, 1], 14) * .72, np.full(14, z)], .06, flat=.3); return retone(w, fin(w, .002 if st.k == 'N' else None, lean=(.0, .03), H=2, col=(.6, .9, 1.2, .16)))
@asset('BuffaloShed', 'Lanna Houses', 'คอกควาย')
def buffaloshed(st):
    """Buffalo shed beside the fields. Photo: thatched shelters in the fields of the north (Commons, small in the views); the animals are out.
    1 crooked round posts, rails of poles tied or pegged, open on all sides.
    2 grey-brown grass roof with a ragged edge that comes down low.
    3 trodden mud, loose straw, a wooden trough, a wooden bell on a rope."""
    w = W(st, 49, t=st.pick((1.0, .88, .76), (1, 1, 1), (1, 1, 1))); g = w.g; k = w.th; hx, hy = 2.2, 1.7; H = 2.0; ov = .6; zr = H + st.pick(1.15, 1.1, 1.5); xo = hy + ov; ze = H - .28; hs = np.array([.38, .85, 1.25])
    with w.at(rz=90): un = thk(gableroof, w, xo, xo, zr, ze, ze, -hx - .55, hx + .55, 'thatch', .08, .9, .50, seed=81, t=st.pick((.86, .84, .82), (1, 1, 1), (1, 1, 1)), ck=dict(dens=.85), fas=False, fin_=False)
    top = lambda y: un(y) - .02; lg = lambda a, b, r: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * st.pick(.018, .03, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * np.linspace(1.1, .9, 5) * w.st.pick(1, 1, 1.3), (9, 6, 4)[w.lod], 'oldwood').tint(w.tn(1, .2, (1, 1, 1))[0]))
    for x in (-hx, 0, hx):
        for y in (-hy, hy): lg((x, y, 0), (x, y, top(hy)), .072)
        lg((x, -hy - .4, top(hy) - .02), (x, hy + .4, top(hy) - .02), .055); lg((x, 0, top(hy)), (x, 0, top(0)), .05)
    for y in (-hy, hy): lg((-hx - .4, y, top(hy) + .05), (hx + .4, y, top(hy) + .05), .058)
    for z in hs: lg((-hx - .2, hy + .07, z), (hx + .2, hy + .07, z + .02), .042); lg((-hx - .07, -hy - .2, z), (-hx - .07, hy + .2, z + .02), .042); lg((hx + .07, -hy - .2, z), (hx + .07, hy + .2, z), .042); lg((-hx - .2, -hy - .07, z), (.15, -hy - .07, z), .042)
    for z in hs[:2 if st.k != 'H' else 1]: lg((-.1, -hy - .10, z + .05), (hx + .25, -hy - .10, z), .038)
    w.add(grid(np.stack([np.stack([X, Y, .03 + .05 * vnoise(np.c_[X, Y, 0 * X], 1.2, 5, 3) * (np.abs(X) < hx) * (np.abs(Y) < hy) - .03 * ((np.abs(X) > hx + .1) | (np.abs(Y) > hy + .1))], 1) for X, Y in ((np.full(15, x), np.linspace(-hy - .3, hy + .3, 15)) for x in np.linspace(-hx - .3, hx + .3, 19))]), 'mudbank', np.stack(np.meshgrid(np.linspace(0, 5, 19), np.linspace(0, 4, 15), indexing='ij'), -1)).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], 0)]))
    with w.at(-.4, hy - .45, .04): L = 1.9; w.box((0, 0, .32), (L, .50, .05)); [w.box((0, s * .25, .46), (L, .05 * k, .30)) for s in (-1, 1)]; [w.box((s * L / 2, 0, .42), (.05 * k, .55, .38)) for s in (-1, 1)]; [w.box((s * .7, 0, .15), (.09, .5, .30)) for s in (-1, 1)]; n = (150, 50, 12)[w.lod]; C = np.c_[(g.random(n) - .5) * L * .9, (g.random(n) - .5) * .42, .44 + .12 * g.random(n)]; q = np.c_[g.normal(size=(n, 2)), .35 * g.normal(size=n)] * .16; w.add(strands(np.stack([C - q, C + [0, 0, .04], C + q], 1), .006 * st.pick(1, 1, 2), 'straw', 3))
    n = (260, 80, 16)[w.lod]; C = np.c_[(g.random(n) - .5) * 3.6, (g.random(n) - .5) * 2.4, .06 + .05 * g.random(n)]; q = np.c_[g.normal(size=(n, 2)) * .14, g.normal(size=n) * .02]; w.add(strands(np.stack([C - q, C + [0, 0, .015], C + q], 1), .005 * st.pick(1, 1, 2.2), 'straw', 3)); w.add(lathe([(.42, 0), (.46, .1), (.40, .5), (.22, .75), (.03, .92), (.001, .95)], (14, 9, 6)[w.lod], 'straw').mv(hx - .55, hy - .6, .03))
    w.add(tube(catmull(np.array([(hx, -hy + .02, 1.0), (hx - .12, -hy - .10, .7), (hx - .05, -hy - .16, .5), (hx + .1, -hy - .14, .72), (hx + .02, -hy - .08, 1.0)]), 5), .013, 6, 'straw')); w.add(lathe([(.05, 0), (.075, .02), (.065, .12), (.03, .16), (.001, .165)], 12, 'oldwood', cap=False).tint((1.4, 1.2, .95)).mv(hx - .02, -hy - .16, .36)); basket(w, -hx - .5, -hy - .3, 0, .26, .34, ('villeaf', (.7, .85, .45)))
    lantern(w, 0, -hy - .2, top(hy) - .04, .10, True, LAMP(w)); growth(w, np.c_[(g.random(16) - .5) * 5, np.full(16, -xo + .1), np.full(16, ze)], (.2, .9), r=.007); return retone(w, fin(w, .006 if st.k == 'N' else None, lean=(-.05, .02), sag=.1, H=3.2, col=(-2.7, -2.2, 2.4, .7)), 'silverwood')
@asset('BambooHouse_Hill', 'Lanna Houses', 'บ้านไม้ไผ่บนดอย')
def bamboohill(st):
    """House of a hill village. Photos: hill village in Chiang Mai province and thatched Akha houses of the same type (Commons): deep grass roof that hides half of the walls.
    1 very deep hipped roof of cut grass, grey-brown, thick rounded ridge, eave at breast height of the floor.
    2 walls of plaited bamboo between dark wooden posts, one low door, hardly a window.
    3 raised floor of split bamboo with an open drying terrace in front.
    4 maize and chillies drying, rice mortar with pestle and firewood under the floor."""
    w = W(st, 48, t=st.pick((.98, .88, .78), (1., .96, .9), (1., .96, .9))); g = w.g; k = st.pick(1, 1, 1.35); hx, hy, z1 = 2.5, 2.2, 1.25; H = 1.95; ex, ey = hx + .85, hy + .75; ze = z1 + H - .62; zr = ze + st.pick(2.85, 2.7, 3.3); xb = .85; zb = zr - .98
    with w.at(rz=90): un = thk(hipgable, w, ey, ex, zr, zb, ze, xb, hx - .85, hx - .45, 'thatch', .12, 71, raf=.45, m='bamboo', t=st.pick((.84, .81, .78), (1, 1, 1), (1, 1, 1)), ck=dict(dens=.72))
    top = lambda x, y: un(y, x) - .06; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, -hy; P_ = lambda x, y: posttop(top, x, y, .07) if (abs(x) > hx - .3 or abs(y) > hy - .3) else None; bdeck(w, -hx, hx, -hy, hy, z1, posts=P_); bdeck(w, -hx - .1, .6, -hy - 1.9, -hy - .02, z1 - .10)
    for y in (-hy + .1, hy - .1): bam(w, (-hx + .02, y, top(0, y) - .06), (hx - .02, y, top(0, y) - .06), .045)
    for x in (-hx + .1, hx - .1): bam(w, (x, -hy + .02, top(x, 0) - .06), (x, hy - .02, top(x, 0) - .06), .045)
    zt = top(0, -hy) - z1 - .02
    with w.at(0, -hy + .06, z1): o = [(-.55, .30, .02, 1.62), (1.1, 1.75, .75, 1.25)]; matwall(w, -hx + .08, hx - .08, .03, zt, o); frame_(w, *o[0], .07, .06, False, m='bamboo'); frame_(w, *o[1], .07, .05, m='bamboo'); w.box((-.12, .9, .85), (1.6, .02, 1.7), t=(.13, .12, .11), b=0) if st.k != 'S' else warm(w, *o[0], .9)
    with w.at(-1.42, -hy - .045, z1 + (.02 if st.k != 'H' else .07), 0, 0, 0 if st.k != 'H' else 7): matwall(w, .02, .84, .0, 1.58, step=.8)          # sliding door panel, pushed open
    for s in (1, 3):
        with w.side(s, hx - .06, hy, z1): matwall(w, -hy + .08, hy - .08, .03, top(hx, 0) - z1 - .02, [(-.3, .3, .75, 1.2)]); frame_(w, -.3, .3, .75, 1.2, .07, .05, m='bamboo')
    with w.side(2, hx, hy - .06, z1): matwall(w, -hx + .08, hx - .08, .03, zt)
    brail(w, (-hx, -hy - 1.82, z1 - .10), (.5, -hy - 1.82, z1 - .10), .66, 2, 1.4); brail(w, (-hx - .02, -hy - 1.8, z1 - .10), (-hx - .02, -hy - .1, z1 - .10), .66, 2, 1.6)
    with w.at(-.0 + 1.42, -hy - .95, 0, 90): stair(w, .85, .02, z1 - .10, .80, (False, False), n=5)
    m = st.pick(26, 14, 12); x = np.linspace(-hx - .3, hx + .3, m); cob = lathe([(.001, 0), (.020, .01), (.027, .06), (.022, .15), (.008, .19)], 9, 'straw'); w.add(arr(cob, rots('x', 180 + g.normal(size=m) * 8), np.c_[x, np.full(m, -ey + .30), top(0, -ey + .30) - .10 + 0 * x], np.full((m, 3), st.pick(1, 1, 1.5)), w.tn(m, .2, np.array((1.55, 1.05, .35)) * st.pick(1, .45, 1) / w.t0))) if w.lod < 2 else None; bam(w, (-hx - .30, -ey + .30, top(0, -ey + .30) - .08), (hx + .30, -ey + .30, top(0, -ey + .30) - .08), .022)
    tray(w, -1.6, -hy - .95, z1 - .07, .46, (.62, .06, .03) if st.k != 'H' else (.4, .2, .15)); tray(w, -.55, -hy - 1.15, z1 - .07, .42, (.75, .65, .35)); basket(w, -2.2, -hy - .4, z1 - .10, .20, .36, flare=1.35); basket(w, .25, -hy - .35, z1 - .10, .17, .26)
    with w.at(1.1, .4, 0): firewood(w, 1.9, .85, .45, .055)
    with w.at(-1.4, .2, 0): w.add(lathe([(.23, 0), (.26, .05), (.20, .22), (.28, .46), (.30, .52), (.26, .52), (.20, .40), (.001, .36)], (18, 11, 8)[w.lod], 'oldwood', cap=False)); w.add(pole((-.05, 0, .42), (.35, .2, 1.05), .034, 8, 0, w.lod, 'oldwood').tint((1.3, 1.2, 1.05)))
    basket(w, -.5, .9, 0, .25, .2); sandals(w, 1.0, -hy - 1.3, 0, -80, 1); lantern(w, -.9, -hy - .30, top(0, -hy) - .15, .11, True, LAMP(w)); washing(w, (-hx - .1, -hy - 1.7, z1 + 1.35), (-hx - .1, hy * .0 - .4 - hy, z1 + 1.35), 0) if False else None; a = g.random(24); growth(w, np.c_[(a - .5) * 2 * ex, g.choice([-1, 1], 24) * ey, np.full(24, ze - .05)], (.2, 1.0), r=.007); debris(w, 2.4, -3.2, 7, .8, 'bamboo'); return retone(w, fin(w, .004 if st.k == 'N' else None, lean=(.04, -.02), sag=.2, H=5, col=(3.2, -2.6, 3.0, 1.05)), 'silverwood')
def bananas(w, x, y, z, rz=0, green=False):
    """one bunch: three hands on a stalk, short thick fruit bent upwards"""
    st, g = w.st, w.g; n = (27, 9, 4)[w.lod] if st.k != 'S' else (12, 7, 4)[w.lod]; a = np.linspace(0, 1, 6); f = tube(np.c_[.075 * np.sin(a * 2.1), 0 * a, .155 * a], np.array([.007, .016, .019, .018, .012, .004]) * st.pick(1, 1, 1.5), (7, 5, 4)[w.lod], 'plastic').uvswap(); r = np.arange(n) // 9; R = rots('z', np.arange(n) * 40 + r * 14 + rz) @ rots('y', 34 + 6 * g.random(n)); c = np.array(st.pick((.80, .52, .05) if not green else (.34, .46, .08), (.34, .27, .12), (1., .85, .3))); w.add(arr(f, R, np.c_[np.full((n, 1), x), np.full(n, y), z + .02 + .075 * r], np.full((n, 3), st.pick(1, 1, 1.25)), w.tn(n, .16, c / w.t0))); w.add(pole((x, y, z), (x + .02, y, z + .30), .014, 6, 0, w.lod, 'bark'))
def cane(w, a, b, n=14):
    """bundle of sugar cane"""
    g = w.g; a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; s = nz(np.cross(d, (0, 0, 1.)))
    for i in range(n): o = s * (.032 * (i % 6) - .08) + A3(0, 0, .031 * (i // 6)); w.add(pole(a + o + nz(d) * g.normal() * .05, b + o + nz(d) * g.normal() * .06, .0155 * w.st.pick(1, 1, 1.4), (8, 6, 4)[w.lod], .14, w.lod).tint(np.array(w.st.pick([(.30, .34, .12), (.36, .20, .14), (.42, .44, .20)][i % 3], (.4, .36, .25), (.65, 1., .6)))))
@asset('ElephantCampSala', 'Countryside', 'โรงเรือนปางช้าง')
def elephantcamp(st):
    """Photo: the long thatched shelter at the show ground of an elephant camp in Mae Sa (Commons, 'Elephant soccer'); no riding seats, no chains.
    1 long, low and dark: slim dark log posts about 16 cm thick, eave at 2.9 m, open towards the yard.
    2 thatch of old grass, grey-brown, low pitch (about 31 degrees), hanging as a ragged fringe over the front.
    3 earth floor, pale trodden sand; a low bar on short posts keeps visitors back.
    4 feeding counter at one end: green and yellow bananas, sugar cane, a bucket.
    5 at the back a low platform of planks for the keepers, a water drum, a bundle of fodder grass.
    6 everything repaired with what was there: posts not quite upright, poles tied with wire."""
    w = W(st, 66, t=st.pick((.74, .62, .52), (1.08, 1.02, .95), (1.08, 1.02, .95))); g = w.g; k = w.th; hx, hy = 3.1, 1.95; ze = 2.92; p = .60; o1, o2 = .80, .55; zr = ze + (hy + o1) * p
    with w.at(rz=90): un = thk(gableroof, w, hy + o1, hy + o2, zr, ze, zr - (hy + o2) * p, -hx - .52, hx + .52, 'thatch', .10, .75, .48, seed=101, t=st.pick((.80, .76, .73), (1, 1, 1), (1, 1, 1)), ck=dict(dens=1.0), fas=False, fin_=False)
    top = lambda y: un(y) - .03; w.top, w.hx, w.hy, w.z1, w.yf = (lambda x, y: top(y)), hx, hy, .1, -hy
    def lg(a, b, r, t=(1, 1, 1), n=5): w.add(tube(np.linspace(a, b, n) + g.normal(size=(n, 3)) * st.pick(.012, .025, 0) * np.r_[0, np.ones(n - 2), 0][:, None], r * np.linspace(1.10, .90, n) * st.pick(1, 1, 1.3), (12, 8, 5)[w.lod], 'oldwood').tint(w.tn(1, .18, t)[0]))
    X = np.linspace(-hx + .08, hx - .08, 5); X[1:4] += g.normal(size=3) * .06
    for i, x in enumerate(X):
        for y in (-hy, hy): lg((x + g.normal() * .03, y + g.normal() * .03, 0), (x, y, top(y) - .06), .085)
        if i % 2 == 0: lg((x, .0, 0), (x, .0, top(0) - .16), .080)
        else: lg((x, 0, top(hy) - .1), (x, 0, top(0) - .16), .055)
        lg((x, -hy - .25, top(hy) - .16), (x, hy + .25, top(hy) - .16), .062); [w.beam((x, s * (hy - .02), top(hy) - .75), (x, s * (hy - .60), top(hy) - .20), .055 * k, .055 * k) for s in (-1, 1)]
    for y in (-hy, 0, hy): z = top(y) - (.07 if y else .15); lg((-hx - .45, y, z), (hx + .45, y, z), .066, n=7)
    # yard floor
    m = 22 if not w.lod else 8; U, V_ = np.meshgrid(np.linspace(-1, 1, m + 1), np.linspace(-1, 1, m + 1), indexing='ij'); rr = np.maximum(np.abs(U), np.abs(V_)); q = grid(np.stack([U * 3.65, V_ * 2.72, np.maximum(.055 * (1 - rr ** 6) + .020 * vnoise(np.c_[U.ravel() * 3.5, V_.ravel() * 2.7, 0 * U.ravel()], 1.1, 5, 3).reshape(U.shape) * (1 - rr ** 4), .0)], -1), 'soil', np.stack([U * 3.65, V_ * 2.72], -1)); w.add(orientto(q, (0, 0, 1)).tint(st.pick((1.75, 1.62, 1.42), (.9, .86, .8), (1.3, 1.2, 1.1))))
    # low bar with the board
    yb = -hy - .42
    for x in (-1.15, .25, 1.65, 3.0): lg((x, yb, 0), (x + g.normal() * .02, yb, 1.02), .050)
    for z in (.52, .95): lg((-1.35, yb - .05, z), (3.2, yb - .05, z + g.normal() * .02), .036, (1.15, 1.1, 1.05), 7)
    with w.at(.95, yb - .105 * k, .72, 0, -3): sign(w, 'ยินดีต้อนรับ', 1.5, .34)
    # feeding counter
    with w.at(-2.35, -hy - .30, 0):
        [lg((x, y, 0), (x, y, 1.0), .045) for x in (-.72, .72) for y in (-.26, .26)]; w.boxn([(0, -.27 + .135 * i, 1.03) for i in range(5)], (1.72, .125, .040 * k), t=(1.25, 1.2, 1.15), j=.25); w.boxn([(0, y, .97) for y in (-.26, .26)], (1.6, .06, .08)); w.boxn([(0, y, .40) for y in (-.22, 0, .22)], (1.55, .18, .03 * k)); [bananas(w, x, y, 1.05, x * 90, gn) for x, y, gn in ((-.66, .12, 0), (-.36, -.10, 1), (-.08, .14, 0), (.20, -.12, 0))]; [bananas(w, x, .0, .42, x * 80, True) for x in (-.5, -.15)]; cane(w, (-.10 + .42, -.02, 1.08), (.86, -.02, 1.08), 1) if False else cane(w, (.40, -.24, 1.07), (.62, .95, 1.07), 12)
        w.add(lathe([(.13, 0), (.165, .28), (.175, .285), (.165, .29), (.155, .28), (.12, .02), (.001, .02)], (16, 10, 7)[w.lod], 'plastic', cap=False).tint(st.pick((.62, .06, .05), (.4, .2, .18), (1., .5, .4))).mv(.45, .02, .42))
    # platform of the keepers, water drum, fodder
    with w.at(1.2, hy - .62, 0): deckb(w, -1.35, 1.35, -.50, .50, .46, .19, .034, 'x', .6, None); [lg((x, y, 0), (x, y, .33), .06) for x in (-1.2, 0, 1.2) for y in (-.38, .38)]; w.box((-.5, .1, .475), (1.1, .62, .012), m='weave', t=(.95, .82, .66), b=0); basket(w, .75, .12, .46, .20, .20); jar(w, 1.12, -.1, .46, .12, .22)
    barrel(w, -2.65, hy - .45, .03); n = (260, 90, 16)[w.lod]; C = np.c_[-1.35 + g.normal(size=n) * .34, hy - .55 + g.normal(size=n) * .20, .06 + .42 * g.random(n) ** 1.6]; q = np.c_[g.normal(size=(n, 2)), .4 * g.normal(size=n)] * .22; w.add(strands(np.stack([C - q, C + [0, 0, .06], C + q], 1) * [1, 1, 1], .005 * st.pick(1, 1, 2), 'straw', 3, st.pick((.72, .82, .36), (.8, .76, .6), (.8, 1., .6)))) if st.k != 'S' or True else None
    n = (150, 50, 12)[w.lod]; C = np.c_[(g.random(n) - .5) * 6.2, (g.random(n) - .5) * 4.4, .062 + .01 * g.random(n)]; q = np.c_[g.normal(size=(n, 2)) * .10, 0 * np.zeros(n)]; w.add(strands(np.stack([C - q, C + [0, 0, .008], C + q], 1), .004 * st.pick(1, 1, 2), 'straw', 3, (.95, .88, .7)))
    lg((-3.0, -.3, .16), (-1.5, .25, .15), .15, (1.05, 1.0, .95), 4)                       # log to play with
    bulb(w, -1.2, -.2, top(.2) - .2, .4, lit=True); bulb(w, 1.4, -.2, top(.2) - .2, .4, lit=st.k != 'H'); a = g.random(24); growth(w, np.c_[(a - .5) * 2 * (hx + .5), np.full(24, -hy - o1 + .05), np.full(24, ze)], (.2, 1.1)); ferns(w, [(-3.35, 2.2, 0), (3.3, 2.0, 0), (.2, 2.45, 0)], .45, ('bush', 'fern', 'blade')); debris(w, -2.6, -2.4, 6, .7)
    return retone(w, fin(w, lean=(.02, .012), sag=.16, H=4.6, col=(-3.4, -2.6, 2.9, .9)), 'silverwood')
def plate(w, t, L, h, c=None, lc=None, seed=0):
    """thin sheet-metal board, painted green-grey, letters by hand in white, nail heads, rust at the edges; centre at the origin, face to -y"""
    st = w.st; c = np.asarray(c if c is not None else st.pick((.115, .205, .135), (.09, .13, .09), (.2, .6, .5))); lc = lc or st.pick((.92, .92, .86), (.62, .62, .54), (1., .95, .84)); n = 9 if not w.lod else 3; g = np.random.default_rng(seed + 5); X, Z = np.meshgrid(np.linspace(-L / 2, L / 2, n * 2), np.linspace(-h / 2, h / 2, n), indexing='ij'); Y = .010 * vnoise(np.stack([X * 2.3, 0 * X + seed, Z * 2.3], -1).reshape(-1, 3), 1., 3, 2).reshape(X.shape) * st.pick(1, 2.4, .3); f = orientto(grid(np.stack([X, Y, Z], -1), 'paint', np.stack([X, Z], -1)), (0, -1, 0)); e = np.maximum(np.abs(f.v[:, 0]) / (L / 2), np.abs(f.v[:, 2]) / (h / 2)); r = (sstep(.90, 1., e + .22 * vnoise(f.v * 7 + seed, 1., 4, 2)) * st.pick(.8, 1, 0))[:, None]; col = c * (1 + .22 * vnoise(f.v * 3 + seed, 1., 6, 3))[:, None]; col = col * (1 - r) + np.array((.22, .085, .035)) * r; w.add(f.cp(c=col), f.mv(0, .004, 0).flip().cp(c=col * .5))
    word(w, t, min(h * .58, L * .84 / LET[t][4]), 0, 0, -.013, lc)
    if w.mk(0): [w.add(lathe([(.011, 0), (.010, .004), (.001, .007)], 7, 'steel', cap=False).rot('x', 90).tint((.3, .16, .10)).mv(x, -.008, z)) for x in (-L * .46, L * .46, 0) for z in ((h * .42,) if x == 0 else (-h * .40, h * .40))]
@asset('ForestPathModule', 'Wat Umong', 'ทางเดินในป่า วัดอุโมงค์')
def forestpath(st):
    """Photo: the paved court and paths under the trees of Wat Umong (Commons). No measurements found; slab size judged from people's feet.
    1 square cast cement slabs of about 20 cm laid on the diagonal, triangles along both edges.
    2 grey-beige, each a little different, black-green with algae where the shade is deepest, worn pale in the middle.
    3 wide open joints filled with moss and earth, no two slabs quite level; roots have lifted some, one is broken.
    4 edge of old bricks on end, partly sunk, then earth with leaves, stones and ferns that runs out raggedly and dips under the forest floor.
    5 the module is 6 m long and 1.9 m wide between the bricks; its ends fit the next one (22 slabs, half slabs at the joint)."""
    w = W(st, 73); g = w.g; L = 6.; H = st.k == 'H'; NJ = 22; dg = L / NJ; s0 = dg / math.sqrt(2); hw = dg * 3.5; hh = .055; yo = lambda y: 1.36 + sum(a_ * np.sin(2 * np.pi * k_ * y / L + k_ * 1.7) for a_, k_ in ((.10, 1), (.07, 3), (.06, 5), (.045, 8), (.035, 13), (.03, 19))); e_ = lambda y: np.clip(1 - (np.abs(y) / 3.) ** 6, 0, 1); gz = lambda x, y: .062 + e_(y) * (st.pick(.022, .060, .010) * vnoise(np.stack([np.ravel(x), np.ravel(y), 0. * np.ravel(x)], -1), .9, 3, 3).reshape(np.shape(x))) - .014 * (np.asarray(x) / hw) ** 2
    if w.lod == 2: w.box((0, 0, .04), (2 * hw, L, .08), m='concrete', t=(.60, .56, .48))
    else:
        C = [(i * dg, -L / 2 + (j + .5) * dg, 0) for i in range(-3, 4) for j in range(NJ)] + [(q * dg / 2, -L / 2 + j * dg, 0) for q in (-5, -3, -1, 1, 3, 5) for j in range(1, NJ)]; T = [(s * hw, -L / 2 + j * dg, 90 * s) for s in (-1, 1) for j in range(1, NJ)] + [(q * dg / 2, s * L / 2, 90 + 90 * s) for q in (-5, -3, -1, 1, 3, 5) for s in (-1, 1)]; gap = .007
        a = (s0 - 2 * gap) / 2; full = prism([(-a, -a), (a, -a), (a, a), (-a, a)], hh, .006 * st.bev, 'concrete').rot('x', 90).rot('z', 45); full = full if normals(full)[:, 2].sum() is None else full; r = dg / 2 - gap * 1.4; half = prism([(-r, -gap * .8), (r, -gap * .8), (0, -r)][::-1], hh, .006 * st.bev, 'concrete').rot('x', 90)
        def lay(u, P, lost):
            P = np.array(P, float); P = P[g.random(len(P)) >= lost]; n = len(P); d = 1e-2; zx, zy = [(gz(P[:, 0] + d * i, P[:, 1] + d * j) - gz(P[:, 0], P[:, 1])) / d for i, j in ((1, 0), (0, 1))]; al = sstep(-.1, .5, vnoise(np.c_[P[:, :2] * .8, 0 * P[:, 0]], 1., 9, 2) + .5 * (np.abs(P[:, 0]) / hw - .4))[:, None]; c = w.tn(n, .30, np.array(st.pick((.80, .72, .58), (.55, .52, .44), (1., .92, .8))) / w.t0) * (1 - al * st.pick(.42, .5, 0)) * (1 - al * np.array([.06, -.05, .10])); w.add(arr(u, rots('x', np.degrees(np.arctan(zy)) + g.normal(size=n) * st.pick(.7, 2.4, 0)) @ rots('y', -np.degrees(np.arctan(zx)) + g.normal(size=n) * st.pick(.7, 2.4, 0)) @ rots('z', P[:, 2] + g.normal(size=n) * st.pick(.7, 2.5, 0)), np.c_[P[:, :2] + g.normal(size=(n, 2)) * .002, gz(P[:, 0], P[:, 1]) + g.normal(size=n) * st.pick(.002, .008, 0) - hh / 2], None, c, g.random((n, 2)) * 2))
        lay(full, C, st.pick(.0, .10, 0)); lay(half, T, st.pick(.03, .16, 0))
    ny = (150, 40, 14)[w.lod]; y = np.linspace(-L / 2, L / 2, ny + 1); R_ = [0, .5, 1 - .10 / hw, 1.] if not w.lod else [0, 1.]; Q = []          # earth: under the slabs, then a border that runs out raggedly and dips under the forest floor
    for s in (-1, 1):
        X = np.stack([np.full(ny + 1, r * (hw + .03)) for r in R_] + [hw + .04 + (yo(s * y + 1.3 * s) - hw - .04) * f for f in ((.30, .62, .85, 1., 1.10) if not w.lod else (.6, 1.10))]) * s; Y = np.broadcast_to(y, X.shape); n0 = len(R_); bump = .035 * e_(Y) * vnoise(np.stack([X, Y, 0 * X], -1).reshape(-1, 3), 2.2, 8, 3).reshape(X.shape); hf = np.array([.100, .066, .026, .002, -.05] if not w.lod else [.08, -.05])[:, None]; Z = np.concatenate([gz(X[:n0], Y[:n0]) - .014, bump[n0:] * np.clip(hf / .08, 0, 1) + hf]); Q.append(orientto(grid(np.stack([X, Y, Z], -1), 'soil', np.stack([X, Y], -1)), (0, 0, 1)))
    q = join(Q); ins = sstep(hw + .1, hw - .05, np.abs(q.v[:, 0]))[:, None]; mo = sstep(-.1, .45, vnoise(q.v * [1, 1, 0], 1.7, 19, 3))[:, None]; w.add(q.tint(np.array(st.pick((.72, .86, .42), (.6, .7, .4), (.8, 1., .6))) * ins + (np.array(st.pick((.60, .72, .74), (.80, .82, .76), (.8, .82, .76))) * (1 - .55 * mo) + np.array(st.pick((.60, .84, .42), (.5, .62, .36), (.8, 1., .6))) * .55 * mo) * (1 - ins)))
    if st.k != 'S':                                                             # outside the bricks the border is the litter of the forest floor itself, a little darker where it is damp beside the path
        q = w.P.pop(); fo = np.where(q.f < 0, q.f[:, [2]], q.f); out = np.abs(q.v[fo][..., 0]).min(1) > hw + .02; far = sstep(hw + .05, hw + .50, np.abs(q.v[:, 0]))[:, None]; cg = np.array(st.pick((.72, .74, .72), (.74, .76, .74), (1, 1, 1))) * (1 - far) + far; q1 = q.cp(f=q.f[~out], uv=q.uv[~out], m=q.m[~out]); q2 = q.cp(f=q.f[out], uv=q.uv[out], c=cg * (1 - .25 * mo * (1 - far) * np.array([1., .3, 1.])), m=np.full(int(out.sum()), mid('ground'))); w.add(q1, q2)
    bl, bw, bh = .225, .068, .11; y = np.arange(-L / 2 + .04, L / 2 - .02, bw + .010)
    for s in (-1, 1):
        if w.lod < 2: kp = g.random(len(y)) > st.pick(.03, .20, 0); w.boxn(np.c_[np.full(len(y), s * (hw + .07)) + g.normal(size=len(y)) * .006, y, .040 + .012 * vnoise(np.c_[0 * y, y, 0 * y], 1.2, 7 + s, 2)][kp], (.112, bw, bl * .55), rots('z', g.normal(size=len(y)) * st.pick(1.5, 5, .2))[kp] @ rots('y', g.normal(size=len(y))[kp] * st.pick(2, 6, 0)), m='brick', t=(.66, .60, .52), b=.008 * st.bev, j=.30)
        n = 7; stones(w, np.c_[s * (hw + .24 + .16 * g.random(n)), (g.random(n) - .5) * L * .9, np.full(n, .07)], np.c_[.16 + .16 * g.random(n), .16 + .14 * g.random(n), .10 + .10 * g.random(n)], t=(.80, .80, .72), sq=.85, n=(4, 2, 1)[w.lod]); C = np.c_[s * (hw + .02 + .14 * g.random(34)), (g.random(34) - .5) * L * .96, np.full(34, .078)]; moss(w, C, .075, flat=.25); ferns(w, [(s * (hw + .26 + .15 * g.random()), v + g.normal() * .3, .05) for v in (-2.0, -.4, 1.5)], .34, ('fern', 'fern', 'bush'))
    if w.lod < 2 and st.k != 'S':                                               # moss in the joints
        m = (620, 120)[w.lod]; u = (g.random(m) - .5) * 2 * hw; sg = g.choice([-1, 1], m); v = g.integers(-4, NJ + 5, m) * dg - L / 2 + sg * (u + np.where(True, dg / 2, 0)); k = np.abs(v) < L / 2 - .05; moss(w, np.c_[u[k], v[k], gz(u[k], v[k]) - .004], .024, flat=.30)
    m = 420 if not w.lod else 70; x = g.normal(size=m) * .95; k = np.abs(x) < 1.55; x = x[k]; v = (g.random(m)[k] - .5) * L * .98; litter(w, np.c_[x, v, np.where(np.abs(x) < hw + .02, gz(x, v) + .012, np.interp((np.abs(x) - hw) / (yo(v) - hw), [0, .3, .7, 1.1], [.125, .115, .06, .012]))], .085)
    if st.k != 'S':
        for a, b, r in ((1.45, .9, .036), (-1.4, -1.5, .028)): u = np.linspace(-1, 1, 18); w.add(tube(np.c_[u * a, b + .5 * u + .15 * np.sin(u * 5), .070 + .040 * np.cos(u * 3) - .05 * np.abs(u) ** 3], st.pick(1, 1.8, 0) * r * np.linspace(1.3, .5, 18), (10, 6, 4)[w.lod], 'bark'))
    if H: w.add(lathe([(.05, 0), (.05, .02), (.035, .035), (.035, .10), (.05, .12)], 10, 'clayjar').mv(1.12, -.9, .12))
    phang(w, .62, -.6, .095); return fin(w, 0, floor=-.06, age=.8)
@asset('ForestMeditationHut', 'Wat Umong', 'กุฏิไม้ในป่า วัดอุโมงค์')
def forestkuti(st):
    """One-room hut of a forest monastery (kuti). Photo: small raised huts between the trees at Wat Pha Lat and Wat Umong (Commons, partly hidden behind trees); no single close picture.
    1 one small room on posts, porch in front with a bench-high rail, steep short stair.
    2 roof of old corrugated fibre cement, black and green under the trees, leaves lying on it.
    3 plain boards, brown-grey, plank shutters; nothing carved, nothing painted.
    4 a water jar with a dipper, a broom, a folded umbrella, one mat; a swept circle of bare earth round the hut."""
    w = W(st, 71, t=st.pick((.72, .62, .54), (1.05, 1., .94), (1.05, 1., .94))); g = w.g; k = w.th; z1 = 1.25; hx, hy, yf = 1.45, 1.95, -.65; zr = z1 + st.pick(3.55, 3.5, 3.95); p = st.pick(.80, .78, .98); xo = hx + .72; un = lonroof(w, xo, xo, zr, zr - xo * p, zr - xo * p, -hy - .62, hy + .55, t=st.pick((.80, .82, .72), (.8, .8, .74), (1, 1, 1)), saw=False, gut=(False, False), mossy=.9, seed=5); top = lambda x, y=0: un(x) - .02; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, yf
    xs, ys = (-hx + .09, 0, hx - .09), (-hy + .09, yf + .08, hy - .09)
    for x in xs:
        for y in ys: post(w, x, y, 0, top(x) - .02 if x else (z1 - .2 if y > -hy + .2 else z1 - .2), .16, True)
    deck(w, -hx, hx, -hy, hy, z1, .15, .028, 'x', .5, None); [w.beam((-hx - .15, y, z1 - .23), (hx + .15, y, z1 - .23), .09 * k, .17 * k) for y in ys]; [w.beam((x, -hy - .45, top(x) - .05), (x, hy + .4, top(x) - .05), .09 * k, .13 * k) for x in (xs[0], xs[2])]; [w.beam((-hx - .1, y, top(hx) - .06), (hx + .1, y, top(hx) - .06), .08 * k, .13 * k) for y in ys]
    zt = lambda x: top(x) - z1 - .02; D_ = (-.10, .75)
    with w.at(0, yf, z1): boards(w, -hx, hx, .02, zt, [(D_[0], D_[1], 0, 1.85), (-1.1, -.45, .8, 1.5)], bw=.17); door(w, *D_, 0, 1.85, (80,), 'board'); window(w, -1.1, -.45, .8, 1.5, (120, 125), 'board', 3); w.box((0, -.02, top(hx) - z1 - .05), (2 * hx, .05, .10))
    for s in (1, 3):
        with w.side(s, hx, hy, z1): a, b = (yf, hy) if s == 1 else (-hy, -yf); c = (a + b) / 2; boards(w, a, b, .02, zt(hx), [(c - .45, c + .45, .8, 1.5)], bw=.17); window(w, c - .45, c + .45, .8, 1.5, (115, 120), 'board', 4); w.box((c, -.02, .07), (b - a, .05, .10))
    with w.side(2, hx, hy, z1): boards(w, -hx, hx, .02, zt, [(-.4, .4, .8, 1.5)], bw=.17); window(w, -.4, .4, .8, 1.5, (120, 125), 'board', 3)
    with w.at(0, -hy + .09, z1): gabfill(w, hx - .1, top(hx) - z1, zt, 'sun')
    for x in (-hx + .07, hx - .07): rail(w, (x, -hy + .08, z1), (x, yf, z1), .55, 'mid', 1.4, ends=(False, True))
    rail(w, (-hx + .07, -hy + .08, z1), (.10, -hy + .08, z1), .55, 'mid', 1.4)
    with w.at(.75, -hy - .95, 0): stair(w, .85, .02, z1, .95, (False, True), 'mid')
    with w.at(-.75, -1.28, z1): w.box((0, 0, .004), (1.15, .75, .008), m='weave', t=(1, .85, .7), b=0); cushion(w, 0, 0, .008, .42, st.pick((.72, .42, .16), (.42, .28, .14), (.95, .62, .25)), 0, .07)
    jar(w, -hx - .35, -hy + .35, 0, .24, .46); dipper(w, -hx - .35, -hy + .35, .52, 30); lantern(w, .95, -hy - .15, top(.95) - .05, .11, True, st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .45))); sandals(w, .75, -hy - 1.35, 0, 0, 1)
    with w.at(hx + .02, -.2, 0): broom(w, (.03, .1, 1.35), (.28, -.05, .02))
    w.add(pole((-1.25, -hy + .16, z1 + .02), (-1.32, -hy + .20, z1 + 1.05), .012, 6, 0, w.lod, 'oldwood'), lathe([(.014, 0), (.045, .10), (.040, .55), (.010, .72)], 10, 'cloth').tint(st.pick((.75, .42, .18), (.4, .27, .15), (.95, .6, .25))).mv(-1.30, -hy + .19, z1 + .18))
    m = 46; a = g.random(m) * 6.28; r = 2.0 + 1.6 * g.random(m); litter(w, np.c_[np.cos(a) * r, np.sin(a) * r * 1.2, np.full(m, .012)], .11); ferns(w, [(-1.9, 1.4, 0), (1.95, 1.0, 0), (-1.2, 2.3, 0), (1.1, 2.4, 0)], .5, ('fern',)); growhouse(w, 22); debris(w, 1.9, -2.6, 5, .6); m = 40; x = (g.random(m) - .5) * 2 * xo * .9; litter(w, np.c_[x, (g.random(m) - .5) * 2 * hy, zr - np.abs(x) * p + .07], .10); return retone(w, fin(w, lean=(.02, -.01), sag=.16, H=5, col=(-2.1, 2.2, 2.4, .7)))
@asset('ForestSignBoards', 'Wat Umong', 'ป้ายคติธรรมในป่า')
def forestsigns(st):
    """Boards with short words of wisdom on the trees of Wat Umong. Photo: 'talking tree' boards (Commons, Wat Umong); the words here are our own.
    1 thin sheet-metal boards painted green-grey, nailed straight to the trunk, white letters by hand.
    2 paint faded and rusty along the edges and round the nails.
    3 two trunks with lichen, roots and moss at the foot, a low board on two posts beside the path.
    4 leaves on bare earth, ferns, a few stones."""
    w = W(st, 72, t=(1.1, 1.05, .98)); g = w.g; H = st.k == 'H'; P1 = foresttree(w, -1.35, .25, 5.5, .17, 1, .12, 'fic'); P2 = foresttree(w, 1.25, .45, 4.9, .14, 4, -.15, 'bod', .85); at = lambda P, z: (np.interp(z, P[:, 2], P[:, 0]), np.interp(z, P[:, 2], P[:, 1])); lc = st.pick((1, .97, .88), (.95, .9, .78), (1., .95, .84))
    def board(P, z, t, L, h, r, tilt, off=0.):
        x, y = at(P, z)
        with w.at(x + off, y - r * st.pick(1, 1, 1.3) - .012 * w.th, z, w.g.normal() * 4, 0, tilt):
            plate(w, t, L, h, seed=int(z * 10))
    board(P1, 2.12, 'ใจสงบ', 1.05, .36, .165, 2.0); board(P1, 1.62, 'หายใจ', .92, .30, .17, -3., .06); board(P2, 1.86, 'ปล่อยวาง', 1.12, .34, .135, -2. if not H else 11., -.04)
    for x in (-.52, .52): w.add(pole((x * .8, -.42, 0), (x * .8, -.42, 1.12), .042 * w.th, 9, 0, w.lod, 'oldwood').tint((.9, .86, .8)))
    with w.at(0, -.42 - .07 * w.th, .88, 0, -8): plate(w, 'เดินช้า ๆ', 1.15, .34, seed=31)
    with w.at(0, -.42 - .06 * w.th, .47, 0, -8): plate(w, 'ฟังเสียงป่า', 1.0, .26, seed=32)
    stones(w, [(-.42, -.45, .05), (.42, -.46, .05), (-.95, -.25, .06), (1.7, .1, .08), (-1.9, .0, .07)], [(.26, .22, .16), (.24, .22, .15), (.35, .3, .2), (.45, .35, .26), (.4, .34, .22)], n=4); ferns(w, [(-1.75, .55, 0), (1.65, .75, 0), (-.95, .6, 0), (.75, .3, 0)], .45, ('fern', 'fern', 'taro')); m = 60; litter(w, np.c_[(g.random(m) - .5) * 4.2, (g.random(m) - .5) * 2.0, np.full(m, .012)], .10); moss(w, np.c_[at(P1, .3)[0] + g.normal(size=16) * .16, at(P1, .3)[1] - .16 + 0 * g.random(16), .1 + .5 * g.random(16)], .08)
    lantern(w, at(P2, 2.55)[0] - .42, at(P2, 2.55)[1] - .25, 2.42, .10, not H, st.pick((.95, .9, .78), (.44, .41, .35), (1., .8, .45))); w.add(tube([(at(P2, 2.6)[0], at(P2, 2.6)[1], 2.66), (at(P2, 2.6)[0] - .25, .25, 2.62), (at(P2, 2.6)[0] - .44, .18, 2.56)], .016, 6, 'bark'))
    growth(w, np.c_[g.normal(size=(12, 2)) * [1.1, .2] + [0, .3], np.full(12, 3.2)], (.4, 1.6), r=.008); return fin(w, .003, H=5, age=.6)
RET = dict(bamboo=('drybamboo', (1, 1, 1)), weave=('dryweave', (1, 1, 1)), brick=(None, (.56, .80, .96)), clayjar=(None, (.76, 1.02, 1.22)), soil=(None, (.92, 1.16, 1.26)), thatch=(None, (.96, 1.0, 1.10)))
def fin(w, *a, **k):
    """the shared finish, then the tones of real weather: dried bamboo instead of fresh yellow, dull brick and clay, earth without the red"""
    p = V.fin(w, *a, **k)
    if w.k == 'S': return p
    p = creepers(w, p); p = join([p] + w.late) if w.__dict__.get('late') else p; f = np.where(p.f < 0, p.f[:, [2]], p.f); m, c = p.m.copy(), p.c.copy()
    for s, (d, t) in RET.items():
        q = p.m == mid(s)
        if not q.any(): continue
        if d: m[q] = mid(d)
        if w.k == 'N': u = np.zeros(len(p.v), bool); u[f[q]] = True; c[u] = c[u] * np.asarray(t)
    return trim(w, p.cp(m=m, c=c))
def ricehill(w, C, h=.42, t=(.94, 1.0, 1.05), nb=13, wd=.011, spread=.30, k=2, dry=0.):
    """full-grown rice before the ears: every hill a fountain of narrow leaves that arch over and touch the next hill; pale yellow-green tips, dark foot"""
    C = np.asarray(C, float).reshape(-1, 3); g = w.g; n = len(C)
    if not n: return
    if w.lod: C = C[::(2, 6)[w.lod - 1]]; n = len(C); h = h * (1.05, 1.10)[w.lod - 1]
    nb = (nb, 9, 6)[w.lod]; wd = wd * (1, 1.9, 4.2)[w.lod]; k = (k, 2, 1)[w.lod]
    def unit(sd):
        q = np.random.default_rng(sd + 140); o = []; u = np.linspace(0, 1, k + 1)
        for i in range(nb):
            a = i * 2.4 + .7 * q.random(); d = np.array([math.cos(a), math.sin(a)]); b = a + math.pi / 2 + .5 * q.normal(); s_ = np.array([math.cos(b), math.sin(b), .15 * q.normal()]); ln = .70 + .42 * q.random(); r = spread * (.35 + .75 * q.random()); be = .04 + .42 * q.random() ** 1.5; c = np.c_[d[None] * (.05 + r * u[:, None] + r * 1.5 * be * u[:, None] ** 2.5), ln * (u - be * u ** 3)]; ww = wd * np.interp(u, [0, .5, 1], [.55, 1., .10])[:, None] / .42; P = np.stack([c + s_ * ww, c - s_ * ww], 1)
            p = grid(P, 'villeaf', np.stack([np.stack([u * .9 + .05, 0 * u + .42], 1), np.stack([u * .9 + .05, 0 * u + .58], 1)], 1)); f = np.repeat(np.interp(u, [0, .5, 1], [.42, .95, 1.22]), 2) if len(p.v) == 2 * (k + 1) else 1.; p = p.cp(c=np.reshape(f, (-1, 1)) * np.array([1., 1., 1.]) * (np.ones((len(p.v), 3)))); o += [p, p.flip()]
        return join(o)
    v = g.integers(0, 5, n); T = np.asarray(t) * (1 + .13 * g.normal(size=(n, 1))) * (1 + np.outer(g.normal(size=n), [.10, .01, -.05])); yl = g.random(n) < dry; T[yl] = T[yl] * [1.45, .92, .85]
    for i in range(5):
        e = v == i
        if e.any(): w.add(arr(unit(i), rots('z', g.random(n)[e] * 360) @ rots('x', g.normal(size=n)[e] * w.st.pick(5, 16, 2)), C[e], (h * (.86 + .28 * g.random(n)))[e, None] * np.ones((1, 3)), T[e]))
def bald(x, y):
    """where feet and rain have bared the mud of a field bank: 1 bare, 0 grass"""
    x = np.asarray(x, float); q = np.c_[np.ravel(x), np.ravel(np.broadcast_to(y, x.shape)), 0 * np.ravel(x)]; return sstep(.10, .34, vnoise(q, 1.9, 311, 2) + .30 * vnoise(q, 7., 312, 2)).reshape(x.shape)
def turf(w, C, h=.10, t=(.78, 1.02, .56), dry=.16, lean=None):
    """short grass of the field banks, cut or grazed: thin upright blades 5 to 15 cm long that stand close, some straw-coloured. lean: degrees each patch leans out towards -y (grass on a steep wall hangs over)"""
    C = np.asarray(C, float).reshape(-1, 3); g = w.g; n = len(C)
    if not n: return
    lean = np.zeros(n) if lean is None else np.asarray(lean, float); s = (1, 3, 9)[w.lod]; C, lean = C[::s], lean[::s]; n = len(C); t = np.asarray(w.st.pick(t, (.52, .50, .40), t)); dry = w.st.pick(dry, .6, 0); nb = (26, 14, 7)[w.lod]; wd = .0021 * (1, 2.4, 6.)[w.lod]; rad = .070 * (1, 1.6, 2.6)[w.lod]
    def unit(sd):
        q = np.random.default_rng(sd + 240); a = q.random(nb) * 6.28; r = rad * np.sqrt(q.random(nb)); b = np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a - .015]; L = h * (.50 + 1.0 * q.random(nb) ** 1.4); d = nz(np.c_[q.normal(size=nb) * .30, q.normal(size=nb) * .30, np.ones(nb)]); e = q.random(nb) * 6.28; sd_ = np.c_[np.cos(e), np.sin(e), 0 * e] * wd; tip = b + d * L[:, None] + np.c_[q.normal(size=(nb, 2)) * .10 * L[:, None], 0 * L]
        V_ = np.stack([b - sd_, b + sd_, tip], 1).reshape(-1, 3); k = np.arange(nb)[:, None] * 3; f = np.concatenate([k + [0, 1, 2], k + [1, 0, 2]]); f = np.c_[f, np.full(len(f), -1)]; U = np.array([(.10, .44), (.10, .56), (.90, .50)]); U2 = U[[1, 0, 2]]; uv = np.concatenate([np.broadcast_to(U, (nb, 3, 2)), np.broadcast_to(U2, (nb, 3, 2))]); uv = np.concatenate([uv, uv[:, 2:]], 1); c = np.tile([.50, .50, 1.12], nb)[:, None] * np.repeat(1 + .16 * q.normal(size=(nb, 1)), 3, 0) * np.ones((1, 3)); return V_, f, uv, c
    v = g.integers(0, 6, n); T = t * (1 + .12 * g.normal(size=(n, 1))) * (1 + np.outer(g.normal(size=n), [.10, .01, -.05])); yl = g.random(n) < dry; T[yl] = T[yl] * [1.75, 1.02, .95]; R = rots('x', lean + g.normal(size=n) * 7) @ rots('z', g.random(n) * 360)
    for i in range(6):
        e = v == i
        if e.any(): V_, f, uv, c = unit(i); w.add(arr(Part(V_, f, uv=uv, c=c, m=mid('villeaf')), R[e], C[e], (.75 + .5 * g.random(n))[e, None] * np.ones((1, 3)), T[e]))
def paddies(w, X, Y, Z, zs, grass):
    """earth of rice fields: bare wet mud below, olive where grass covers it (grass 0..1); all sides run down to zs"""
    P = np.pad(np.stack([X, Y, Z], -1), ((1, 1), (1, 1), (0, 0)), 'edge'); P[[0, -1], :, 2] = zs; P[:, [0, -1], 2] = zs; U = P[..., :2].copy(); d = np.pad(Z, 1, 'edge') - zs; U[0, :, 0] -= d[0]; U[-1, :, 0] += d[-1]; U[:, 0, 1] -= d[:, 0]; U[:, -1, 1] += d[:, -1]; q = grid(P, 'mudbank', U); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); a = np.pad(grass, 1, 'edge').reshape(-1, 1); a = a * (P[..., 2].reshape(-1, 1) > zs + .01); c = np.array(w.st.pick((.92, .86, .78), (.85, .85, .8), (1, 1, 1))) * (1 - a) + np.array(w.st.pick((.86, 1.42, .90), (.80, .95, .70), (1, 1, 1))) * a; w.add(q.cp(c=c * (1 + .22 * vnoise(q.v, 2.1, 7, 3))[:, None]), under(X.min(), X.max(), Y.min(), Y.max(), zs, 'mudbank'))
def spout(w, x, y, z, zb, L=.62, r=.034):
    """bamboo pipe through the bank with a thread of water"""
    w.add(pole((x, y + L * .6, z + .035), (x + .02, y - L * .4, z - .01), r, 10, .30, w.lod).tint(np.array((.92, .88, .80)) / w.t0))
    if w.lod < 2 and w.k != 'H': u = np.linspace(0, 1, 7); w.add(tube(np.c_[x + .02 + 0 * u + .004 * np.sin(u * 9), y - L * .4 - .02 - .10 * u ** .6, z - .02 - (z - .02 - zb) * u ** 1.6], np.linspace(.011, .006, 7), 6, 'frothwater').tint((.95, .98, .98))); trickle(w, [(x + .02, y - L * .4 - .02, z - .02), (x + .02, y - L * .4 - .08, (z + zb) / 2 + .03), (x + .02, y - L * .4 - .12, zb)], .05, 2, .3); soft(w, F.drift(w.st, (x + .02, y - L * .4 - .15, zb + .007), .09, .12, 10, int(x * 10) + 50))
SMALL = ('clayjar', 'plastic', 'dryweave', 'weave', 'rubber', 'steel', 'cloth', 'ceramic', 'glass', 'metal', 'glow', 'paper', 'paint', 'glaze', 'straw', 'signs', 'gilt', 'giltplate')
def trim(w, p):
    """for the far detail levels: loose parts too small to be seen from there go away (cups, bulbs, small lanterns, nails; short laths only at the last level)"""
    if not w.lod: return p
    q = np.round(p.v, 4); _, u = np.unique(q, axis=0, return_inverse=True); f = np.where(p.f < 0, p.f[:, [2]], p.f); G_ = u.ravel()[f]; lab = np.arange(G_.max() + 1)
    while True:
        m = lab[G_].min(1); new = lab.copy(); np.minimum.at(new, G_.ravel(), np.repeat(m, 4)); new = new[new]
        if (new == lab).all(): break
        lab = new
    c, i = np.unique(lab[G_[:, 0]], return_inverse=True); i = i.ravel(); lo = np.full((len(c), 3), 1e9); hi = -lo; P = p.v[f]; np.minimum.at(lo, i, P.min(1)); np.maximum.at(hi, i, P.max(1)); d = np.linalg.norm(hi - lo, axis=1)[i]; s = np.isin(p.m, [mid(n) for n in SMALL if n != 'paper' or not getattr(w, 'blooms', False)]); t = np.isin(p.m, [mid(n) for n in ('oldwood', 'agedteak', 'oiledteak', 'silverwood', 'deckwood', 'woodcarve', 'drybamboo')]) & ~np.isin(p.m, [mid('deckwood')]); gl = np.isin(p.m, [mid('glow'), mid('glowcold')]); k = ~(s & ~gl & (d < (.10, .46)[w.lod - 1]) | gl & (d < (.0, .12)[w.lod - 1]) | t & (d < (.06, .30)[w.lod - 1])); f = p.f[k]; g = f >= 0; v, j = np.unique(f[g], return_inverse=True); f = f.copy(); f[g] = j.ravel(); return p.cp(v=p.v[v], c=p.c[v], f=f, uv=p.uv[k], m=p.m[k])
def pondsheet(w, P, t):
    """still water of a rice field; the rim is turned down so that no slit shows"""
    P = np.pad(np.asarray(P, float), ((1, 1), (1, 1), (0, 0)), 'edge'); P[[0, -1], :, 2] -= .10; P[:, [0, -1], 2] -= .10; q = grid(P, 'paddywater', P[..., :2]); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint(t))
def shore(w, cx, cy, rx, ry, z, seed):
    """low bank of earth and pebbles round V.pool with the same outline, running out into the ground"""
    n = (72, 36, 18)[w.lod]; a = np.linspace(0, 2 * np.pi, n + 1); f = 1 + .34 * vnoise(np.c_[np.cos(a), np.sin(a), 0 * a + seed], 1.4, seed + 2, 2); j = 1 + .05 * vnoise(np.c_[np.cos(a) * 4, np.sin(a) * 4, 0 * a], 1., seed + 5, 2); R = [(.96, z - .05), (1.02, z + .022), (1.07, z + .012), (1.15, .055), (1.27, -.01)]
    P = np.stack([np.c_[cx + np.cos(a) * (rx * f + (u - 1) * 2.2) * (j if i > 1 else 1), cy + np.sin(a) * (ry * f + (u - 1) * 2.2) * (j if i > 1 else 1), np.full(n + 1, h)] for i, (u, h) in enumerate(R)], 1); P[-1] = P[0]; q = grid(P, 'mudbank', P[..., :2]); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); no = vnoise(q.v, 2.4, 4, 3)[:, None]; g_ = sstep(-.1, .35, no); w.add(q.cp(c=(np.array(w.st.pick((.95, .92, .84), (.8, .8, .76), (1, 1, 1))) * (1 - g_) + np.array(w.st.pick((.80, 1.30, .72), (.7, .85, .6), (1, 1, 1))) * g_)))
    m = (70, 26, 0)[w.lod]
    if m: b = w.g.random(m) * 2 * np.pi; fb = np.interp(b, a, f); u = 1.0 + .16 * w.g.random(m); s = .05 + .09 * w.g.random(m) ** 2; stones(w, np.c_[cx + np.cos(b) * (rx * fb + (u - 1) * 2.2), cy + np.sin(b) * (ry * fb + (u - 1) * 2.2), z * np.interp(u, [1, 1.16], [1., .3])], np.c_[s * 1.3, s, s * .7], 'streamrock', n=(2, 1, 1)[w.lod], seed=9)
def phang(w, x, y, z, rz=0, cup=False, ground=None):
    """the one thing somebody still cares for in the long-abandoned set: a clay oil lamp of the Lanna lamp festival (phang prathip) that burns, on a piece of banana leaf, with a few marigolds put down beside it; cup: it floats in a cup of banana leaf. ground(X, Y): height of the ground, where it is not flat"""
    if w.k != 'H' or w.nl or w.lod > 1: return
    from .b_props import bloom, petals
    w.nl += 1; g = np.random.default_rng(5); r = .058; n = (22, 10)[w.lod]; c_, s_ = math.cos(math.radians(rz)), math.sin(math.radians(rz)); f = (lambda X, Y: 0 * X) if cup or ground is None else (lambda X, Y: np.asarray(ground(np.asarray(x + X * c_ - Y * s_, float), np.asarray(y + X * s_ + Y * c_, float)), float) - z); t = lambda *c: np.asarray(c, float) / w.t0
    with w.at(x, y, z, rz):
        zl = .0
        if cup: w.add(lathe([(.001, 0), (.10, .0), (.118, .030), (.105, .034), (.001, .028)], n, 'villeaf', cap=False).tint((.75, .95, .55))); zl = .028
        else:                                                                   # the leaf: cut straight, lying on the ground, corners lifted a little
            a, b = (13, 8) if w.lod == 0 else (6, 4); u, v = np.meshgrid(np.linspace(-1, 1, a), np.linspace(-1, 1, b), indexing='ij'); X = .02 + u * (.150 + .010 * np.sin(v * 5)) + .034 * v; Y = v * (.098 - .012 * u) - .014 * u; Z = f(X, Y) + .0035 + .012 * np.maximum(0, np.abs(u) + np.abs(v) - 1.35) ** 1.3 + .0016 * np.cos(v * 9) * np.abs(v); q = orientto(grid(np.stack([X, Y, Z], -1), 'tongleaf', np.stack([X, Y], -1)), (0, 0, 1)); w.add(q.tint(t(.60, .98, .40)), q.mv(0, 0, -.0016).flip().tint(t(.4, .52, .3))); zl = float(np.max(f(r * .62 * np.cos(np.arange(8)), r * .62 * np.sin(np.arange(8))))) + .0048
        w.add(*[p.mv(0, 0, zl) for p in (lathe([(.001, 0), (r * .62, 0), (r * .80, .010), (r, .024), (r * .985, .0275), (r * .93, .026), (r * .60, .010), (.001, .008)], n, 'clayjar', cap=False).tint((1.5, 1.35, 1.2)), lathe([(.001, .0165), (r * .72, .0165)][::-1], n, 'gilt', cap=False).tint((.9, .7, .4)), lathe([(.001, .066), (.004, .052), (.0085, .034), (.006, .022), (.001, .018)][::-1], 8, 'glow', cap=False).mv(r * .55, 0, 0))])
        F_ = [(-.082, .030, .024, 65, 200), (-.066, -.052, .022, 40, 300), (.020, -.084, .025, 75, 110), (.110, .052, .021, 20, 60), (.176, -.034, .023, 80, 20)] if not cup else [(-.080, .028, .021, 35, 160), (-.052, -.064, .022, 20, 230), (.030, -.080, .020, 40, 290), (.072, .042, .019, 25, 30)]          # heads rolled together unevenly: x, y, radius, how far they lean and to where
        for i, (a, b, q, le, d) in enumerate(F_):
            e = math.radians(le); d = math.radians(d); N = A3(math.sin(e) * math.cos(d), math.sin(e) * math.sin(d), math.cos(e)); C = A3(a, b, float(np.asarray(f(np.array([a]), np.array([b])))[0]) + zl * cup + .0035 + q * (.42 + .36 * math.sin(e))); c = [(2.3, 1.02, .07), (2.4, 1.42, .13), (2.2, .86, .06)][i % 3]
            for s in (1, -1): p = bloom(w.st, C[None] + N * s * q * .10, (N * s)[None], q * (1 if s > 0 else .93), 0, t(*c) * (1 if s > 0 else .72), seed=i * 2 + s, dome=.72, n=12, jit=.05, fresh=True); w.add(p)
        m = 5 if cup else 16; a = np.r_[g.normal(size=m) * .085 + .03]; b = g.normal(size=m) * .065; k = np.hypot(a, b) > .072; k = k & (np.hypot(a, b) < .098) if cup else k; a, b = a[k], b[k]
        if len(a): w.add(petals(w.st, np.c_[a, b, f(a, b) + zl * cup + .007], (0, 0, 1), .013, .009, '#e8871c', 3, jit=.25).tint(1 / w.t0))
# ================================================================== goods of the village shops: printed packaging (sheet drawn by data/vilr_goods.py)
GD = {k: tuple(v) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'vilr_goods.json'), encoding='utf8')).items()}; GPART = {}
GOODS = dict(coffee=('gusset', [f'coffee{i}' for i in range(5)], .125, .074, .225), tea=('block', [f'tea{i}' for i in range(3)], .085, .055, .110), tin=('tin', ['tin0', 'tin1'], .076, .076, .118), honey=('jar', [f'jar{i}' for i in range(3)], .074, .074, .108), fruit=('pouch', [f'fruit{i}' for i in range(6)], .160, .060, .220), snack=('pillow', [f'snack{i}' for i in range(8)], .145, .056, .205), herb=('sachet', [f'herb{i}' for i in range(6)], .110, .018, .132), soap=('block', ['soap0', 'soap1'], .082, .028, .051))
def guv(k, s, t):
    """place on the printed sheet: s 0..1 from the left, t 0..1 from the top; a name with _ in front is the plain colour of that article"""
    u, v, a, b = GD[k]; return np.stack(np.broadcast_arrays(u + (.012 + .976 * np.asarray(s, float)) * a, 1 - (v + (.012 + .976 * np.asarray(t, float)) * b)), -1)
def toward(p, d): return p if (normals(p) @ np.asarray(d, float)).sum() > 0 else p.flip()
def goodpart(kd, k, lod):
    """one article in metres, standing on z = 0, its face towards -y"""
    if (kd, k, lod) in GPART: return GPART[kd, k, lod]
    shape, _, W_, D, H = GOODS[kd]; pl = '_' + k; o = []; q = lambda P, uv, d: o.append(toward(grid(np.asarray(P, float), 'vilgoods', uv), d)); sw = lambda a, b: guv(pl, .2 + .6 * np.linspace(0, 1, a)[:, None], .2 + .6 * np.linspace(0, 1, b)[None])
    if shape == 'block' or lod > 1:
        x, y = W_ / 2, D / 2; f = lambda a, b, c, d: np.array([[a, b], [d, c]], float)
        q(f((-x, -y, 0), (-x, -y, H), (x, -y, H), (x, -y, 0)), guv(k, [[0, 0], [1, 1]], [[1, 0], [1, 0]]), (0, -1, 0)); q(f((-x, y, 0), (-x, y, H), (x, y, H), (x, y, 0)), guv(k, [[1, 1], [0, 0]], [[1, 0], [1, 0]]) if lod == 0 else sw(2, 2), (0, 1, 0)); [q(f((s * x, -y, 0), (s * x, -y, H), (s * x, y, H), (s * x, y, 0)), sw(2, 2), (s, 0, 0)) for s in (-1, 1)]; q(f((-x, -y, H), (-x, y, H), (x, y, H), (x, -y, H)), sw(2, 2), (0, 0, 1))
        if shape == 'block' and H > .08 and lod == 0: z = [H + .0008, H + .0035, H + .0035, H + .0008]; q([[(a, b, c) for b, c in zip((-y * .30, -y * .26, y * .26, y * .30), z)] for a in (-x, x)], sw(2, 4), (0, 0, 1))          # the folded end of the paper
    elif shape == 'gusset':
        Z = A3(0, .03, .30, .58, .78, .89, .93, 1.); w_ = A3(.47, .50, .505, .50, .495, .50, .50, .50) * W_; d = A3(.46, .50, .54, .47, .26, .06, .025, .022) * D; j = [0, 2, 3, 5, 7] if lod else list(range(8)); Z, w_, d = Z[j], w_[j], d[j]; s = np.linspace(-1, 1, 5 - 2 * lod); b = 1 + .12 * np.interp(Z, [0, .3, .7, .9], [0, 1, .8, 0])[None] * (1 - s[:, None] ** 2)
        P = np.stack([s[:, None] * w_, -d * b, np.broadcast_to(Z * H, b.shape)], -1); q(P, guv(k, (s[:, None] + 1) / 2, 1 - Z[None]), (0, -1, 0)); q(P * [1, -1, 1], sw(len(s), len(Z)), (0, 1, 0)); g_ = .30 * sstep(.08, .9, Z)
        for e in (-1, 1): q(np.stack([np.c_[e * w_, -d, Z * H], np.c_[e * w_ * (1 - g_), 0 * d, Z * H], np.c_[e * w_, d, Z * H]]), sw(3, len(Z)), (e, 0, 0))
        q(np.stack([P[:, -1], P[:, -1] * [1, -1, 1]]), sw(2, len(s)), (0, 0, 1))
    elif shape in ('pillow', 'pouch', 'sachet'):
        nu, nv = ((9, 11), (5, 6))[lod]; u = np.sin(np.linspace(-1, 1, nu) * 1.35) / math.sin(1.35); v = np.interp(np.linspace(0, 1, nv), [0, .15, .85, 1], [0, .10, .90, 1]); U_, Q_ = np.meshgrid(u, v, indexing='ij'); a = np.random.default_rng(len(k) + ord(k[-1])).random(3) * 6
        T = {'pillow': np.minimum(sstep(.055, .32, v), sstep(.945, .68, v)), 'pouch': np.interp(v, [0, .05, .22, .55, .82, .87, 1], [.50, .82, 1, .78, .10, .02, .02]), 'sachet': np.interp(v, [0, .06, .4, .85, .93, 1], [.35, .8, 1, .4, .05, .03])}[shape][None] * D / 2 * np.clip(1 - np.abs(U_) ** 2.3, 0, 1) ** .62; T = T * (1 + (.14 if shape != 'sachet' else .05) * np.sin(U_ * 5 + Q_ * 7 + a[0]) * np.sin(Q_ * 11 + a[1])); X = U_ * W_ / 2 * (1 - (.055 if shape == 'pillow' else .02) * np.sin(np.pi * Q_)); F = np.stack([X, -T - .0005, Q_ * H], -1)
        q(F, guv(k, (U_ + 1) / 2, 1 - Q_), (0, -1, 0)); q(F * [1, -1, 1], guv(k, (1 - U_) / 2, 1 - Q_) if shape == 'pouch' else sw(nu, nv), (0, 1, 0))
        if shape == 'pillow' and lod == 0:                                       # saw-tooth edge beyond the weld
            x = np.linspace(-W_ / 2, W_ / 2, 25); h = .0038 * (np.arange(25) % 2)
            for z, e, t in ((0, -1, .99), (H, 1, .01)): P = np.stack([np.c_[x, 0 * x, z + 0 * x], np.c_[x, 0 * x, z + e * h]]); uv = guv(k, np.linspace(0, 1, 25)[None], np.array([[t], [t - e * .008]])); q(P - [0, .0004, 0], uv, (0, -1, 0)); q(P + [0, .0004, 0], uv, (0, 1, 0))
    elif shape == 'tin':
        n = (20, 10)[lod]; s = np.linspace(0, 1, n + 1); a = -np.pi / 2 + (s - .25) * 2 * np.pi; r = W_ / 2 * .96; hb = H * .80; P = np.stack([np.stack([np.cos(a) * r, np.sin(a) * r, 0 * a + z], -1) for z in (0, hb)], 1); p = grid(P, 'vilgoods', guv(k, s[:, None], np.array([[1, 0]]))); f = np.where(p.f < 0, p.f[:, [2]], p.f); o.append(p if (normals(p)[:len(p.v), :2] * p.v[:, :2]).sum() > 0 else p.flip())
        c = ((.86, .66, .30), (.90, .70, .30))[k == 'tin1']; o.append(lathe([(r * 1.03, hb - .002), (r * 1.04, hb), (r * 1.04, H * .97), (r * .99, H), (r * .80, H), (r * .78, H - .003), (.001, H - .003)], n, 'metal', cap=False).tint(c)); o.append(lathe([(r * 1.015, 0), (r * 1.02, .002), (r * 1.015, .005), (r, .006)], n, 'metal', cap=False).tint(c)) if lod == 0 else None
    else:
        n = (20, 10)[lod]; r = W_ / 2 * .97; h = H * .84; c = dict(jar0=(.42, .16, .015), jar1=(.74, .36, .04), jar2=(.42, .02, .02))[k]; o.append(lathe([(r * .86, 0), (r * .96, .004), (r, .012), (r, h * .84), (r * .93, h * .93), (r * .80, h)], n, 'ceramic').tint(c)); a = -np.pi / 2 + np.linspace(-1.12, 1.12, (13, 6)[lod]); rl = r + .0007; p = grid(np.stack([np.stack([np.cos(a) * rl, np.sin(a) * rl, 0 * a + z], -1) for z in (h * .16, h * .76)], 1), 'vilgoods', guv(k, np.linspace(0, 1, len(a))[:, None], np.array([[1, 0]]))); o.append(toward(p, (0, -1, 0)))
        o.append(lathe([(r * .84, h - .004), (r * .88, h - .003), (r * .88, H - .002), (r * .84, H), (.001, H + .0005)], n, 'metal', cap=False).tint(((.88, .68, .28), (.86, .86, .84), (.75, .10, .08))[int(k[-1])]))
        if k == 'jar0' and lod == 0: x = np.linspace(0, 2 * np.pi, 31); e = 1 + .05 * np.cos(x * 9); P = np.stack([np.stack([np.cos(x) * R_ * (e if i > 2 else 1), np.sin(x) * R_ * (e if i > 2 else 1), 0 * x + z], -1) for i, (R_, z) in enumerate(((.001, H + .0035), (r * .82, H + .003), (r * .92, H - .001), (r * .95, H - .013), (r * 1.18, H - .024)))], 1); p = grid(P, 'fabricsin', np.stack([P[..., 0], P[..., 1] + P[..., 2]], -1)); o += [toward(p, (0, 0, 1)), toward(p.cp(v=p.v - [0, 0, .0006]), (0, 0, -1))]          # cloth cap tied over the lid
    GPART[kd, k, lod] = join(o); return GPART[kd, k, lod]
def putgoods(w, L):
    """L: list of (kind, name, place, turn (3, 3), size)"""
    B = {}; [B.setdefault((kd, k), []).append((C, R, s)) for kd, k, C, R, s in L]; dm = w.st.pick(1., .72, 1.)
    for (kd, k), q in B.items(): n = len(q); w.add(arr(goodpart(kd, k, w.lod), np.stack([a[1] for a in q]), np.array([a[0] for a in q], float), np.array([[a[2]] * 3 for a in q], float), dm * (.93 + .12 * w.g.random((n, 1))) * np.ones((1, 3))))
def pricecard(w, x, y, z, i, rz=0.):
    """hand-written price on a card that leans on a bit of wire"""
    if w.lod: return
    uv = guv(f'price{i % 4}', [[0, 0], [1, 1]], [[1, 0], [1, 0]]); a, h = .036, .062; P = A3((-a, 0, 0), (-a, .016, h), (a, 0, 0), (a, .016, h)).reshape(2, 2, 3)
    with w.at(x, y, z + .006, rz): w.add(toward(grid(P, 'vilgoods', uv), (0, -1, 0)), toward(grid(P + [0, .0012, 0], 'vilgoods', guv('_white', [[0, 0], [1, 1]], [[1, 0], [1, 0]])), (0, 1, 0))); w.add(strands([[(s * .02, .002, -.006), (s * .02, .018, h * .6)] for s in (-1, 1)], .0011, 'steel', 3))
def rowgoods(w, x0, x1, y, z, kinds, seed=0, rows=2, price=.6, big=1.):
    """goods set out the way a village shop does it: every group one article, two or three side by side and some behind each other, a card with the price in front, small things in trays. H: most are gone, some have fallen over"""
    g = np.random.default_rng(seed + 900); H = w.k == 'H'; x = x0; i = 0; L = []; used = {}; rows = 1 if w.lod > 1 else rows
    while x < x1 - .10 and i < 60:
        kd = kinds[i % len(kinds)]; i += 1; shape, names, W_, D, Hh = GOODS[kd]; s = big * (.94 + .12 * g.random()); a, d, hh = W_ * s, D * s, Hh * s; n = min(int((x1 - x) / (a * 1.05)), int(g.integers(2, 4 if a > .10 else 5)))
        if n < 1: continue
        k = names[(int(g.integers(len(names))) if kd not in used else used[kd] + 1) % len(names)]; used[kd] = names.index(k); tray = kd in ('herb', 'soap', 'snack') and not H; nr = rows + (kd in ('herb', 'soap')) * 2; ln = dict(fruit=-13, snack=-12, herb=-16).get(kd, 0); st_ = d * (1.12 if ln == 0 else 1.0) + (.008 if ln else .006); b = .012 if tray else 0; wd = n * a * 1.05
        if tray and w.lod < 2: td = nr * st_ + .05; w.boxn([(x + wd / 2, y - .012, z + .02), (x + wd / 2, y - .012 + td, z + .02), (x - .004, y - .012 + td / 2, z + .02), (x + wd + .004, y - .012 + td / 2, z + .02), (x + wd / 2, y - .012 + td / 2, z + .005)], [(wd + .02, .008, .04), (wd + .02, .008, .04), (.008, td, .04), (.008, td, .04), (wd, td, .006)], m='bamboo' if kd == 'herb' else None, t=(1.1, 1, .85), b=0)
        for r in range(nr):
            for c in range(n):
                if g.random() < (.07 if not H else .62): continue
                C = np.array([x + a * 1.05 * (c + .5) + g.normal() * .004, y + d * .55 + r * st_ + g.normal() * .003 + (.02 if ln else 0), z + b + .001]); R = rotm('z', g.normal() * (5 if n < 4 else 8)) @ rotm('x', ln * (.8 + .4 * g.random()))
                if H and g.random() < .40: R = rotm('z', g.normal() * 40) @ rotm('x', -90 if shape != 'tin' else 0); C[2] = z + d * .5 * (shape != 'tin') + .001; C[1] -= hh * .3
                L.append((kd, k, C, R, s))
                if not H and kd in ('tea', 'soap', 'tin') and g.random() < .45 and w.lod < 2: L.append((kd, k, C + [g.normal() * .004, g.normal() * .004, hh + .002], rotm('z', g.normal() * 7), s))
        if price and g.random() < price and not H: pricecard(w, x + wd * (.3 + .4 * g.random()), y - .022 - .012 * tray, z, dict(coffee=2, fruit=int(g.integers(0, 2)), snack=1, honey=3).get(kd, 0), g.normal() * 9)
        x += wd + .014 + .035 * g.random()
    putgoods(w, L)
def hangstrips(w, x0, x1, z, y, n, seed=0, kinds=('snack', 'fruit', 'herb'), step=.165, rail=True, big=.80):
    """bags clipped one under the other on plastic strips that hang from a wire or a rack: each strip one article"""
    g = np.random.default_rng(seed + 700); H = w.k == 'H'; m = max(1, int((x1 - x0) / step)); L = []; o = int(g.integers(0, 40)); S_ = []
    for i in range(m):
        if H and g.random() < .35: continue
        kd = kinds[(i + o) % len(kinds)]; shape, names, W_, D, Hh = GOODS[kd]; k = names[(o + i * 3) % len(names)]; s = min(big, step * .97 / W_); hh = Hh * s; x = x0 + (i + .5) * (x1 - x0) / m; nn = max(1, int(round(n * .176 / (hh + .012)))); a0 = g.normal() * 5
        for j in range(nn):
            if g.random() < (.05 if not H else .5): continue
            L.append((kd, k, (x + g.normal() * .004, y - .004 - D * s * .5, z - .035 - j * (hh + .012) - hh), rotm('z', a0 + g.normal() * 6) @ rotm('y', g.normal() * (2.2 if not H else 9)) @ rotm('x', 3 + 3 * g.random()), s))
        S_.append((x, nn * (hh + .012) + .03))
    putgoods(w, L)
    if S_ and w.lod < 2: S_ = np.array(S_); w.boxn(np.c_[S_[:, 0], 0 * S_[:, 0] + y + .002, z - S_[:, 1] / 2], np.c_[0 * S_[:, 0] + .011, 0 * S_[:, 0] + .0012, S_[:, 1]], m='plastic', t=(.80, .82, .80), b=0, j=.05)
    if rail: w.add(tube([(x0 - .04, y, z), (x1 + .04, y, z)], .004, 6, 'steel'))
def cardrack(w, x0, x1, z0, z1, nx, nz, y, seed=0):
    """postcards clipped to the wires of a rack"""
    g = np.random.default_rng(seed + 40); a, h = .138, .098; o = int(g.integers(0, 10)); uw = guv('_white', [[0, 0], [.5, .5], [1, 1]], [[1, 0]] * 3)
    for i in range(nx):
        for j in range(nz):
            if g.random() < w.st.pick(.06, .55, .06) or w.lod > 1: continue
            uv = guv(f'card{(o + i * 3 + j * 7) % 10}', [[0, 0], [.5, .5], [1, 1]], [[1, 0]] * 3); R = rotm('y', g.normal() * w.st.pick(1.6, 11, 0)) @ rotm('x', -4); P = np.stack([np.c_[np.full(2, x), np.full(2, 0 if x else -.003), (-h / 2, h / 2)] for x in (-a / 2, 0, a / 2)]) @ R.T; c = w.st.pick(1, .62, 1) * (.95 + .08 * g.random())
            with w.at(x0 + (i + .5) * (x1 - x0) / nx, y, z0 + (j + .5) * (z1 - z0) / nz): w.add(toward(grid(P, 'vilgoods', uv), (0, -1, 0)).tint(c), toward(grid(P + [0, .001, 0], 'vilgoods', uw), (0, 1, 0)).tint(c)); w.box((0, -.004, h / 2 - .004), (.010, .008, .022), m='plastic', t=((.8, .2, .15), (.2, .45, .75), (.95, .75, .15))[(i + j) % 3], b=0)
def yaam(w, x, y, z, m='fabricstripe', c=(1, 1, 1), s=1., rz=0.):
    """yaam, the woven shoulder bag of the north, hung by its strap: soft body, plain band round the mouth, fringe below"""
    if w.lod > 1: return
    g = np.random.default_rng(int(abs(x * 977 + z * 31)) + 5); c = np.asarray(c, float) * w.st.pick(1, .55, 1); W_, H, T = .27, .27, .042; zt = -.40; nu, nv = ((9, 9), (5, 4))[w.lod]; u = np.sin(np.linspace(-1, 1, nu) * 1.35) / math.sin(1.35); U_, Q_ = np.meshgrid(u, np.linspace(0, 1, nv), indexing='ij'); a = g.random() * 6
    with w.at(x, y, z, rz):
        th = T * np.clip(1 - np.abs(U_) ** 2.2, 0, 1) ** .6 * np.interp(Q_, [0, .10, .4, 1], [.25, .8, 1, .45]) * (1 + .16 * np.sin(U_ * 4 + Q_ * 5 + a)); X = U_ * W_ / 2 * (1 - .05 * Q_); Z = zt - H * (1 - Q_) - .018 * (1 - U_ ** 2) * Q_
        for e in (-1, 1): P = np.stack([X, e * (th + .001), Z], -1) * s; w.add(toward(grid(P, m, np.stack([X * 1.4, Q_ * H * 1.4], -1)), (0, e, 0)).tint(c)); P2 = P[:, -2:] + [0, e * .002, 0]; w.add(toward(grid(P2, 'cloth', P2[..., [0, 2]]), (0, e, 0)).tint(c * [.30, .10, .10]))
        t = np.linspace(0, 1, (11, 5)[w.lod]); q = np.interp(t, [0, .5, 1], [-1, 0, 1]); xx = q * W_ * .46 * np.abs(q) ** .12; zz = zt * np.abs(q) ** .9
        for e in (-1, 1): P = np.stack([np.c_[xx, 0 * t + f, zz] for f in (-.017, .017)], 1) * s; w.add(toward(grid(P, m, np.stack([np.broadcast_to(t[:, None] * .9, (len(t), 2)), np.broadcast_to([[.0, .034]], (len(t), 2))], -1)), (0, 0, e)).tint(c))
        if not w.lod: w.add(strands([[(a_, 0, (zt - H) * s), (a_ + g.normal() * .004, -.004, (zt - H - .055) * s)] for a_ in np.linspace(-W_ * .47, W_ * .47, 19) * s], .0022, 'cloth', 4).tint(c * [.7, .25, .2]))
def mohom(w, x, y, z, c=(.050, .075, .17), rz=0.):
    """mo hom, the indigo cotton shirt of northern farmers, on a hanger: straight cut, short sleeves, white tapes instead of buttons"""
    if w.lod > 1: return
    c = np.asarray(c, float) * w.st.pick(1, .7, 1); n, k = ((11, 13), (6, 6))[w.lod]; U_, Q_ = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, k), indexing='ij'); q = np.linspace(0, 1, 5)
    with w.at(x, y, z, rz):
        for e in (-1, 1):
            X = U_ * np.interp(Q_, [0, .12, 1], [.205, .200, .215]); Z = -.05 - .035 * np.abs(U_) - .60 * Q_; Y = e * (.010 + .022 * np.clip(1 - np.abs(U_) ** 3, 0, 1) * np.interp(Q_, [0, .2, 1], [.5, 1, .8])) + .007 * np.sin(U_ * 11 + e) * Q_; w.add(toward(grid(np.stack([X, Y, Z], -1), 'cloth', np.stack([X, Z], -1)), (0, e, 0)).tint(c))
            for s in (-1, 1): P = np.stack([np.c_[s * (.200 + q * .125 - f * (.010 + q * .075)), e * (.012 - .004 * q), -.085 - q * .175 - f * .165] for f in (0, .5, 1)], 1); w.add(toward(grid(P, 'cloth', P[..., [0, 2]]), (0, e, 0)).tint(c * .92))
        w.boxn([(s * .028, -.034, -.14 - i * .13) for i in range(4) for s in (-1, 1)], (.040, .003, .006), m='cloth', t=(.80, .79, .74), b=0, j=.05); w.box((0, -.0335, -.36), (.006, .002, .58), m='cloth', t=c * .55, b=0); w.add(tube([(-.19, 0, -.082), (0, 0, -.045), (.19, 0, -.082)], .006, 6, 'steel'), tube([(0, 0, -.045), (0, 0, -.012), (.014, 0, .004), (.004, 0, .016), (-.010, 0, .008)], .0022, 5, 'steel')); w.add(toward(ngon([(math.cos(a) * .062, -.027, -.052 + math.sin(a) * (.030 if math.sin(a) < 0 else .006)) for a in np.linspace(0, 6.283, 15)[:-1]], 'cloth'), (0, -1, 0)).tint(c * .30))
def sheetboard(w, k, x, y, z, W_, rz=0, tilt=0., frame=(.30, .20, .13)):
    """a printed board (menu, map) in a wooden frame, lower edge at z, face towards -y"""
    H = W_ * GD[k][3] / GD[k][2]
    with w.at(x, y, z, rz, tilt): w.box((0, .010, H / 2), (W_, .012, H), t=(.5, .45, .4), b=0); P = A3((-W_ / 2, 0, 0), (-W_ / 2, 0, H), (W_ / 2, 0, 0), (W_ / 2, 0, H)).reshape(2, 2, 3) + [0, .003, 0]; w.add(toward(grid(P, 'vilgoods', guv(k, [[0, 0], [1, 1]], [[1, 0], [1, 0]])), (0, -1, 0)).tint(w.st.pick(1, .6, 1))); w.boxn([(0, 0, 0), (0, 0, H)], (W_ + .05, .03, .035), m='paint', t=frame); w.boxn([(s * W_ / 2, 0, H / 2) for s in (-1, 1)], (.035, .03, H), m='paint', t=frame)
def footboard(w, x, y, z, rz=0, W_=.56):
    """folding board that stands in the street in front of the shop"""
    with w.at(x, y, z, rz):
        for s, k in ((1, 'menu'), (-1, 'map')):
            with w.at(0, -.17 * s, .16, 0 if s > 0 else 180): sheetboard(w, k, 0, 0, 0, W_ if s > 0 else W_ * .60, 0, -14); w.boxn([(e * W_ / 2, .012, -.08) for e in (-1, 1)], (.035, .03, .18), m='paint', t=(.30, .20, .13))
def footcuts(p, sel, cut=.42, lmin=1.):
    """long quads of the chosen faces get two extra cuts near their ends, so that colour can change there"""
    f = p.f; q = sel & (f[:, 3] >= 0); P = p.v[np.where(f < 0, f[:, [2]], f)]; l0 = np.linalg.norm(P[:, 1] - P[:, 0], axis=1); l1 = np.linalg.norm(P[:, 2] - P[:, 1], axis=1); q &= np.maximum(l0, l1) > lmin; i = np.flatnonzero(q)
    if not len(i): return p
    r = (l1 > l0)[i]; F = np.where(r[:, None], np.roll(f[i], -1, 1), f[i]); U = np.where(r[:, None, None], np.roll(p.uv[i], -1, 1), p.uv[i]); a = (cut / np.maximum(l0, l1)[i])[:, None]; n = len(i); o = len(p.v); m = lambda s, e, t: s + (e - s) * t; J = [o + k * n + np.arange(n) for k in range(4)]; k = np.ones(len(f), bool); k[i] = False
    ln = lambda X: [m(X[0], X[1], a), m(X[0], X[1], 1 - a), m(X[3], X[2], a), m(X[3], X[2], 1 - a)]; u = [U[:, j] for j in range(4)]; T = ln(u); nf = [np.stack(z, 1) for z in ((F[:, 0], J[0], J[2], F[:, 3]), (J[0], J[1], J[3], J[2]), (J[1], F[:, 1], F[:, 2], J[3]))]; nu = [np.stack(z, 1) for z in ((u[0], T[0], T[2], u[3]), (T[0], T[1], T[3], T[2]), (T[1], u[1], u[2], T[3]))]
    return p.cp(v=np.concatenate([p.v] + ln([p.v[F[:, j]] for j in range(4)])), c=np.concatenate([p.c] + ln([p.c[F[:, j]] for j in range(4)])), f=np.concatenate([f[k]] + nf), uv=np.concatenate([p.uv[k]] + nu), m=np.concatenate([p.m[k]] + [p.m[i]] * 3))
def silvered(w, p, k=.7, sun=(-.55, -.80, .25), m='agedteak', grey=(.93, 1.10, 1.24), foot=.45, z0=.1):
    """teak that stands outdoors: silver-grey on top and on the sunny side, brown in the lee, darker near the ground. k: how far the weather has come"""
    if w.k != 'N' or w.lod: return p
    fn = lambda p: (lambda c: (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12), np.linalg.norm(c, axis=1)))((lambda P: np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * 1e-6)(p.v[np.where(p.f < 0, p.f[:, [2]], p.f)])); s = p.m == mid(m); n, _ = fn(p); p = footcuts(p, s & (np.abs(n[:, 2]) < .5)); s = p.m == mid(m); n, ar = fn(p); f = np.where(p.f < 0, p.f[:, [2]], p.f)
    q = np.clip(.95 * sstep(.25, .85, n[:, 2]) + .75 * sstep(.15, .85, n @ nz(A3(*sun))), 0, 1) * s; W4 = np.repeat(ar + 1e-9, 4); a = np.bincount(f.ravel(), np.repeat(q, 4) * W4, len(p.v)) / np.maximum(np.bincount(f.ravel(), W4, len(p.v)), 1e-12); on = np.bincount(f.ravel(), np.repeat(s, 4), len(p.v)) > 0; v = p.v
    a = np.clip(k * a * (1 + .7 * vnoise(v * [2.2, 2.2, .7], 1., 31, 3)) + .10 * k, 0, .92)[:, None] * on[:, None]; lum = p.c.mean(1, keepdims=True); lum = lum + (np.median(lum[on]) - lum) * .5 if on.any() else lum; c = p.c * (1 - a) + np.asarray(grey) * lum * 1.85 * a; d = 1 - on * foot * sstep(.55, .0, v[:, 2] - z0 + .12 * vnoise(v, 2.5, 4, 2)); return p.cp(c=c * d[:, None])
def splash(w, x, y, z, wd, h, seed=0, turn=0.):
    """drops that jump up where water lands: three upright sheets that cross each other, dense at the foot, gone at the top"""
    if w.lod or w.k == 'H' and seed % 2: return
    S, Q = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 7), indexing='ij')
    for i, (dy, dt, f) in enumerate(((0, 0, 1.), (-.035, 24, .78), (.03, -27, .70))):
        a = math.radians(turn + dt); no = vnoise(np.stack([S * 3, Q * 1.5, 0 * S + i + seed], -1).reshape(-1, 3), 1., 15 + seed, 3).reshape(S.shape); X0 = S * wd / 2 * f * (1 + .18 * Q); Y0 = dy - .30 * h * Q ** 1.4 + .02 * np.sin(S * 4 + seed); p = grid(np.stack([x + X0 * math.cos(a) - Y0 * math.sin(a), y + X0 * math.sin(a) + Y0 * math.cos(a), z - .01 + h * f * Q * (1 - .55 * S ** 2) * (1 + .5 * no)], -1), 'spray', np.stack([Q * h * 1.6 + seed * .3 + i * .4, np.clip(.50 + .48 * np.maximum(np.abs(S) ** 1.6, Q ** .75) + .26 * no, .20, .985)], -1)).tint(np.array(w.st.pick((.93, .95, .95), (.62, .66, .60), (1, 1, 1))) * (.95, .85, .9)[i]); w.add(p, p.flip())
def trickle(w, P, wd, seed=0, thin=.12):
    """a thread of water in the air along the points P: closed at the start, wider and torn into drops the further it falls; three sheets that cross each other"""
    if w.lod > 1 or w.k == 'H': return
    n = (33, 9)[w.lod]; C = resample(catmull(np.asarray(P, float), 8), n); L = np.r_[0, np.linalg.norm(np.diff(C, axis=0), axis=1).cumsum()]; far = min(L[-1] / 2.6, 1.); q = L / L[-1]; wv = np.stack([vnoise(np.c_[L * 2.2, 0 * L + i * 5, 0 * L + seed], 1., 41 + seed, 3) for i in range(3)], 1); C = C + wv * (.030 * far * q)[:, None] * [1, 1, 0]; T = nz(np.gradient(C, axis=0)); A = nz(np.cross(T, A3(.3, .9, .1) + 0 * T)); B = np.cross(T, A)
    for i in range(3 if w.lod == 0 else 2):
        a = i * np.pi / (3 if w.lod == 0 else 2); D = A * math.cos(a) + B * math.sin(a); e = np.linspace(-1, 1, (9, 5)[w.lod]); hw = wd / 2 * (.55 + (.7 + 1.5 * far) * q ** 1.2) * (1 + .35 * vnoise(np.c_[L * 4, 0 * L + i, 0 * L + seed], 1., 47, 2)); no = vnoise(np.stack([np.broadcast_to(L[:, None] * 5, (n, len(e))), np.broadcast_to(e[None] * 2 + i * 7, (n, len(e))), np.full((n, len(e)), seed * 1.)], -1).reshape(-1, 3), 1., 43, 3).reshape(n, len(e))
        v = np.clip(thin + (.16 + .46 * far) * q[:, None] ** .8 + .62 * np.abs(e[None]) ** 1.4 + (.10 + .36 * far) * no * q[:, None], .02, .985); p = grid(C[:, None] + e[None, :, None] * D[:, None] * hw[:, None, None], 'spray', np.stack([np.broadcast_to(L[:, None], v.shape) * .7 + seed * .31 + i * .43, v], -1)).tint((.93, .95, .95)); w.add(p, p.flip())
def bulbshape(r, h, n, s0=.36):
    """profile of a pear-shaped glass bulb: neck at 0, widest at about two thirds, round at the end; radius r, height h downwards"""
    a = np.linspace(0, np.pi / 2, n); lo = [(max(r * math.sin(q), .001), -h + r * (1 - math.cos(q))) for q in a]; k = np.linspace(0, 1, n)[1:]
    return lo + [(r * (1 - (1 - s0) * (3 * q * q - 2 * q ** 3)), -h + r + (h - r) * q) for q in k]
def bulb(w, x, y, z, drop=.5, lit=None, shade=True):
    """lamp on a cord hanging from (x, y, z), round glass"""
    if w.k == 'S' or w.lod: return V.bulb(w, x, y, z, drop, lit, shade)
    H = w.k == 'H'; lit = (not H) if lit is None else lit; lit = lit and not (H and w.nl); w.nl += bool(lit); m = ('glowcold' if H else 'glow') if lit else 'glass'; zb = z - drop; w.add(strands([[(x, y, z), (x + .004, y, z - drop * .5), (x, y, zb)]], .004, 'rubber', 5)); w.add(lathe([(.012, .0), (.020, -.012), (.018, -.055), (.012, -.058)][::-1], 16, 'plastic', cap=True).tint((.2, .19, .18)).mv(x, y, zb)); w.add(lathe([(a, b - .052) for a, b in bulbshape(.030, .073, 7, .43)], 24, m, cap=False).mv(x, y, zb))
    if shade: q = lathe([(.020, .0), (.030, -.004), (.045, -.010), (.085, -.030), (.12, -.055), (.150, -.085)][::-1], 32, 'metal', cap=False).tint((.45, .62, .52)); w.add(q.mv(x, y, zb), q.flip().mv(0, 0, -.003).tint((1.6, 1.5, 1.5)).mv(x, y, zb))
def growth(w, C, L=(.3, 1.2), leaf=.5, r=.010):
    """creepers of the abandoned set. Here they are only noted; fin() hangs every one from the nearest roof edge, beam or bough of the finished, sunken building"""
    if w.k != 'H': return
    C = np.asarray(C, float).reshape(-1, 3); n0 = len(w.P); V.growth(w, C, L, leaf, r); del w.P[n0:]
    if len(C): M = w.M[-1]; w.__dict__.setdefault('gw', []).append((C @ M[:3, :3].T + M[:3, 3], L, leaf, r))
def growhouse(w, n=26):
    """creepers along the eaves, moss at the feet"""
    old = V.growth
    def note(w, C, *a, **k): V.growth = old; growth(w, C, *a, **k)
    V.growth = note
    try: V.growhouse(w, n)
    finally: V.growth = old
def surfpts(p, mats, zmin=.35, sp=.13):
    """points spread over the faces of a finished building, without plants, litter and water"""
    f = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[f]; k = ~np.isin(p.m, [mid(m) for m in mats]) & (P[..., 2].max(1) > zmin); P = P[k]; ln = lambda i, j: np.linalg.norm(P[:, i] - P[:, j], axis=1); q = lambda d: 2 ** np.clip(np.ceil(np.log2(np.maximum(d / sp, 1))), 0, 6).astype(int); a, b, o = q(np.maximum(ln(0, 1), ln(2, 3))), q(np.maximum(ln(1, 2), ln(3, 0))), []
    for na in np.unique(a):
        for nb in np.unique(b[a == na]): Q = P[(a == na) & (b == nb)]; u, v = [x.ravel()[None, :, None] for x in np.meshgrid(np.linspace(0, 1, na + 1), np.linspace(0, 1, nb + 1))]; o.append(((Q[:, None, 0] * (1 - u) + Q[:, None, 1] * u) * (1 - v) + (Q[:, None, 3] * (1 - u) + Q[:, None, 2] * u) * v).reshape(-1, 3))
    if not o: return np.zeros((0, 3))
    S = np.concatenate(o); i = np.floor((S - S.min(0)) / .05).astype(np.int64); return S[np.unique(i[:, 0] + 4096 * (i[:, 1] + 4096 * i[:, 2]), return_index=True)[1]]
NOHOLD = ('villeaf', 'mossmat', 'spray', 'sprayfig', 'litter', 'glow', 'glowcold', 'brookwater', 'paddywater', 'soil', 'bankearth')
def creepers(w, p):
    """hangs the noted creepers: the start moves to the nearest solid point, one without a hold within 1.2 m is left out; leaves sit on the stem"""
    G = w.__dict__.get('gw')
    if not G: return p
    S = surfpts(p, NOHOLD); g = np.random.default_rng(len(p.f) % 9973); n0 = len(w.P); k = (9, 5, 3)[w.lod]; s = np.linspace(0, 1, k)
    if not len(S): return p
    for C, L, leaf, r in G:
        A, ln = [], []
        for c in C:
            q = S[np.abs(S - c).max(1) < 1.3]
            if not len(q): continue
            d = np.sqrt(((q - c) ** 2 * [1, 1, .6]).sum(1)); e = q[d < d.min() + .06]; e = e[e[:, 2].argmin()]
            if d.min() < 1.2: A.append(e); ln.append(min(L[0] + (L[1] - L[0]) * g.random() ** 1.6, max(.15, e[2] - .04)))
        if not A: continue
        A, ln = np.array(A), np.array(ln); n = len(A); P = A[:, None] + np.stack([0 * s, 0 * s, -s], 1)[None] * ln[:, None, None]; P[..., :2] += np.cumsum(g.normal(size=(n, k, 2)) * .10 * ln[:, None, None] / k, 1) * s[None, :, None]; P[:, 0, 2] += .012; w.add(strands(P, r * np.linspace(1, .25, k)[None] * (.5 + g.random((n, 1))), 'bark', (5, 4, 3)[w.lod], w.tn(n, .25, A3(.60, .56, .50) / w.t0)))
        i = np.flatnonzero(g.random(n) < leaf); m = (8, 3)[w.lod] if w.lod < 2 else 0
        if len(i) and m: i = np.repeat(i, m); u = g.random(len(i)) * .92 * (k - 1); j = np.minimum(u.astype(int), k - 2); u = (u - j)[:, None]; leaves(w, P[i, j] * (1 - u) + P[i, j + 1] * u, g.random(len(i)) * 360, -30 - 40 * g.random(len(i)), .06 + .06 * g.random(len(i)), leafp(1, .7, .5, .2, 2), (.62, .68, .50))
    q = w.P[n0:]; del w.P[n0:]; return join([p] + q) if q else p
def foresttree(w, x, y, h, r, seed, leanx=0., cell='fic', dens=1.):
    """young tree at the edge of the forest: boughs that fork into twigs, foliage as whole sprays at true leaf scale (shared sheets of the new trees), dark inside, sky between the boughs"""
    st = w.st
    if st.k == 'S': return tree(w, x, y, h, r, seed, leanx=leanx)
    from . import b_nature as BN, t_naturer as TN
    P = tree(w, x, y, h, r, seed, False, leanx); u = np.linspace(0, 1, len(P)); g = np.random.default_rng(seed + 70); m = 12; Q, D = [], []
    for i in range(m):
        e = i / (m - 1); t = .50 + .48 * e ** .9; b = np.array([np.interp(t, u, P[:, j]) for j in range(3)]); a = i * 2.4 + seed + g.normal() * .3; l = (1.85 - 1.05 * e) * g.uniform(.72, 1.22) * h / 5; d = nz(A3(math.cos(a), math.sin(a), .30 + .75 * e)); q = np.linspace(0, 1, 7); B = b + d * l * q[:, None] + A3(0, 0, .16 * l) * (q ** 2)[:, None] + np.cumsum(g.normal(size=(7, 3)), 0) * .022 * l * (q > 0)[:, None]; w.add(tube(B, np.linspace(.36, .07, 7) * r * (1 - .35 * e), (7, 5, 3)[w.lod], 'bark'))
        for j, s in enumerate((.36, .50, .63, .75, .87, 1.)):
            o = np.array([np.interp(s, q, B[:, n]) for n in range(3)]); f = a + (-1) ** j * g.uniform(.45, 1.05) * (s < 1); k = l * g.uniform(.26, .46) * (1.15 - .45 * s); v = nz(A3(math.cos(f), math.sin(f), g.uniform(.05, .75))); T = o + v * k * np.linspace(0, 1, 4)[:, None] + A3(0, 0, .03) * np.array([0, .7, .8, 0])[:, None]
            if w.lod < 2: w.add(tube(T, np.linspace(.10, .03, 4) * r, (5, 3)[w.lod], 'bark', cap=False))
            n = (9, 3, 1)[w.lod]; z = g.uniform(.15, 1.05, n)[:, None] if n > 1 else np.array([[.6]]); Q.append(o + v * k * z + g.normal(size=(n, 3)) * .05); D.append(nz(v + g.normal(size=(n, 3)) * .55 + A3(0, 0, .12)))
    Q, D = np.concatenate(Q), np.concatenate(D); kp = g.random(len(Q)) < st.pick(1., .42, 1) * dens; Q, D = Q[kp], D[kp]; n = len(Q); c = TN.names(cell) if w.lod == 0 else TN.names(cell + 'C'); M0 = TN.SIZE[c[0]] * (.82, .85, 1.25)[w.lod] * g.uniform(.75, 1.15, n); cc = Q.mean(0); ou = nz((Q - cc) * [1, 1, 1.3]); N = nz(A3(0, 0, .85) + ou * .45 + g.normal(size=(n, 3)) * .32)
    t = BN.tone(st, g, Q + D * M0[:, None] * .5, M0 ** 2 * .30, seed, .45, (.34, .42, .36), (1.10, 1.08, .88), var=.10); w.__dict__.setdefault('late', []).append(BN.many(st, c, Q - D * M0[:, None] * .15, D, N, M0, t, g, .26, .22, tap=(.7, 1, 1), res=((3, 3), (2, 2), (2, 2))[w.lod], dark=.86)); return P
def soft(w, *ps):
    """parts of cm/foam.py: they join the model after the shared finish, so that they stay white and are not bent"""
    w.__dict__.setdefault('late', []).extend(p.T(w.M[-1]) if len(w.M) > 1 else p for p in ps if len(p.f))
def freefall(w, xc, wd, P, seed=0, flow=1.):
    """water that leaves a ledge and falls to -y along P = [(dx, y, z, width factor), ...]: wet black rock behind, a dark glassy tongue over the lip, then uneven white strands with gaps between them"""
    P = np.asarray(P, float); n = (44, 16, 8)[w.lod]; C = resample(catmull(P[:, :3], 8), n); L = np.r_[0, np.linalg.norm(np.diff(C, axis=0), axis=1).cumsum()]; t = L / L[-1]; fw = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(P)), P[:, 3]) * wd / 2 * flow; T = nz(np.gradient(C, axis=0)); N = nz(np.c_[0 * L, T[:, 2], -T[:, 1]]); N = N * np.where((N[:, 1] < 0) | (N[:, 2] > 0), 1, -1)[:, None]; g = np.random.default_rng(seed); nn = lambda k, i: vnoise(np.c_[L * k, 0 * L + i * 3.3, 0 * L + seed], 1., 71 + i, 3)
    def sheet(off, hw, lift, m, mat, uv, tint, rough=0., i=0):
        A = np.linspace(-1, 1, m) if np.ndim(m) == 0 else m; m = len(A); X = C[:, [0]] + xc + np.broadcast_to(off, (n,))[:, None] + A[None] * np.broadcast_to(hw, (n,))[:, None]; Q = np.stack([X, np.broadcast_to(C[:, [1]], X.shape), np.broadcast_to(C[:, [2]], X.shape)], -1); r = rough * vnoise(np.stack([X * 6, Q[..., 1] * 6, Q[..., 2] * 6 + i], -1).reshape(-1, 3), 1., 81 + i, 3).reshape(X.shape) if rough else 0 * X; Q = Q + N[:, None] * (np.broadcast_to(lift, (n,))[:, None] + r - .03 * np.abs(A[None]) ** 3 * (mat != 'villrock'))[..., None]; q = grid(Q, mat, uv(X, A)); d = (normals(q) * np.repeat(N, m, 0)).sum() if len(q.v) == n * m else (normals(q) * [0, -1, 1]).sum(); w.add((q if d > 0 else q.flip()).tint(tint))
    LL = L[:, None]; sheet(0, fw * 1.45 * (1 + .15 * nn(5, 1)), -.045, (13, 7, 4)[w.lod], 'villrock' if w.k != 'S' else 'streamrock', lambda X, A: np.stack([X, LL + 0 * X], -1), np.array(w.st.pick((.40, .38, .35), (.40, .40, .36), (1, 1, 1))), .05)
    sheet(.02 * nn(4, 2), fw * np.interp(t, [0, .2, .6, .8], [1., .95, .62, .3]) * (1 + .12 * nn(6, 3)), np.interp(t, [0, .30, .58, .75, 1], [.010, .014, .0, -.06, -.09]), (13, 7, 4)[w.lod], 'brookwater', lambda X, A: np.stack([X, LL * .5 + 0 * X], -1), np.array(w.st.pick((.40, .38, .34), (.6, .65, .6), (1, 1, 1))), .012, 1)
    a = int(np.argmax(C[:, 1] < -2.40)); S_ = [(-.30, 1.16, 1.), (.50, .52, .75), (.14, .30, .5)] if w.k == 'N' else [(-.22, .74, .5), (.48, .32, .4)]          # shares of the half width: offset, width, how dense; dark rock shows between them
    for i, (o, hw, de) in enumerate(S_):
        Q = C[a:] + [xc, 0, 0] + N[a:] * .012 + np.c_[(o + .16 * nn(2.4, 10 + i) * t)[a:] * fw[a:], 0 * t[a:], 0 * t[a:]]; soft(w, F.fall(w.st, Q, np.interp(np.linspace(0, 1, 6), t[a:], (fw * hw)[a:]) * np.array([.80, .85, .95, 1., 1.12, 1.2]) * (1 + .16 * np.random.default_rng(seed + i).normal(size=6)), (1, 0, 0), seed * 7 + i, dense=de, out=(0, -1, .3)))
    b = int(np.argmin(np.abs(C[:, 1] + 3.10))); soft(w, F.splash(w.st, C[b] + [xc, 0, .01], fw[b] * .55, .07, seed + 3, n=(4, 2, 1)[w.lod])); e = C[-1]; soft(w, F.splash(w.st, e + [xc, -.03, .02], fw[-1] * .95, .19 * w.st.pick(1, .6, 1), seed + 5))
