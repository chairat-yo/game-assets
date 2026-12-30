"""stylish set, heroes: own designs, see STYLISH.md. Second round after the design reviews"""
import numpy as np, math
from .geo import *
from .neo import *
from . import sdf as D
from .assets import neo
from .a_chedi import orientto
# ------------------------------------------------------------------ naga
_H = {}
def nagahead2(k=1., col=(TEAL, CELADON), vox=.0118):
    """Lanna naga: long straight snout, calm almond eyes, small fangs, one swept flame crest. No antlers, whiskers or pearl. Looks to -y, neck joint at the origin"""
    key = tuple(np.round(np.r_[col[0], col[-1]], 3))
    if key not in _H:
        up_ = D.U([(D.ell((0, -.10, .10), (.142, .205, .125)), .06), (D.chain([(0, -.22, .095), (0, -.52, .070), (0, -.80, .085)], [.118, .084, .058]), .08), (D.chain([(0, -.80, .085), (0, -.89, .125), (0, -.90, .185)], [.056, .036, .010]), .03), (D.chain([(0, .20, -.20), (0, .05, -.04)], [.160, .145]), .10)], .06)
        low = D.U([(D.chain([(0, .02, -.10), (0, -.28, -.125), (0, -.56, -.120), (0, -.72, -.085)], [.108, .070, .046, .018]), .05), (D.chain([(0, -.40, -.155), (0, -.47, -.235), (0, -.42, -.29)], [.030, .020, .004]), .04)], .05)
        brow = D.chain([(.042, -.50, .135), (.098, -.29, .200), (.145, -.06, .225), (.190, .10, .285)], [.012, .027, .033, .005]); ck = D.ell((.092, -.09, .010), (.066, .125, .082)); lip = D.chain([(.050, -.80, .050), (.080, -.55, .018), (.114, -.28, .010), (.145, -.09, .048)], [.010, .016, .020, .006]); nos = D.ell((.036, -.80, .125), (.020, .030, .018)); soc = D.ell((.126, -.275, .120), (.030, .072, .038))
        def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = up_(p); d = D.smin(d, ck(q), .05); d = -D.smin(-d, soc(q), .02); d = D.smin(d, brow(q), .022); d = D.smin(d, lip(q), .018); d = D.smin(d, nos(q), .014); return D.smin(d, low(p), .03)
        g = D.mesh(fn, (-.28, -.98, -.36), (.28, .42, .36), vox, 'celadon', .3); t = np.clip((g.v[:, 1] + .85) / 1.05, 0, 1); g = paint(g, CELADON, col[-1], col[0], by=t ** .8); lw = (sstep(.0, .06, -g.v[:, 2] - .065) * sstep(.0, .25, .2 - g.v[:, 1]))[:, None]; g = g.cp(c=g.c * (1 - lw * .85) + lin(CREAM) * lw * .85); o = [g]
        for s in (-1, 1):
            o.append(lathe([(.001, -.040), (.017, -.030), (.027, 0), (.017, .030), (.001, .040)], 18, 'glow').sc(.55, 1.35, .9).rot('x', 10).mv(s * .115, -.272, .122))
            for kz in (1, -1): o.append(tube(catmull([(s * .082, -.360, .118), (s * .134, -.278, .122 + kz * .036), (s * .146, -.175, .135)], 6), .008, 6, 'aurum'))
            for y, z, h in ((-.68, .028, .052), (-.53, .010, .036), (-.40, .002, .030)): x = .060 + (y + .68) * .13; o.append(horn2([(s * x, y, z), (s * (x + .004), y - .008, z - h)], [.012, .002], 'glaze', 7).tint(lin(CREAM)))
            o.append(petal([(s * .125, .01, .02), (s * .175, .10, .05), (s * .215, .24, .14), (s * .20, .36, .30)], np.array([.6, 1., .7, .02]) * .085, 25 * s, side=(0, -.45, .9), nu=18, nv=9, t=.024, out_=(col[0], col[-1]), in_=(CORAL, CORAL), rim=.010, bead=False))
        for x, y, a, h, w in ((0, -.12, 0, 1.02, .125), (.055, -.02, 13, .76, .105), (-.055, -.02, -13, .76, .105)):          # the crest: three flames of one flower, swept back
            q = petal([(0, 0, -.06), (0, -.045, h * .24), (0, .10, h * .56), (0, .20, h * .80), (0, .10, h * 1.02)], np.array([.55, 1., .86, .50, .02]) * w, 34, side=(1, 0, 0), nu=28, nv=13, t=.030, out_=(CORAL, CORAL, LIGHT), in_=(PLUM, CORAL), rim=.012); o.append(q.rot('y', a).mv(x, y, .215))
        o.append(collar(.150, -.06, .09, 9, (CORAL, LIGHT)).rot('x', 32).mv(0, .10, -.13)); _H[key] = join(o)
    return _H[key].sc(k)
def ringat(P, frames, rr):
    """points on the skin of a tube: skin(s, a, h) with s the place along it in rings, a the angle (90 degrees = back) and h the height over the skin"""
    T, B, S = frames; n = len(P); k = np.arange(n)
    def skin(s, a, h=0.): s = np.clip(s, 0, n - 1); g = lambda V: np.stack([np.interp(s, k, V[:, i]) for i in range(3)], -1); d = nz(g(S)) * np.cos(a)[..., None] + nz(g(B)) * np.sin(a)[..., None]; return g(P) + d * (np.interp(s, k, rr) + h)[..., None], d
    return skin
def nagaskin(P, frames, rr, cols, gild=0., blend=.3, s0=.0, seed=5, per=8, pitch=.60):
    """scales over the back and flanks and broad plates under the belly, free ends towards the tail. Between gild and gild + blend more and more single scales are gold leaf, so that glaze turns to gold without a seam"""
    n = len(P); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; g = np.random.default_rng(seed); skin = ringat(P, frames, rr); q = np.r_[0, (np.diff(L) / (pitch * (rr[1:] + rr[:-1]) / 2)).cumsum()]; i0 = np.interp(max(s0, .004) * n, np.arange(n), q); rows = np.arange(np.ceil(i0), q[-1] - .4); at = np.interp(rows, q, np.arange(n)); r_ = np.interp(at, np.arange(n), rr); st_ = np.interp(at, np.arange(n), np.gradient(L)); C = np.array([lin(c) for c in cols]); kc = np.linspace(0, 1, len(cols)); tone = lambda u: np.stack([np.interp(u, kc, C[:, i]) for i in range(3)], -1); isg = lambda u: g.random(len(u)) < np.clip((gild + blend - u) / max(blend, 1e-6), 0, 1) ** 1.25 if gild else np.zeros(len(u), bool)
    o = []; t = np.linspace(0, 1, 5); w = np.array([.60, 1.0, .98, .62, .04]); x = np.array([-1., 0, 1.]); A0, A1 = math.radians(-28), math.radians(208); da = (A1 - A0) / per
    M, J = np.meshgrid(np.arange(len(rows)), np.arange(per + 1), indexing='ij'); odd = (rows[M].astype(int) % 2) == 1; k = ~(odd & (J == per)); M, J, odd = M[k], J[k], odd[k]; a = A0 + (J + np.where(odd, .5, 0.)) * da; a = np.where((J == 0) & ~odd, a + .1 * da, np.where((J == per) & ~odd, a - .1 * da, a)); s = at[M]; r1 = r_[M]; sp = pitch * r1 / st_[M]
    for lay, (tt, xx, aa, ww, hh, name) in enumerate((('scale',) * 0 or (t, x, a, w, .105, 'scale'), (np.linspace(0, 1, 4), np.linspace(-1, 1, 9), np.full(len(rows), -math.pi / 2), np.array([.96, 1., 1., .97]), .075, 'plate'))):
        if name == 'plate': s, r1, sp = at, r_, pitch * r_ / st_ * 1.0; half_, ln, bow = math.radians(63), 1.45, .10
        else: half_, ln, bow = da * .56, 1.62, .0
        ss = s[:, None, None] - (tt[None, :, None] - .25) * (sp * ln)[:, None, None] + (bow * xx[None, None] ** 2 * sp[:, None, None] * 2 if bow else 0); ang = aa[:, None, None] + xx[None, None] * ww[None, :, None] * half_; ss, ang = np.broadcast_arrays(ss, ang); h = hh * r1[:, None, None] * ((-.10 + 1.1 * tt[None, :, None] ** .8) * (1 - .55 * np.abs(xx[None, None]) ** 2 if name == 'scale' else 1 - .30 * np.abs(xx[None, None]) ** 3)); V, _ = skin(ss, ang, h); m_, a_, b_ = V.shape[:3]; u = s / n; G = isg(u); G0 = grid(V[0], 'celadon'); F_ = (G0.f[None] + np.arange(m_)[:, None, None] * a_ * b_).reshape(-1, 4); base = tone(u) if name == 'scale' else np.broadcast_to(lin(CREAM), (m_, 3)) * np.where(np.arange(m_) % 2, .93, 1.)[:, None]; base = np.where(G[:, None], lin(IVORY), base * (1 if name == 'plate' else 1.18)); sh = ((.34 + .80 * tt ** .7) if name == 'scale' else (.55 + .50 * tt ** .6))[None, :, None, None] * (1 - .16 * np.abs(xx)[None, None, :, None]) * (1 + .10 * g.uniform(-1, 1, m_))[:, None, None, None]; c = np.broadcast_to(base[:, None, None] * sh, (m_, a_, b_, 3)); p = Part(V.reshape(-1, 3), F_, np.tile(G0.uv, (m_, 1, 1)) + g.uniform(0, 1, (m_, 1, 2)).repeat(len(G0.f), 0), np.repeat(np.where(G, mid('leafgold'), mid('celadon')), len(G0.f)), c.reshape(-1, 3)); i = len(V) // 2; _, d = skin(np.array([s[i]]), np.array([aa[i]])); j = p.f[i * len(G0.f) + len(G0.f) // 2]; fn = np.cross(p.v[j[2]] - p.v[j[0]], p.v[j[3]] - p.v[j[1]]); o.append(p if fn @ d[0] > 0 else p.flip())
    return join(o)
def easebend(P, rr, most=.46, turns=900):
    """opens every bend that is tighter than the body is thick (radius of the bend at least 1 / most times the body's), so that the scales inside it do not crowd; the ends stay where they are"""
    P = P.copy(); n = len(P); w0 = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 6, 0, 1)
    for _ in range(turns):
        a, b = P[1:-1] - P[:-2], P[2:] - P[1:-1]; la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1); k = np.linalg.norm(np.cross(a, b), axis=1) * 2 / np.maximum(la * lb * np.linalg.norm(a + b, axis=1), 1e-9) * rr[1:-1]; over = np.r_[0, np.clip(k / most - 1, 0, 1), 0]
        if over.max() < .03: break
        f = np.convolve(over, np.hanning(11) / 2.5, 'same').clip(0, 1) * w0; P[1:-1] += (f[1:-1, None] * .5) * ((P[:-2] + P[2:]) / 2 - P[1:-1])
    return P
def naga2(path, r=.26, head=1., col=(DEEP, TEAL, CELADON), fins=True, turn=0., taper=None, nf=None, gild=0., scales=True, blend=.30, skin0=.03, up=(0, 0, 1)):
    """ribbon naga: one smooth body, scales on back and flanks, broad pale plates under it, a gold line along both sides, a crest that grows towards the head. gild: the tail end is gold leaf, which gives way to glaze scale by scale over `blend` of the length; skin0: where the scales begin; up: where the back looks at the tail end, or 'auto' = turned so that the belly lies on the ground further on"""
    P = spline(path, max(70, 14 * len(path))); n = len(P); P = easebend(P, table(np.array(taper or [.10, .55, .85, 1., 1.05, 1.08, .92]) * r, n))
    if isinstance(up, str): T, B, S = rmf(P); q = nz(np.array([0, 0, 1.]) - T * T[:, 2:]); w = (1 - T[:, 2] ** 2) ** 2 * np.linspace(0, 1, n); a = math.atan2((w * (q * S).sum(1)).sum(), (w * (q * B).sum(1)).sum()); up = B[0] * math.cos(a) + S[0] * math.sin(a)
    R = np.array(taper or [.10, .55, .85, 1., 1.05, 1.08, .92]) * r; scales = scales and not lod(); k_ = 20 if scales else 28; b = swell(P, R, col, n=n, k=k_, belly=CREAM, m='celadon', up=up, raw=True);      # the eased curve P, not the path: with two curves the body broke through its own plates in every bend
    u = np.minimum(np.arange(len(b.v)) // k_, n - 1) / n; fr = rmf(P, up); T, B, S = fr; rr = table(R, n)
    if gild:                                                                    # under the scales the ground changes too: bronze first, then leaf
        w = np.clip((gild + blend * .75 - u) / (blend * .75), 0, 1)[:, None]; b = b.cp(c=b.c * (1 - w) + lin(GOLD) * .62 * w); fu = u[b.f[:, 0]]; m_ = b.m.copy(); m_[fu < gild] = mid('leafgold'); c_ = b.c.copy(); c_[u < gild] = lin(IVORY); b = b.cp(m=m_, c=c_)
    o = [b.cp(c=b.c * (.55 if scales else 1.) ** ((u > skin0)[:, None] * (1 if not gild else (u > gild)[:, None])))]
    if scales: o.append(nagaskin(P, fr, rr, col, gild, blend, max(skin0, gild * .72)))
    o.append(sweep(P[1:-1] + B[1:-1] * rr[1:-1, None] * 1.02, circ(1, 6), 'aurum', up=B[1:-1], scale=np.c_[rr[1:-1], rr[1:-1]] * .085))
    for s in (-1, 1): q = nz(S * s * .885 - B * .47); o.append(sweep(P[2:-1] + q[2:-1] * rr[2:-1, None] * 1.02, circ(1, 6), 'aurum', up=B[2:-1], scale=np.c_[rr[2:-1], rr[2:-1]] * .060))
    if fins:                                                                    # crest: swept flames, tall and short by turns, bigger towards the head
        L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; m = int((nf or max(5, int(n / 12))) * 1.5); at = np.interp(np.linspace(L[-1] * .14, L[-1] * .965, m), L, np.arange(n)); pr = [.10, .40, .72, 1.0, 1.22]
        for j, i in enumerate(at.astype(int)):
            z = rr[i]; h = z * (1.25 + .85 * j / m) * (1. if j % 2 else .70); q = P[i] + B[i] * z * .90; g_ = gild and i / n < gild + blend * .6; c = (hexc('#c98b3a'), GOLD) if g_ else (hexc('#c4482f'), CORAL, LIGHT); o.append(petal([q - B[i] * .05 * z, q + B[i] * h * .36 - T[i] * h * .10, q + B[i] * h * .74 - T[i] * h * .42, q + B[i] * h * .98 - T[i] * h * .98, q + B[i] * h * 1.20 - T[i] * h * 1.36], np.array([.95, 1., .70, .36, .02]) * z * .50, 10, side=T[i], nu=12, nv=5, t=z * .09, out_=c, in_=c, rim=z * .042, bead=False, rn=6))
    o.append(nagahead2(head * rr[-1] / .150, (col[-1], col[-2])).rot('z', turn).mv(P[-1])); return satin(join(o))
def satin(p, **k):
    """the same part in glazes without the mirror coat: where a big round body turns away from the camera, the coat reflected what stood behind it and the body looked see-through"""
    m = p.m.copy(); [m.__setitem__(p.m == mid(a), mid(b)) for a, b in dict(dict(celadon='scaleglaze'), **k).items()]; return p.cp(m=m)
# ------------------------------------------------------------------ gate and wall
def walldeco(P): return join([innerline(P, .20, .013, u0=.10), emboss(P, flame(), [(.60, 0, .80, 0)], .024), emboss(P, rosette(8, 3), [(.43, 0, .30, 0)], .024)])
def wallrow(xs, hs, y=0., lean=.21, w=.80, cols=((NIGHT, PLUM, CORAL), (PLUM, CORAL, BLUSH))):
    """the rolling wall: every petal lies over the next one and leans the same way, light comes through the gaps"""
    return join([petal([(x, y, .10), (x + lean * h * .22, y - .32, h * .30), (x + lean * h * .60, y - .20, h * .66), (x + lean * h * .92, y - .02, h * .90), (x + lean * h * 1.22, y - .24, h * 1.07)], np.array([.82, 1., .92, .54, .02]) * w * (.55 + .45 * h / 3.9), 32, side=(1, 0, 0), t=.12, nv=21, nu=30, roll=11, out_=cols[i % 2], in_=(CREAM, CREAM), rim=.042, m='crackle', mi='sapaper', deco=walldeco) for i, (x, h) in enumerate(zip(xs, hs))])
def wallrun(L, n, hs, flip=1):
    x = -L / 2 + (np.arange(n) + .5) * L / n; core = lambda: paint(box(L - .3, .16, 1.75, .05, 'lumen', True), AMBER, CORE, AMBER); return [wallrow(x, hs), wallrow(-x, hs).rot('z', 180).mv(0, .75, 0), core().mv(0, .375, .30), sill(L, n, -.42, 1.17, .34)]
@neo('CityWall_Straight', 'Old City', 'กำแพงเมือง ช่วงตรง')
def s_wall(st): return join(wallrun(8., 7, 3.9 * (.70 + .30 * (.5 + .5 * np.cos(2 * np.pi * np.arange(7) / 7)))))
def tower(s, H, y1):
    """one flame of petals; s side, H height of its tip, y1 which side it passes the other"""
    k = H / 14.; C = np.array([(5.3, 0, .2), (5.95, 0, 2.9 * k), (5.75, 0, 5.9 * k), (4.65, y1 * .1, 8.9 * k), (2.45, y1 * .55, 11.2), (.02, y1, 12.75), (-1.35 * k ** 2, y1 * 1.1, 12.75 + 2.3 * k ** 3)]); C[:, 0] *= s; R = [1.72, 2.05, 1.86, 1.34, .76, .30, .06]; S = spline(C, 60); r = table(R, 60); o = []; core = sweep(S[:46], circ(1, 28), 'lumen', up=(0, 1, 0), scale=np.c_[r, r][:46] * .74); o.append(paint(core, AMBER, CORE, AMBER, by=np.clip(core.v[:, 2] / (10 * k), 0, 1)))
    T = nz(np.gradient(S, axis=0)); X = nz(np.cross(T, np.broadcast_to([.0, 1., .001], T.shape))); X = X * np.sign(X[:, :1] + 1e-9) * s; Y = np.cross(T, X); d1 = lambda P: join([tilescales(P, .42, .04, .50, (hexc('#5a2a48'), hexc('#9a3f52')), vee=.30, inset=.14, edge=.008), innerline(P, .17, .013, u0=.30)]); d2 = lambda P: join([innerline(P, .20, .015, u0=.34), emboss(P, flame(), [(.72, 0, .80, 0), (.685, .30, .50, -24), (.685, -.30, .50, 24)], .028), emboss(P, rosette(8, 4), [(.56, 0, .34, 0)], .028)]); d3 = lambda P: veins(P, .018, .010, n=8, start=.46); L = [dict(deco=d1, n=6, t0=.0, t1=.34, off=30, gap=.50, fl=1.0, col=(hexc('#5a2a48'), hexc('#7a3350'), PLUM), w=1.05), dict(deco=d2, n=5, t0=.03, t1=.58, off=0, gap=.17, fl=.85, col=(hexc('#5a2a48'), hexc('#9a3f52'), CORAL), w=1.12), dict(deco=d3, n=4, t0=.10, t1=.92, off=45, gap=.03, fl=.0, col=(PLUM, CORAL, BLUSH, CREAM), w=1.06)]
    for l in L:
        i = np.linspace(int(l['t0'] * 59), int(l['t1'] * 59), 9).astype(int); u = np.linspace(0, 1, 9)
        for j in range(l['n']):
            a = math.radians(l['off'] + j * 360 / l['n']); d = X * math.cos(a) + Y * math.sin(a); sd = -X * math.sin(a) + Y * math.cos(a); rr = r[i] * (1 + l['gap']) + l['fl'] * u ** 3; P = S[i] + d[i] * rr[:, None]; w = np.maximum(r[i], r[i[0]] * .10) * math.tan(math.pi / max(l['n'], 3)) * l['w']; o.append(petal(P, w * np.interp(u, np.linspace(0, 1, 7), [.86, 1., 1.06, 1., .82, .46, .02]), 40, side=sd[i].mean(0), nu=36, nv=23, roll=8, t=.11, out_=l['col'], in_=(CREAM, LIGHT), rim=.048, m='crackle', mi='sapaper', deco=l['deco']))
    j = slice(50, 60); o.append(paint(sweep(resample(S[j], 24), circ(1, 18), 'aurum', up=(0, 1, 0), scale=np.c_[np.interp(np.linspace(0, 1, 24), [0, .04, .10, .15, .19, .26, .5, 1], [.16, .37, .42, .34, .27, .29, .17, .012])] * [1, 1]), IVORY, IVORY)); o += [collar(1.95, .40, .42, 16, (PLUM, CORAL)).mv(s * 5.3, 0, 0), scalloped(2.75, 0, .42, 12, .08, (NIGHT, PLUM)).mv(s * 5.3, 0, 0)]; return join(o)
@neo('ThaPhaeGate', 'Old City', 'ประตูท่าแพ')
def s_gate(st):
    """two flames of petals of unequal height cross their golden tips; from the knot hangs a khom half as wide as the way through"""
    o = [tower(1, 15.4, -.42), tower(-1, 13.6, .42)] + [lotusband(lobeline(2.70, .04, 12, .08), .36, .44, (NIGHT, CORAL), two=False, edge=.018).mv(s * 5.3, 0, 0) for s in (-1, 1)]; z = 12.70; o += [revolve([(.004, -.42), (.20, -.30), (.30, 0), (.20, .30), (.004, .42)], 24, 8, .08, 0, 'aurum').mv(0, 0, z), hoop(.62, z + .02, .075, sy=1.45), hoop(.60, z - .26, .045, sy=1.45), hoop(.60, z + .30, .045, sy=1.45)]
    o += [khom(1.72, 3.7, tails=7, L=1.25, rib=.045).mv(0, 0, 5.6), tube([(0, 0, 9.6), (0, 0, z)], .035, 8, 'aurum')]
    hs = [4.9, 4.3, 3.8, 3.4]
    for s in (-1, 1):
        x = np.array([8.5, 9.65, 10.8, 11.95]); o += [wallrow(x * s, hs, lean=.21 * s), wallrow(-x * s, hs, lean=-.21 * s).rot('z', 180).mv(0, .75, 0), paint(box(4.3, .16, 2.1, .05, 'lumen', True), AMBER, CORE, AMBER).mv(s * 10.2, .375, .30), sill(5.2, 5, -.42, 1.17, .34).mv(s * 10.2, 0, 0)]
    o += [scalloped(3.7, -.02, .06, 14, .09, (PLUM, CORAL), sy=.74), scalloped(3.1, .05, .12, 14, .09, (BLUSH, CREAM), sy=.74)]
    o += [tungpole(6.4, 3.9, (CORAL, CREAM), 0).mv(-8.0, -1.7, 0), tungpole(5.4, 3.2, (CELADON, CREAM), 1).mv(-8.9, -2.0, 0), tungpole(7.2, 4.6, (SAFF, CREAM), 2).mv(7.9, -1.9, 0)]; return join(o)
# ------------------------------------------------------------------ hall of Phra Singh
def ogee(W, H, n=45, foot=1.10):
    """half lotus petal seen from the front: flick at the foot, full belly, hollow neck, sharp tip; left foot to right foot (x, z)"""
    h = resample(catmull([(foot, -.06 / H), (1.0, .085), (.985, .24), (.86, .47), (.55, .68), (.24, .83), (.075, .93), (0, 1.)], 10), n // 2 + 1) * [W, H]; return np.r_[h * [-1, 1], h[::-1][1:]]
def shellgrid(W, H, y0, L, flare=.16, lift=1.2, lean=1.1, back=.96, nu=34, close=False, n=61):
    q = ogee(W, H, n); u = np.linspace(0, 1, nu) ** 1.35; P = np.zeros((nu, len(q), 3))
    for i, a in enumerate(u):
        e = (1 - a) ** 2.6; s = back + (1 - back) * (1 - a) + flare * e; c = math.sqrt(max(0., 1 - max(0., (a - .35) / .65) ** 2.4)) if close else 1.; c = max(c, .02); x, z = q[:, 0] * s * c, q[:, 1] * (1 + .10 * e) * c; z = z + lift * e * np.exp(-(q[:, 0] / (.13 * W)) ** 2); P[i] = np.c_[x, y0 + a * L - lean * e * np.clip(q[:, 1] / H, 0, None) ** 2.2, z]
    return P
def shell(P, col, horn=.5, t=.16, in_=(IVORY, IVORY), mi='laikham', rim=.075):
    n = P.shape[1]; k = n // 2; p = sheet(P[:, ::-1], t, col, in_, mi=mi, rim=rim, along='u', edges='u0'); T = P[0, k]; h = horn; return p + horn2([T + [0, .25, -.35], T + [0, -.10, .05], T + np.array([0, -.42, .62]) * h, T + np.array([0, -.34, 1.30]) * h, T + np.array([0, -.62, 2.05]) * h], [.14, .15, .10, .055, .004], 'aurum')
def paperring(A_, B, y, ribs=15, col=(AMBER, CORE, AMBER), f=.55, bead=True):
    """glowing screen between two outlines (n,2) in the plane y; few gold ribs, a gold bead where paper meets shell"""
    w = np.linspace(0, 1, 7); P = np.stack([np.c_[A_[:, 0] * (1 - t) + B[:, 0] * t, np.full(len(A_), y), A_[:, 1] * (1 - t) + B[:, 1] * t] for t in w], 1); g = grid(P, 'lumen'); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); o = [paint(g, *[dim(c, f) for c in col], by=np.tile(w, len(A_)))]; k = np.linspace(0, len(A_) - 1, ribs + 2)[1:-1].astype(int); o += [tube([P[i, 0] + [0, -.012, 0], P[i, -1] + [0, -.012, 0]], .022, 6, 'aurum') for i in k]
    if bead: o += [sweep(P[:, j] + [0, -.02, 0], circ(.032, 7), 'aurum', up=(0, 1, 0)) for j in (0, -1) if np.ptp(P[:, j, 0]) > .1]
    return join(o)
def door(w=1.4, h=2.35, ajar=22, col=(LACQ, RED), reveal=.28, skirt=0, deep=1.2):
    """ogee doorway with two leaves, warm light inside; threshold at y=0 z=0, wall plane y=0"""
    q = ogee(w / 2, h, 41, 1.0); o = [sweep(np.c_[q[:, 0] * k, np.full(41, y), q[:, 1] * kz], circ(r_, 8), 'aurum', up=(0, 1, 0)) for k, kz, y, r_ in ((1.10, 1.06, -.05, .055), (1.0, 1.0, .0, .026), (1.0, 1.0, reveal, .020))]; tn = grid(np.stack([np.c_[q[:, 0], np.full(41, y), q[:, 1]] for y in (-.05, reveal)]), 'glaze'); tn = tn if (normals(tn)[:, 0] * tn.v[:, 0]).sum() < 0 else tn.flip(); o.append(paint(tn, LACQ, LACQ)); f = grid(np.stack([np.c_[q[:, 0] * k, np.full(41, -.05), q[:, 1] * kz] for k, kz in ((1, 1), (1.10, 1.06))], 1), 'glaze'); o.append(orientto(f, (0, -1, 0)).tint(lin(LACQ))); o.append(orientto(ngon(np.c_[q[:, 0], np.full(41, reveal + deep), q[:, 1]], 'lumen'), (0, -1, 0)).tint(lin(CORE) * .5)); fl = box(w, reveal + deep + .2, .05, .01, 'glaze').mv(0, (reveal + deep) / 2 - .05, .0); o.append(paint(fl, CREAM, CREAM)); o.append(box(w * 1.12, .34, .08, .025, 'aurum').mv(0, .02, .04))
    if skirt: sk = grid(np.stack([np.c_[q[:, 0] * k, np.full(41, y), q[:, 1] * kz] for y, k, kz in ((-.05, 1.10, 1.06), (skirt * .5, 1.12, 1.07), (skirt, 1.04, 1.03))]), 'glaze'); o.append(paint(sk if (normals(sk)[:, 0] * sk.v[:, 0]).sum() > 0 else sk.flip(), *col))
    for s in (-1, 1):
        r = q[20:] if s > 0 else q[:21][::-1]; poly = np.r_[[[0, .06]], [[0, h * .995]], r[1:]] if False else np.r_[r, [[0, .06]]]; lf = prism(poly * [1, 1], .06, .012, 'laikham'); lf = lf.mv(-s * w / 2, 0, 0).rot('z', -s * ajar).mv(s * w / 2, reveal - .02, 0); o.append(lf); a = math.radians(-s * ajar); hp = np.array([-s * (w / 2 - .10), -.05, 0]); hp = np.array([hp[0] * math.cos(a) - hp[1] * math.sin(a), hp[0] * math.sin(a) + hp[1] * math.cos(a), 1.05]) + [s * w / 2, reveal - .02, 0]; o.append(hoop(.055, 0, .012, n=18).rot('x', 90).rot('z', -s * ajar).mv(*hp))
    return join(o)
def treads(n, w, run, h, col=((PLUM, CORAL), (CORAL, BLUSH)), lobes=9, sy=1.):
    """scalloped steps that fan out from (0,0): n treads, each run deep; the last riser meets the floor at height (n+1)*h"""
    return join([scalloped(w + run * (n - 1 - i), i * h - .01, (i + 1) * h, lobes + 2 * ((n - 1 - i) // 2), .05, col[i % 2], sy=sy) for i in range(n)])
@neo('WatPhraSingh_ViharnLaiKham', 'Old City', 'วิหารลายคำ วัดพระสิงห์')
def s_hall(st):
    """lotus hall: four shells of very different size open one after the other; one naga is horn, flank and handrail in a single line"""
    z0 = 1.155; o = [scalloped(6.9, 0, .60, 22, .06, (NIGHT, PLUM), sy=1.50).mv(0, .4, 0), scalloped(6.3, .58, z0, 22, .06, (PLUM, CORAL), sy=1.50).mv(0, .4, 0), scalloped(5.95, z0 - .10, z0 + .02, 22, .06, (CREAM, CREAM), sy=1.50, gold=False).mv(0, .4, 0), inlay(5.42, z0 + .02, 34, .30, (LACQ, hexc('#d9983c')), 1.52, skip=((-24, 24),)).mv(0, .4, 0)]
    Q = [(5.0, 12.0, .6, 7.6, 0, (CORAL, PLUM, PLUM), .95, True), (3.9, 8.4, -2.7, 6.2, 8, (CORAL, CORAL, PLUM), .50, False), (2.85, 5.75, -5.4, 5.4, 16, (BLUSH, CORAL, CORAL), .40, False), (1.95, 3.75, -7.7, 4.4, 24, (CREAM, BLUSH, CORAL), .30, False)]; G = []
    for W, H, y, L, a, c, hn, cl in Q: P = shellgrid(W, H, y, L, lift=.5 + H * .08, lean=.35 + H * math.tan(math.radians(a)) * .8, close=cl, nu=40 if cl else 30); G.append(P); o.append(shell(P, c, hn).mv(0, 0, z0) if not cl else shell(P, c, .01).mv(0, 0, z0))
    for (W, H, y, *_), (W2, H2, y2, *_) in zip(Q[:-1], Q[1:]): o.append(paperring(ogee(W2 * .99, H2 * .99, 61), ogee(W * .975, H * .98, 61), y + .95, max(3, int(H * 1.9 / 3))).mv(0, 0, z0))
    W, H, y = Q[3][:3]; o += [paperring(ogee(.80, 2.52, 61, 1.0), ogee(W * .97, H * .975, 61), y + 1.2, 3).mv(0, 0, z0), door(1.45, 2.40, 26).mv(0, y + 1.2, z0)]; tip = Q[3]; o += [khom(.34, .72, tails=5, L=.55).mv(0, y - .15, z0 + 2.45), tube([(0, y - .15, z0 + 3.3), (0, y - .15, z0 + 3.95)], .012, 6, 'aurum')]
    # the naga: from the tip of the tallest shell over its flank to the stair
    W, H, y = Q[0][:3]; q = ogee(W * .97, H, 81)[40:]; k = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; k /= k[-1]; on = lambda f, dy, c=1., out=.30: np.array([np.interp(f, k, q[:, 0]) * c + out * (.25 + .75 * f), y + dy, z0 + np.interp(f, k, q[:, 1]) * c + out * (1 - f)]); T = G[0][0, 30] + [0, 0, z0]
    path = [T + [0, -1.55, 3.1], T + [0, -.95, 1.95], T + [0, -.45, .95], T + [.02, .05, .20], on(.05, 1.5), on(.22, 3.0, 1.), on(.42, 3.7, .985), on(.62, 3.3, .99), on(.80, 2.2, 1.), (5.75, .9, z0 + .62), (5.85, -2.2, z0 + .36), (5.35, -4.6, z0 + .34), (4.75, -6.7, z0 + .26), (4.35, -8.4, .72), (4.15, -9.9, .46), (4.05, -10.9, .62), (4.05, -11.35, 1.35), (4.05, -11.10, 2.15), (4.05, -11.15, 2.80)]
    o.append(naga2(path, .42, 1.0, (GOLD, TEAL, TEAL, CELADON), taper=[.05, .30, .50, .66, .78, .87, .94, .99, 1.03, 1.05, 1.0, .74], nf=20, gild=.16, up='auto'))
    o.append(treads(6, 1.75, .32, .165).mv(0, -8.35, 0)); o.append(bench([(-4.35, -5.6, z0), (-4.95, -3.9, z0), (-5.40, -1.8, z0), (-5.55, .4, z0)]))
    for x, y_, h, c, s in ((-3.1, -9.3, 6.6, (SAFF, CREAM), 0), (-4.2, -8.7, 5.4, (CORAL, CREAM), 1), (-5.1, -8.0, 4.5, (CELADON, CREAM), 2)): o.append(tungpole(h, h * .60, c, s).mv(x, y_, 0))
    return join(o)
# ------------------------------------------------------------------ Doi Suthep
def seedribs(SP, n, tw):
    """gold cords that run up the ridges of the twisted seed"""
    q = resample(catmull(np.c_[[p[0] for p in SP], np.zeros(len(SP)), [p[1] for p in SP]], 10), 90); u = np.linspace(0, 1, 90); o = revolve(SP, 176, n, .17, tw, 'aurum', pw=.75, cap=False); V = o.v; out = []
    z = q[:, 2]; th = np.arctan2(V[:, 1], V[:, 0]); R = np.hypot(V[:, 0], V[:, 1]); uz = np.unique(np.round(V[:, 2], 4)); pr = None
    for zz in uz:                                                               # follow one ridge upwards
        i = np.where(np.abs(V[:, 2] - zz) < 1e-3)[0]
        if len(i) < 20: continue
        if pr is None: k = i[np.argmax(R[i])]
        else: d = np.abs((th[i] - pr + np.pi) % (2 * np.pi) - np.pi); j = i[d < np.pi / n * .8]; k = j[np.argmax(R[j])] if len(j) else i[np.argmin(d)]
        pr = th[k]; out.append(V[k] * [1.01, 1.01, 1])
    P = np.array(out); P = resample(P, 80); r = np.clip(R.max() * .012 * np.linspace(1.3, .5, 80), .012, .05); g = tube(P, r, 6, 'aurum'); return ring_of(g, n)
@neo('DoiSuthep_Chedi', 'Doi Suthep', 'พระธาตุดอยสุเทพ')
def s_suthep(st):
    """the mountain flowers: a great gilt seed stands in light above an open lotus that turns with it. One naga lies along the stair, lifts over the lotus and climbs the seed to its needle; five small parasols crown it. One petal lies down as the stair"""
    MR = hexc('#c23b34'); SG = hexc('#57a99a'); o = [scalloped(4.7, 0, .38, 18, .08, (DEEP, TEAL)), scalloped(3.9, .36, .80, 18, .08, (TEAL, CELADON)), lotusband(lobeline(4.62, .03, 18, .08), .34, .42, (DEEP, CELADON), two=False, edge=.018)]
    d1 = lambda P: join([veins(P, .020, .012, n=7, start=.10, reach=.62, top=.80), innerline(P, .24, .014)]); d2 = lambda P: join([innerline(P, .26, .014, u0=.20), emboss(P, flame(), [(.72, 0, .92, 0), (.585, .40, .50, -20), (.585, -.40, .50, 20)], .034), emboss(P, rosette(8, 4), [(.52, 0, .40, 0)], .030), beads(P, .13, .34, .022, u0=.30)]); d3 = lambda P: veins(P, .012, .010, n=9, start=.35)
    o.append(ringpetals(10, 0, 2.2, ((0, .72), (1.6, .82), (3.1, 1.20), (4.3, 2.0), (4.95, 3.1)), 1.42, 30, (TEAL, SG, CELADON), (CELADON, CREAM), .09, twist=16, bad=(0,), m='celadon', mi='celadon', deco=d1)); o.append(ringpetals(9, 20, 1.9, ((0, .85), (1.25, 1.30), (2.5, 2.45), (3.2, 4.0), (3.55, 5.6)), 1.42, 34, (LACQ, MR, BLUSH), (BLUSH, hexc('#ffddb0')), .09, twist=18, m='crackle', mi='sapaper', deco=d2)); o.append(ringpetals(8, 0, 1.6, ((0, 1.0), (1.0, 1.75), (1.9, 3.0), (2.3, 4.5), (2.2, 6.1)), 1.36, 38, (dim(AMBER, .12), dim(LIGHT, .17), dim(CORE, .22)), (dim(AMBER, .3), dim(CORE, .45)), .09, twist=20, m='lumen', mi='lumen', deco=d3)); o.append(collar(2.25, .78, .40, 18, (TEAL, CELADON)))
    o.append(revolve([(1.55, 1.0), (1.35, 1.7), (.75, 2.7), (.26, 3.7), (.05, 4.5)], 40, m='lumen').tint(lin(dim(CORE, .8))))
    for i in range(18): R = 1.75 + .25 * (i % 2); o.append(tube(catmull([(0, -R * .8, 1.3), (0, -R, 2.6), (0, -R * .92, 3.7 + .5 * (i % 2))], 6), .020, 6, 'aurum').rot('z', i * 20 + 5)); o.append(revolve([(.004, -.12), (.085, -.02), (.06, .08), (.004, .22)], 12, m='glow').mv(0, -R * .92, 3.75 + .5 * (i % 2)).rot('z', i * 20 + 5))
    SP = [(.06, 4.75), (.85, 5.05), (1.85, 5.95), (2.35, 7.35), (2.12, 9.1), (1.40, 10.9), (.72, 12.7), (.34, 14.5), (.15, 16.3), (.07, 17.6)]; o.append(flutes(SP, 12, 150, .77, .13)); o.append(revolve([(.004, 3.95), (.13, 4.2), (.06, 4.5), (.18, 4.80)], 18, m='aurum')); sr = lambda z: np.interp(z, [q[1] for q in SP], [q[0] for q in SP])
    # the one naga: needle, three turns round the seed, over the open lotus, along the stair
    t = np.linspace(0, 1, 25); a = math.radians(-138) - (1 - t) * 6 * np.pi * .90; z = 16.4 - 8.9 * t ** .95; br = .15 + .27 * t; r = sr(z) * 1.13 + br * .92; P = np.c_[np.cos(a) * r, np.sin(a) * r, z].tolist() + SUTHEP_S
    o.append(naga2(P, .42, 1.0, (GOLD, GOLD, GOLD, GOLD, TEAL, CELADON), taper=[.10, .30, .38, .48, .58, .70, .82, .92, 1.0, 1.02, .98, .74], nf=30, gild=.50, blend=.28))
    for i, r_ in enumerate((.90, .74, .58, .42, .27)): o.append(umbrella(r_, r_ * .30, 12, (LIGHT, IVORY), (CORE, CORE), t=.012, rim=.020, nr=7, sag=.05, scallop=.08, finial=.01, m='silk', mi='lumen', lip=.06).mv(0, 0, 15.95 + i * .42))
    o.append(horn2([(0, 0, 17.6), (0, 0, 18.3), (0, 0, 19.2)], [.08, .065, .004], 'aurum'))
    # the petal that lies down: closed steps that swell to its middle, a second short naga on the far edge
    sp = [(0, -2.4, 1.05), (.03, -5.0, 1.20), (0, -7.6, .98), (-.03, -10.2, .56), (0, -12.4, .16), (0, -13.9, .02)]; w = [1.15, 1.42, 1.66, 1.62, 1.36, .30]; o.append(petal(sp, w, .6, side=(1, 0, 0), nu=60, nv=15, t=.10, in_=(TEAL, SG, CELADON), out_=(DEEP, TEAL), rim=.045, bead=False, m='celadon', flute=0)); S = spline(sp, 200); zr = lambda y: np.interp(-np.asarray(y, float), -S[:, 1], S[:, 2]) + .10      # the walking side of the petal lies one thickness above its spine
    for i in range(12):                                                         # twelve level treads, one width, each a closed block that stands on the ribbon
        y1 = -13.02 + .62 * i; y0 = y1 - .06; yb = y1 + .62; hw = (.64, .93)[i] if i < 2 else .98; zt = float(zr(np.linspace(y1, yb, 9)).max()) + .045; xs = np.linspace(-hw, hw, 9); lo = lambda y: float(zr(y)) - .035
        sec = [(yb, lo(yb)), (yb, zt), (y1 - .02, zt), (y0, zt - .02), (y0, zt - .055), (y1, zt - .07), (y1, lo(y1))]; g = grid(np.stack([np.c_[np.full(9, x) if False else xs, np.full(9, a), np.full(9, b)] for a, b in sec for x in (0,)]), 'glaze'); g = g if normals(g)[9:18, 2].sum() > 0 else g.flip(); o.append(paint(g, CREAM, IVORY, by=np.repeat([.3, 1, 1, 1, .5, .2, 0], 9)))
        for sx in (-1, 1): e = ngon(np.array([(sx * hw, a, b) for a, b in sec]), 'glaze'); o.append(paint(e if normals(e)[:, 0].sum() * sx > 0 else e.flip(), CREAM, IVORY))
        o.append(tube([(-hw, y0 - .004, zt - .030), (hw, y0 - .004, zt - .030)], .015, 6, 'aurum'))
    o.append(naga2(SUTHEP_T, .40, 1.0, (DEEP, TEAL, CELADON), taper=[.06, .40, .72, .92, 1.0, 1.02, .98, .74], nf=16)); return join(o)
# the long naga comes from behind the seed, sweeps across the front, swings out over the rim of the lotus, lands beside the stair and draws one more bow before it lifts its head; the short one mirrors it with other beats
SUTHEP_S = [(-.35, -3.75, 6.92), (2.05, -4.75, 6.22), (4.05, -5.55, 5.35), (5.35, -6.55, 3.72), (5.55, -8.05, 1.80), (4.60, -9.30, .95), (3.35, -10.05, .43), (2.42, -10.95, .43), (2.30, -12.05, .43), (2.62, -13.10, .43), (2.35, -13.95, .62), (1.98, -14.42, 1.35), (1.92, -14.28, 2.10), (1.92, -14.42, 2.70)]
SUTHEP_T = [(-2.35, -4.95, 4.35), (-3.10, -6.15, 3.50), (-4.10, -7.40, 2.25), (-4.60, -8.75, .85), (-4.05, -9.75, .42), (-2.95, -10.35, .41), (-2.30, -11.30, .41), (-2.55, -12.55, .41), (-2.45, -13.70, .46), (-2.00, -14.35, 1.15), (-1.92, -14.22, 2.0), (-1.92, -14.36, 2.60)]
# ------------------------------------------------------------------ songthaew
@neo('Songthaew', 'Vehicles', 'รถแดง (สองแถว)')
def s_songthaew(st):
    """two red petals with light between them: the lower one is the hull, the upper one the roof. The two benches are ribbons that run out at the tail and become the step"""
    L = 2.55; nu = 57; yy = np.linspace(-1, 1, nu); Y = yy * L; t = (yy + 1) / 2; W = np.interp(t, *np.array([(0, .015), (.04, .20), (.10, .50), (.18, .76), (.32, .93), (.55, .98), (.80, .95), (.94, .86), (1., .80)]).T); W[4:-4] = np.convolve(W, np.ones(5) / 5, 'same')[4:-4]; ZT = 1.02 + .66 * np.clip(1 - t / .24, 0, 1) ** 2.0 + .16 * np.clip((t - .72) / .28, 0, 1) ** 2; ZB = .34 + 1.22 * np.clip(1 - t / .25, 0, 1) ** 2.0 + .16 * np.clip((t - .80) / .20, 0, 1) ** 2; sc = np.linspace(0, np.pi, 41); P = np.stack([np.c_[-np.cos(sc) * 0 + W[i] * np.sign(np.cos(sc)) * np.abs(np.cos(sc)) ** .50, np.full(41, Y[i]), ZT[i] - (ZT[i] - ZB[i]) * np.sin(sc) ** .72] for i in range(nu)])
    R2 = hexc('#ec4a33'); R1 = hexc('#cf3027'); hull = sheet(P, .055, (R1, R2), (LACQ, LACQ), rim=.030, taper=False); v = hull.v; o = [hull]; g0 = grid(P, 'glaze'); q = hull.c.copy(); n0 = P.shape[0] * P.shape[1]; q[:n0] = paint(Part(v[:n0], hull.f[:1], m=hull.m[0]), R1, R1, R2, by=np.clip((v[:n0, 2] - .34) / .85, 0, 1)).c; o[0] = hull.cp(c=q)
    for s in (-1, 1): o.append(sweep(np.c_[s * (W[3:-2] * 1.012 + .004), Y[3:-2], ZT[3:-2] - .16], circ(.014, 6), 'aurum'))
    # the two sides of the hull close in a raised tip
    tp = np.array([0, Y[0], (ZT[0] + ZB[0]) / 2]); o.append(horn2([tp + [0, .10, -.06], tp, tp + [0, -.10, .08], tp + [0, -.10, .24]], [.050, .060, .036, .004], 'aurum', 10))
    # sleepy lantern eyes on the shoulders of the bow
    for s in (-1, 1):
        e = np.array([s * .565, -1.98, .93]); f = join([revolve([(.004, .075), (.08, .062), (.125, .025), (.135, -.02)][::-1], 26, m='lumen').tint(lin(dim(CORE, 1.))).rot('x', 90), hoop(.142, 0, .024, n=30).rot('x', 90), revolve([(.15, .0), (.12, .16), (.02, .20)], 24, m='glaze').tint(lin(R1)).rot('x', -90), petal([(0, .10, .13), (0, -.10, .165), (0, -.20, .085)], [.135, .175, .12], -46, t=.022, out_=(R1, R2), in_=(LACQ, LACQ), rim=.010, bead=False, flute=0)] + [tube(catmull([(math.sin(a) * .13, -.028, math.cos(a) * .13), (math.sin(a) * .07, -.072, math.cos(a) * .07), (0, -.082, 0)], 5), .005, 5, 'aurum') for a in np.radians(np.arange(8) * 45)]); o.append(f.sc(1.28).rot('z', s * 38).mv(*e)); o.append(khom(.085, .15, (LACQ, RED, LACQ), tails=0, top=False).mv(s * .72, 2.50, .92))
    # deck and the two ribbon benches that become the step
    o.append(paint(box(1.62, 3.0, .06, .02, 'glaze').mv(0, .98, .70), LACQ, LACQ))
    yb = np.linspace(-.42, 2.36, 40); e_ = np.clip(1 - np.abs(np.linspace(-1, 1, 40)) ** 8, 0, 1) ** .5; sx = np.array([.40, .365, .37, .42, .54, .66, .755, .815, .850, .875, .905]); sz = np.array([-.11, -.05, -.005, .015, .010, .012, .045, .13, .25, .36, .46]); hw = np.interp(yb, Y, W)
    BP = np.stack([np.c_[np.minimum(sx, 2.) * (hw[i] / .97) ** .8, np.full(11, yb[i]), 1.13 + np.where(sz > .02, .02 + (sz - .02) * (.18 + .82 * e_[i]), sz)] for i in range(40)]); bn = sheet(BP[:, ::-1], .055, (IVORY, IVORY), (R1, R1), m='silk', mi='glaze', rim=.018); bn = bn if normals(bn)[:440, 2].sum() > 0 else sheet(BP, .055, (IVORY, IVORY), (R1, R1), m='silk', mi='glaze', rim=.018); sk = paint(box(.05, 2.55, .32, .02, 'glaze').mv(.43, .97, .88), R1, R1); o += [bn, sk, mirror(bn), mirror(sk)]
    o += [orientto(ngon(P[-1], 'glaze'), (0, 1, 0)).tint(lin(R1))] if False else []; o.append(petal([(-.50, 2.86, .40), (0, 2.80, .412), (.50, 2.86, .40)], [.10, .20, .10], -8, side=(0, 1, 0), nu=22, nv=11, t=.045, out_=(CREAM, IVORY), in_=(R1, R1), rim=.020, bead=False, flute=0, taper=False)); o += [petal([(0, 2.30, .60), (0, 2.52, .50), (0, 2.72, .425), (0, 2.92, .400)], [.52, .44, .38, .34], .1, side=(-1, 0, 0), nu=16, nv=9, t=.045, out_=(R1, R2), in_=(R1, R1), rim=.018, bead=False, flute=0, taper=False)] + [tube(catmull([(s * .40, 2.80, .37), (s * .46, 2.62, .44), (s * .50, 2.36, .58)], 6), .026, 7, 'aurum') for s in (-1, 1)]
    # fore deck: the red skin closes over the bow; driver's floor and seat box
    yf = np.linspace(-2.46, -1.50, 26); wf = np.interp(yf, Y, W); zf = np.interp(yf, Y, ZT); u_ = np.linspace(-1, 1, 15); cr = .10 * np.sin(np.clip((yf + 2.46) / .5, 0, 1) * np.pi / 2); FD = np.stack([np.c_[wf * v, yf, zf - .03 + cr * (1 - v * v)] for v in u_], 1); fd = grid(FD, 'glaze'); fd = fd if normals(fd)[:, 2].sum() > 0 else fd.flip(); o += [paint(fd, R1, R2, by=np.repeat(np.linspace(0, 1, 26), 15)), fd.flip().mv(0, 0, -.03).tint(lin(LACQ)), sweep(FD[-1], circ(.022, 7), 'aurum', up=(0, 1, 0)), sweep(FD[2:, 7] + [0, 0, .004], circ(.012, 6), 'aurum'), paint(box(1.30, 1.30, .06, .02, 'glaze').mv(0, -1.12, .56), LACQ, LACQ), paint(box(1.10, .40, .44, .04, 'glaze').mv(0, -.90, .78), R1, R1)]
    # driver's place
    o += [paint(box(1.15, .44, .14, .06, 'silk').mv(0, -.92, 1.05), CREAM, IVORY), sweep(np.c_[np.linspace(-.6, .6, 15), np.full(15, -.68), np.full(15, 1.36)], circ(1, 12), 'silk', up=(0, 0, 1), scale=np.tile([.055, .22], (15, 1))).tint(lin(CREAM)), hoop(.165, 0, .014).rot('x', 62).mv(-.34, -1.32, 1.36), tube([(-.34, -1.32, 1.36), (-.34, -1.60, 1.06)], .016, 6, 'aurum')]
    # roof petal
    rf = [(0, -2.02, 2.02), (0, -1.35, 2.24), (0, -.4, 2.42), (0, .9, 2.46), (0, 2.1, 2.42), (0, 3.0, 2.50), (0, 3.55, 2.86)]; rw = [.40, .82, 1.02, 1.08, 1.0, .62, .02]; RP, RS, *_ = petalgrid(rf, rw, -38, (1, 0, 0), 60, 41, .020, 7); o.append(petal(rf, rw, -38, (1, 0, 0), 60, 41, .020, 7, t=.045, out_=(R2, R1, R1, R2), in_=(dim(AMBER, .5), dim(CORE, .5), dim(AMBER, .4)), mi='lumen', rim=.030, taper=False))
    ed = lambda y, s: RP[np.argmin(np.abs(RS[:, 1] - y)), 0 if (RP[30, 0, 0] * s > 0) else -1]
    for y, dy in ((-.98, -.24), (2.12, .34)):                                       # two posts a side, each one line out of the hull rim into the roof rim
        for s in (-1, 1): a = np.array([s * (np.interp(y, Y, W) - .02), y, np.interp(y, Y, ZT) - .05]); b = ed(y + dy, s) * [.965, 1, 1] + [0, 0, .01]; o.append(swell([a + [0, -dy * .55, -.10], a + [0, -dy * .10, .10], (a * .55 + b * .45) + [s * .07, dy * .05, 0], b + [s * .03, -dy * .10, -.16], b + [0, dy * .25, .03]], [.075, .062, .040, .032, .026], (R1, R2, R2), n=34, k=12)); o.append(sweep(spline([a + [s * .055, -dy * .10, .10], (a * .55 + b * .45) + [s * .108, dy * .05, 0], b + [s * .058, -dy * .10, -.16]], 24), circ(.007, 5), 'aurum'))
    # one pane of glass round the front
    th = np.linspace(-1.42, 1.42, 31); lo = np.stack([np.sin(th) * .86, -.62 - np.cos(th) * 1.02, np.interp(-.62 - np.cos(th) * 1.02, Y, ZT) + .01], 1); hi = np.stack([np.sin(th) * .80, -.62 - np.cos(th) * .72, np.full(31, 2.02) + .17 * np.abs(np.sin(th)) ** 2], 1); GP = np.stack([lo * (1 - u) + hi * u + np.c_[np.sin(th), -np.cos(th), 0 * th] * .07 * math.sin(u * math.pi) for u in np.linspace(0, 1, 7)], 1); gl = grid(GP, 'crystal'); gl = gl if (normals(gl) * (gl.v - [0, -.6, 1.5])).sum() > 0 else gl.flip(); o += [gl.tint((.62, .80, .80)), gl.mv(0, .008, 0).flip().tint((.62, .80, .80)), sweep(lo, circ(.018, 7), 'aurum'), sweep(hi, circ(.018, 7), 'aurum')]
    for s in (-1, 1): o += [horn2([(s * .90, -1.12, 1.18), (s * 1.12, -1.22, 1.32), (s * 1.18, -1.24, 1.50)], [.016, .013, .010], 'aurum', 8), umbrella(.115, .045, 8, (R2, CORAL), (CREAM, CREAM), t=.008, rim=.007, nr=6, finial=.7).rot('x', 80).mv(s * 1.18, -1.24, 1.60)]
    for y in (.15, 1.35): o += [khom(.115, .22, tails=3, L=.16).mv(0, y, 1.98), tube([(0, y, 2.25), (0, y, 2.44)], .006, 5, 'aurum')]
    o.append(tails_(.42, .55, 5).mv(0, 3.50, 2.80))
    for y0 in (-1.42, 1.38):
        for s in (-1, 1): o.append(wheel(.42, .24).rot('z', 90 * s).mv(s * .86, y0, .42)); a = np.linspace(.02, .98, 9) * np.pi; o.append(petal([(s * .93, y0 - math.cos(q) * .55, .46 + math.sin(q) * .53) for q in a], [.02, .10, .165, .195, .165, .10, .02], 42 * s, side=(1, 0, 0), t=.040, out_=(R1, R2, R1), in_=(NIGHT, NIGHT), rim=.014, nu=30, nv=9, bead=False))
    return join(o)
def wheel(r, w):
    """umbrella wheel: soft plum tyre, cream canopy hub with gold ribs. Axle along y, outside to -y"""
    a = np.linspace(0, 2 * np.pi, 14, endpoint=False); t = np.stack([(r - w * .30) + np.cos(a) * w * .30, np.sin(a) * w * .5], 1); n = 48; b = np.linspace(0, 2 * np.pi, n, endpoint=False); P = np.stack([np.stack([np.cos(b) * q, np.full(n, y), np.sin(b) * q], 1) for q, y in t], 1); g = orient(grid(P, 'silk', wu=True, wv=True)); return join([g.tint(lin(hexc('#5a3350'))), umbrella(r * .66, r * .20, 10, (CORAL, CREAM), (CREAM, CREAM), t=.012, rim=.014, nr=7, scallop=0, sag=.06, finial=.8).rot('x', 90).mv(0, -w * .34, 0), revolve([(r * .66, -w * .2), (r * .64, 0), (.01, .02)], 30, m='glaze').tint(lin(PLUM)).rot('x', -90)])
# ------------------------------------------------------------------ tree
@neo('YangNa_A', 'Nature', 'ต้นยางนา')
def s_yang(st):
    """parasol giant with one slow bend: three trunks twisted like cloth, one after the other lets go at a different height and becomes the handle of an umbrella"""
    from .s_nature import canopy
    o = []; TC = (TEAL, TEAL, CELADON); lit = (dim(AMBER, .20), dim(FERN, .30), dim(FERN, .26)); BC = (hexc('#5f3436'), hexc('#8a5048'), hexc('#a4655a'), hexc('#bd8272'), hexc('#d6a591')); cx = lambda z: np.array([1.7 * np.sin(np.pi * np.clip(z, 0, 34) / 30), .5 * np.sin(np.pi * np.clip(z, 0, 34) / 22), 0])
    def strand(k, zt): Z = np.r_[-.3, .6, 2.4, np.arange(6.0, zt + .1, 3.6)]; Rr = np.interp(Z, [-.3, .6, 2.4, 6, 20, 30], [2.0, 1.15, .76, .66, .56, .36]); a = np.radians(k * 120 + 100 + Z * 20); return [cx(z) + [math.cos(q) * r, math.sin(q) * r, z] for q, r, z in zip(a, Rr, Z)]
    # x, y, z, radius, tilt, strand, height where it leaves
    U = [(.4, .6, 35.6, 7.2, 5, 0, 29.0), (-7.9, 2.4, 27.6, 4.3, 14, 1, 20.6), (8.6, -2.4, 30.4, 4.1, 17, 2, 24.4), (-3.4, -6.0, 23.6, 2.5, 20, 1, 14.0), (6.2, 9.2, 28.6, 2.4, 22, 2, 18.0)]
    for i, (x, y, z, r, ti, k, zl) in enumerate(U):
        S_ = strand(k, zl); e = S_[-1]; top = np.array([x, y, z + r * .30]); q3 = np.array([x, y, z]); d = q3 - e; ax = math.degrees(math.atan2(y - e[1], x - e[0])); go = [e + d * [.30, .30, .34], e + d * [.78, .78, .66], q3, top]
        if i < 3: rad = np.r_[1.18, .92, .78, np.interp(np.arange(len(S_) - 3), [0, max(1, len(S_) - 4)], [.70, .56 - .06 * i]), .40, .24, .13, .07]; o.append(swell(S_ + go, rad, BC, n=200, k=26, ribs=5))
        else: o.append(swell([S_[-2] * [.985, .985, 1], e] + go, [.08, .34, .26, .16, .11, .06], BC[2:], n=80, k=20, ribs=5))
        q = canopy(r, r * .36, 24, TC, lit, lip=.08, finial=.45).rot('y', ti * .75 if i else ti); o.append(q.rot('z', ax).mv(x, y, z))
        d = np.array([math.cos(math.radians(ax + 60)), math.sin(math.radians(ax + 60)), 0]) * r * .45; s_ = .16 * r ** .5 + .10; o += [khom(s_, s_ * 2.0, tails=5, L=s_ * 1.7).mv(x + d[0], y + d[1], z - s_ * 3.6), tube([(x + d[0], y + d[1], z - s_ * 1.1), (x + d[0], y + d[1], z + r * .22)], .014, 5, 'aurum')]
    for i in range(7): a = i * 2 * np.pi / 7 + .2; d = np.array([math.cos(a), math.sin(a), 0]); o.append(swell([d * 1.25 + [0, 0, 2.6], d * 1.75 + [0, 0, 1.05], d * 2.2 + [0, 0, .24], d * (3.3 + .6 * (i % 2)) + [0, 0, -.08], d * (3.8 + .6 * (i % 2)) + [0, 0, -1.75]], [.10, .36, .29, .14, .04], (hexc('#8a3f5c'), PLUM), n=32, k=14))
    # saffron sash: one wrap of cloth 1.5 m high in soft folds, a knot and two long tails
    n = 72; t = np.linspace(0, 2 * np.pi, n, endpoint=False); SC = (SAFF, hexc('#ffa030'), hexc('#ffc469')); R_ = lambda z: np.interp(z, [2.4, 3.2, 4.2], [1.72, 1.62, 1.55]); rows = [(2.55 + 1.5 * v, .045 * math.sin(v * math.pi) + .040 * abs(math.sin(v * 7 * math.pi))) for v in np.linspace(0, 1, 36)]; P = np.stack([np.stack([cx(z)[0] + np.cos(t) * (R_(z) + b), cx(z)[1] + np.sin(t) * (R_(z) + b), z + .08 * np.sin(t * 3 + 1)], 1) for z, b in rows]); so = dict(m='silk', rm='silk', out_=SC, in_=(SAFF, SAFF), t=.03, rim=.018, bead=False, taper=False); g = sheet(P[:, ::-1], .03, SC, (SAFF, SAFF), m='silk', rm='silk', rim=.02, closed=True); g = g.cp(c=np.where((g.c == 1).all(1)[:, None], lin(SAFF), g.c)); o.append(g); K = cx(3.6) + [0, -1.74, 3.70]
    for p_, w_ in (([(.04, .02, 0), (.20, -.28, -.5), (.12, -.24, -1.5), (.34, -.52, -2.85)], [.10, .26, .30, .30]), ([(-.06, .02, 0), (-.36, -.26, -.45), (-.42, -.22, -1.4), (-.66, -.46, -2.75)], [.10, .25, .29, .28])): q = petal([K + x_ for x_ in p_], w_, 24, folds=5, flute=.10, nv=21, nu=40, **so); o.append(q.cp(c=np.where((q.c == 1).all(1)[:, None], lin(SAFF), q.c)))
    o.append(paint(revolve([(.004, -.24), (.20, -.14), (.24, .02), (.16, .18), (.004, .24)], 24, 6, .12, .8, 'silk'), *SC).rot('x', 70).mv(*(K + [0, -.04, 0]))); return join(o)
# ------------------------------------------------------------------ house
def roundwindow(r):
    """moon window with a gold lattice of three petals"""
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False); g = orientto(ngon(np.c_[np.cos(a) * r, 0 * a, np.sin(a) * r], 'lumen'), (0, -1, 0)); o = [g.tint(lin(dim(CORE, .95))).mv(0, -.04, 0), hoop(r, 0, .055, n=32).rot('x', 90).mv(0, -.05, 0)]
    for k in range(6):
        b = k * np.pi / 3; d = np.array([math.cos(b), 0, math.sin(b)]); e = np.array([-math.sin(b), 0, math.cos(b)])
        for s in (-1, 1): o.append(tube(catmull([[0, -.06, 0], d * r * .5 + e * r * .22 * s + [0, -.06, 0], d * r + [0, -.06, 0]], 5), .013, 5, 'aurum'))
    return join(o)
@neo('MaeKampong_House_A', 'Mae Kampong', 'บ้านแม่กำปอง แบบ ก')
def s_house(st):
    """gourd of lit paper under two green leaves that cross as kalae horns, on curling stilts"""
    f = 2.5; o = []
    for i in range(6): a = i * np.pi / 3 + .3; d = np.array([math.cos(a), math.sin(a), 0]); o += [swell([d * 2.45 + [0, 0, -.04], d * 2.70 + [0, 0, .28], d * 2.05 + [0, 0, .95], d * 1.25 + [0, 0, 1.6], d * 1.75 + [0, 0, f]], [.07, .17, .15, .17, .24], (NIGHT, PLUM), n=26, k=12), scalloped(.42, 0, .10, 7, .12, (TEAL, CELADON), gold=False).mv(*(d * 2.55))]
    o += [scalloped(3.25, f - .02, f + .20, 15, .07, (PLUM, CORAL)), paint(revolve([(1.0, f - .75), (1.6, f - .35), (2.4, f)], 48, m='glaze'), PLUM, PLUM), scalloped(1.05, f - .0, f + .195, 9, .07, (PLUM, CORAL)).mv(0, -3.65, 0)]
    body = [(1.55, f + .20), (2.02, f + .75), (2.10, f + 1.45), (1.85, f + 2.15), (1.30, f + 2.75), (.92, f + 3.25), (.95, f + 3.6)]; b = revolve(body, 96, 16, .03, 0, 'lumen'); o.append(paint(b, dim(AMBER, .22), dim(CORE, .42), dim(CORE, .40), dim(AMBER, .30))); B = np.array(body); q = spline(np.c_[B[:, 0] * 1.012, 0 * B[:, 0], B[:, 1]], 40); o.append(ring_of(tube(q, .016, 6, 'aurum'), 16, 11.25)); o.append(collar(1.60, f + .18, .22, 16, (PLUM, CORAL)))
    on = lambda az, z, p: p.mv(0, -np.interp(z, B[:, 1], B[:, 0]) - .02, z).rot('z', az)
    for az in (67.5, 135, 225, 292.5): o.append(on(az, f + 1.42, roundwindow(.46)))
    o.append(porch(1.10, 2.15, -2.92, -1.6).mv(0, 0, f + .20))
    # roof: two pleated leaves; the cut where they cross is a gold roll with lashings
    LV = {}
    for s in (-1, 1):
        sp = [(s * 4.75, .06 * s, f + 1.15), (s * 3.9, .08 * s, f + 1.72), (s * 2.75, .08 * s, f + 2.80), (s * 1.50, .08 * s, f + 4.05), (s * .30, .08 * s, f + 4.95), (-s * .80, .08 * s, f + 5.75), (-s * 1.55, .08 * s, f + 6.75), (-s * 2.15, .08 * s, f + 7.15)]; w = [.02, 1.55, 2.85, 2.95, 1.90, .85, .36, .02]; cu = [16, 24, 34, 44, 56, 60, 50, 40]; k = dict(cup=cu, side=(0, s, 0), nu=64, nv=61, flute=.026, folds=17); LV[s] = petalgrid(sp, w, **k)[0]; o.append(petal(sp, w, t=.08, out_=(CELADON, TEAL, TEAL, DEEP) if s > 0 else (CELADON, CELADON, TEAL, DEEP), in_=(BLUSH, CORAL), rim=.045, taper=False, m='celadon', mi='silk', **k))
    P = LV[1]; C = []
    for j in range(2, 59):
        x = P[:, j, 0]; i = np.where((x[:-1] > 0) & (x[1:] <= 0))[0]
        if len(i): i = i[-1]; u = x[i] / (x[i] - x[i + 1]); C.append(P[i, j] * (1 - u) + P[i + 1, j] * u)
    C = np.array(C); C = resample(C, 40); o.append(tube(C, .085, 10, 'aurum'))
    o.append(paint(revolve([(1.20, f + 2.9), (1.30, f + 3.2), (.95, f + 3.7), (.50, f + 4.2), (.15, f + 4.6)], 48, m='lumen'), dim(CORE, .6), dim(CORE, .6)))
    for i in range(8):                                                         # struts from the neck ring to the leaves
        a = math.radians(22.5 + 45 * i); d = np.array([math.cos(a), math.sin(a), 0]); s = 1 if d[0] > 0 else -1; h = d * [2.35, 1.75, 0]; G = LV[s].reshape(-1, 3); k = np.argmin(((G - (h + [0, 0, 0]))[:, :2] ** 2).sum(1) + (G[:, 0] * s < .3) * 9); e = G[k] - [0, 0, .10]; b0 = d * 1.42 + [0, 0, f + 2.62]; o += [swell([b0, b0 * .62 + e * .38 + [0, 0, -.16], b0 * .26 + e * .74 + [0, 0, -.12], e], [.058, .050, .044, .036], (CORAL, CORAL, LIGHT), n=26, k=11), revolve([(.004, -.05), (.08, -.02), (.075, .02), (.03, .06)], 14, m='aurum').mv(*e), revolve([(.004, -.05), (.07, -.02), (.065, .02), (.02, .05)], 14, m='aurum').mv(*b0)]
    # stair winds up to the landing: 16 risers of 17 cm
    n = 16; A = lambda i: math.radians(-104 - 74 * (1 - i / (n - 1))); RR = lambda i: 4.35 - .55 * i / n
    for i in range(n - 1): a = A(i); o.append(paint(box(1.05, .36, .09, .04, 'glaze'), CORAL, BLUSH).rot('z', math.degrees(a)).mv(math.cos(a) * RR(i), math.sin(a) * RR(i), .17 * (i + 1) - .045))
    I = np.linspace(-1.2, n - 1.2, 14); xy = lambda r: np.c_[[math.cos(A(i)) * (RR(i) + r) for i in I], [math.sin(A(i)) * (RR(i) + r) for i in I]]; zz = np.clip(.17 * (I + 1), -.02, None)
    for e in (-.55, .55): o.append(swell(np.c_[xy(e), zz - .10], [.05, .09, .09, .09, .07], (NIGHT, PLUM), n=44, k=10))
    H = np.c_[xy(.60), zz + .95]; o.append(swell(np.r_[[H[0] + [-.12, .10, -.32]], H], [.02, .040, .040, .036], (CORAL, LIGHT), n=48, k=10)); o += [tube([H[i] - [0, 0, 1.02], H[i]], .014, 6, 'aurum') for i in range(1, 14, 2)]
    # railing: thin gold balusters and hand rail, five great coral leaves
    t = np.radians(np.linspace(-68, 224, 80)); rl = np.c_[np.cos(t) * 3.05, np.sin(t) * 3.05, np.full(80, f + 1.20)]; o += [tube(rl, .026, 8, 'aurum'), tube(rl - [0, 0, .86], .014, 6, 'aurum')] + [tube([rl[i] - [0, 0, 1.0], rl[i]], .011, 6, 'aurum') for i in range(0, 80, 3)]
    lr = np.array([(3.05 * math.cos(math.radians(-68)), 3.05 * math.sin(math.radians(-68)), 0), (1.16, -3.30, 0), (1.10, -3.95, 0), (.66, -4.52, 0), (.02, -4.68, 0), (-.55, -4.56, 0), (-1.05, -4.32, 0)]); lr = spline(lr, 32) + [0, 0, f + 1.20]; o += [tube(lr, .026, 8, 'aurum'), tube(lr - [0, 0, .86], .014, 6, 'aurum')] + [tube([lr[i] - [0, 0, 1.0], lr[i]], .011, 6, 'aurum') for i in range(1, 32, 3)] + [tube([lr[-1] - [0, 0, 1.0], lr[-1] + [0, 0, .06]], .024, 8, 'aurum')]
    for a in (52, 108, 164, 220, 308): o.append(petal([(0, -3.10, f + .16), (0, -3.38, f + .52), (0, -3.30, f + .92), (0, -3.52, f + 1.30)], [.42, .56, .40, .02], 30, t=.045, out_=(CORAL, CORAL, BLUSH), in_=(CREAM, CREAM), rim=.020, nu=18, nv=15).rot('z', a))
    for az in (24, 336): d = np.array([math.sin(math.radians(az)), -math.cos(math.radians(az)), 0]); h = d * 3.62 + [0, 0, f + 2.06]; o += [horn2([d * 2.95 + [0, 0, f + .15], d * 3.05 + [0, 0, f + 1.1], d * 3.12 + [0, 0, f + 2.0], d * 3.38 + [0, 0, f + 2.34], d * 3.60 + [0, 0, f + 2.24], h], [.045, .040, .034, .028, .020, .012], 'aurum', 10), khom(.20, .42, tails=5, L=.34).mv(*(h - [0, 0, .56]))]
    o.append(tungpole(4.6, 2.7, (CORAL, CREAM), 1).mv(-3.9, 1.0, 0)); return join(o)
def porch(w, h, y0=-2.42, y1=-1.55, leaf='laikham', horn=True):
    """ogee doorway that grows out of a round wall; double door of lit paper"""
    dr = ogee(w / 2, h, 33, 1.0); tn = grid(np.stack([np.c_[dr[:, 0] * k, np.full(33, y), dr[:, 1] * k] for y, k in ((y0, 1.10), (y0 + .16, 1.03), (y0 + .4, 1.0), (y1, 1.0))]), 'glaze'); out_ = grid(np.stack([np.c_[dr[:, 0] * k, np.full(33, y), dr[:, 1] * kz] for y, k, kz in ((y0, 1.276, 1.177), (y0 + .16, 1.195, 1.102), (y0 + .4, 1.16, 1.07), (y1, 1.12, 1.05), (y1 + .30, .98, .95), (y1 + .75, .60, .74))]), 'glaze'); out_ = out_ if (normals(out_)[:, 0] * out_.v[:, 0]).sum() > 0 else out_.flip(); inn = tn if (normals(tn)[:, 0] * tn.v[:, 0]).sum() < 0 else tn.flip(); fr = [paint(out_, CORAL, BLUSH), paint(inn, PLUM, CORAL)]; q = grid(np.stack([np.c_[dr[:, 0] * 1.10, np.full(33, y0), dr[:, 1] * 1.10], np.c_[dr[:, 0] * 1.276, np.full(33, y0), dr[:, 1] * 1.177]], 1), 'glaze'); fr.append(paint(orientto(q, (0, -1, 0)), CORAL, BLUSH)); g = orientto(ngon(np.c_[dr[:, 0], np.full(33, y0 + .42), dr[:, 1]], leaf), (0, -1, 0)); fr += [paint(g, dim(AMBER, .5), dim(CORE, .8)) if leaf == 'lumen' else g, box(.035, .03, h * .97, .008, 'aurum', True).mv(0, y0 + .40, 0)] + [sweep(np.c_[dr[:, 0] * k, np.full(33, y), dr[:, 1] * kz], circ(r_, 8), 'aurum', up=(0, 1, 0)) for k, kz, y, r_ in ((1.276, 1.177, y0, .038), (1.10, 1.10, y0, .026), (1.0, 1.0, y0 + .41, .022))]; k = w / 1.2
    for sx in (-1, 1): fr += [tube(catmull([(sx * .06 * k, y0 + .39, .9), (sx * .30 * k, y0 + .39, 1.05), (sx * .33 * k, y0 + .39, .62), (sx * .12 * k, y0 + .39, .42)], 6), .012, 5, 'aurum'), revolve([(.004, -.03), (.035, 0), (.004, .03)], 12, m='aurum').mv(sx * .07, y0 + .36, 1.02)]
    tip = dr[16] * [1, 1.177]; fr.append(Part() if not horn else horn2([(0, y0 + .15, tip[1] - .10), (0, y0 - .02, tip[1] + .06), (0, y0 - .16, tip[1] + .30), (0, y0 - .10, tip[1] + .62)], [.06, .07, .04, .004], 'aurum')); return join(fr)
