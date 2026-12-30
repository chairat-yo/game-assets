"""ground rebuilt from photographs: the grey stone square in front of Tha Phae Gate (squares of washed concrete, 8 m wide, between narrow bands of red brick; hairline cuts, tyre marks)"""
from .assets import asset
from .a_ground import *
from .a_ground import slabs, weeds, per
from .a_nature import grassblades
GR = 'Ground'
@asset('Plaza_Paver', GR, 'ลานปูหิน 8 x 8 เมตร')
def plaza(st):
    W = 3.80; C = np.array(st.pick((1.27, 1.30, 1.37), (1.02, 1.02, .98), (1, 1, 1))); RED = np.array(st.pick((1.02, .98, .98), (.92, .86, .84), (1, 1, 1))); H_ = st.k == 'H'
    A = [(2.6, -5.2, 6.4, 1.45), (-6.0, 1.4, 5.6, 1.40), (6.6, 3.2, 7.6, 1.45), (-1.2, 7.4, 6.2, 1.50)]                    # turning cars: centre, radius of the inner wheel, track
    def tint(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); e = np.clip((3.75 - np.maximum(np.abs(x), np.abs(y))) / 1.1, 0, 1); s = 0 * x; n = lambda f, q: vnoise(np.stack([x * f, y * f, 0 * x + q], 1), 1., 3700 + q, 3)
        for i, (a, b, r, t) in enumerate(A):
            d = np.hypot(x - a, y - b); g_ = np.clip(.35 + 1.3 * vnoise(np.stack([np.arctan2(y - b, x - a) * 2.2, 0 * x, 0 * x + i], 1), 1., 3720 + i, 2), 0, 1)
            for q in (r, r + t): s = s + (1, -.8, 1, -.9)[i] * np.exp(-((d - q) / .115) ** 2) * g_
        t = 1 + .055 * per(x, y, 8, 8, 3701, (1, 2, 3)) + .05 * n(1.1, 2) + st.pick(.23, .09, 0) * s * e; dk = np.clip(1.6 * n(.8, 5) - .35, 0, 1) * st.pick(.16, .42, 0) + .12 * np.exp(-((W - np.maximum(np.abs(x), np.abs(y))) / .10) ** 2)
        return t[:, None] * C * (1 - dk[:, None] * np.array((.9, .92, 1.)))
    z0 = lambda x, y: 0 * np.asarray(x, float)
    if st.lod == 2: return join([field(-W, W, -W, W, 9, z0, 'washedcon', lambda x, y: np.broadcast_to(C, (len(np.ravel(x)), 3)).copy())] + [field(*b, 9, z0, 'firebrick').tint(RED * .86) for b in ((-4, 4, -4, -W), (-4, 4, W, 4), (-4, -W, -W, W), (W, 4, -W, W))])
    d = (.10, .24)[st.lod]; o = [box(8, 8, .05, 0, 'slab', True).tint(st.pick((.40, .37, .34), (.22, .24, .18), (1, 1, 1))).mv(0, 0, -.0535)]      # sand in the joints and cuts, 3.5 mm down
    for a in (-1, 1):
        for b in (-1, 1): o.append(field(*sorted((a * .0035, a * W)), *sorted((b * .0035, b * W)), d, z0, 'washedcon', tint))      # four fields with a saw cut between them
    c = []; L, D = .198, .0975                                                   # two rows of brick along each side, so that two modules make a band of 40 cm
    for r in range(2): u = np.arange(-4 + L / 2 + (r % 2) * L / 2, 4.01 - L / 2 * (r % 2), L + .00203); u = u[np.abs(u) <= 4 - L / 2 + 1e-6]; [c.append(np.c_[u, np.full(len(u), s * (4 - D * (r + .5) - .0015 * (r + 1))), u * 0]) for s in (-1, 1)]
    for r in range(2): u = np.arange(-W + L / 2 + (r % 2) * L / 2, W, L + .00203); u = u[np.abs(u) <= W - L / 2 + .02]; [c.append(np.c_[np.full(len(u), s * (4 - D * (r + .5) - .0015 * (r + 1))), u, u * 0 + 90]) for s in (-1, 1)]
    c = np.concatenate(c); g = np.random.default_rng(3710); c = c[g.random(len(c)) > st.pick(.004, .05, 0)]; n = len(c); h, w = (L - .004) / 2, (D - .004) / 2; k = .0025
    V = [(-h + k, -w + k, 0), (h - k, -w + k, 0), (h - k, w - k, 0), (-h + k, w - k, 0), (-h, -w, -.005), (h, -w, -.005), (h, w, -.005), (-h, w, -.005)]; b = Part(np.array(V[:4] if st.lod else V, float), [[0, 1, 2, 3]] + ([] if st.lod else [[4 + i, 4 + (i + 1) % 4, (i + 1) % 4, i] for i in range(4)]), None, mid('firebrick')); b = boxuv(b)
    fade = 1 + .30 * vnoise(np.c_[c[:, :2] * .9, c[:, 2] * 0], 1., 3711, 3); t = st.tints(n, .20, .05) * fade[:, None] * RED; dusty = np.clip(.45 + 1.2 * vnoise(np.c_[c[:, :2] * .5, c[:, 2] * 0 + 3], 1., 3712, 2), 0, 1)[:, None]; t = t * (1 + dusty * np.array(st.pick((.06, .34, .52), (0, .10, .10), (0, 0, 0))))      # trodden dust takes the red away here and there
    o.append(arr(b, np.stack([rotm('z', q) for q in c[:, 2]]), np.c_[c[:, :2], g.normal(0, st.pick(.0006, .0030, 0), n)], None, t, g.uniform(0, 4, (n, 2))))
    n = st.pick(5, 24, 0)
    if st.lod == 2 or not n: return join(o)
    g = np.random.default_rng(123); q, e, k_ = g.uniform(-3.85, 3.85, n), g.normal(0, .10, n), g.integers(0, 6, n); q = np.where(k_ > 3, q, np.where(np.arange(n) % 3 == 0, np.round(q), q)); a = np.where(k_ == 4, 0, np.where(k_ == 5, 0, np.where(k_ % 2, 3.90, -3.90))) + np.where(k_ < 4, np.clip(e, -.09, .09), 0); C2 = np.where((k_ // 2 % 2 == 0)[:, None], np.c_[q, a], np.c_[a, q])      # weeds stand only in the brick bands and in the two saw cuts
    m = (30, 10)[st.lod]; c = np.repeat(np.arange(n), m); f = np.where(k_[c] > 3, .16, 1.) [:, None]; along = (k_ // 2 % 2 == 0)[c]; j = g.normal(0, .05, (n * m, 2)); j = np.where(np.c_[along, ~along], j, j * f); p = np.c_[C2[c] + j, np.full(n * m, -.01)]
    return join(o + [grassblades(st, g, p, .095 * g.uniform(.4, 1.25, n * m) * g.uniform(.6, 1.2, n)[c], .0065 if st.lod == 0 else .012, .40, .45, 4 if st.lod == 0 else 3, st.pick(.12, .06, 0)).tint(st.pick((1, 1, 1), (.42, .50, .38), 1))])
# ------------------------------------------------------------------ walls of the river Ping
# Nearly all of the bank between the Nawarat and the iron bridge is grey: cast concrete at the water, above it a low step of concrete blocks and field stones, grass to the edge. Dark wet band of 30 to 60 cm over the water, green just above it, pale silt lines of the last floods.
def ringnoise(x, z, fx, fz, seed, oc=3, L=8.):
    """noise that repeats every L metres along x"""
    a = np.asarray(x, float) * 2 * np.pi / L; r = L / (2 * np.pi) * fx; return vnoise(np.c_[np.cos(a) * r, np.sin(a) * r, np.asarray(z, float) * fz], 1., seed, oc)
def tideline(x, z, zw, st, seed=0, marks=(.95, 1.52), rnd_=None):
    """colour factor (n, 3) of masonry that stands in the river: below the water brown, over it a dark wet band, moss on its upper edge, pale silt lines of old floods, black runs from above. x runs along the wall, zw = water level"""
    x, h = np.asarray(x, float), np.asarray(z, float) - zw; nz_ = rnd_ or (lambda a, b, c, d, e=3: ringnoise(a, b, c, d, seed + e)); n1, n2, n3 = nz_(x, h, .7, .5, 1), nz_(x, h, 2.6, 1.5, 2), nz_(x, h, 5.5, .16, 3); H_ = st.k == 'H'
    top = st.pick(.40, .52, 0) + .16 * n1 + .10 * n2; wet = 1 - sstep(top - .045, top + .03, h); c = np.ones((len(x), 3)); c = c * (1 - st.pick(.40, .45, 0) * np.clip(1.5 * n3 - .05, 0, 1) * sstep(.1, .9, h))[:, None]
    for m, w in zip(marks, (.075, .05)): e = h - m - .03 * n1; c = c * (1 + np.exp(-(e / w) ** 2) * st.pick(.34, .22, 0) - .17 * (1 - sstep(-.32, .02, e)) * (e > -.6))[:, None] * (1, 1, 1)
    ms = np.exp(-((h - top - .06) / .17) ** 2) * np.clip(.50 + 1.5 * n2 + .5 * n1, 0, 1); ms = np.maximum(ms, .55 * np.clip(1.8 * n3 + n2 - .35, 0, 1) * (1 - sstep(.5, 1.5, h))); c = c * (1 - wet[:, None] * (1 - np.array(st.pick((.33, .31, .26), (.42, .42, .36), 1)))); gn = np.array(st.pick((.23, .30, .085), (.34, .44, .17), 1)); c = c * (1 - ms[:, None]) + gn * ms[:, None] * (.75 + .5 * np.clip(n2 + .5, 0, 1))[:, None]
    return np.clip(np.where((h < .02)[:, None], c * np.array((.62, .56, .44)), c), .04, 1.6)
def stoneface(x0, x1, z0, z1, y0, m, g, lod, rough, ch):
    """front of one block towards -y with its edges broken back: net of about 11 cm, bulge of the split face; uv from a random place of the sheet"""
    s = (.11, .30)[lod]; X = np.linspace(x0, x1, max(2, round((x1 - x0) / s) + 1)); Z = np.linspace(z0, z1, max(2, round((z1 - z0) / s)) + 1); 
    if lod == 0: X = np.r_[x0, x0 + ch, X[1:-1], x1 - ch, x1]; Z = np.r_[z0, z0 + ch, Z[1:-1], z1 - ch, z1]
    xx, zz = np.meshgrid(X, Z, indexing='ij'); q = g.uniform(0, 50, 3); e = np.minimum(np.minimum(xx - x0, x1 - xx), np.minimum(zz - z0, z1 - zz)); b = vnoise(np.c_[xx.ravel() * 5 + q[0], zz.ravel() * 5 + q[1], 0 * xx.ravel() + q[2]], 1., 881, 3).reshape(xx.shape); y = y0 - rough * (.4 + b) * sstep(0, .07, e) + ch * (1 - sstep(0, ch * 1.01, e)); p = grid(np.stack([xx, y, zz], -1), m, np.stack([xx + q[0], zz + q[1]], -1)); return p if normals(p)[:, 1].sum() < 0 else p.flip()
@asset('River_Bank', GR, 'ตลิ่งแม่น้ำปิง ช่วง 8 เมตร')
def river_bank(st):
    """grass slope, a low step of grey blocks of six kinds, a cast wall with coping and two drains that stands in the river; water level is z -2.2, the river lies towards -y"""
    y = np.array([4.0, 2.6, 1.9, 1.3, .9, .3, -.3, -.9]); zz = np.array([0, .02, -.10, -.42, -.75, -.80, -1.35, -1.42]); f = lambda x, yy: np.interp(-yy, -y, zz) + .05 * per(x, yy, 8, 8, 91, (1, 2, 3)) * (np.asarray(yy) > .9) * np.clip(4 - np.asarray(yy), 0, 1); d = (.16, .4, 1.6)[st.lod]; zw = -2.2; H_ = st.k == 'H'; g = np.random.default_rng(3801)
    def gr(x, yy): e = sstep(1.75, .95, yy) * np.clip(.55 + ringnoise(x, 0 * yy, 1.1, 1, 3811), 0, 1); return (1 + .16 * per(x, yy, 8, 8, 92))[:, None] * np.array(st.pick((.88, .84, .98), (.72, .72, .66), 1)) * (1 - e[:, None] * np.array((.18, .34, .30)))
    o = [field(-4, 4, .9, 4, d, f, 'grass', gr)]; back = np.array(st.pick((.24, .23, .21), (.20, .20, .17), 1)); o.append(box(8, 1.9, 1.5, 0, 'concrete', True).tint(back).mv(0, .36, -2.95)); o.append(box(8, .74, .74, 0, 'concrete', True).tint(back).mv(0, .66, -1.50))
    # upper step: blocks. Kinds: split grey stone, smooth cast block, washed gravel block, dark river stone, block that has sunk, tall block through both courses
    y0, zt, h_ = .26, -.70, .345; blk = []; xs = []; x = -4.
    while x < 3.99: w = g.uniform(.62, 1.05); w = 4 - x if 4 - x - w < .55 else w; xs.append((x, w)); x += w
    tall = {1, 6}; row = [[(a, w, 0, i in tall) for i, (a, w) in enumerate(xs)], []]; free = []; a0 = None
    for i, (a, w) in enumerate(xs + [(4., 0)]):
        if i in tall or i == len(xs): free.append((a0, a)) if a0 is not None else None; a0 = None
        elif a0 is None: a0 = a
    for a, b in free: n = max(1, round((b - a) / .74)); t = np.cumsum(np.r_[0, g.uniform(.7, 1.3, n)]); t = a + (b - a) * t / t[-1]; row[1] += [(p_, q_ - p_, 1, False) for p_, q_ in zip(t[:-1], t[1:])]
    K_ = [('stone', (.62, .62, .60), .040), ('quaycrete', (.98, .97, .93), .004), ('washedcon', (.96, .94, .88), .010), ('stone', (.40, .41, .40), .050), ('stone', (.74, .70, .62), .034), ('quaycrete', (.80, .80, .77), .008)]
    for a, w, c, tl in row[0] + row[1]:
        k = 5 if tl else int(g.choice(5, p=(.30, .24, .15, .16, .15))); m, tt, rg = K_[k]; z1 = zt - h_ * c - (g.uniform(.004, .022) if c == 0 else 0); z0 = zt - h_ * (2 if tl else c + 1) + .006; yy = y0 + g.normal() * st.pick(.007, .020, 0); j = .007
        if H_ and not tl and c == 0 and g.random() < .14: continue
        if st.lod == 2: p = box(w - .012, .30, z1 - z0, 0, m, True).mv(a + w / 2, yy + .15, z0)
        else:
            p = stoneface(a + j, a + w - j, z0, z1 - .004, yy, m, g, st.lod, rg, .016)
            if c == 0: v_ = np.array([[a + j, yy + .014, z1 - .004], [a + w - j, yy + .014, z1 - .004], [a + w - j, .97, z1 - .004], [a + j, .97, z1 - .004]]); q = Part(v_, [[0, 1, 2, 3]], v_[None][..., :2], mid(m)); p = p + q
        blk.append(p.tint(np.array(tt) * g.uniform(.86, 1.12) * st.pick(1, .86, 1)))
    b = join(blk); v = b.v; top_ = sstep(zt - .10, zt - .01, v[:, 2]) * np.clip(.62 + ringnoise(v[:, 0], v[:, 1], 1.6, 1.6, 3812), 0, 1); foot = sstep(zt - 2 * h_ + .26, zt - 2 * h_, v[:, 2]) * np.clip(.55 + ringnoise(v[:, 0], v[:, 2], 1.3, .5, 3813), 0, 1); c = tideline(v[:, 0], v[:, 2], zw, st, 3820, (9., 9.)); c = c * (1 - .52 * top_[:, None] * np.array((1, .96, 1.05))) * (1 - foot[:, None] * np.array((.42, .30, .62))); o.append(b.cp(c=b.c * c))
    # ledge between the two steps: silt, dust and moss, some grass
    nx = (56, 16, 1)[st.lod]; le = face_up(grid(np.stack(np.broadcast_arrays(np.linspace(-4, 4, nx + 1)[:, None], np.linspace(-.60, .30, (6, 3, 2)[st.lod])[None], -1.372), -1), 'quaycrete')); v = le.v; dn = np.clip(.45 + 1.1 * ringnoise(v[:, 0], v[:, 1], 1.4, 2.2, 3814) + .8 * (v[:, 1] + .2), 0, 1); mo = np.clip(1.5 * ringnoise(v[:, 0], v[:, 1], 2.1, 2.1, 3815), 0, 1); o.append(le.cp(c=le.c * (1 - dn[:, None] * np.array((.42, .50, .62))) * (1 - mo[:, None] * np.array((.45, .22, .62)))))
    # lower step: three cast panels with open joints, coping with broken edge
    J = (-4., -1.37, 1.52, 4.); W = []; hole = [(2.32, -1.80, .175), (-2.71, -1.66, .055)]
    for i, (a, b_) in enumerate(zip(J[:-1], J[1:])):
        dy = (0, .012, -.006)[i]; n_ = max(1, round((b_ - a) / (.13, .5, 1.3)[st.lod])); X = np.linspace(a + .010, b_ - .010, n_ + 1); Z = np.r_[np.linspace(-1.50, zw - .06, (11, 6, 4)[st.lod]), -2.95]; P = np.stack(np.broadcast_arrays(X[:, None], 0 * X[:, None], Z[None]), -1).copy(); P[..., 1] = -.60 + dy - (Z[None] < -2.3) * .0 + .006 * ringnoise(P[..., 0].ravel(), P[..., 2].ravel(), .8, 1., 3816).reshape(P.shape[:2]); p = grid(P, 'quaycrete', np.stack([P[..., 0] + 1.7 * i, P[..., 2]], -1)); W.append((p if normals(p)[:, 1].sum() < 0 else p.flip()).tint((1., .93, 1.04)[i]))
        X = np.linspace(a + .006, b_ - .006, max(1, round((b_ - a) / (.10, .5, 9)[st.lod])) + 1); chip = np.clip(ringnoise(X, 0 * X, 6., 1, 3817, 2) - .20, 0, .5) * st.pick(.10, .20, 0) * (st.lod == 0); pr = [(-.585, -1.515), (-.655, -1.500), (-.662, -1.40), (-.645, -1.378), (-.36, -1.364)]; P = np.stack([np.stack([X, np.full(len(X), y_ + dy) + chip * (1 if 0 < k_ < 4 else 0), np.full(len(X), z_) - chip * .6 * (k_ == 3)], -1) for k_, (y_, z_) in enumerate(pr)], 1); p = grid(P, 'quaycrete', np.stack(np.broadcast_arrays(X[:, None] + 2.3, np.r_[0, .07, .17, .20, .48][None] + .9), -1)); W.append((p if normals(p)[:, 1].sum() < 0 else p.flip()).tint((.94, .90, .97)[i]))
    w_ = join(W); v = w_.v; c = tideline(v[:, 0], v[:, 2], zw, st, 3830, (.58, 9.)); cop = (v[:, 2] > -1.52); run = np.clip(1.9 * ringnoise(v[:, 0], v[:, 2], 4.6, .22, 3818) - .15, 0, 1) * (1 - .45 * sstep(-1.5, -2.1, v[:, 2])); c = c * (1 - run[:, None] * st.pick(.52, .55, 0)); c = np.where(cop[:, None], c * (1 - np.clip(.42 + ringnoise(v[:, 0], v[:, 1], 2.2, 2.2, 3819), 0, .75)[:, None] * np.array((.62, .60, .66))), c)
    for (x_, z_, r_), k_, col in zip(hole, (.85, .7), ((.17, .19, .09), (.30, .17, .08))): s_ = np.exp(-((v[:, 0] - x_ - .03 * np.sin(v[:, 2] * 9)) / (r_ * .75 + .05 + .16 * np.clip(z_ - v[:, 2], 0, 1))) ** 2) * (v[:, 2] < z_ + .02) * k_; hl = np.exp(-(np.hypot(v[:, 0] - x_, v[:, 2] - z_) / (r_ + .12)) ** 4) * .45; c = c * (1 - np.maximum(s_, hl)[:, None]) + np.maximum(s_, hl)[:, None] * np.array(col) * st.pick(1, .8, 1)
    o.append(w_.cp(c=w_.c * c))
    if st.lod < 2:
        (xa, za, ra), (xb, zb, rb) = hole; na = (20, 10)[st.lod]; o += [lathe([(ra - .035, -.02), (ra - .035, .15), (ra - .028, .16), (ra, .16), (ra + .006, .12), (ra + .006, -.02)], na, 'quaycrete', cap=False).rot('x', 90).mv(xa, -.59, za).tint(st.pick((.62, .60, .54), (.5, .5, .44), 1)), disc_(ra - .034, na).mv(xa, -.608, za)]      # concrete pipe and a small one of blue-grey plastic, both black inside
        o += [lathe([(rb - .006, -.02), (rb - .006, .20), (rb, .20), (rb, -.02)], (12, 7)[st.lod], 'plastic', cap=False).rot('x', 97).mv(xb, -.59, zb).tint(st.pick((.36, .45, .52), (.26, .28, .27), 1)), disc_(rb - .005, 9).mv(xb, -.608, zb)]
        n = (2950, 780)[st.lod]; x, yy = g.uniform(-3.98, 3.98, n), .95 + 3.03 * g.random(n) ** 1.3; p = np.stack([x, yy, f(x, yy) - .01], 1); o.append(grassblades(st, g, p, st.pick(.16, .30, .2) * g.uniform(.5, 1.3, n), .007 if st.lod == 0 else .015, .4, .45, 4 if st.lod == 0 else 3, .35))
        n = (260, 70)[st.lod]; x = g.uniform(-3.98, 3.98, n); k = ringnoise(x, 0 * x, 1.2, 1, 3821) > -.05; x = x[k]; o.append(grassblades(st, g, np.c_[x, g.uniform(.27, .50, len(x)), np.full(len(x), zt - .02)], g.uniform(.16, .36, len(x)), (.008, .015)[st.lod], .9, .9, (4, 3)[st.lod], .5, None, g.normal(-1.57, .5, len(x))))       # long grass that falls over the edge
        cl = np.array([-3.72, -3.1, -1.95, -1.36, -.5, .35, 1.50, 1.62, 2.75, 3.5]); i = g.integers(0, len(cl), (330, 90)[st.lod]); yb = np.array([.2, .22, .18, -.45, .2, .12, -.40, .2, .21, .16]); x = cl[i] + g.normal(0, .07, len(i)); o.append(grassblades(st, g, np.c_[x, np.minimum(yb[i] + g.normal(0, .035, len(i)), .24), np.full(len(i), -1.385)], g.uniform(.07, .30, len(i)) * np.array([1, .6, 1.2, .8, .6, 1, .9, 1.2, .5, 1])[i] * st.pick(1, 1.4, 1), (.008, .015)[st.lod], .5, .6, (4, 3)[st.lod], .3))      # weeds of the ledge and of the open joints
    return join(o)
def disc_(r, n):
    t = np.arange(n) * 2 * np.pi / n; return Part(np.r_[[[0, 0, 0]], np.c_[r * np.cos(t), 0 * t, r * np.sin(t)]], [[0, 1 + i, 1 + (i + 1) % n, -1] for i in range(n)], None, mid('quaycrete')).tint((.02, .02, .018))
