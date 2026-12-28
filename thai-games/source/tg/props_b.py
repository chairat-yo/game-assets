"""Props 2: board games, contests, martial arts and animal contests."""
from .geo import *
from .props_a import prop, bamboo, lash, between, knot, heap, seed_tam, saba, REG as _A
from . import props_a
REG = {}
def prop(id, th, en, ol=.0026, kind='props', ao=.5):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, kind=kind, ao=ao, fn=f); return f
    return d
line = lambda a, b, w=.0022, c='#3a2018', z=0: box(math.dist(a, b) + w, w, .0012, .0003, c, 'decal', seg=1).rot('z', math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))).move((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z)
# ---- makruk: pieces follow the turned-wood Thai set (khun, met, khon, ma, ruea, bia)
MW, MR = '#f0d9a8', '#a8402c'
def mk(prof, c, sub=2, n=18): m = lathe([(x * .001, z * .001) for x, z in prof], n, c, 'lacquer', (2, .05), 45., sub=sub); m.uv *= .7; return m
def khun(c): return mk([(0, 0), (12.5, .4), (13.6, 2.4), (12.6, 5), (9, 7), (10.4, 9.5), (12.2, 14), (11.4, 19), (8, 23), (5.6, 25), (7.6, 27), (6.6, 30), (3.6, 34), (4.4, 36.5), (2.6, 41), (.8, 47), (0, 49)], c)
def met(c): return khun(c).scale(.80, .80, .66)
def khon(c): return mk([(0, 0), (11.5, .4), (12.4, 2.2), (11.4, 4.6), (8.4, 6.4), (9.6, 9), (10.8, 13), (9.4, 18), (6.4, 21.5), (5.4, 23), (6.6, 25), (4.8, 29), (2, 32.5), (0, 33.6)], c)
def ruea(c): return mk([(0, 0), (12.6, .3), (14, 2), (13.4, 4), (11.6, 5.4), (12.4, 8.5), (14, 11), (13.4, 13), (9, 14.6), (5, 15.6), (4.6, 17.4), (0, 18.4)], c)
def bia(c): return mk([(0, 0), (9.6, .3), (10.8, 2), (10.2, 4.2), (7.4, 6.4), (3.6, 7.8), (0, 8.2)], c, n=20)
def ma(c):
    base = mk([(0, 0), (12, .4), (13, 2.4), (12, 5), (9, 7), (9.6, 9), (0, 9.6)], c); k = .001; o = np.array([(-7, 8), (7, 8), (8.6, 15), (7.6, 23), (4, 30), (-1, 34.5), (-3.4, 38), (-5, 34), (-9, 31), (-14.5, 26), (-15.6, 22.5), (-13, 20.4), (-8, 22), (-5, 21), (-6.4, 16)]) * k
    o = catmull(np.c_[o, np.zeros(len(o))], 3, True)[:, :2]; h = prism(o, .0115, .0028, c, mat='lacquer', uv=.04).rot('x', 90); mane = join([ell(.0026, .0036, .0024, 8, c=mix(c, '#3a1a10', .35), mat='plain').move((7.6 - i * 1.5) * k * (1 if i < 4 else .8), 0, (17 + i * 3.3) * k) for i in range(5)]); eye = join([ell(.0013, .001, .0013, 6, c='#2a1512').move(-.0062, s * .0060, .0285) for s in (1, -1)]); return join([base, h, mane, eye]).rot('z', 90)
def board8(S=.36, a='#e9c78c', b='#e9c78c', fr='#8a4e2a', check=False, h=.028):
    q = S / 8; out = [box(S + .04, S + .04, h, .006, fr, 'wood', uv=.2).move(0, 0, h / 2)]
    if check: out += [box(q - .0006, q - .0006, .003, .0005, a if (i + j) % 2 else b, 'wood', seg=1, uv=.12).uvs(1, 1, i * .3, j * .17).move((i - 3.5) * q, (j - 3.5) * q, h + .0008) for i in range(8) for j in range(8)]
    else: out += [box(S, S, .003, .0005, a, 'wood', seg=1, uv=.3).move(0, 0, h + .0008)] + [line(((i - 4) * q, -S / 2), ((i - 4) * q, S / 2), .0020, z=h + .0026) for i in range(9)] + [line((-S / 2, (i - 4) * q), (S / 2, (i - 4) * q), .0020, z=h + .0026) for i in range(9)]
    return join(out), q, h + .0028
@prop('makruk_set', 'หมากรุกไทย', 'Makruk (Thai chess) set', .0015)
def _():
    B, q, z = board8(); at = lambda m, f, r: m.scale(1.28).move((f - 3.5) * q, (r - 3.5) * q, z); out = [B]; row = [ruea, ma, khon, khun, met, khon, ma, ruea]              # each met (counsellor) stands at its khun's right hand
    for f in range(8): w = row[f](MW); r = row[7 - f](MR); out += [at(w, f, 0), at(r.rot('z', 180), f, 7), at(bia(MW), f, 2 if f != 4 else 3), at(bia(MR), f, 5)]
    return join(out)
for _n, _f, _t, _e in (('khun', khun, 'ขุน', 'King'), ('met', met, 'เม็ด', 'Counsellor'), ('khon', khon, 'โคน', 'Bishop/nobleman'), ('ma', ma, 'ม้า', 'Knight/horse'), ('ruea', ruea, 'เรือ', 'Rook/boat'), ('bia', bia, 'เบี้ย', 'Pawn/shell')): prop('makruk_' + _n, 'ตัวหมากรุก: ' + _t, 'Makruk piece: ' + _e, .0011)(lambda f=_f: f(MW).move(-.018) + f(MR).move(.018))
def cap(c, up=True):
    n = 21; a = np.arange(n * 2) / (n * 2) * 2 * np.pi; w = lambda r, k: np.stack([(r + k * np.cos(n * a)) * np.cos(a), (r + k * np.cos(n * a)) * np.sin(a)], 1); R_ = [(.0002, 0, .0068), (.0085, 0, .0068), (.0105, 0, .0060), (.0118, .0003, .0038), (.0135, .0010, 0), (.0120, .0010, .0004), (.0100, 0, .0050), (.0002, 0, .0056)]
    m = outward(grid(np.stack([np.c_[w(r, k), np.full(n * 2, z)] for r, k, z in R_]), cv=True, c=c, mat='gloss')); return (m + torus(.0062, .0008, 20, 5, '#fff6e0').move(0, 0, .0068)) if up else m.rot('x', 180).move(0, 0, .0068)
@prop('makhos_set', 'หมากฮอส', 'Makhos (Thai checkers) with bottle caps', .0014)
def _():
    B, q, z = board8(.34, '#f6e6c0', '#3f7f5f', '#7a4a28', True); out = [B]
    for r in (0, 1, 6, 7):
        for f in range(8):
            if (f + r) % 2 == 0: out.append(cap('#e0352f' if r < 4 else '#2f6fd0').scale(1.12).move((f - 3.5) * q, (r - 3.5) * q, z))
    return join(out)
@prop('mak_khum', 'หมากขุม / หมากหลุม', 'Southern Thai mancala board', .0022)
def _():
    from . import sdf
    L, W = .40, .092; pits = [((i - 3) * .083, s * .0405, .0335) for i in range(7) for s in (1, -1)] + [(s * .338, 0, .040) for s in (1, -1)]
    def f(p):
        t = np.clip(np.abs(p[:, 0]) / L, 0, 1.2); w = W * np.sqrt(np.maximum(1 - t ** 3.2, 1e-4)); rise = .030 * t ** 4; bz = .010 + .034 * (np.abs(p[:, 1]) / np.maximum(w, .02)) ** 2.4 + rise * .8; top = .062 + rise
        d = np.maximum(np.maximum((np.abs(p[:, 1]) - w) * .8, (np.abs(p[:, 0]) - L) * .8), np.maximum(p[:, 2] - top, (bz - p[:, 2]) * .6))
        for x, y, r in pits: d = sdf.smax(d, r - np.linalg.norm((p - [x, y, .066 + .018 * (abs(x) / L) ** 4]) * [1, 1, 1.15], axis=1), .004)
        return d
    m = sdf.mesh(f, (-L, -W, 0), (L, W, .10), .0062, '#c5803f', 'lacquer', 4, None); m.uv = np.stack([m.fp()[..., 0] / .35, m.fp()[..., 1] / .35 + m.fp()[..., 2] / .35], -1)
    inpit = lambda P: np.max([smooth(.0025, -.001, np.linalg.norm((P - [x, y, .066 + .018 * (abs(x) / L) ** 4]) * [1, 1, 1.15], axis=1) - r) for x, y, r in pits], 0); m = m.crease(38.).paint(lambda P: inpit(P) * .75, '#f0c588'); q = np.random.default_rng(5); out = [m] + [box(.05, .10, .012, .004, '#8a4e2a', 'wood').move(s * .22, 0, .006) for s in (1, -1)]
    for k, (x, y, r) in enumerate(pits[:14]):
        for j in range(5 if k % 3 else 6): a = j * 1.3 + k; out.append(ell(.0092, .0088, .0078, 10, c=mix('#7d8f86', '#c9d3c4', q.random()), mat='gloss').move(x + .0125 * math.cos(a) * (j > 0), y + .0125 * math.sin(a) * (j > 0), .0415 + .006 * (j == 0) + (.012 if j == 5 else 0)))
    return join(out)
def token(kind):
    if kind == 'tiger': b = ell(.0145, .012, .0125, 14, c='#ffa531').move(0, 0, .016); ex = [ell(.0045, .003, .0045, 8, c='#ffa531').move(s * .010, 0, .0275) for s in (1, -1)] + [tube([(s * .004, -.0118, .019 + k * .004), (s * .0125, -.0055, .021 + k * .004)], .0010, 5, '#3a1a12') for s in (1, -1) for k in range(2)] + [ell(.006, .004, .0042, 10, c='#fff3dc').move(0, -.0105, .012), ell(.0018, .0012, .0014, 6, c='#3a1a12').move(0, -.0148, .0135)]
    else: b = ell(.0125, .0115, .0112, 14, c='#ffb3bf').move(0, 0, .0145); ex = [ell(.0036, .0022, .0044, 8, c='#ff8fa3').move(s * .0085, -.001, .0240) for s in (1, -1)] + [cyl(.0044, .004, 12, c='#ff8fa3').rot('x', 90).move(0, -.0095, .013)] + [ell(.0011, .001, .0015, 6, c='#5a1a2a').move(s * .0016, -.0140, .013) for s in (1, -1)]
    return join([b] + ex + [ell(.0015, .001, .0018, 6, c='#2a1512').move(s * .0052, -.0100 if kind != 'tiger' else -.0112, .0185) for s in (1, -1)] + [cyl(.0125, .0045, 18, c='#7a4a28', mat='wood')])
@prop('tiger_pig_board', 'เสือกินหมู / เสือตกถัง', 'Tiger-and-pigs board game', .0014)
def _():
    S = .26; q = S / 4; out = [box(S + .06, S + .06, .022, .007, '#d99a55', 'wood', uv=.22).move(0, 0, .011)]; z = .0226; P = lambda i, j: ((i - 2) * q, (j - 2) * q)
    for i in range(5): out += [line(P(i, 0), P(i, 4), .003, z=z), line(P(0, i), P(4, i), .003, z=z)]
    for a, b in (((0, 0), (4, 4)), ((4, 0), (0, 4)), ((2, 0), (0, 2)), ((0, 2), (2, 4)), ((2, 4), (4, 2)), ((4, 2), (2, 0))): out.append(line(P(*a), P(*b), .003, z=z))
    out += [cyl(.0062, .0014, 12, c='#3a2018').move(*P(i, j), z - .0004) for i in range(5) for j in range(5)]; out += [token('tiger').scale(1.25).move(*P(i, j), z) for i, j in ((1, 4), (3, 4))] + [token('pig').scale(1.2).rot('z', 0).move(*P(i, j), z) for i, j in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (2, 1), (4, 1), (1, 2), (3, 2))]; return join(out)
@prop('spiral_board', 'จูงนางเข้าห้อง', 'Lead-the-lady spiral race board', .0016)
def _():
    out = [prism(catmull(np.c_[circle(.165, 14)[:, :2] * (1 + .03 * np.sin(np.arange(14) * 2.1))[:, None], np.zeros(14)], 4, True)[:, :2], .024, .006, '#6f7a8c', mat='stone', uv=.2).move(0, 0, .012)]; t = np.linspace(0, 1, 90); a = t * 2 * np.pi * 2.6; r = .148 * (1 - t * .80); z = .0252
    out.append(tube(np.stack([r * np.cos(a), r * np.sin(a), np.full(90, z)], 1), .0021, 5, '#fff8ea', 'decal'));
    for k in range(17): s = k / 17 * .93; aa = s * 2 * np.pi * 2.6; r0, r1 = .148 * (1 - s * .80), .148 * (1 - min(1, s + 1 / 2.6) * .80); out.append(line((r0 * math.cos(aa), r0 * math.sin(aa)), (r1 * math.cos(aa), r1 * math.sin(aa)), .0026, '#fff8ea', z))
    out.append(cyl(.026, .003, 24, c='#ffd257').move(0, 0, .0240)); out += [token_doll(c).move(x, y, .0246) for c, x, y in (('#e8483e', .105, -.055), ('#3a86c8', -.118, .02), ('#4fae5a', .03, .108))]; return join(out)
def token_doll(c): return lathe([(0, 0), (.0095, .0003), (.0105, .002), (.0085, .010), (.0050, .0165), (.0062, .019), (.0066, .0225), (.0048, .0265), (0, .0285)], 16, c, 'lacquer', cols=[c] * 5 + ['#f3c79b'] * 4, crisp=True)
@prop('tangte_chalk', 'ช่องตั้งเต', 'Hopscotch chalk grid (ground decal)', 0, ao=0)
def _():
    q = .27; w = .020; out = []; C = '#fffaf0'; rng = np.random.default_rng(3)
    def ln(a, b): 
        P = np.array([np.array(a) * (1 - t) + np.array(b) * t for t in np.linspace(0, 1, 9)]); P += rng.normal(size=P.shape) * .0025; out.append(ribbon(np.c_[P, np.full(9, .004)], [w * .7, w, w * .85, w * 1.05, w * .8], up=(0, 0, 1), th=.003, c=C, k=3, mat='decal'))
    for a, b in ([(-q/2, 0), (q/2, 0)], [(-q/2, q), (q/2, q)], [(-q/2, 2*q), (q/2, 2*q)], [(-q, 3*q), (q, 3*q)], [(-q, 2*q), (-q/2, 2*q)], [(q/2, 2*q), (q, 2*q)], [(-q/2, 4*q), (q/2, 4*q)], [(-q, 5*q), (q, 5*q)], [(-q, 4*q), (-q/2, 4*q)], [(q/2, 4*q), (q, 4*q)], [(-q, 6*q), (q, 6*q)], [(-q/2, 0), (-q/2, 2*q)], [(q/2, 0), (q/2, 2*q)], [(-q, 2*q), (-q, 3*q)], [(q, 2*q), (q, 3*q)], [(0, 2*q), (0, 3*q)], [(-q/2, 3*q), (-q/2, 4*q)], [(q/2, 3*q), (q/2, 4*q)], [(-q, 4*q), (-q, 6*q)], [(q, 4*q), (q, 6*q)], [(0, 4*q), (0, 5*q)]): ln(a, b)
    a = np.linspace(0, np.pi, 17); out.append(ribbon(np.stack([q * np.cos(a), 6 * q + q * .9 * np.sin(a), np.full(17, .004)], 1), w, up=(0, 0, 1), th=.003, c=C, k=3, mat='decal')); return join(out).move(0, -3 * q, 0)
# ---- contests
def gpot(R_=.10, c='#c8643a', lid=False): return lathe([(0, .004), (R_ * .42, 0), (R_ * .72, R_ * .16), (R_ * .97, R_ * .52), (R_ * 1.0, R_ * .80), (R_ * .84, R_ * 1.16), (R_ * .62, R_ * 1.30), (R_ * .60, R_ * 1.38), (R_ * .76, R_ * 1.52), (R_ * .78, R_ * 1.57), (R_ * .70, R_ * 1.57), (R_ * .53, R_ * 1.38), (R_ * .55, R_ * 1.26), (R_ * .78, R_ * 1.06), (R_ * .88, R_ * .74), (R_ * .6, R_ * .2), (0, R_ * .1)], 34, c, 'clay', (3, .22), 50., sub=2, cols=[c] * 9 + [mix(c, '#ffffff', .12)] * 2 + [mix(c, '#2a1010', .45)] * 6)
@prop('smash_pot', 'ปิดตาตีหม้อ', 'Clay pot, stick and blindfold', .0030)
def _():
    p = gpot(.115); band = tube(circle(.1165, 40, .080), .0040, 6, '#fff2dc', closed=True, flat=.5); dots = join([ell(.0062, .004, .0062, 8, c='#fff2dc').aim((0, 0, 1)).move(0, -.1145, .1).rot('z', k * 30) for k in range(12)]); st = join([between(tube([(0, 0, 0), (0, 0, .52)], [.012, .013, .015], 10, '#b9773c', 'wood', sub=8), (.17, -.12, .015), (.30, .36, .015))] + [torus(.0155, .0038, 14, 6, '#e8483e').aim((.13, .48, 0)).move(.17 + .13 * t, -.12 + .48 * t, .015) for t in (.05, .075, .1)]); return join([p, band, dots, st, props_a.REG['blindfold']['fn']().scale(1.05).move(-.18, -.10, 0)])
@prop('broken_pot', 'หม้อแตก', 'Broken clay pot', .0028)
def _():
    from .sdf import split, sub as sb
    p = gpot(.115); q = np.random.default_rng(3); z = lambda P: P[:, 2] - .085 - .030 * np.sin(np.arctan2(P[:, 1], P[:, 0]) * 5) - .018 * np.sin(np.arctan2(P[:, 1], P[:, 0]) * 11 + 1); base = split(p, z, keep='in'); out = [base.rot('x', 8)]
    for k in range(7): a = k * .9 + .3; r = .17 + .05 * (k % 3); o = np.array([(math.cos(t) * q.uniform(.022, .045), math.sin(t) * q.uniform(.018, .036)) for t in np.sort(q.random(5)) * 6.28 * .9 + np.arange(5) * .12]); out.append(prism(catmull(np.c_[o, np.zeros(5)], 1, True)[:, :2], .010, .002, '#c8643a', mat='clay', uv=.2).bend(2, .010, 0).rot('x', q.uniform(-14, 14)).rot('z', q.uniform(0, 360)).move(r * math.cos(a), r * math.sin(a), .010))
    return join(out + [ell(.011, .007, .004, 10, c=c, mat='gloss').move(x, y, .004) for c, x, y in (('#ffd257', .13, -.09), ('#e8483e', .10, -.15), ('#4fae5a', .16, -.04), ('#ffd257', -.12, -.14), ('#3a86c8', -.05, -.18))])
@prop('mongkol', 'มงคลและประเจียด', 'Muay Thai headband and armband', .0022)
def _():
    P = catmull([(.0, .150, .024), (.055, .095, .020), (.085, .02, .016), (.055, -.055, .014), (0, -.080, .014), (-.055, -.055, .014), (-.085, .02, .016), (-.055, .095, .020), (0, .150, .024)], 7); m = join([rope(P, .013, '#e8483e', '#ffd257', pitch=7, strands=3, mat='cloth'), torus(.012, .005, 14, 8, '#ffd257').aim((0, 1, 0)).move(0, .150, .026)]); t = join([ribbon([(0, .155, .024), (s * .012, .20, .022), (s * .024, .25, .006)], [.014, .020, .026], th=.004, c='#e8483e', mat='cloth', sub=4) for s in (1, -1)]); arm = join([rope(circle(.036, 22, .010) + [.16, -.02, 0], .0085, '#3a6fd0', '#fff4dc', closed=True, strands=2), ribbon([(.16, .018, .012), (.185, .045, .014), (.20, .08, .004)], [.012, .02, .024], th=.004, c='#3a6fd0', mat='cloth', sub=4)]); return join([m, t, arm])
def glove(c='#e0352f', s=1):
    from . import sdf
    f = sdf.union([(sdf.ellip((0, -.010, .098), (.047, .054, .050)), .02), (sdf.cone((0, .008, .030), (0, .0, .075), .036, .038), .03), (sdf.cone((s * .040, -.022, .070), (s * .034, -.046, .104), .0185, .0175), .010)]); g = lambda p: sdf.smax(f(p), .008 - p[:, 2], .004); m = sdf.mesh(g, (-.08, -.09, 0), (.08, .06, .16), .0072, c, 'gloss', 4); m = sdf.split(m, lambda p: p[:, 2] - .034, c='#fff4e4', mat='plain'); m = sdf.split(m, lambda p: p[:, 2] - .016, c=mix(c, '#3a0a1a', .35), mat='plain'); return m
@prop('boxing_gloves', 'นวมมวยไทย', 'Boxing gloves, red and blue', .0026)
def _(): return join([glove('#e0352f', 1).move(-.115, -.02, 0), glove('#e0352f', -1).rot('x', -75).rot('z', 160).move(-.135, .115, .05), glove('#2f6fd0', -1).move(.115, -.02, 0), glove('#2f6fd0', 1).rot('x', -78).rot('z', 200).move(.150, .120, .05)])
def krabi(L=.62):
    P = catmull([(0, 0, 0), (0, .008, .15), (0, .004, .32), (0, -.030, .50)], 8); pr = np.array([(0, 1), (.28, .2), (.22, -1), (-.22, -1), (-.28, .2)]); b = tube(P, [.0125, .013, .0135, .003], 5, '#e4e8f2', 'metal', prof=pr[:, ::-1], up=(0, 1, 0), caps='flat', a=25.).move(0, 0, .135); h = lathe([(0, -.012), (.011, -.008), (.0125, 0), (.0095, .012), (.0105, .035), (.0095, .06), (.0105, .085), (.0095, .11), (.015, .122), (.017, .130), (.008, .138)], 18, '#c8402f', 'lacquer', cols=['#ffc83d', '#ffc83d', '#ffc83d', '#c8402f', '#a82f24', '#c8402f', '#a82f24', '#ffc83d', '#ffc83d', '#ffc83d', '#ffc83d'], crisp=True); g = tube([(0, -.012, .126), (0, -.045, .110), (0, -.050, .06), (0, -.035, .010), (0, -.008, -.002)], .0040, 8, '#ffc83d', 'gloss', sub=7); return join([b, h, g, tube([(0, -.010, -.010), (.01, -.03, -.05), (.0, -.035, -.09)], [.003, .009, .005], 7, '#e8483e', 'cloth', sub=5)])
@prop('krabi_sword', 'กระบี่', 'Krabi curved sword', .0024)
def _(): return krabi().rot('x', 90).rot('z', 70).ground()
def staff(L=1.05): return join([tube([(0, 0, 0), (0, 0, L)], .0145, 12, '#8a4e2a', 'lacquer', sub=14)] + [tube([(0, 0, a), (0, 0, b)], .0162, 12, c, 'cloth', caps='flat') for a, b, c in ((.012, .10, '#ffc83d'), (.10, .135, '#e8483e'), (L - .10, L - .012, '#ffc83d'), (L - .135, L - .10, '#e8483e'))])
def shield_round():
    m = lathe([(0, .040), (.07, .036), (.130, .020), (.158, .004), (.164, .002), (.166, .008), (.160, .014), (.130, .032), (.07, .050), (0, .054)], 40, '#c8302a', 'lacquer', (4, .2), 45., cols=['#7a4a28'] * 4 + ['#ffc83d'] * 2 + ['#c8302a'] * 4, crisp=True); st = join([ell(.0105, .0105, .006, 10, c='#ffc83d', mat='gloss').move(.112, 0, .042).rot('z', k * 30) for k in range(12)]); rays = join([prism(catmull([(-.013, .030, 0), (0, .092, 0), (.013, .030, 0), (0, .022, 0)], 3, True)[:, :2], .005, .0015, '#ffc83d').move(0, 0, .050).map(lambda v: np.c_[v[:, 0], v[:, 1], v[:, 2] - .55 * (v[:, 1] ** 2)]).rot('z', k * 45) for k in range(8)]); return join([m, st, rays, ell(.024, .024, .014, 18, c='#ffe07a', mat='gloss').move(0, 0, .054)])
def shield_long():
    a = np.linspace(-1, 1, 15); Z = np.linspace(0, 1, 12); X = np.stack([np.stack([a * .075, .024 * a ** 2 , np.full(15, z * .56)], 1) for z in Z]); P = np.concatenate([X, X[:, ::-1] + [0, .011, 0]], 1); m = outward(grid(P, cv=True, mat='kanok', c='#ffffff', U=Z * 2.9, V=np.concatenate([np.linspace(0, 1, 15), np.linspace(1, 0, 15), [0]]), a=35)); rims = join([tube([(s * .077, .028, 0), (s * .077, .028, .56)], .0062, 8, '#ffc83d', 'gloss') for s in (1, -1)] + [tube([(x * .077, .005 + .024 * x * x, z) for x in np.linspace(-1, 1, 11)], .0062, 8, '#ffc83d', 'gloss') for z in (0, .56)]); return m + rims
@prop('krabi_rack', 'กระบี่กระบอง', 'Krabi-krabong weapon rack', .0036)
def _():
    w = '#a8302a'; out = [box(.74, .045, .035, .008, w, 'lacquer').move(0, 0, z) for z in (.16, .50)] + [box(.045, .05, .60, .010, w, 'lacquer').move(s * .35, 0, .30) for s in (1, -1)] + [box(.055, .30, .035, .010, w, 'lacquer').move(s * .35, 0, .018) for s in (1, -1)] + [lathe([(0, 0), (.026, .004), (.030, .018), (.018, .036), (.006, .058), (0, .064)], 16, '#ffc83d', 'gloss', sub=3).move(s * .35, 0, .60) for s in (1, -1)]
    for k, x in enumerate((-.265, -.195)): out.append(krabi().rot('z', 180).rot('x', 7).move(x, -.055, .085))
    out += [staff(.98).rot('x', 7).move(x, -.070, .0) for x in (.215, .272)]; out += [shield_long().rot('x', 5).move(-.085, -.080, .035), shield_round().rot('x', 90 - 6).scale(.80).move(.095, -.050, .33)]; return join(out)
@prop('shields', 'โล่และดั้ง', 'Round shield and tall shield', .0030)
def _(): return shield_round().rot('x', 78).rot('z', 15).ground().move(.13, 0, 0) + shield_long().rot('x', -8).rot('z', -12).move(-.13, .02, 0)
@prop('mai_sok', 'ไม้ศอก', 'Mai sok forearm guards', .0024)
def _():
    def one(): return join([box(.050, .24, .020, .007, '#b5713a', 'wood', uv=.25).move(0, 0, .010), tube([(0, -.088, .018), (0, -.088, .058)], .0095, 10, '#8a4e2a', 'lacquer'), tube([(-.02, -.088, .060), (.02, -.088, .060)], .0095, 10, '#8a4e2a', 'lacquer')] + [ribbon([(-.027, y, .006), (-.024, y, .032), (0, y, .046), (.024, y, .032), (.027, y, .006)], .026, side=(0, 1, 0), th=.005, c='#e8483e', mat='cloth', sub=5) for y in (.02, .085)])
    return one().rot('z', 14).move(-.055) + one().rot('z', -18).move(.055, .015)
@prop('paddle', 'พาย', 'Long-boat paddle', .0024)
def paddle(): return join([tube([(0, -.30, .012), (0, .14, .012)], .0105, 10, '#c98545', 'wood', sub=10), prism(catmull([(-.012, .10, 0), (-.034, .18, 0), (-.040, .28, 0), (-.022, .345, 0), (0, .362, 0), (.022, .345, 0), (.040, .28, 0), (.034, .18, 0), (.012, .10, 0)], 4, True)[:, :2], .012, .004, '#e0a35a', mat='wood', uv=.25).move(0, 0, .012), tube([(-.028, -.302, .012), (.028, -.302, .012)], .0105, 10, '#8a4e2a', 'wood'), tube([(0, .125, .012), (0, .148, .012)], .0125, 10, '#e8483e', caps='flat')])
def longboat(L=4.4, W=.150, n=60, seats=10, c='#b8382c'):
    """Slender dugout with high painted ends; seats along the hull."""
    t = np.linspace(-1, 1, n); at = np.abs(t); w = W * np.sqrt(np.maximum(1 - at ** 2.6, 0)) + .012; keel = .0 + .34 * np.maximum(at - .55, 0) ** 1.9 / .45 ** 1.9 * (1 + .25 * (t < 0)); gun = .135 + .34 * np.maximum(at - .50, 0) ** 1.7 / .5 ** 1.7 * (1 + .30 * (t < 0)); a = np.linspace(-1, 1, 13); out = []
    def shell(k, dz): return np.stack([np.stack([np.sign(a) * np.abs(np.sin(a * np.pi / 2)) ** .75 * w[i] * k, np.full(13, t[i] * L / 2), keel[i] + dz + (gun[i] - keel[i] - dz) * (1 - np.cos(a * np.pi / 2) ** .9)], 1) for i in range(n)])
    O, I = shell(1, 0), shell(.88, .018); I[:, 1:-1, 2] = np.maximum(I[:, 1:-1, 2], np.minimum(.082, gun[:, None] - .02)); P = np.concatenate([O, I[:, ::-1]], 1); Pc = np.concatenate([P[:1] * 0 + P[:1].mean(1, keepdims=True), P, P[-1:] * 0 + P[-1:].mean(1, keepdims=True)]); cc = np.ones((n + 2, 26, 3)) * col(c); cc[:, 13:] = col('#e0a865'); cc[:, [0, 12]] = col('#ffc83d'); m = outward(grid(Pc, cv=True, mat='lacquer', c=c, U=np.linspace(0, 6, n + 2), V=np.linspace(0, 1, 27), cols=cc, a=50)); out.append(m)
    for s in (1, -1): out += [tube(np.stack([s * w * 1.01, t * L / 2, gun + .004], 1), .0105, 8, '#ffc83d', 'gloss'), tube(np.stack([s * w * 1.0, t * L / 2, keel + (gun - keel) * .66], 1)[4:-4], .0052, 6, '#fff4dc')]
    for k in range(seats): y = (k - (seats - 1) / 2) * L * .70 / seats; i = np.argmin(np.abs(t * L / 2 - y)); out.append(box(w[i] * 1.86, .062, .016, .005, '#d99a55', 'wood').move(0, y, .105))
    return join(out), (t * L / 2, keel, gun, w)
@prop('long_boat', 'แข่งเรือยาว', 'Racing long boat with garlanded prow', .0046, ao=.35)
def _():
    m, (y, k, g, w) = longboat(); p = np.array([0, y[0] - .005, g[0]]); out = [m, tube([p + [0, .04, -.05], p, p + [0, -.05, .10], p + [0, -.04, .20]], [.022, .024, .018, .004], 10, '#ffc83d', 'gloss', sub=5)]
    for r_, zz, c in ((.052, .02, '#ff8a3a'), (.047, .045, '#fff6e0'), (.043, .068, '#ff6f9a')): out.append(join([ell(.0135, .0135, .0135, 8, c=c).move(r_ * math.cos(a), r_ * math.sin(a), 0) for a in np.arange(16) * 2 * np.pi / 16]).rot('x', 26).move(0, y[0] - .010, g[0] - .02 + zz))
    for s, c in ((-1, '#e8483e'), (0, '#ffd257'), (1, '#3a86c8')): out.append(ribbon([p + [s * .02, -.02, .06], p + [s * .05, -.05, -.02], p + [s * .065, -.03, -.13], p + [s * .085, -.06, -.23]], [.02, .034, .036, .04], up=(0, -1, 0), th=.004, c=c, mat='cloth', sub=5))
    out.append(ribbon([(0, y[-1] - .01, g[-1] - .02), (0, y[-1] + .06, g[-1] + .08), (0, y[-1] + .04, g[-1] + .16)], [.05, .04, .004], side=(1, 0, 0), th=.012, c='#ffc83d', mat='gloss', sub=5)); return join(out)
@prop('greasy_pole', 'ปีนเสาน้ำมัน', 'Greasy pole with prizes', .0060, ao=.3)
def _():
    h = 3.4; out = [tube([(0, 0, 0), (0, 0, h)], [.062, .056, .050], 18, '#d9a45a', 'lacquer', sub=26, caps='flat', uv=(.9, 1)), blob(.24, 3, '#b98658', 'dirt', 2, .10).scale(1, 1, .32)]; out.append(torus(.27, .018, 30, 10, '#e8483e').move(0, 0, h - .10)); out += [tube([(0, 0, h - .06), (.27 * math.cos(a), .27 * math.sin(a), h - .10)], .010, 8, '#ffc83d') for a in np.arange(4) * np.pi / 2]
    for k in range(8):
        a = k * np.pi / 4 + .2; p = np.array([.27 * math.cos(a), .27 * math.sin(a), h - .115]); out.append(tube([p, p - [0, 0, .09]], .004, 5, '#fff4dc')); q = p - [0, 0, .15]
        out.append([lambda: box(.09, .06, .10, .012, '#3a86c8').move(*q) + box(.094, .016, .102, .004, '#ffd257').move(*q), lambda: ell(.05, .05, .062, 14, c='#ff7a9a', mat='gloss').move(*q), lambda: join([ell(.018, .018, .05, 10, c='#ffd93d').rot('y', s * 24).move(s * .022, 0, 0) for s in (-1, 0, 1)]).move(*q), lambda: lathe([(0, 0), (.028, 0), (.03, .05), (.012, .08), (.012, .11), (0, .11)], 14, '#e8483e', 'gloss').move(*(q - [0, 0, .05]))][k % 4]())
    for k in range(6): a = k * np.pi / 3; out.append(ribbon([(0, 0, h + .06), (.10 * math.cos(a), .10 * math.sin(a), h + .14), (.22 * math.cos(a), .22 * math.sin(a), h + .10)], [.05, .05, .003], th=.004, up=(0, 0, 1), c=['#e8483e', '#ffd257', '#3aa65a'][k % 3], mat='cloth', sub=4))
    out += [torus(.066, .008, 24, 8, '#e8483e').move(0, 0, z) for z in (.7, .73, .76)] + [tube([(0, 0, h), (0, 0, h + .10)], .012, 8, '#ffc83d')]; return join(out)
@prop('sea_boxing', 'มวยทะเล', 'Sea-boxing pole on trestles', .0060)
def _():
    out = [tube([(-1.05, 0, .80), (1.05, 0, .80)], .066, 20, '#c98545', 'wood', sub=14, caps='flat', uv=(.7, 1))]
    for s in (1, -1): out += [between(bamboo(1.02, .030, seg=.24, seed=3 + s), (s * .92, d * .34, 0), (s * .92, -d * .10, .98)) for d in (1, -1)]; out += [lash(.050, .08, turns=5).aim((1, 0, 0)).move(s * .92, 0, .86), between(bamboo(.50, .020, seg=.2), (s * .92, -.25, .28), (s * .92, .25, .28)), torus(.068, .012, 20, 8, '#e8483e').aim((1, 0, 0)).move(s * .80, 0, .80), torus(.068, .012, 20, 8, '#fff4dc').aim((1, 0, 0)).move(s * .775, 0, .80)]
    return join(out)
@prop('clap_poles', 'ลาวกระทบไม้', 'Bamboo clapping poles', .0036)
def _(): return join([between(bamboo(1.7, .024, seg=.26, seed=k), (s * (.10 + .02 * k), -.85, .075), (s * (.10 + .02 * k), .85, .075)) for k, s in enumerate((1, -1))] + [between(bamboo(.70, .030, seg=.2, seed=9), (-.35, y, .026), (.35, y, .026)) for y in (-.72, .72)])
# ---- animal contests
@prop('kwang_beetle', 'ชนกว่าง', 'Two rhinoceros beetles locking horns on a sugar-cane log', .0020)
def beetle_log():
    log = join([bamboo(.40, .030, '#9a6f8f', 16, .10, 3, .98, '#c9b58a', False).rot('y', 90).move(-.20, 0, .034)] + [cyl(.028, .002, 16, c='#f3e6b8').rot('y', 90).move(.199, 0, .034)]); return join([log, beetle().scale(1.02).move(.074, 0, .0645), beetle('#6f3420').scale(1.02).rot('z', 180).move(-.074, .003, .0645), tube([(.11, -.055, .006), (.30, -.085, .006)], [.0035, .0055, .004], 7, '#c98545', 'wood', sub=4), rope([(.095, .012, .072), (.125, .035, .055), (.15, .045, .03), (.17, .05, .004), (.10, .10, .003)], .0018, '#e8483e', sub=5)])
def beetle(c='#8a4426'):
    g = '#5a2c1c'; out = [ell(.040, .025, .0200, 22, c=c, mat='gloss').move(.030, 0, .019), ell(.022, .0225, .0175, 18, c=mix(c, '#000000', .2), mat='gloss').move(-.014, 0, .0185), ell(.0125, .012, .0105, 14, c=mix(c, '#000000', .3), mat='gloss').move(-.036, 0, .0145), tube([(-.006, 0, .0385), (.070, 0, .021)], .0012, 5, '#1d0f0c', sub=6)]
    out[-1] = tube([(-.002 + t * .070, 0, .019 + .0203 * math.sqrt(max(0, 1 - ((-.002 + t * .070 - .030) / .040) ** 2))) for t in np.linspace(0, 1, 9)], .0011, 5, '#1d0f0c')
    out += [tube([(-.018, 0, .032), (-.034, 0, .046), (-.054, 0, .048), (-.070, 0, .041)], [.007, .0062, .0048, .002], 10, c, 'gloss', sub=6)] + [tube([(-.066, 0, .0425), (-.076, s * .007, .040)], [.0028, .0010], 7, c, 'gloss') for s in (1, -1)] + [tube([(-.044, 0, .015), (-.062, 0, .018), (-.078, 0, .030)], [.0060, .0050, .0018], 10, c, 'gloss', sub=6)] + [tube([(-.075, 0, .027), (-.084, s * .007, .034)], [.0024, .0009], 7, c, 'gloss') for s in (1, -1)]
    for s in (1, -1):
        out.append(ell(.0026, .0022, .0026, 8, c='#120808', mat='gloss').move(-.040, s * .0100, .0175))
        for x, dx in ((-.018, -.020), (.010, .006), (.034, .028)): out.append(tube([(x, s * .016, .012), (x + dx * .5, s * .034, .020), (x + dx, s * .046, .003), (x + dx * 1.3, s * .053, -.010)], [.0026, .0026, .0017, .0011], 6, g, 'gloss', sub=4))
    return join(out)
def betta(c='#3a4fd0', c2='#e8483e'):
    """Siamese fighting fish in full flare, swimming towards -x."""
    b = ell(.0215, .0078, .0098, 22, c=c, mat='gloss').map(lambda v: v * np.c_[np.ones(len(v)), 1 - .35 * np.clip(v[:, 0] / .02, 0, 1), 1 - .45 * np.clip(v[:, 0] / .02, 0, 1)]); out = [b]; c3 = mix(c2, '#fff4dc', .45); dk = mix(c2, c, .55)
    def fin(o, a0, a1, r0, r1, n=15, wv=.0030, sc=.10, ph=0.):          # a veil: rays fan out from o in the xz plane, rippling in y with a scalloped hem
        a = np.radians(np.linspace(a0, a1, n)); u = np.linspace(0, 1, n); R1 = (r1 * (1 - .28 * np.abs(2 * u - 1) ** 2) if np.ndim(r1) == 0 else np.interp(u, np.linspace(0, 1, len(r1)), r1)) * (1 + sc * np.cos(np.arange(n) * np.pi)); K = np.linspace(0, 1, 6)
        P = np.stack([np.stack([o[0] + (r0 + (R1 - r0) * k) * np.cos(a), wv * k * np.sin(np.arange(n) * 1.15 + ph + k * 1.5), o[1] + (r0 + (R1 - r0) * k) * np.sin(a) - .006 * k * k * np.cos(a)], 1) for k in K]); m = shell(P, .0010, '#ffffff', 'cloth', a=180); f = m.fp(); d = np.hypot(f[..., 0] - o[0], f[..., 2] - o[1]); t = np.clip((d - r0) / (np.max(R1) - r0), 0, 1)[..., None]; m.c = np.where(t < .45, col(dk) + (col(c2) - col(dk)) * t / .45, col(c2) + (col(c3) - col(c2)) * (t - .45) / .55); return m
    out += [fin((.014, 0), -70, 70, .004, .047, 19, .0030, .055), fin((.000, .006), 28, 112, .003, [.040, .034, .024], 11, .0022, .08, 1.), fin((.002, -.005), -140, -22, .003, [.018, .034, .046], 13, .0024, .08, 2.)]
    for s in (1, -1): out += [ribbon([(-.010, s * .007, -.003), (-.003, s * .013, -.009), (.005, s * .015, -.016)], [.005, .011, .003], th=.0008, c=c3, sub=4), ell(.0030, .0014, .0030, 10, c='#fffdf2').move(-.0140, s * .0060, .0026), ell(.0017, .0009, .0017, 8, c='#1a1020').move(-.0146, s * .0072, .0026)]
    return join(out)
@prop('betta_jars', 'กัดปลา', 'Two glass tanks of fighting fish, side by side', .0018)
def _():
    out = []; w, h, D = .064, .155, .044
    for s, c, c2 in ((-1, '#2f45c8', '#e8483e'), (1, '#b3242c', '#ff9f43')):
        x = s * (w + .004); q = np.random.default_rng(5 + s)
        out += [box(2 * w, 2 * D, .008, .002, '#8fcbd8', 'gloss').move(x, 0, .004), box(2 * w - .006, .002, .118, .0004, '#a9e0e6', 'plain').move(x, D - .002, .067), box(2 * w - .006, .0018, .028, .0004, '#e6f6f6', 'plain').move(x, D - .002, .140), box(2 * w - .006, 2 * D - .006, .012, .003, '#e2cfa4', 'dirt').move(x, 0, .013), box(2 * w - .006, 2 * D - .006, .0016, .0004, '#6fc4d4', 'gloss').move(x, 0, .1265)]     # floor, water seen against the back pane, sand, water surface
        out += [tube([(x + a * w, b * D, .006), (x + a * w, b * D, h)], .0024, 7, '#dff4f6', 'gloss') for a in (1, -1) for b in (1, -1)] + [tube([(x - w, b * D, h), (x + w, b * D, h)], .0024, 7, '#dff4f6', 'gloss') for b in (1, -1)] + [tube([(x + a * w, -D, h), (x + a * w, D, h)], .0024, 7, '#dff4f6', 'gloss') for a in (1, -1)]
        out += [prism([(0, 0), (.007, 0), (.027, .046), (.020, .046)], .0005, .0001, '#ffffff', mat='foam').rot('x', 90).move(x - .050, -D - .0006, .070), prism([(0, 0), (.0025, 0), (.017, .034), (.0145, .034)], .0005, .0001, '#ffffff', mat='foam').rot('x', 90).move(x - .036, -D - .0006, .070)]      # two glints on the front pane
        out += [ell(.0060 * q.uniform(.7, 1.1), .0050, .0040, 9, c=['#d8c9b0', '#a9b2c0', '#ffb0a0', '#8fb8a0'][k % 4]).move(x + q.uniform(-.050, .050), q.uniform(-.034, .030), .020) for k in range(8)] + [ribbon([(x - s * .050 + .008 * k, .022, .016), (x - s * .046 + .008 * k, .024, .050 + .008 * k), (x - s * .054 + .010 * k, .020, .085 + .010 * k)], [.006, .010, .001], th=.0012, c=['#4f9e4a', '#7fbf4a', '#3f8a4f'][k], sub=5, k=3) for k in range(3)]
        out.append(betta(c, c2).rot('z', 180 if s < 0 else 0).move(x - s * .018, -.006, .074))
    return join(out + [box(.0045, 2 * D + .010, .158, .0008, '#d9b27c', 'wood').move(0, 0, .080)])
@prop('cricket_arena', 'กัดจิ้งหรีด', 'Cricket-fighting box', .0020)
def _():
    out = [box(.26, .17, .008, .003, '#c98d55', 'wood').move(0, 0, .004), box(.25, .16, .003, .001, '#d9b98a', 'dirt', uv=.2).move(0, 0, .010)] + [box(.26, .010, .050, .003, '#e0a35a', 'wood').move(0, s * .080, .028) for s in (1, -1)] + [box(.010, .17, .050, .003, '#e0a35a', 'wood').move(s * .125, 0, .028) for s in (1, -1)]
    def cr(c): return join([ell(.021, .0095, .0085, 14, c=c, mat='gloss').move(.004, 0, .013), ell(.0095, .0090, .0090, 12, c=mix(c, '#000000', .25), mat='gloss').move(-.020, 0, .014)] + [tube([(-.026, s * .003, .019), (-.040, s * .012, .030), (-.056, s * .020, .026)], .0008, 5, '#2a1512', sub=4) for s in (1, -1)] + [tube([(.008, s * .008, .014), (.018, s * .017, .034), (.030, s * .021, .001)], [.0034, .0030, .0012], 6, c, 'gloss', sub=3) for s in (1, -1)] + [tube([(x, s * .007, .011), (x - .006, s * .017, .014), (x - .010, s * .022, .001)], .0013, 5, c, sub=3) for x in (-.012, -.002) for s in (1, -1)] + [tube([(.022, s * .003, .013), (.040, s * .009, .012)], .0009, 5, c) for s in (1, -1)] + [ell(.002, .0016, .002, 6, c='#ffffff').move(-.0265, s * .006, .017) for s in (1, -1)])
    return join(out + [cr('#7a4a28').move(.045, .008, .011), cr('#3a2a2a').rot('z', 170).move(-.050, -.006, .011), tube([(.09, -.10, .055), (.02, -.02, .045)], [.0022, .0012], 5, '#8fb04a')])
@prop('mango_cocks', 'ไก่ชนมะม่วง', 'Mango-seed fighting cocks', .0018)
def _():
    def one(c, f): 
        b = ell(.034, .013, .020, 18, c=c, mat='husk').map(lambda v: v + np.c_[0 * v[:, 0], 0 * v[:, 0], .010 * (v[:, 0] / .034) ** 2]).move(0, 0, .034); return join([b, tube([(0, 0, 0), (0, 0, .022)], .0032, 6, '#b98d45', 'bamboo'), cyl(.012, .005, 14, c='#7a4a28', mat='wood')] + [ribbon([(.026, 0, .042), (.050, y, .062 + .008 * k), (.066, y * 2, .050 + .010 * k)], [.005, .012, .002], th=.0014, side=(0, 0, 1), c=x, sub=4, k=3) for k, (y, x) in enumerate(((-.003, f), (0, '#ffd257'), (.003, f)))] + [prism([(-.010, 0), (-.006, .010), (-.002, .004), (.002, .012), (.006, .004), (.010, .008), (.010, 0)], .003, .0006, '#e8353a').rot('x', 90).move(-.026, 0, .054), tube([(-.033, 0, .046), (-.043, 0, .042)], [.0036, .0006], 6, '#ffb52e'), ell(.0020, .0016, .0020, 6, c='#1d0f0c').move(-.027, -.0085, .048), ell(.0020, .0016, .0020, 6, c='#1d0f0c').move(-.027, .0085, .048)])
    return one('#e8b04a', '#3aa65a').move(.050) + one('#c98545', '#3a6fd0').rot('z', 180).move(-.050)
