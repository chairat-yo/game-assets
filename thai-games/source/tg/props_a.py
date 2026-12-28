"""Props 1: walking, riding, throwing, rolling and rope games."""
from .geo import *
REG = {}
def prop(id, th, en, ol=.0026, kind='props', ao=.5):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, kind=kind, ao=ao, fn=f); return f
    return d
BAM, BAMD, GREEN, STR = '#e3c67a', '#b98d45', '#7fae46', '#efe0b8'
def bamboo(L, r, c=BAM, n=12, seg=.22, seed=0, taper=.92, node=None, open_=True):
    """Upright culm with nodes, z 0..L."""
    q = np.random.default_rng(seed); z = 0; prof = [(0, 0)] if not open_ else [(r * .62, .012), (r * .66, 0)]; cols = [mix(c, '#7a5524', .35)] * len(prof); node = node or mix(c, '#7c5a28', .55); prof.append((r * .96, 0)); cols.append(c)
    while z < L - seg * .45:
        s = seg * q.uniform(.85, 1.15); z1 = min(z + s, L); k = 1 - (1 - taper) * z1 / L
        if z1 >= L - 1e-6: break
        prof += [(r * k * .97, z1 - r * .55), (r * k * 1.12, z1 - r * .16), (r * k * 1.0, z1), (r * k * 1.10, z1 + r * .14), (r * k * .97, z1 + r * .5)]; cols += [c, node, mix(node, '#3c2a18', .4), node, mix(c, '#fff2c0', .25)]; z = z1
    prof += [(r * taper * .97, L)]; cols += [c]
    prof += [(r * taper * .66, L), (r * taper * .62, L - .012), (0, L - .012)] if open_ else [(0, L)]; cols += [mix(c, '#fff0c8', .5), mix(c, '#6b4a22', .6), mix(c, '#6b4a22', .7)][:3 if open_ else 1]
    return lathe(prof, n, c, 'bamboo', (1, .3), 32., cols=cols).swapuv()
def lash(r, h, c='#d8b06a', turns=5, z=0): return join([torus(r + h / turns * .35, h / turns * .56, 16, 6, mix(c, '#5a3a1a', .12 * (k % 2)), 'rope').move(0, 0, z + (k - (turns - 1) / 2) * h / turns) for k in range(turns)])
def between(m, a, b):  # aim a z-up mesh of unit... from a to b (no scaling)
    a, b = np.array(a, float), np.array(b, float); return m.aim(b - a).move(*a)
def coil(R_, r, turns, c, seed=0, mat='rope', h=0):
    t = np.linspace(0, turns * 2 * np.pi, int(turns * 22)); q = np.random.default_rng(seed); k = 1 + .10 * np.sin(t * .37 + q.random() * 6) + .05 * np.sin(t * 1.7); return rope(np.stack([R_ * k * np.cos(t) * (1 - .25 * t / t[-1]), R_ * k * np.sin(t) * (1 - .25 * t / t[-1]), r + h * t / t[-1] + r * .7 * np.abs(np.sin(t * .5 + 1))], 1), r, c)
def shell_half(R_=.062, c='#7a4a2c'):
    prof = [(0, R_ * .86), (R_ * .30, R_ * .845), (R_ * .62, R_ * .70), (R_ * .87, R_ * .44), (R_ * .985, R_ * .12), (R_, 0), (R_ * .93, -.001), (R_ * .88, R_ * .03), (R_ * .80, R_ * .36), (R_ * .55, R_ * .62), (0, R_ * .74)]
    m = lathe(prof[::-1], 30, c, 'shell', (2, .16), 45., crisp=True, cols=['#f3e6cf'] * 5 + [c, c, mix(c, '#a86b3c', .25), mix(c, '#a86b3c', .45), mix(c, '#a86b3c', .5), c])
    return join([m] + [ell(.0065, .0065, .003, 8, c='#2b1712').move(R_ * .26 * math.cos(a), R_ * .26 * math.sin(a), R_ * .846) for a in (1.57, 3.67, 5.76)])
def kala_one(h=.34): return join([shell_half(), rope([(-.004, 0, .050), (-.018, 0, .10), (-.026, 0, h * .7), (-.012, 0, h), (.012, 0, h), (.026, 0, h * .7), (.018, 0, .10), (.004, 0, .050)], .0048, '#e9cf95', sub=6), knot(.0095, '#e9cf95').move(0, 0, .058)])
@prop('kala_shoe', 'กะลา (ข้างเดียว)', 'Coconut-shell stilt, single (rope up)', .0024)
def _(): return kala_one()
@prop('kala_pair', 'เดินกะลา', 'Coconut-shell stilts, pair', .0024)
def _():
    a = shell_half().move(-.075, 0, 0); b = shell_half(c='#6e4128').rot('z', 40).move(.075, .01, 0); out = [a, b]
    for x, s in ((-.075, 1), (.075, -1)): out += [rope([(x, 0, .052), (x + s * .01, -.01, .085), (x + s * .05, -.055, .070), (x + s * .072, -.105, .012), (x + s * .02, -.150, .006), (x - s * .06, -.140, .006), (x - s * .09, -.085, .010), (x - s * .060, -.040, .060), (x - s * .012, -.006, .082), (x, 0, .053)], .0050, '#e9cf95', sub=7), knot(.010, '#e9cf95').move(x, 0, .060)]
    return join(out)
@prop('banana_horse', 'ม้าก้านกล้วย', 'Banana-stalk hobby horse', .0030)
def _():
    g, g2, lg = '#a9cc5c', '#7fae3e', '#e6efb0'
    P = catmull([(0, .62, .30), (0, .40, .385), (0, .15, .415), (0, -.10, .425), (0, -.27, .455), (0, -.36, .535), (0, -.415, .615)], 8); prof = np.array([(math.cos(a) * (1 if math.sin(a) < 0 else 1), math.sin(a) * (1. if math.sin(a) < 0 else .38)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
    body = tube(P, [.010, .017, .022, .025, .026, .027, .024], 16, g, 'leafplain', prof=prof[:, ::-1] * [-1, 1], up=(0, 0, 1)).grad('#dfeeb0', '#ffffff', 2)
    H = catmull([(0, -.400, .600), (0, -.440, .628), (0, -.490, .610), (0, -.540, .560), (0, -.566, .515)], 7); head = tube(H, [.024, .031, .031, .025, .018], 14, g, 'leafplain')
    out = [body, head, tube([(0, .60, .305), (0, .30, .418), (0, -.05, .452), (0, -.25, .480)], [.002, .006, .006, .003], 6, lg, 'leafplain', sub=8)]
    for s in (1, -1):
        out.append(ribbon([(s * .014, -.415, .632), (s * .030, -.395, .680), (s * .036, -.372, .725), (s * .030, -.350, .755)], [.030, .034, .022, .002], up=(0, -1, .3), th=.006, c=g2, mat='leafplain', sub=5, cup=.35))
        out += [ell(.0068, .0105, .0135, 10, c='#2a1716').move(s * .0305, -.468, .606), ell(.003, .004, .0045, 8, c='#ffffff').move(s * .0365, -.474, .6115), ell(.0032, .0042, .0042, 8, c='#4e6b22').move(s * .0165, -.561, .523)]
        for k in range(3): out.append(tube([(s * .012, -.405 + k * .022, .634 - k * .004), (s * .020, -.392 + k * .022, .662 - k * .004)], .0028, 5, g2, 'leafplain'))
    out.append(tube([(0, -.545, .538), (.0, -.553, .530)], .0225, 12, '#e8483e', 'plain', caps='flat')); out.append(tube([(0, -.427, .634), (0, -.418, .604)], .0335, 14, '#e8483e', 'plain', caps='flat').scale(1, 1, 1))
    for s in (1, -1): out.append(tube(catmull([(s * .024, -.548, .535), (s * .045, -.45, .500), (s * .050, -.33, .470), (s * .036, -.20, .470), (0, -.13, .462)], 6), .0040, 6, '#e8483e'))
    for k, (a, L) in enumerate(((-.5, .20), (-.22, .27), (.02, .30), (.24, .26), (.52, .19), (-.36, .15), (.36, .16))): out.append(ribbon([(0, .600, .306), (a * .10, .60 + L * .45, .325), (a * .22, .60 + L * .85, .270), (a * .28, .60 + L, .200)], lambda t: .062 * np.sin(np.pi * min(1, .12 + t * .88)) ** .7, up=(0, 0, 1), th=.004, c=mix('#6fae3a', '#9ccc52', (k % 3) / 2), mat='leaf', sub=6, fold=.22, uv=.5))
    return join(out)
def stilt(seed=0, L=.875): b = bamboo(L, .022, seed=seed, seg=.24); peg = join([between(bamboo(.115, .017, '#cfae62', seg=.4, open_=False), (0, .005, .235), (0, -.110, .250)), between(tube([(0, 0, 0), (0, 0, .125)], .010, 8, '#b98d45', 'bamboo'), (0, -.012, .140), (0, -.080, .240)), lash(.0235, .050, z=.235), lash(.0225, .026, z=.145, turns=3)]); return b + peg
@prop('stilt', 'ไม้โถกเถก (ข้างเดียว)', 'Bamboo stilt, single', .0028)
def _(): return stilt(1)
@prop('stilts_pair', 'เดินโถกเถก / โก๋งเก๋ง', 'Bamboo stilts, pair', .0032)
def _(): return join([stilt(1).rot('y', 5).move(-.10), stilt(4).rot('y', -6).move(.10, 0, .0)])
@prop('hoop_stick', 'ตีลูกล้อ', 'Rolling hoop and stick', .0030)
def _():
    R_ = .185; hoop = tube(circle(R_, 48), .0135, 12, '#4a4a55', 'plain', closed=True, prof=np.array([(math.cos(a) * (.62 if math.cos(a) < 0 else 1), math.sin(a) * 1.15) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]))
    rim = torus(R_ - .010, .0062, 48, 8, '#c9ccd8', 'metal'); tread = join([box(.012, .019, .008, .002, '#383842').move(R_ + .012, 0, 0).rot('z', k * 360 / 26) for k in range(26)]); h = join([hoop, rim, tread]).rot('x', 90).rot('z', 18).move(0, 0, R_ + .017)
    st = join([between(tube([(0, 0, 0), (0, 0, .42)], [.009, .0095, .0085], 8, '#b07a42', 'wood', sub=6), (.30, -.05, .012), (.12, -.13, .37)), tube([(.300, -.05, .012), (.305, -.045, .012), (.26, -.045, .010)], .008, 8, '#b07a42', 'wood')]); return h + st
@prop('wheel_toy', 'กลิ้งวงล้อไม้', 'Wooden push wheel on a stick', .0026)
def _():
    d = lathe([(0, -.016), (.105, -.016), (.115, -.010), (.115, .010), (.105, .016), (0, .016)], 32, '#d9924e', 'wood_end'); d.uv = d.fp()[..., :2] / .24 + .5
    ax = cyl(.014, .075, 12, c='#7a4a28').move(0, 0, -.0375); dots = join([ell(.018, .018, .004, 14, c=c).move(.068 * math.cos(a), .068 * math.sin(a), s * .016) for s in (1, -1) for a, c in zip(np.arange(6) * 1.047, ['#e8483e', '#ffd257', '#3aa6a0'] * 2)])
    w = join([d, ax, dots, torus(.116, .006, 40, 8, '#e8483e')]).rot('y', 90).move(0, 0, .121); f = join([between(bamboo(.70, .012, seg=.17), (s * .030, 0, .121), (s * .008, .52, .575)) for s in (1, -1)]); return join([w, f, lash(.021, .03).aim((0, .52, .454)).move(0, .50, .555), between(tube([(0, 0, 0), (0, 0, .16)], .011, 8, BAMD, 'bamboo'), (-.08, .525, .58), (.08, .525, .58))])
def sack_m(h=.40, seed=1):
    """Soft jute sack: bulging belly, buckled cloth and a slumped, wavy mouth."""
    n = 54; Z = np.linspace(0, 1, 30); P = []; a = np.arange(n) / n * 2 * np.pi
    for z in Z:
        r = .150 + .030 * math.sin(math.pi * min(z * 1.02, 1) ** .8) - .012 * smooth(.80, .97, z) + .010 * smooth(.95, 1., z); buck = .0060 * np.sin(z * 25 + 1.6 * np.sin(a * 2 + 1)) * math.sin(math.pi * z) + .0045 * np.sin(z * 41 + 2.2 * np.sin(a * 3)) * smooth(.45, .9, z); fold = 1 + .045 * np.sin(a * 4 + 1.1 + z * 1.3) * z ** 1.5 + .020 * np.sin(a * 7 - z * 3) * z; rr = r * fold + buck
        P.append(np.stack([rr * np.cos(a), rr * .82 * np.sin(a), z * h + (.016 * np.sin(a * 2 + .6) + .009 * np.sin(a * 5)) * z ** 4], 1))
    P = np.array(P); inn = P[::-1].copy()[:14]; c = inn.mean(1, keepdims=True); inn[..., :2] = c[..., :2] + (inn[..., :2] - c[..., :2]) * .945; bot = np.concatenate([P[:1] * [.90, .90, 1] - [0, 0, .004], P[:1] * [.05, .05, 1] - [0, 0, .004]])[::-1]; lipm = (P[-1:] + inn[:1]) / 2 + [0, 0, .006]; allP = np.concatenate([bot, P, lipm, inn, inn[-1:] * [.02, .02, 1]])
    cols = np.array([col('#ecd6a6')] * (2 + 30) + [col('#f6e6c0')] + [col('#a98652')] * 15); cols[9:12] = col('#d8483a'); cols[14:16] = col('#3f7fb8'); m = grid(allP, cv=True, mat='sack', U=np.linspace(0, 3.2, len(allP)), V=np.linspace(0, 5, n + 1), cols=cols, crisp=True, a=75); return outward(m)
@prop('sack', 'วิ่งกระสอบ', 'Rice sack for the sack race', .0032)
def _():
    return sack_m()
@prop('land_boat', 'แข่งเรือบก', 'Land-boat team skis', .0036)
def _():
    out = []
    for s in (1, -1):
        out.append(box(.085, 1.50, .026, .010, '#d08a48', 'wood', uv=.5, div=2).move(s * .095, 0, .013)); tip = box(.085, .10, .026, .010, '#e8483e', 'wood').rot('x', -22).move(s * .095, -.785, .030); out.append(tip)
        for k in range(4):
            y = -.54 + k * .36; out.append(ribbon([(s * .095 - .046, y, .008), (s * .095 - .044, y - .004, .045), (s * .095, y - .008, .070), (s * .095 + .044, y - .004, .045), (s * .095 + .046, y, .008)], .046, side=(0, 1, 0), th=.007, c=['#3a86c8', '#ffc83d', '#4fae5a', '#ff7a9a'][k], mat='cloth', sub=5)); out += [ell(.006, .006, .004, 8, c='#5a5a66', mat='metal').move(s * .095 + e * .047, y, .020) for e in (1, -1)]
    return join(out)
@prop('areca_sled', 'ลากกาบหมาก', 'Areca-palm sheath sled', .0034)
def _():
    n = 20; X = []; Y = np.linspace(0, 1, n)
    for t in Y:
        w = .155 * np.sin(np.pi * min(1, .20 + t * .72)) ** .6; a = np.linspace(-1, 1, 11); lift = .070 * np.abs(a) ** 2.2 * (.30 + 1.2 * t); X.append(np.stack([a * w, np.full(11, .30 - t * .56), .010 + lift + .10 * max(0, t - .72) ** 1.4 * 3], 1))
    X = np.array(X); th = np.array([0, 0, .009]); Pq = np.concatenate([X, (X - th)[:, ::-1]], 1); m = outward(grid(Pq, cv=True, mat='bamboo', c='#d9b27c', U=Y * 1.6, V=np.linspace(0, 2, 23))).paint(lambda P: smooth(.05, .10, P[:, 2]) * .6, '#9fae58')
    stem = catmull([(0, -.24, .035), (0, -.42, .115), (0, -.66, .235), (0, -.92, .33), (0, -1.12, .345)], 8); out = [m, tube(stem, [.045, .030, .020, .014, .006], 10, '#93b04e', 'leafplain', flat=.62)]
    for k in range(13):
        t = .30 + .68 * k / 12; i = int(t * (len(stem) - 1)); p = stem[i]
        for s in (1, -1): L = .30 * math.sin(math.pi * (.25 + .65 * (t - .3) / .7)); out.append(ribbon([p, p + [s * L * .45, -.07, .055], p + [s * L * .9, -.16, -.01], p + [s * L * 1.05, -.20, -.07]], [.010, .030, .022, .001], up=(0, 0, 1), th=.0035, c=mix('#5f9c3a', '#8cc04c', (k % 3) / 2), mat='leafplain', sub=4, fold=.3, k=3))
    return join(out)
@prop('spin_top', 'ลูกข่าง', 'Turned wooden top with cord', .0020)
def top_only(): return lathe([(0, 0), (.0035, .002), (.0042, .026), (.0065, .030), (.022, .050), (.0415, .078), (.0470, .094), (.0465, .103), (.032, .134), (.016, .147), (.0085, .152), (.0075, .162), (.0055, .167), (0, .168)], 30, '#c47a3a', 'lacquer', (2, .2), 45., cols=['#8f93a3', '#8f93a3', '#6d7080', '#b86c32', '#c47a3a', '#c47a3a', '#3a2018', '#d18a47', '#c47a3a', '#c47a3a', '#c47a3a', '#8a4e24', '#8a4e24', '#8a4e24'], crisp=True)
@prop('spin_top_set', 'เล่นลูกข่าง', 'Tops with throwing cord', .0020)
def _():
    t = top_only(); a = t.rot('x', 62).rot('z', 30).move(-.085, 0, .043); b = t.tint(lambda P: np.array([[1.05, .72, .55]])).rot('x', 60).rot('z', -50).move(.075, -.035, .042); w = join([torus(.0085 + k * .0042, .0024, 18, 6, '#e8483e', 'rope').move(0, 0, .034 + k * .0036) for k in range(9)]); s = t + w; return join([a, b, s.rot('x', 58).rot('z', 175).move(.01, .085, .044), coil(.050, .0036, 3.2, '#e8483e', 2).move(-.01, -.085, 0)])
@prop('hum_top', 'ลูกข่างโว้', 'Humming bamboo top', .0020)
def _():
    b = lathe([(0, .030), (.046, .030), (.050, .034), (.050, .094), (.046, .098), (0, .098)], 28, '#dcb768', 'bamboo', (1, .3)).swapuv(); sl = box(.018, .012, .044, .004, '#3a2416').move(0, -.0475, .064); disc = join([cyl(.056, .010, 28, c='#b5713a', mat='wood').move(0, 0, z) for z in (.024, .094)]); return join([b, sl, disc, tube([(0, 0, 0), (0, 0, .024)], [.003, .008], 8, '#7a4a28'), tube([(0, 0, .10), (0, 0, .175)], .0085, 10, '#8a552d', 'wood'), torus(.0505, .0028, 28, 6, '#e8483e').move(0, 0, .044), torus(.0505, .0028, 28, 6, '#e8483e').move(0, 0, .084)])
def marble(r, c, c2, seed): 
    q = np.random.default_rng(seed); A = R('z', q.uniform(0, 360)) @ R('x', q.uniform(0, 180)); from .sdf import split; return split(sphere(r, 26, 14, c=c, mat='gloss'), lambda P: .34 - np.sin(np.arctan2((P @ A)[:, 1], (P @ A)[:, 0]) * 2 + (P @ A)[:, 2] / r * 2.2), c=c2)
@prop('marbles', 'ดีดลูกแก้ว', 'Glass marbles', .0014)
def _():
    C = [('#5fc3e8', '#ffffff'), ('#ff9f43', '#fff1c0'), ('#7ad07f', '#fff'), ('#e8596b', '#ffe08a'), ('#8f7ae0', '#ffd0f0'), ('#4a74d8', '#ffd257'), ('#ffe07a', '#e8596b')]; q = np.random.default_rng(4); P = [(0, 0), (.040, .012), (-.036, .024), (.012, .046), (-.018, -.040), (.052, -.036), (-.066, -.016)]
    return join([marble(.0165 if k else .021, a, '#ffffff' if b == '#fff' else b, k).move(x, y, .0165 if k else .021) for k, ((a, b), (x, y)) in enumerate(zip(C, P))])
def saba(r=.040, c='#7a2f1e'): return lathe([(0, -.013), (r * .5, -.0125), (r * .86, -.0085), (r, 0), (r * .86, .0085), (r * .5, .0125), (0, .013)], 30, c, 'gloss', sub=4).paint(lambda P: np.exp(-((np.hypot(P[:, 0], P[:, 1]) - r * .25) / (r * .22)) ** 2) * .5, '#b85a35')
@prop('saba', 'เล่นสะบ้า', 'Saba seeds and stands', .0020)
def _():
    out = []
    for i in range(4): x = (i - 1.5) * .115; out += [saba().rot('x', 90).move(x, .10, .052), cyl(.030, .016, 18, c='#caa05a', mat='wood', top='wood_end').move(x, .10, 0)]
    return join(out + [saba(c='#8c3a22').rot('x', 12).move(-.05, -.05, .022), saba(c='#6b281a').move(.055, -.075, .013), saba(.044, '#9a4a28').rot('x', 84).rot('z', 35).move(.0, -.14, .044)])
@prop('cloth_ball', 'ลูกช่วง', 'Luk chuang cloth ball', .0024)
def cloth_ball():
    b = sphere(.055, 28, 18, c='#ffffff', mat='red_check', uv=(3, .14)).map(lambda v: v * (1 + .02 * np.sin(np.arctan2(v[:, 1], v[:, 0]) * 7) * (v[:, 2:3][:, 0] > 0))[:, None]).move(0, 0, .055); tie = torus(.0165, .006, 18, 8, '#ffd257').move(0, 0, .112); out = [b, tie]
    for k in range(6): a = k * 1.047 + .2; d = np.array([math.cos(a), math.sin(a), 0]); out.append(ribbon([np.array([0, 0, .108]), d * .018 + [0, 0, .140], d * .050 + [0, 0, .150], d * .085 + [0, 0, .118 - .02 * (k % 2)]], [.022, .036, .046, .040], up=(0, 0, 1), th=.0035, c='#ffffff', mat='red_check', sub=5, uv=.14, cup=.3).uvs(1, .3))
    return join(out)
@prop('twisted_cloth', 'ลูกตูม (มอญซ่อนผ้า)', 'Twisted cloth for Mon Son Pha', .0024)
def twisted_cloth():
    P = catmull([(-.15, .02, .020), (-.09, -.018, .024), (-.03, .012, .026), (.03, -.012, .026), (.085, .014, .028)], 7); t = np.linspace(0, 1, len(P)); b = tube(P, lambda s: .020 + .004 * math.sin(s * 28), 14, '#ffffff', 'red_check', twist=900, prof=np.array([(math.cos(a) * (1 + .22 * math.cos(3 * a)), math.sin(a) * (1 + .22 * math.cos(3 * a))) for a in np.linspace(0, 2 * np.pi, 18, endpoint=False)]), uv=(.16, 1)); out = [b, blob(.036, 3, '#ffffff', 'red_check', 5, .10, uv=.15).scale(1.05, .95, .85).move(.105, .012, .032)]
    for k, (y, z) in enumerate(((.030, .012), (-.012, .008), (.008, .034))): out.append(ribbon([(.125, .010, .032), (.160, y * .7 + .01, .040), (.200, y * 1.6 + .01, z)], [.022, .040, .046], th=.004, c='#ffffff', mat='red_check', sub=5, uv=.15, cup=.2).uvs(1, .3))
    return join(out + [ribbon([(-.15, .02, .020), (-.185, .030, .022), (-.225, .022, .008)], [.024, .040, .050], th=.004, c='#ffffff', mat='red_check', sub=5, uv=.15).uvs(1, .3)])
@prop('mai_hueng', 'ไม้หึ่ง', 'Mai hueng tip-cat sticks', .0026)
def _():
    L = between(tube([(0, 0, 0), (0, 0, .46)], [.013, .0135, .012], 10, '#b9773c', 'wood', sub=8), (-.22, .08, .014), (.22, .10, .014)); s = tube([(-.075, -.03, .040), (.075, -.02, .046)], [.011, .012, .011], 10, '#d79a55', 'wood', sub=6); pit = lathe([(0, .004), (.030, .005), (.048, .016), (.058, .022), (.075, .012), (.100, 0)], 24, '#a87850', 'dirt', (2, .2), 60., cols=['#6b4630', '#6b4630', '#8a5f40', '#bb8a5c', '#bb8a5c', '#c69a6a']).flip().map(lambda v: v * [1.25, .8, 1]).move(0, -.025, 0); return join([L, s, pit, torus(.0145, .003, 12, 6, '#e8483e').aim((1, .05, 0)).move(-.17, .082, .014), torus(.0145, .003, 12, 6, '#e8483e').aim((1, .05, 0)).move(-.155, .083, .014)])
@prop('coconut_ball', 'ลูกบอลใบมะพร้าว', 'Woven coconut-leaf ball', .0022)
def _():
    out = []; s = .052; n = 4
    f = lambda v: np.sign(v) * np.abs(v)
    for ax in range(3):
        for sg in (1, -1):
            for i in range(n):
                for j in range(n):
                    o = (i + j + ax) % 2; w = 2 * s / n; q = box(w * (1.12 if o else .90), w * (.90 if o else 1.12), .006, .0022, mix('#8fc04a', '#c9dd7a', .15 + .75 * ((i * 3 + j * 5 + ax) % 4) / 3), 'leafplain', seg=1).bend(2, -.0035 , 0 if o else 1).move(-s + (i + .5) * w, -s + (j + .5) * w, s + (.002 if o else 0)); q = q if sg > 0 else q.rot('x', 180); out.append(q if ax == 0 else q.rot('x', 90) if ax == 1 else q.rot('y', 90))
    m = join(out + [box(2*s-.004, 2*s-.004, 2*s-.004, .02, '#5f8a34', 'leafplain')]).map(lambda v: v * (.22 + .78 * (s * 1.16 / np.maximum(np.linalg.norm(v, axis=1), 1e-6)))[:, None]); m = m.rot('z', 24).ground(); return join([m, ribbon([(.03, 0, .095), (.05, -.01, .125), (.09, -.03, .135)], [.014, .013, .002], th=.003, c='#a8d05a', mat='leafplain', sub=5)])
def takraw(R_=.062):
    g = (1 + 5 ** .5) / 2; N = nz(np.array([(0, 1, g), (0, 1, -g), (1, g, 0), (1, -g, 0), (g, 0, 1), (-g, 0, 1)], float)); out = [sphere(R_ * .80, 20, c='#4a2c1c')]
    for k, n in enumerate(N):
        F0 = frame(n); a = np.linspace(0, 2 * np.pi, 60, endpoint=False); pr = []
        x = F0[:, 0]; best = N[(k + 1) % 6]; ln = nz(np.cross(n, best)); ph = math.atan2(ln @ F0[:, 1], ln @ F0[:, 0]) # start on a crossing
        rr = R_ * (1 + .050 * np.cos(5 * (a - ph))); C = rr[:, None] * (np.cos(a)[:, None] * F0[:, 0] + np.sin(a)[:, None] * F0[:, 1])
        for j in range(3): w = (j - 1) * R_ * .150; out.append(tube((C * (1 - .5 * (w / R_) ** 2) + n * w)[::1], R_ * (.090 if j != 1 else .066), 6, ['#e3b163', '#f6d797', '#e3b163'][j], 'plain', closed=True, up=n, flat=.9))
    return join(out)
@prop('takraw', 'ลูกตะกร้อ', 'Rattan takraw ball', .0020)
def _(): return takraw().move(0, 0, .067)
@prop('takraw_hoop', 'ห่วงชัยตะกร้อลอดห่วง', 'Three-ring takraw hoop with net', .0034)
def _():
    out = []; R_ = .20; cs = ['#e8483e', '#ffc83d', '#3a6fd0']; d = R_ * .62
    for k in range(3): A = R('z', k * 120); c = np.array([0, -d, 0]) @ A.T; out.append(torus(R_, .0125, 40, 10, cs[k]).rot('x', 90).rot('z', k * 120).move(*(c + [0, 0, R_]))); out.append(torus(.0155, .006, 12, 6, '#f2ead8').aim(np.array([1, 0, 0]) @ A.T).move(*(c + [0, 0, 2 * R_])))
    for k in range(3):                                                 # hanging net between the rings
        a0, a1 = math.radians(k * 120 - 90), math.radians(k * 120 + 30)
        for i in range(5):
            for s in (0, 1): u = lambda t: a0 + (a1 - a0) * ((i / 5 + t * .45) if s == 0 else (1 - i / 5 - t * .45)); P = [(d * 1.02 * math.cos(u(t)) * (1 - .12 * t), d * 1.02 * math.sin(u(t)) * (1 - .12 * t), .055 + (1 - t) * .30) for t in np.linspace(0, 1, 7)]; out.append(tube(P, .0026, 5, '#f4efe2', 'rope'))
    for k in range(3): A = R('z', k * 120); out.append(rope([np.array([0, -d, 2 * R_]) @ A.T, np.array([0, -d * .4, 2 * R_ + .10]) @ A.T, (0, 0, 2 * R_ + .17)], .0045, '#e9cf95', sub=5))
    return join(out + [torus(.018, .006, 16, 8, '#8f93a3', 'metal').rot('x', 90).move(0, 0, 2 * R_ + .188), rope([(0, 0, 2 * R_ + .20), (0, 0, 2 * R_ + .42)], .0065, '#e9cf95', sub=4)])
@prop('slingshot', 'หนังสติ๊ก', 'Slingshot with clay pellets', .0022)
def _():
    y = tube([(0, 0, 0), (0, 0, .05), (0, 0, .095)], [.0125, .013, .0145], 12, '#a8662f', 'lacquer', sub=5); arms = [tube([(0, 0, .085), (s * .022, 0, .115), (s * .043, 0, .150), (s * .046, 0, .185)], [.0135, .0115, .0105, .0105], 12, '#a8662f', 'lacquer', sub=6) for s in (1, -1)]
    b = [ribbon([(s * .046, -.010, .172), (s * .040, -.05, .150), (s * .018, -.105, .118)], .010, up=(s, 0, .2), th=.0035, c='#d8453a', sub=5) for s in (1, -1)]; pouch = ribbon([(-.022, -.103, .118), (0, -.112, .114), (.022, -.103, .118)], [.012, .026, .012], up=(0, -1, .3), th=.004, c='#7a4a2c', sub=5); ties = [torus(.0118, .003, 14, 6, '#ffd257').move(s * .046, 0, .172) for s in (1, -1)]; f = join([y] + arms + b + [pouch] + ties).rot('x', -64).rot('z', 25); f = f.ground()
    return join([f] + [sphere(.0105, 14, c='#b8683c', mat='clay').move(x, y_, .0105) for x, y_ in ((.09, .02), (.105, .0), (.082, -.006), (.094, .008 - .035))])
@prop('mak_kep', 'หมากเก็บ', 'Five jack stones', .0016)
def _(): return join([blob(.0165, 3, c, 'stone', k, .10, uv=.08).scale(1.12, .95, .82).ground().move(x, y, 0) for k, (c, x, y) in enumerate((('#c9b8a4', 0, 0), ('#a9b2c0', .046, .015), ('#d8c9b0', -.040, .022), ('#9a8f96', .015, -.044), ('#bfae9c', -.034, -.032)))])
@prop('mak_kep_sticks', 'หมากเก็บไม้', 'Pick-up sticks with a lime', .0016)
def _():
    q = np.random.default_rng(6); out = [ell(.0215, .0215, .0225, 18, c='#8cc63f', mat='gloss').move(.075, -.035, .0225), ell(.004, .004, .003, 8, c='#5a7a28').move(.075, -.035, .0455)]
    for k in range(10): a = q.uniform(-24, 24); out.append(tube([(-.095, 0, 0), (.095, 0, 0)], .0042, 7, mix('#e8c988', '#cfa35c', (k % 3) / 2), 'bamboo').rot('z', a).move(q.uniform(-.012, .012) - .02, q.uniform(-.035, .035) + .01, .0045 + k * .0024))
    return join(out)
def seed_tam(k): q = np.random.default_rng(k); return ell(.0105 * q.uniform(.9, 1.1), .0085, .0052, 12, c=mix('#5a2a1a', '#7a3d22', q.random()), mat='gloss').map(lambda v: v * (1 + .08 * np.cos(np.arctan2(v[:, 1], v[:, 0]) * 4))[:, None])
def heap(fn, n, R_, h, seed=0, s=.012):
    q = np.random.default_rng(seed); out = []
    for k in range(n): r = R_ * math.sqrt(q.random()); a = q.random() * 6.283; z = h * (1 - (r / R_) ** 1.4) * q.random(); out.append(fn(k).rot('x', q.uniform(-30, 30)).rot('z', q.uniform(0, 360)).move(r * math.cos(a), r * math.sin(a), z + s * .45))
    return join(out)
@prop('itak', 'อีตัก', 'Tamarind seeds and leaf scoop', .0015)
def _():
    n = 14; X = []                                                       # folded jackfruit-leaf cone scoop
    for t in np.linspace(0, 1, 12): a = np.linspace(-2.2, 2.2, n) * (1 - .25 * t); r = .006 + .034 * t; X.append(np.stack([r * np.sin(a), np.full(n, .065 - t * .135), r * .72 - r * .72 * np.cos(a) + .004], 1))
    X = np.array(X); P = np.concatenate([X, X[:, ::-1] * [.9, 1, .9] + [0, 0, .004]], 1); sc = outward(grid(P, cv=True, mat='leaf', c='#6fae3f', U=np.linspace(0, 1.2, 12), V=np.concatenate([np.linspace(0, 1, n), np.linspace(1, 0, n), [0]]))); pin = tube([(-.012, .04, .020), (.012, .04, .022)], .0018, 5, '#caa05a'); return join([heap(seed_tam, 34, .058, .022, 3).move(-.035, .01, 0), (sc + pin).rot('z', 40).move(.075, -.005, 0), seed_tam(90).move(.062, -.028, .013), seed_tam(91).move(.05, -.075, .005), seed_tam(92).move(.09, -.085, .005)])
def rband(c, k): q = np.random.default_rng(k); t = np.linspace(0, 2 * np.pi, 26, endpoint=False); r = .021 * (1 + .16 * np.sin(2 * t + q.random() * 6) + .07 * np.sin(3 * t)); return tube(np.stack([r * np.cos(t), r * np.sin(t), .0022 + .003 * np.sin(2 * t + 1) ** 2], 1), .0021, 6, c, closed=True)
RB = ['#e8483e', '#ffc83d', '#3aa65a', '#3a7fd0', '#ff8a3a', '#e86aa0']
@prop('rubber_bands', 'เป่ากบ (หนังยาง)', 'Rubber bands for pao kop', .0011)
def _(): q = np.random.default_rng(2); return join([rband(RB[k % 6], k).rot('x', q.uniform(-14, 14)).move(q.normal() * .020, q.normal() * .020, k * .0024) for k in range(16)] + [rband(RB[3], 50).move(.078, -.04, 0), rband(RB[0], 51).move(-.082, -.035, 0)])
def band_chain(P, link=.026):
    L = lens(P); n = int(L[-1] / link); out = []
    for k in range(n):
        s = (k + .5) * L[-1] / n; p = np.array([np.interp(s, L, P[:, i]) for i in range(3)]); d = nz(np.array([np.interp(s + .01, L, P[:, i]) - np.interp(s - .01, L, P[:, i]) for i in range(3)])); t = np.linspace(0, 2 * np.pi, 16, endpoint=False); q = tube(np.stack([.0065 * np.sin(t) * (1 + .4 * np.cos(2 * t)), 0 * t, link * .72 * np.cos(t)], 1), .0026, 5, RB[k % 6], closed=True).rot('z', 90 * (k % 2)); out.append(q.aim(d).move(*p))
    return join(out)
@prop('band_rope', 'กระโดดหนังยาง', 'Braided rubber-band rope', .0014)
def _(): return band_chain(catmull([(-.13, .06, .007), (-.02, .10, .007), (.10, .05, .007), (.06, -.05, .010), (-.06, -.04, .012), (-.09, .03, .012), (.0, .045, .014), (.09, -.01, .012), (.15, -.09, .007)], 14))
@prop('jump_rope', 'กระโดดเชือก', 'Long skipping rope', .0026)
def _(): return join([coil(.13, .0075, 3.4, '#e9cf95', 5), rope([(.12, .02, .012), (.20, -.03, .010), (.23, -.12, .010), (.16, -.19, .010)], .0075, '#e9cf95', sub=6), knot(.015, '#e9cf95').move(.155, -.193, .014)])
@prop('tug_rope', 'ชักเย่อ', 'Tug-of-war rope with centre cloth', .0040)
def _():
    P = [(-1.6, 0, .020), (-1.0, .03, .020), (-.4, -.02, .020), (0, 0, .022), (.4, .02, .020), (1.0, -.03, .020), (1.6, 0, .020)]; out = [rope(P, .019, '#e2bf7c', sub=6), knot(.036, '#e2bf7c').move(-1.62, 0, .036), knot(.036, '#e2bf7c').move(1.62, 0, .036), tube([(-.055, 0, .022), (.055, 0, .022)], .025, 14, '#e0352f', 'cloth', caps='flat'), blob(.030, 2, '#e0352f', 'cloth', 1, .08).move(0, -.020, .038)]
    for s in (1, -1): out.append(ribbon([(0, -.03, .042), (s * .03, -.085, .040), (s * .055, -.15, .008)], [.022, .040, .050], th=.005, c='#e0352f', mat='cloth', sub=5, cup=.2))
    return join(out)
def tug_line(L=1.6): return join([rope([(-L, 0, 0), (0, 0, 0), (L, 0, 0)], .019, '#e2bf7c', sub=12), tube([(-.055, 0, 0), (.055, 0, 0)], .025, 14, '#e0352f', 'cloth', caps='flat')] + [ribbon([(s * .01, -.02, 0), (s * .02, -.032, -.06), (s * .035, -.028, -.15)], [.024, .040, .052], th=.005, up=(0, -1, 0), c='#e0352f', mat='cloth', sub=5) for s in (1, -1)])
@prop('relay_post', 'หลักวิ่งเปี้ยว', 'Wing priao post with flag', .0034)
def _():
    p = bamboo(.92, .021, seg=.23, seed=5); m = blob(.10, 3, '#b98658', 'dirt', 3, .12).scale(1, 1, .42).move(0, 0, .006); X = []
    f = ribbon([(.020, 0, .815), (.10, -.02, .825), (.19, .022, .805), (.29, -.012, .800)], [.17, .165, .16, .15], side=(0, 0, 1), th=.006, c='#e8483e', mat='cloth', sub=7, k=5); return join([p, m, f, lash(.022, .02, '#fff4dc', 3, .89), lash(.022, .02, '#fff4dc', 3, .745), sphere(.027, 16, c='#ffc83d', mat='gloss').move(0, 0, .935)])
@prop('relay_cloth', 'ผ้าวิ่งเปี้ยว', 'Relay cloths, red and blue', .0022)
def _():
    def one(c): P = catmull([(-.13, 0, .018), (-.05, .012, .022), (.04, -.010, .022), (.10, .008, .024)], 7); return join([tube(P, .0175, 12, c, 'cloth', twist=620, prof=np.array([(math.cos(a) * (1 + .22 * math.cos(3 * a)), math.sin(a) * (1 + .22 * math.cos(3 * a))) for a in np.linspace(0, 2 * np.pi, 15, endpoint=False)])), blob(.025, 2, mix(c, '#ffffff', .1), 'cloth', 2, .1).move(.115, .006, .026), ribbon([(.13, .006, .026), (.165, .0, .034), (.21, .012, .008)], [.02, .045, .055], th=.004, c=c, mat='cloth', sub=5, cup=.2)])
    return one('#e8483e').rot('z', 16).move(0, .05) + one('#3a6fd0').rot('z', -12).move(.01, -.055)
@prop('tile_marker', 'เบี้ยตั้งเต', 'Hopscotch tile marker', .0018)
def _(): return prism([(-.034, -.020), (.010, -.034), (.038, -.010), (.030, .028), (-.016, .034), (-.040, .010)], .014, .004, '#d4713e', mat='clay', uv=.12).move(0, 0, .007)
@prop('blindfold', 'ผ้าปิดตา', 'Knotted blindfold cloth', .0020)
def _(): return join([ribbon(np.concatenate([catmull([(.080 * math.cos(a), .070 * math.sin(a), .022 + .004 * math.sin(3 * a)) for a in np.linspace(-4.6, 1.5, 12)], 3)]), .044, side=(0, 0, 1), th=.005, c='#ffffff', mat='red_check', uv=.16).uvs(1, .3), blob(.015, 2, '#ffffff', 'red_check', 1, .1, uv=.15).move(.0, .075, .024)] + [ribbon([(0, .08, .024), (s * .03, .11, .030), (s * .06, .145, .005)], [.016, .030, .036], th=.004, c='#ffffff', mat='red_check', sub=4, uv=.16).uvs(1, .3) for s in (1, -1)])
@prop('snake_tail', 'หางงู (งูกินหาง)', 'Cloth snake tail', .0022)
def _(): return join([ribbon(catmull([(-.02, .02, .10), (-.01, 0, .06), (.03, -.03, .012), (.10, -.01, .008), (.15, -.06, .008), (.22, -.03, .006)], 6), [.040, .048, .052, .050, .042, .010], th=.005, c='#ffffff', mat='green_check', uv=.18, cup=.15).uvs(1, .3), blob(.024, 2, '#ffffff', 'green_check', 1, .1, uv=.15).move(-.02, .02, .112), torus(.022, .006, 16, 8, '#e8483e').move(-.02, .02, .092)])
