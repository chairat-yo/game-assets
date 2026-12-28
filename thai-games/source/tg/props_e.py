"""Second-pass props: corrected toys, worn markers, and pieces for the games added after the cultural review."""
from .geo import *
from . import sdf
from .props_a import lash, bamboo, seed_tam
from .props_b import token_doll, line
from .env_b import TEAK, TEAK2, DARK
REG = {}
def prop(id, th, en, ol=.004, kind='set', ao=0., lol=None):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, lol=lol or ol, kind=kind, ao=ao, fn=f); return f
    return d
A = np.array
def band(c='#e8822a', r=.008, z=.880): a = np.linspace(0, 6.2832, 41)[:-1]; return tube(np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), z + 0 * a], r, 8, c, closed=True)
# worn ------------------------------------------------------------------------------------------------------------------------------
@prop('rabbit_ears', 'หูกระต่าย (สวม)', 'Rabbit-ear headband, worn', .0024, 'worn')
def _():
    o = [band('#fff4ec')]
    for s in (1, -1):
        P = catmull([(s * .050, .0, .955), (s * .064, .002, 1.02), (s * .082, .010, 1.085), (s * .104, .030, 1.135)], 6); o += [tube(P, [.020, .031, .030, .009], 14, '#fffaf4', flat=.52, up=(1, 0, 0)), tube(P[2:-3] + [0, -.0125, 0], [.009, .017, .015, .004], 10, '#ffb3bd', flat=.42, up=(1, 0, 0))]
    return join(o)
@prop('police_cap', 'หมวกตำรวจ (สวม)', 'Toy police cap, worn', .0026, 'worn')
def _():
    k = lathe([(.150, .872), (.153, .905), (.150, .915), (.182, .945), (.184, .957), (.150, .976), (.060, .984), (0, .985)], 36, '#7a6a48', 'cloth', (3, .3), 50, sub=2).scale(1, .97, 1).move(0, .016, 0); bd = lathe([(.1525, .874), (.1545, .876), (.1550, .903), (.1530, .906)], 36, '#4a3f2c', 'plain').scale(1, .97, 1).move(0, .016, 0)
    a = np.linspace(-1.05, 1.05, 13) - np.pi / 2; P = np.stack([np.c_[.150 * np.cos(a), .016 + .1455 * np.sin(a), .880 + 0 * a], np.c_[.176 * np.cos(a), .016 + .186 * np.sin(a), .872 - .004 * np.cos((a + np.pi / 2) * 1.4)], np.c_[.190 * np.cos(a) * .93, .016 + .218 * np.sin(a), .858 + 0 * a]]); v = shell(P, .006, '#2b2430', 'gloss', a=60)
    st = [( .022 * (1 if i % 2 == 0 else .42) * math.sin(i * math.pi / 5), .022 * (1 if i % 2 == 0 else .42) * math.cos(i * math.pi / 5)) for i in range(10)]
    return join([k, bd, v, prism(st, .008, .0015, '#ffd257', mat='gloss').rot('x', 90).move(0, -.146, .927)])
for q, nm in ((1, 'L'), (-1, 'R')):
    REG[f'prajiad_{nm}'] = dict(id=f'prajiad_{nm}', th='ประเจียด (ผ้าผูกแขน)', en=f'Prajiad boxing armband, {nm}', ol=.0018, lol=.0018, kind='worn', ao=0, fn=(lambda q=q: _prajiad(q)))
def _prajiad(q):                                                          # tied round the upper arm in rest pose
    d = A([math.cos(math.radians(42)) * q, 0, -math.sin(math.radians(42))]); c = A([.080 * q, .004, .600]) + d * .088; X = frame(d); m = join([torus(.0345, .0075, 24, 8, '#e8483e', 'cloth'), torus(.0350, .0045, 24, 6, '#ffd257', 'cloth').move(0, 0, .009)]).mat3(X).move(*c); k = c + A([0, -.036, 0])
    return join([m, ell(.0095, .008, .0095, 10, c='#e8483e', mat='cloth').move(*k)] + [ribbon([k, k + [s * .010, -.012, -.018], k + [s * .018, -.008, -.046]], [.008, .013, .015], up=(0, -1, 0), th=.003, c=x, mat='cloth', sub=4) for s, x in ((1, '#e8483e'), (-1, '#ffd257'))])
# toys and board pieces --------------------------------------------------------------------------------------------------------------
@prop('copter_tube', 'กระบอกปล่อยกำหมุน', 'Launch tube for the bamboo copter, with pull string hole', .0020, 'worn')
def _(): return join([lathe([(.006, -.085), (.0145, -.085), (.0150, -.080), (.0150, -.012), (.0165, -.008), (.0150, -.004), (.0150, .080), (.0145, .085), (.006, .085)], 16, '#c9b05a', 'bamboo', (.5, .5), 40), cyl(.0062, .172, 10, c='#4a3322').move(0, 0, -.086), ell(.0045, .003, .0045, 8, c='#3a2416').move(0, -.0145, .040)])
@prop('pull_grip', 'ไม้จับเชือก', 'Pull-string grip', .0016, 'worn')
def _(): return join([tube([(-.030, 0, 0), (.030, 0, 0)], .0062, 9, '#b5713a', 'wood'), torus(.0068, .0022, 12, 6, '#fff4dc', 'rope').aim((1, 0, 0))])
@prop('pick_sticks', 'ไม้หมากเก็บ', 'Ten pick-up sticks', .0016, 'set')
def _():
    q = np.random.default_rng(6); return join([tube([(-.095, 0, 0), (.095, 0, 0)], .0042, 7, mix('#e8c988', '#cfa35c', (k % 3) / 2), 'bamboo').rot('z', q.uniform(-24, 24)).move(q.uniform(-.012, .012), q.uniform(-.035, .035), .0045 + k * .0024) for k in range(10)])
@prop('seeds_scatter', 'เม็ดมะขามโปรย', 'Scattered tamarind seeds', .0014, 'set')
def _():
    q = np.random.default_rng(12); P = []
    while len(P) < 17:
        a, r = q.random() * 6.283, .155 * math.sqrt(q.random()); x = A([r * math.cos(a), r * .85 * math.sin(a)])
        if all(np.linalg.norm(x - y) > .034 for y in P): P.append(x)
    return join([seed_tam(200 + k).scale(1.15).rot('z', 47 * k).move(*x, .006) for k, x in enumerate(P)])
@prop('seed_one', 'เม็ดมะขาม', 'Single tamarind seed', .0014, 'worn')
def _(): return seed_tam(7).scale(1.2).move(0, 0, .006)
@prop('grass_head', 'หญ้าตีไก่', 'Fighting grass stalk (head at top, grip at origin)', .0016, 'worn')
def _():
    q = np.random.default_rng(4); s = tube([(0, 0, -.06), (.002, 0, .05), (.008, 0, .125), (.018, 0, .172)], [.0030, .0032, .0028, .0024], 7, '#8dbb4a', 'leafplain', sub=5); T = A([.020, 0, .178]); d = nz(A([.22, 0, 1.])); o = [s, ell(.0100, .0100, .0220, 10, c='#7d9a45').aim(d).move(*(T + d * .012))]
    for k in range(26): a = k * 2.4; h = (k + .5) / 26; b = T + d * (.036 * h - .004); X = frame(d); u = X[:, 0] * math.cos(a) + X[:, 1] * math.sin(a); o.append(tube([b + u * .008, b + u * .018 + d * .012], [.0042, .0010], 5, mix('#a9b85a', '#7a5a78', h), 'plain'))
    return join(o + [ribbon([(0, 0, -.02), (-.03, .006, .03), (-.075, .010, .028)], [.004, .009, .001], side=(0, 1, 0), th=.0016, c='#8dbb4a', mat='leafplain', sub=5)])
@prop('grass_patch', 'กอหญ้าตีไก่', 'Clump of fighting grass', .0022, 'set')
def _():
    from .env_a import tuft
    q = np.random.default_rng(9); g = REG['grass_head']['fn'](); o = [tuft(22, .17, .10, 5, w=.09)]
    for k in range(8): a = k * 2.4; r = .02 + .055 * math.sqrt(k / 8); o.append(g.scale(1.05 + .35 * q.random()).move(0, 0, .055).rot('y', 14 * q.normal()).rot('z', 57 * k).move(r * math.cos(a), r * math.sin(a), .02))
    return join([x if isinstance(x, M) else x[-1] for x in o])
@prop('flower_hang', 'พวงดอกไม้แขวน', 'Hanging jasmine and rose garland (pivot at top)', .0022, 'set')
def _():
    from .env_a import petal_flower
    L = .92; o = [tube([(0, 0, 0), (0, 0, -L + .14)], .0045, 6, '#fff4dc', 'rope')]; c = A([0, 0, -L]); n = 22; R_ = .078
    for k in range(n): a = k / n * 6.2832 + .14; p = c + [R_ * math.sin(a), 0, R_ * math.cos(a)]; o.append(ell(.0135, .0125, .0135, 9, c='#fffdf2').move(*p)); o.append(ell(.0045, .0045, .0045, 6, c='#dfeeb0').move(*(p + [0, -.0115, 0])))
    o += [ell(.017, .017, .013, 10, c='#8dbb4a').move(0, 0, -L + .105), petal_flower('#ff6f8f', '#c8304a', .052, 8, .35, .5).aim((0, -1, .2)).move(0, -.012, -L - R_ - .012), ell(.022, .020, .020, 12, c='#e0405a').move(0, -.004, -L - R_ - .012)]
    for s in (-1, 0, 1): o += [tube([(s * .008, 0, -L - R_ - .02), (s * .022, 0, -L - R_ - .075)], .0022, 5, '#fff4dc'), ell(.0095, .0095, .020, 9, c='#fffdf2').move(s * .024, 0, -L - R_ - .088), ell(.0095, .0095, .010, 9, c='#ff9f43').move(s * .024, 0, -L - R_ - .068)]
    return join(o)
@prop('small_chair', 'เก้าอี้ไม้เด็ก', 'Small wooden chair', .0036, 'set', .3)
def _():
    o = [box(.30, .28, .026, .008, '#e0a868', 'wood', 1).move(0, 0, .275)]
    for x in (-.12, .12): o += [tube([(x, -.11, 0), (x * .96, -.10, .27)], .0165, 9, '#c98545', 'wood', caps='flat'), tube([(x, .12, 0), (x * .98, .11, .27), (x * .98, .135, .56)], .0165, 9, '#c98545', 'wood', sub=3)]
    for z, y in ((.40, .124), (.50, .131)): o.append(box(.25, .018, .055, .006, ['#e8483e', '#3a86c8'][int(z > .45)], 'wood', 1).rot('x', -8).move(0, y, z))
    return join(o + [tube([(-.12, .115, .13), (.12, .115, .13)], .0095, 7, '#b5713a', 'wood'), tube([(-.12, -.105, .13), (.12, -.105, .13)], .0095, 7, '#b5713a', 'wood')])
@prop('chung_nang_sheet', 'กระดานจูงนางเข้าห้อง (เขียนบนกระดาษ)', 'Lead-the-lady spiral drawn on paper, with cowries', .0014, 'set')
def _():
    n = 9; g = np.linspace(-.19, .19, n); P = np.array([[(x, y, .004 + .0025 * math.sin(x * 21) * math.sin(y * 17) + .010 * (max(abs(x), abs(y)) / .19) ** 14 * (1 if x * y > 0 else .2)) for x in g] for y in g]); o = [shell(P[:, ::-1], .0016, '#fff3d6', 'paper', a=60)]; z = .0078; ink = '#5a3a34'
    t = np.linspace(0, 1, 120); turns = 2.55; a = t * 2 * np.pi * turns + .6; r = .158 * (1 - t * .80); o.append(tube(np.stack([r * np.cos(a), r * np.sin(a), np.full(120, z)], 1), .0019, 5, ink, 'decal'))
    rr = lambda s: .158 * (1 - s * .80); an = lambda s: s * 2 * np.pi * turns + .6; N = 19
    for k in range(N + 1):
        s = k / N * (1 - 1 / turns); o.append(line((rr(s) * math.cos(an(s)), rr(s) * math.sin(an(s))), (rr(s + 1 / turns) * math.cos(an(s)), rr(s + 1 / turns) * math.sin(an(s))), .0022, ink, z))
        if k % 4 == 1 and k < N: s_ = s + .5 / N * (1 - 1 / turns); m = (rr(s_) + rr(s_ + 1 / turns)) / 2; o.append(cyl(.0105, .0012, 14, c=['#ff9f43', '#7ad07f', '#5fb0e8', '#ff8fb0', '#ffd257'][k // 4]).move(m * math.cos(an(s_)), m * math.sin(an(s_)), z - .0010))
    o.append(cyl(.026, .0014, 24, c='#ffb3c4').move(0, 0, z - .0006)); lady = join([lathe([(0, 0), (.0135, .0003), (.0145, .003), (.0095, .018), (.0075, .024), (.0085, .027), (.0050, .030)], 18, '#ff7a9a', 'lacquer', cols=['#d8385e'] * 2 + ['#ff7a9a'] * 3 + ['#ffd257'] * 2, crisp=True), ell(.0088, .0085, .0092, 14, c='#f3c79b').move(0, 0, .0365), ell(.0092, .0088, .0070, 12, c='#2b2026').move(0, .0018, .0405), tube([(0, .001, .046), (0, .001, .060)], [.0050, .0008], 8, '#ffd257', 'gloss')]); o.append(lady.scale(1.15).move(0, 0, z))
    for c, s in (('#3a86c8', .10), ('#4fae5a', .27)): m = (rr(s) + rr(s + 1 / turns)) / 2; o.append(token_doll(c).scale(.95).move(m * math.cos(an(s)), m * math.sin(an(s)), z))
    return join(o)
def cowrie(up=True):
    b = ell(.0125, .0088, .0062, 14, c='#fff6e4', mat='gloss').map(lambda v: np.c_[v[:, 0], v[:, 1] * (1 + .18 * v[:, 0] / .0125), np.maximum(v[:, 2], -.0028)]).move(0, 0, .0030); return join([b] + ([ell(.0095, .0016, .0012, 8, c='#a8683a').move(0, 0, .0086)] + [box(.0009, .0044, .0008, .0002, '#a8683a').move(x, 0, .0088) for x in np.linspace(-.0065, .0065, 5)] if up else [ell(.0072, .0046, .0018, 8, c='#d9a86a').move(0, 0, .0084)]))
@prop('cowries', 'หอยเบี้ย', 'Five cowries thrown like dice', .0014, 'set')
def _(): return join([cowrie(k % 2 == 0).rot('z', 73 * k).move(x, y, 0) for k, (x, y) in enumerate(((0, 0), (.036, .014), (-.030, .020), (.012, -.034), (-.026, -.022)))])
@prop('cowrie_one', 'หอยเบี้ย (หนึ่งตัว)', 'Single cowrie', .0014, 'worn')
def _(): return cowrie(True)
@prop('klong_khaek', 'กลองแขก', 'Klong khaek, laced barrel drum on a cradle', .0034, 'festival', .3)
def _():
    L = .62; pr = [(0, -.31), (.088, -.31), (.096, -.300), (.098, -.285), (.110, -.12), (.112, .02), (.104, .18), (.090, .285), (.088, .300), (.080, .31), (0, .31)]; m = lathe(pr, 28, '#9a4a2a', 'lacquer', (2, .5), 45., crisp=True, cols=['#fff1d8', '#fff1d8', '#d9a86a', '#9a4a2a', '#a8532e', '#a8532e', '#9a4a2a', '#d9a86a', '#fff1d8', '#fff1d8']); o = [m]
    for z, r in ((-.292, .100), (.292, .091)): o.append(torus(r, .008, 28, 6, '#e8c98a', 'rope').move(0, 0, z))
    for k in range(14): a = k * 6.2832 / 14; b = a + 3.1416 / 14; f = lambda t, h: (t * math.cos(h), t * math.sin(h)); o += [tube([(*f(.102, a), -.285), (*f(.114, (a + b) / 2), 0), (*f(.093, b), .285)], .0034, 5, '#fff1d8', 'rope', sub=2), tube([(*f(.093, b), .285), (*f(.114, b + .11), 0), (*f(.102, a + 6.2832 / 14), -.285)], .0034, 5, '#fff1d8', 'rope', sub=2)]
    o += [ell(.040, .040, .004, 14, c='#4a3034').move(0, 0, s * .311) for s in (1, -1)]; d = join(o).rot('y', 90).move(0, 0, .225)
    return d + join([join([tube([(x, -.13, 0), (x, .11, .17)], .013, 8, TEAK2, 'wood', caps='flat'), tube([(x, .13, 0), (x, -.11, .17)], .013, 8, TEAK2, 'wood', caps='flat')]) for x in (-.17, .17)] + [tube([(-.17, 0, .075), (.17, 0, .075)], .010, 7, TEAK2, 'wood')])
@prop('leaf_stall', 'แผงใบตองเล่นขายของ', 'Play shop: bamboo bench under a banana-leaf roof', .0042, 'set', .25)
def _():
    from .env_a import banana_leaf, petal_flower
    W, D = .62, .24; zt = .36; o = []; q = np.random.default_rng(5)
    for x in (-W, W):
        for y, h in ((-D - .02, 1.12), (D + .02, 1.34)): o.append(bamboo(h + .05, .017, '#c9b05a', 9, .24, 3).move(x, y, -.05))
    o += [tube([(-W - .08, y, h), (W + .08, y, h)], .014, 8, '#b9a04a', 'bamboo') for y, h in ((-D - .02, 1.11), (D + .02, 1.33))] + [tube([(-W - .04, y, zt - .02), (W + .04, y, zt - .02)], .014, 8, '#b9a04a', 'bamboo') for y in (-D, D)] + [tube([(-W - .05, y, zt), (W + .05, y, zt)], .0125, 7, mix('#d9c070', '#c0a24a', k % 2), 'bamboo', caps='flat', uv=(.5, .8)) for k, y in enumerate(np.linspace(-D - .02, D + .02, 19))] + [lash(.020, .03, '#e8cf9a').move(x, y, zt - .02) for x in (-W, W) for y in (-D - .02, D + .02)]
    for k, x in enumerate(np.linspace(-W + .02, W - .02, 7)):              # roof: overlapping split banana leaves laid down the slope
        c = [('#6fae3a', '#a8cc52'), ('#5c9c3a', '#93c04a'), ('#7ab53f', '#b9d65c')][k % 3]; t = np.linspace(0, 1, 9); y = D + .16 - t * (2 * D + .36); z = 1.375 - (D + .16 - y) * .43 + .018 * (k % 2) - .05 * np.maximum(t - .75, 0) * 4 * .6; w = .118 * np.sin(np.pi * np.clip(t * .9 + .10, 0, 1)) ** .45; P = np.stack([x + .012 * np.sin(t * 7 + k), y, z], 1); o.append(ribbon(P, w * 2.0, side=(1, 0, 0), th=.008, c=c[1], mat='leafplain', cols=np.stack([mix(c[0], c[1], .35 + .5 * u + .12 * (i % 2)) for i, u in enumerate(t)]), k=5, fold=.10, a=60)); o.append(tube(P + [0, 0, .012], .0055, 5, '#dbe59a', 'leafplain'))
    zz = zt + .014
    def tray(x, y, r, rz): return prism(catmull([(r * math.cos(a), r * .8 * math.sin(a), 0) for a in np.arange(6) * 1.0472], 5, True)[:, :2], .004, .001, '#7ab53f', mat='leafplain').rot('z', rz).move(x, y, zz)
    def bowl(x, y, fill, s=1.): return join([lathe([(0, 0), (.030, .002), (.050, .024), (.054, .042), (.048, .042), (.044, .028), (0, .022)], 20, '#8a5a3a', 'husk', (3, .3)).scale(s), cyl(.045, .003, 18, c=fill).scale(s).move(0, 0, .034 * s)]).move(x, y, zz)
    o += [tray(-.40, -.08, .13, 10), tray(.02, -.11, .13, 40), tray(.42, -.07, .13, -20)] + [lathe([(0, 0), (.026, 0), (.028, .014), (.022, .020), (0, .021)], 14, '#8d6244', 'dirt').move(-.40 + .055 * math.cos(a), -.08 + .045 * math.sin(a), zz + .004) for a in np.arange(5) * 1.2566] + [petal_flower('#fff4dc', '#ffc83d', .020).aim((0, 0, 1)).move(-.40 + .055 * math.cos(a), -.08 + .045 * math.sin(a), zz + .028) for a in np.arange(5) * 1.2566]
    o += [ell(.022, .022, .020, 12, c=['#ff8fb0', '#8fd18a', '#fff4dc', '#ffc83d'][k % 4]).move(.02 + .052 * math.cos(a), -.11 + .044 * math.sin(a), zz + .020) for k, a in enumerate(np.arange(6) * 1.0472)]
    for k in range(5): o.append(ribbon([(.36 + .003 * k, -.10 + .012 * k, zz + .006 + .004 * k), (.42, -.08 + .012 * k, zz + .009 + .004 * k), (.48, -.09 + .012 * k, zz + .006 + .004 * k)], [.020, .042, .020], side=(0, 1, 0), th=.002, c=mix('#8fbf45', '#d9c25a', k / 5), mat='leafplain', sub=4))   # leaf money
    o += [bowl(-.17, .10, '#d9543a'), bowl(-.44, .13, '#f0d48a'), bowl(.20, .11, '#7fae3e'), bowl(.47, .12, '#c98545', .95)] + [ell(.008, .008, .004, 7, c='#fff4dc').move(-.17 + .02 * math.cos(a), .10 + .02 * math.sin(a), zz + .038) for a in (0, 2, 4)]
    return join(o)
@prop('lantern_pole', 'เสาแขวนโคม', 'Bamboo pole with a hanging Lanna lantern', .0040, 'festival')
def _():
    from .env_b import REG as EB
    P = catmull([(0, 0, -.05), (.01, 0, 1.0), (.05, 0, 1.75), (.24, 0, 2.02), (.46, 0, 1.96)], 6); return join([tube(P, [.028, .024, .020, .015, .010], 9, '#b9a04a', 'bamboo', uv=(.5, 1)), EB['lantern']['fn']().scale(1.15).move(.45, 0, 1.955 - .74 * 1.15), blob(.10, 2, '#b98658', 'dirt', 2, .10).scale(1, 1, .4)])
@prop('toy_ball', 'ลูกบอลยาง', 'Striped rubber ball (origin at centre)', .0030)
def _():
    m = ell(.098, .098, .098, 40, mat='gloss'); f = m.fp(); a = np.degrees(np.arctan2(f[..., 1], f[..., 0]).mean(-1)) % 360; z = f[..., 2].mean(-1); k = (a // 60).astype(int) % 3; C = np.array([col('#ea4335'), col('#fff6e4'), col('#2f7fd0')])[k]; C[np.abs(z) > .090] = col('#ffc83d'); m.c = np.repeat(C[:, None], f.shape[1], 1) if m.c.ndim == 3 else C; return m
@prop('boat_wake', 'คลื่นข้างเรือยาว', 'Bow wave and wake for the long-boat (bow at -y)', 0, 'fx')
def _():
    q = np.random.default_rng(11); o = []
    def strip(P, W):                                                                 # flat foam ribbon with a ragged outer edge
        P = np.asarray(P, float); T = np.gradient(P, axis=0); N = np.c_[-T[:, 1], T[:, 0]] / np.linalg.norm(T, axis=1)[:, None]; W = np.asarray(W)[:, None]; g = grid(np.stack([np.c_[P - N * W / 2, 0 * P[:, 0]], np.c_[P + N * W / 2, 0 * P[:, 0]]]), c='#ffffff', mat='foam', a=180); n = np.cross(g.v[g.f[0][1]] - g.v[g.f[0][0]], g.v[g.f[0][2]] - g.v[g.f[0][0]])[2]; o.append(g if n > 0 else g.flip())
    hull = lambda y: .165 * np.sqrt(np.clip(1 - np.abs(y / 1.98) ** 2.6, 0, 1))
    for s in (1, -1):
        y = np.linspace(-1.93, 1.95, 90); w = .020 + .020 * smooth(-1.9, .5, y) + .010 * np.sin(y * 9 + s) + .008 * np.sin(y * 23 + 2 * s); strip(np.c_[s * (hull(y) + .012 + w / 2), y], np.clip(w, .008, 1))      # contact foam along the hull
        for k, (y0, y1, off, sp) in enumerate(((-1.86, -.95, .035, .20), (-.80, .10, .24, .17), (.32, 1.05, .43, .15), (1.25, 1.75, .60, .14))):                                                                      # broken bow wave, opening like a V
            y = np.linspace(y0, y1, 26); u = np.linspace(0, 1, 26); strip(np.c_[s * (.13 + off + sp * u + .012 * np.sin(u * 9 + k)), y], (.034 - .005 * k) * np.sin(np.pi * u) ** .6 * (1 + .25 * np.sin(u * 17 + k)) + .001)
        y = np.linspace(1.98, 2.62, 26); u = np.linspace(0, 1, 26); strip(np.c_[s * (.02 + .10 * u + .015 * np.sin(u * 11)), y], .036 * (1 - u) ** .7 + .001)
    return join(o)
