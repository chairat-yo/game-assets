"""Props 3: kites, noise makers, handmade toys, pretend play and household bits used in games."""
from .geo import *
from .props_a import bamboo, lash, between, knot, coil, heap, blob
from .props_b import gpot
REG = {}
def prop(id, th, en, ol=.0026, kind='props', ao=.5):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, kind=kind, ao=ao, fn=f); return f
    return d
def sheet_(o, th=.004, c='#ffffff', mat='paper', uv=.2, bow=0., side=None):  # paper panel in XZ plane facing -Y, slightly bowed
    m = prism(o, th, 0, c, side, mat, uv, 1).rot('x', 90); return m.map(lambda v: np.c_[v[:, 0], v[:, 1] + bow * v[:, 0] ** 2, v[:, 2]]) if bow else m
def spar(P, r=.0045, c='#c9973f', sub=5): return tube(P, r, 7, c, 'bamboo', sub=sub)
def disc(r, c, y, x=0, z=0, th=.003, mat='decal'): return cyl(r, th, 24, b=0, c=c, mat=mat).rot('x', 90).move(x, y, z)
def poly3(P, n=4): return catmull(np.c_[np.array(P), np.zeros(len(P))], n)[:, :2]
@prop('kite_chula', 'ว่าวจุฬา', 'Chula kite (male, five-pointed star)', .0036, ao=0.)
def _():
    top = poly3([(.0, .62), (.030, .50), (.055, .36), (.085, .235)], 4); wing = poly3([(.085, .235), (.20, .235), (.33, .200), (.445, .120)], 4); low = poly3([(.445, .120), (.33, .055), (.205, .015), (.130, -.035)], 4); leg = poly3([(.130, -.035), (.165, -.14), (.185, -.26), (.175, -.385)], 4); cr = poly3([(.175, -.385), (.115, -.30), (.055, -.225), (0, -.200)], 4)
    half = np.concatenate([top[:-1], wing[:-1], low[:-1], leg[:-1], cr]); o = np.concatenate([half, (half[1:-1] * [-1, 1])[::-1]]); m = sheet_(o, .004, mat='chula', uv=.16, bow=.14); B = lambda P: [np.array([x, .14 * x * x - .006, z]) for x, z in P]; f = lambda x: .14 * x * x + .007
    e = join([spar(B(half * [s, 1]), .0042, '#d9a94e', 1) for s in (1, -1)]); s1 = [tube([(0, .008, .64), (0, .008, -.21)], .0075, 8, '#b98d45', 'bamboo')] + [spar([(-.445, f(.445), .12), (-.22, f(.22), .205), (0, .010, .225), (.22, f(.22), .205), (.445, f(.445), .12)], .0062)] + [spar([(s * .175, f(.175), -.385), (s * .15, f(.15), -.10), (s * .09, .010, .10), (0, .012, .26)], .0052) for s in (1, -1)]
    trim = [ell(.012, .012, .012, 10, c='#e0352f').move(*p) for p in ((0, 0, .635), (.45, .028, .12), (-.45, .028, .12), (.175, .006, -.392), (-.175, .006, -.392))]; tas = [ribbon([(s * .175, .0, -.39), (s * .185, -.01, -.44), (s * .175, .01, -.50)], [.014, .024, .020], th=.003, side=(1, 0, 0), c='#e0352f', mat='cloth', sub=4) for s in (1, -1)]
    br = [tube([(0, -.004, .30), (0, -.16, .13)], .0018, 5, '#f4efe2'), tube([(0, -.004, -.10), (0, -.16, .13)], .0018, 5, '#f4efe2'), ell(.006, .006, .006, 8, c='#e0352f').move(0, -.16, .13)]; return join([m, e] + s1 + trim + tas + br).move(0, 0, .51)
@prop('kite_pakpao', 'ว่าวปักเป้า', 'Pakpao kite (female, diamond with tail)', .0030, ao=0.)
def _():
    h = np.concatenate([poly3([(0, .20), (.055, .155), (.120, .100), (.170, .045)], 4)[:-1], poly3([(.170, .045), (.165, .0), (.090, -.105), (0, -.205)], 5)]); o = np.concatenate([h, (h[1:-1] * [-1, 1])[::-1]]); m = sheet_(o, .0035, '#e0352f', 'paper', bow=.25); f = lambda x: .25 * x * x + .006
    sp = [tube([(0, .007, .205), (0, .007, -.21)], .0045, 7, '#c9973f', 'bamboo'), spar([(-.170, f(.17), .045), (-.10, f(.1), .115), (0, .010, .150), (.10, f(.1), .115), (.170, f(.17), .045)], .0038)]; dc = [disc(.024, '#ffc83d', -.0030, 0, .085), disc(.024, '#ffc83d', -.0030, 0, -.045), disc(.010, '#fff4dc', -.0045, 0, .085), disc(.010, '#fff4dc', -.0045, 0, -.045)]
    T = catmull([(0, .004, -.20), (.02, -.01, -.32), (-.03, .015, -.46), (.025, -.01, -.62), (-.02, .01, -.78)], 7); tail = [tube(T, .0022, 5, '#f4efe2')]
    for k in range(6): p = T[3 + k * 4]; tail.append(ribbon([p - [.030, 0, -.004], p, p + [.030, 0, .004]], [.030, .006, .030], side=(0, 0, 1), th=.0025, c=['#ffc83d', '#fff4dc', '#3a86c8'][k % 3], mat='cloth', sub=4, k=3))
    br = [tube([(0, -.004, .12), (0, -.10, .05)], .0014, 5, '#f4efe2'), tube([(0, -.004, -.06), (0, -.10, .05)], .0014, 5, '#f4efe2')]; return join([m] + sp + dc + tail + br).move(0, 0, .80)
@prop('kite_wao_bulan', 'ว่าววงเดือน', 'Southern moon kite (wao bulan)', .0034, ao=0.)
def _():
    w = np.concatenate([poly3([(0, .30), (.12, .315), (.29, .270), (.40, .165)], 5)[:-1], poly3([(.40, .165), (.27, .125), (.12, .090), (0, .085)], 5)]); W = np.concatenate([w, (w[1:-1] * [-1, 1])[::-1]]); a = np.linspace(0, np.pi, 26); mo = np.concatenate([np.c_[.255 * np.cos(-a), -.105 + .215 * np.sin(-a) - .0], np.c_[.150 * np.cos(-a[::-1]) , -.105 + .085 * np.sin(-a[::-1])]]); body = poly3([(.026, .09), (.040, .0), (.050, -.10), (.030, -.20)], 4); BD = np.concatenate([body, (body * [-1, 1])[::-1]])
    out = [sheet_(W, .004, '#ffffff', 'batik', .34, bow=.16), sheet_(mo, .004, '#ffc83d', 'paper', bow=.16), sheet_(BD, .005, '#c8302a', 'paper')]; f = lambda x: .16 * x * x
    out += [spar([np.array([x, f(x) - .003, z]) for x, z in w * [s, 1]], .0052, '#ffd257', 1) for s in (1, -1)] + [spar([np.array([x, f(x) - .003, z]) for x, z in mo[:26]], .0050, '#c8302a', 1), spar([np.array([x, f(x) - .003, z]) for x, z in mo[26:]], .0050, '#c8302a', 1)]
    P = lambda *q: catmull(np.c_[np.array(q), np.zeros(len(q))], 4, True)[:, :2]
    for s in (1, -1):
        for x, z, k, r in ((.19, .205, 1., 12), (.275, .185, .7, -8), (.105, .20, .7, 20)): out.append(prism(P((0, -.030), (.020, -.008), (.010, .022), (0, .040), (-.010, .022), (-.020, -.008)) * k, .003, 0, '#fff4dc', mat='decal').rot('x', 90).rot('y', s * r).move(s * x, f(x) - .0042, z))
        for t in np.linspace(.35, 1.2, 4): x, z = .205 * math.cos(t), -.105 - .150 * math.sin(t); out.append(prism(P((0, -.020), (.016, 0), (0, .030), (-.016, 0)), .003, 0, '#c8302a', mat='decal').rot('x', 90).rot('y', -s * math.degrees(t - 1.57)).move(s * x, f(x) - .0042, z))
        out.append(ribbon([(s * .40, .025, .165), (s * .44, .02, .12), (s * .425, .035, .05)], [.012, .024, .020], side=(1, 0, 0), th=.003, c='#e0352f', mat='cloth', sub=4))
    out += [tube([(0, .008, .345), (0, .008, -.32)], .0062, 8, '#b98d45', 'bamboo'), spar([(-.17, .012, .345), (0, -.004, .385), (.17, .012, .345)], .0055, '#c8302a'), tube([(-.17, .012, .345), (.17, .012, .345)], .0014, 5, '#f4efe2')] + [disc(.018, '#ffc83d', -.004, 0, z) for z in (-.02, -.11)]
    return join(out).move(0, 0, .33)
@prop('kite_snake', 'ว่าวงู', 'Snake kite with long tail', .0030, ao=0.)
def _():
    a = np.linspace(0, np.pi, 20); o = np.concatenate([np.c_[.115 * np.cos(a), .06 + .115 * np.sin(a)], [(-.105, -.02), (-.06, -.09), (.06, -.09), (.105, -.02)]]); out = [sheet_(o, .004, '#4fae5a', 'paper', bow=.4)]
    for s in (1, -1): out += [disc(.030, '#fffaf0', -.006, s * .045, .085, .006, 'plain'), disc(.015, '#2a1716', -.0095, s * .043, .083), disc(.005, '#ffffff', -.0125, s * .043 - .005, .090)]
    out += [tube([(-.05, -.006, .005), (0, -.004, -.014), (.05, -.006, .005)], .0036, 6, '#2a1716', 'decal', sub=6), ribbon([(0, -.004, -.012), (0, -.016, -.045), (.012, -.02, -.075)], [.012, .012, .003], side=(1, 0, 0), th=.003, c='#e0352f', sub=4)] + [disc(.010, '#ffd257', -.004, x, .135 + z) for x, z in ((0, .015), (.04, .0), (-.04, 0))]
    P = catmull([(0, .004, -.08), (.05, -.02, -.22), (-.06, .02, -.40), (.05, -.02, -.60), (-.03, .015, -.80), (.02, 0, -.98)], 9); L = len(P); W = np.linspace(.11, .012, L); C = np.array([col(['#4fae5a', '#ffd257'][(i // 4) % 2]) for i in range(L)]); r = ribbon(P, W, side=(1, 0, 0), th=.0035, mat='cloth', cols=C); r.c[:, :, :] = r.c[:, :1, :]; return join(out + [r]).move(0, 0, 1.0)
@prop('kite_dui_dui', 'ว่าวดุ๊ยดุ่ย', 'Humming dui-dui kite', .0032, ao=0.)
def _():
    P = [(0, .28), (.06, .26), (.30, .215), (.33, .165), (.10, .13), (.055, .07), (.05, -.02), (.075, -.05), (.21, -.075), (.225, -.125), (.06, -.16), (0, -.18)]; h = poly3(P, 4); o = np.concatenate([h, (h[1:-1] * [-1, 1])[::-1]]); f = lambda x: .16 * x * x; out = [sheet_(o, .004, '#fff4dc', 'paper', bow=.16)] + [spar([np.array([x, f(x) - .003, z]) for x, z in h * [s, 1]], .0042, '#d9a94e', 1) for s in (1, -1)]
    for s in (1, -1): out += [disc(.032, '#3a86c8', f(.2) - .004, s * .20, .185), disc(.016, '#ffc83d', f(.2) - .0062, s * .20, .185), disc(.020, '#e0352f', f(.13) - .004, s * .135, -.105)] + [ribbon([(s * .20, .008, -.11), (s * .22, -.01, -.26), (s * .19, .015, -.42), (s * .22, 0, -.56)], [.03, .034, .030, .020], side=(1, 0, 0), th=.003, c=['#3a86c8', '#e0352f'][s > 0], mat='cloth', sub=6)]
    out += [tube([(0, .008, .36), (0, .008, -.20)], .0062, 8, '#b98d45', 'bamboo'), spar([(-.24, .03, .315), (0, -.01, .372), (.24, .03, .315)], .0062, '#8a5a2a'), ribbon([(-.24, .03, .315), (0, .03, .322), (.24, .03, .315)], .013, side=(0, 0, 1), th=.0018, c='#ffe9b0', sub=4)]; return join(out).move(0, 0, .56)
@prop('kite_reel', 'หลอดป่านว่าว', 'Kite line reel', .0022)
def _(): return join([tube([(0, 0, 0), (0, 0, .24)], .0105, 10, '#b9773c', 'wood', sub=6), tube([(0, 0, .075), (0, 0, .10), (0, 0, .125), (0, 0, .15), (0, 0, .165)], [.026, .038, .042, .038, .026], 18, '#fff4dc', 'rope', caps='flat')] + [torus(.040 - .009 * abs(k - 3.5) / 3.5 * abs(k - 3.5) / 3.5 * 1.2, .0032, 24, 5, '#f2dfb4' if k % 2 else '#fff8e6').move(0, 0, .082 + k * .0108) for k in range(8)] + [cyl(.046, .010, 24, c='#d98a48', mat='wood', top='wood_end').move(0, 0, z) for z in (.062, .168)] + [tube([(.038, 0, .12), (.075, -.02, .09), (.095, -.06, .03), (.06, -.10, .004)], .0016, 5, '#fff8e6', sub=6)]).rot('x', 78).rot('z', 35).ground()
@prop('pinwheel', 'กังหันใบมะพร้าว', 'Palm-leaf pinwheel', .0022)
def _(): return pin_stick() + pin_rotor().move(0, -.022, .36)
def pin_stick(): return join([tube([(0, 0, 0), (0, .004, .36)], .0065, 8, '#c9973f', 'bamboo', sub=6), tube([(0, .004, .36), (0, -.040, .36)], .0026, 6, '#8a5a2a')])
def pin_rotor():
    """Four split coconut-leaf strips folded into each other: a woven square hub with one narrow blade leaving each side."""
    G_ = ('#86b440', '#cfe083'); out = [ell(.0065, .0065, .0065, 10, c='#8a5a2a').move(0, -.013, 0)]
    for k in range(4):
        c = G_[k % 2]; w = .0245; out.append(box(w - .0012, .0085, w - .0012, .0015, c, 'leafplain').move(w / 2, -.0012 * (k % 2), w / 2).rot('y', k * 90))
        out.append(ribbon([(.004, .001, w / 2), (.030, -.002, w / 2), (.075, -.008, w / 2 + .001), (.128, -.004, w / 2 + .003)], [w, w, w * 1.04, w * .80], side=(0, .42, 1), th=.0026, c=c, mat='leafplain', sub=5, k=5, fold=.16).rot('y', k * 90))
    return join(out)
@prop('bamboo_copter', 'กำหมุน / คอปเตอร์ไม้ไผ่', 'Bamboo copter with pull string', .0020)
def _():
    bl = join([ribbon([(0, 0, .185), (s * .035, 0, .187), (s * .085, 0, .190), (s * .125, 0, .190)], [.012, .024, .030, .022], side=(0, 1, s * .38), th=.0030, c='#e3c67a', mat='bamboo', sub=5) for s in (1, -1)]); return join([bl, tube([(0, 0, .02), (0, 0, .200)], .0048, 8, '#c9973f', 'bamboo'), ell(.027, .027, .024, 18, c='#7a3d22', mat='shell').move(0, 0, .078), torus(.0062, .0022, 12, 6, '#fff4dc').move(0, 0, .103), tube([(0, 0, 0), (0, 0, .06)], .0095, 10, '#b98d45', 'bamboo'), tube([(.024, 0, .078), (.06, -.02, .075), (.10, -.05, .04), (.12, -.05, .006)], .0018, 5, '#fff4dc', sub=6), tube([(.105, -.062, .006), (.135, -.038, .006)], .0052, 8, '#c9973f', 'bamboo')]).rot('y', 6)
@prop('banana_gun', 'ปืนก้านกล้วย', 'Banana-stalk clapper gun', .0026)
def _():
    pr = np.array([(math.cos(a), math.sin(a) * (1. if math.sin(a) < 0 else .30)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])[:, ::-1] * [-1, 1]; g = '#a9cc5c'; out = [tube([(-.36, 0, .050), (-.15, 0, .054), (.10, 0, .054), (.40, 0, .046)], [.030, .029, .026, .020], 16, g, 'leafplain', prof=pr, sub=6, caps='flat', uv=(.4, 1)), cyl(.023, .003, 14, c='#eef3cf').rot('y', 90).move(.399, 0, .044)]
    for k in range(6): x = -.20 + k * .085; out += [ribbon([(x + .050, 0, .060), (x + .040, 0, .082), (x + .012, 0, .108 + .004 * (k % 2)), (x - .012, 0, .122)], [.036, .038, .036, .028], side=(0, 1, 0), th=.0070, c='#8fbf45', mat='leafplain', sub=5, k=5, cup=-.2), ribbon([(x - .018, 0, .0585), (x + .046, 0, .0585)], [.034, .036], side=(0, 1, 0), th=.004, c='#e6efb0', mat='leafplain', k=3)]
    for k, (a, L) in enumerate(((-.32, .13), (.0, .17), (.34, .12))): out.append(ribbon([(-.35, 0, .05), (-.35 - L * .5, a * .07, .065), (-.35 - L, a * .22, .03)], [.012, .046, .002], up=(0, 0, 1), th=.003, c='#6fae3a', mat='leaf', sub=6, fold=.2))
    return join(out + [tube([(-.27, 0, .025), (-.27, 0, .018)], .033, 12, '#e8483e', caps='flat').scale(.6, 1, 1).move(-.108, 0, 0)][:-1])
@prop('pop_gun', 'ปืนโพละ', 'Bamboo pop gun with seed pellets', .0022)
def _():
    b = bamboo(.27, .019, seg=.30, seed=2).rot('y', 90).move(-.02, 0, .020); pl = join([tube([(-.30, 0, .020), (-.07, 0, .020)], .0082, 8, '#d9a45a', 'wood'), bamboo(.085, .0195, '#cfae62', seg=.4, open_=False).rot('y', 90).move(-.345, 0, .020)]); q = np.random.default_rng(1); return join([b, pl, lash(.0205, .02, '#e8483e').aim((1, 0, 0)).move(.20, 0, .020), lash(.0205, .02, '#e8483e').aim((1, 0, 0)).move(.01, 0, .020)] + [ell(.0085, .0085, .0080, 10, c=mix('#7fae3e', '#5f8a34', q.random()), mat='gloss').move(.05 + q.normal() * .045, -.075 + q.normal() * .014, .008) for _ in range(9)])
@prop('bamboo_cannon', 'สะโป้ก (ปืนใหญ่ไม้ไผ่)', 'Bamboo cannon', .0036)
def _():
    d = nz(np.array([.92, 0, .28])); b = bamboo(1.0, .058, '#8fb04a', 18, .26, 4, .95, '#6f8a34').aim(d).move(-.48, 0, .075); hole = -.48 * np.array([1, 0, 0]) + d * .17 + np.array([0, 0, .075]); return join([b, cyl(.012, .010, 12, c='#2a1716').move(*(hole + [-.012, 0, .056]))] + [between(tube([(0, 0, 0), (0, 0, .44)], .016, 8, '#b9773c', 'wood', sub=4), (.20, s * .13, 0), (.255, -s * .035, .36)) for s in (1, -1)] + [lash(.030, .04).aim((0, 1, 0)).move(.245, 0, .305), blob(.05, 2, '#9aa0ad', 'stone', 1).move(-.47, .06, .03), blob(.045, 2, '#b3a89c', 'stone', 2).move(-.46, -.065, .03), tube([(-.42, -.18, .01), (-.28, -.05, .14)], [.005, .006], 6, '#8a5a2a', 'wood'), ell(.010, .010, .018, 8, c='#ff8a3a').move(-.276, -.046, .150), ell(.006, .006, .010, 8, c='#ffe07a').move(-.279, -.050, .150)])
def weave_fish(L=.10, c1='#e8483e', c2='#ffd257', seed=0):
    out = []; n = 5; w = L * .118                                       # diamond body from diagonal woven strips
    for i in range(n):
        for j in range(n): x = (i + j - n + 1) * w * .72; z = (i - j) * w * .72; k = (i + j) % 2; t = 1 - (abs(i + j - n + 1) / (n + .5)) ** 2; out.append(box(w * 1.02, L * .10 * t + .004, w * 1.02, .0014, c1 if k else c2, 'plain', seg=1).rot('y', 45).move(x, 0, z))
    b = join(out); X = w * .72 * n
    fin = [ribbon([(X * .86, 0, 0), (X * 1.25, 0, s * L * .14), (X * 1.62, 0, s * L * .34)], [L * .10, L * .16, L * .03], side=(0, 0, 1), th=.002, c=c1, sub=4, k=3) for s in (1, -1)] + [ribbon([(X * .05, 0, s * X * .92), (X * .35, 0, s * X * 1.18), (X * .62, 0, s * X * 1.24)], [L * .06, L * .13, L * .02], side=(0, 0, 1), th=.002, c=c2, sub=4, k=3) for s in (1, -1)]; head = [prism([(-X * 1.22, 0), (-X * .72, -X * .34), (-X * .52, 0), (-X * .72, X * .34)], L * .085, .002, c1).rot('x', 90)] + [ell(L * .034, L * .014, L * .034, 10, c='#fffaf0').move(-X * .78, s * L * .046, X * .10) for s in (1, -1)] + [ell(L * .017, L * .010, L * .017, 8, c='#2a1716').move(-X * .79, s * L * .057, X * .10) for s in (1, -1)]
    return join([b] + fin + head)
@prop('woven_fish_mobile', 'ปลาตะเพียนใบลาน', 'Woven palm-leaf fish mobile', .0020, ao=.35)
def _():
    out = [weave_fish(.17).move(0, 0, .30), torus(.012, .003, 14, 6, '#c9973f').rot('x', 90).move(0, 0, .52), tube([(0, 0, .39), (0, 0, .51)], .0015, 5, '#f4efe2'), box(.050, .050, .004, .0015, '#ffd257').rot('z', 45).move(0, 0, .44)]; C = [('#ffa53a', '#fff1c0'), ('#3aa65a', '#ffd257'), ('#3a86c8', '#ffd257'), ('#ff7a9a', '#fff1c0'), ('#e8483e', '#ffd257')]
    out.append(tube([(-.15, 0, .19), (0, 0, .200), (.15, 0, .19)], .0028, 6, '#c9973f', 'bamboo', sub=5)); out.append(tube([(0, 0, .22), (0, 0, .20)], .0015, 5, '#f4efe2'))
    for k in range(5): x = (k - 2) * .072; z = .125 - .040 * (k % 2); out += [tube([(x, 0, .197 - abs(x) * .05), (x, 0, z + .025)], .0012, 5, '#f4efe2'), weave_fish(.062, *C[k]).rot('z', [20, -30, 0, 28, -18][k]).move(x, 0, z), ell(.0042, .0042, .0042, 6, c='#e0352f').move(x, 0, z + .036)]
    return join(out)
@prop('finger_snake', 'งูกินนิ้ว', 'Woven finger-trap snake', .0018)
def _():
    t = np.linspace(0, 1, 26); P = catmull([(-.10, .02, .013), (-.05, -.02, .014), (.0, .015, .014), (.05, -.012, .015), (.10, .0, .018)], 7); T, N, B = frames(P); n = 12; h = np.arange(n) / n * 2 * np.pi; r = np.interp(np.linspace(0, 1, len(P)), [0, .15, .85, 1], [.012, .0115, .0125, .0145]); X = P[:, None] + r[:, None, None] * (np.cos(h)[None, :, None] * N[:, None] + np.sin(h)[None, :, None] * B[:, None]); g = grid(X, cv=True, mat='plain'); nu = len(P) - 1; i, j = np.meshgrid(np.arange(nu), np.arange(n), indexing='ij'); k = ((i + j) // 1 % 2).ravel()[:len(g.f)]; g.c[k == 0] = col('#c9dd7a'); g.c[k == 1] = col('#5f9c3a'); g = outward(g); g.a[:] = 60
    return join([g, ell(.022, .017, .012, 16, c='#7fae3e', mat='leafplain').move(.122, 0, .020)] + [ell(.0045, .0035, .0050, 8, c='#ffd257').move(.128, s * .0115, .0275) for s in (1, -1)] + [ell(.0022, .002, .0028, 6, c='#2a1716').move(.131, s * .0135, .0285) for s in (1, -1)] + [ribbon([(.142, 0, .017), (.158, s * .003, .018), (.170, s * .010, .016)], [.004, .0035, .001], th=.0014, c='#e0352f', sub=4, k=3) for s in (1, -1)] + [torus(.0125, .0022, 14, 6, '#8a5a2a').aim((1, -.4, 0)).move(-.10, .02, .013)])
def tumbler(c, c2, s):
    b = lathe([(0, 0), (.022, .003), (.040, .016), (.046, .034), (.041, .054), (.030, .070), (.028, .073), (.033, .082), (.035, .096), (.030, .112), (.017, .123), (0, .127)], 28, c, 'gloss', (2, .12), 60., sub=2, crisp=True, cols=[c] * 5 + [c2, '#f6c79c', '#f6c79c', '#f6c79c', '#f6c79c', '#2b2026', '#2b2026']); f = [ell(.0036, .002, .0046, 8, c='#2a1716').move(x * .012, -.0342, .098) for x in (1, -1)] + [ell(.005, .0015, .0030, 8, c='#ff8f80').move(x * .020, -.0290, .0895) for x in (1, -1)] + [tube([(-.006, -.0350, .0885), (0, -.0352, .0868), (.006, -.0350, .0885)], .0011, 5, '#a8303a', sub=4), ell(.012, .012, .012, 12, c='#2b2026', mat='gloss').move(0, 0, .134), torus(.0085, .0030, 14, 6, '#ffd257').move(0, 0, .127)] + [ell(.0060, .0022, .0060, 10, c=c2).move(.0445 * math.sin(a), -.0445 * math.cos(a), .034) for a in (-.7, 0, .7)] + [ell(.0095, .0070, .0070, 8, c='#f6c79c').move(x * .034, -.024, .050) for x in (1, -1)]; return join([b] + f).scale(s)
@prop('tumbler_dolls', 'ตุ๊กตาล้มลุก', 'Tumbling dolls', .0022)
def _():
    one = tumbler
    return join([one('#e0352f', '#ffd257', 1.1).rot('y', 9).move(-.055, 0, 0), one('#2f8f6f', '#ffe9b0', .92).rot('y', -16).move(.050, -.022, .002), one('#8d4fb8', '#ffc0d0', .74).rot('y', 5).move(.012, -.082, 0)])
@prop('toy_kitchen', 'หม้อข้าวหม้อแกง (เล่นขายของ)', 'Toy clay kitchen set', .0022)
def _():
    st = lathe([(0, .006), (.048, 0), (.052, .008), (.056, .050), (.066, .066), (.066, .072), (.054, .072), (.046, .058), (.0, .040)], 28, '#d98a5a', 'clay', (2, .15), 45., cols=['#d98a5a'] * 6 + ['#6b3a2a'] * 3, crisp=True); mouth = box(.040, .024, .026, .008, '#3a1c16').move(0, -.050, .022); fire = [ell(.008, .008, .014, 8, c=c).move(x, y, .062) for x, y, c in ((0, 0, '#ff8a3a'), (.016, .008, '#ffc83d'), (-.014, -.006, '#ffc83d'))]; prongs = [box(.014, .020, .020, .005, '#c97a4a', 'clay').move(0, .056, .076).rot('z', a) for a in (0, 120, 240)]; P = gpot(.046).move(0, 0, .082); lid = lathe([(.036, 0), (.037, .003), (.024, .011), (.010, .014), (.006, .018), (.010, .024), (.006, .028), (0, .028)], 20, '#e09a6a', 'clay', sub=2).move(0, 0, .154)
    wok = lathe([(0, 0), (.020, .001), (.040, .012), (.050, .026), (.047, .027), (.036, .015), (0, .005)], 24, '#4a4650', 'gloss').move(.125, -.03, 0); eg = [lathe([(0, .0058), (.017, .0056), (.021, .008), (0, .0095)], 14, '#fffdf2').move(.128, -.032, .002), ell(.0078, .0078, .0055, 10, c='#ffb52e').move(.126, -.032, .012)]; mor = lathe([(0, 0), (.026, 0), (.028, .006), (.019, .016), (.030, .034), (.036, .056), (.031, .057), (.022, .036), (0, .026)], 22, '#c8743f', 'clay', sub=2).move(-.115, -.025, 0); pes = tube([(-.115, -.025, .036), (-.092, -.050, .092)], [.0085, .0055, .0065], 10, '#b9773c', 'wood', sub=4); plate = lathe([(0, .002), (.022, 0), (.036, .006), (.035, .008), (.021, .004), (0, .004)], 22, '#8fbf45', 'leafplain').move(.045, -.115, 0); food = [ell(.007, .006, .005, 8, c=c).move(.045 + x, -.115 + y, .008) for x, y, c in ((0, 0, '#e8483e'), (.013, .004, '#ffd257'), (-.010, .008, '#fff4dc'), (.002, -.013, '#ff8fa3'))]; spoon = [tube([(-.055, -.130, .006), (.0, -.150, .006)], .0032, 6, '#b9773c', 'wood'), ell(.011, .008, .004, 10, c='#8a5a2a', mat='shell').move(-.062, -.127, .006)]
    return join([st, mouth, P, lid, wok, mor, pes, plate] + fire + prongs + eg + food + spoon)
@prop('tin_car', 'รถกระป๋อง', 'Tin-can pull car', .0022)
def _():
    can = tube([(-.075, 0, .058), (.075, 0, .058)], .036, 26, '#e0352f', 'gloss', caps='flat', uv=(.15, 1)); out = [can] + [torus(.0365, .0028, 28, 6, '#d5d9e6', 'metal').aim((1, 0, 0)).move(x, 0, .058) for x in (-.074, .074)] + [cyl(.034, .002, 24, c='#e6eaf4', mat='metal').rot('y', 90).move(.0745, 0, .058), tube([(-.028, 0, .058), (.028, 0, .058)], .0368, 26, '#fff4dc', caps='flat'), prism(catmull([(-.016, 0, 0), (0, .013, 0), (.018, 0, 0), (0, -.013, 0)], 3, True)[:, :2], .004, .001, '#3a86c8').rot('x', 90).move(0, -.0365, .058), box(.052, .046, .022, .007, '#ffd257', 'gloss').move(-.012, 0, .100), box(.044, .048, .012, .003, '#8fd3ea', 'gloss').move(-.012, 0, .099)]
    for x in (-.046, .048):
        out.append(tube([(x, -.052, .024), (x, .052, .024)], .0035, 6, '#8a5a2a'))
        for s in (1, -1): out += [cyl(.0245, .010, 22, c='#4a4a55').rot('x', 90).move(x, s * .050 + .005, .0245), cyl(.0095, .012, 12, c='#ffd257').rot('x', 90).move(x, s * .050 + .006, .0245)]
    return join(out + [rope([(.078, 0, .050), (.12, -.01, .030), (.17, -.05, .006), (.21, -.03, .006), (.24, -.07, .006)], .0024, '#e9cf95', sub=5), torus(.012, .0028, 14, 6, '#e0352f').move(.248, -.080, .005)])
@prop('banana_boat', 'เรือกาบกล้วย', 'Banana-bark toy boat', .0024)
def _():
    n = 16; t = np.linspace(-1, 1, n); a = np.linspace(-1, 1, 9); w = .042 * np.sqrt(np.maximum(1 - np.abs(t) ** 2.8, 0)) + .003; O = np.stack([np.stack([np.full(9, t[i] * .13), a * w[i], .032 * np.abs(a) ** 2 + .050 * np.abs(t[i]) ** 4], 1) for i in range(n)]); I = O * [.97, .84, 1] + [0, 0, .006]; h = outward(grid(np.concatenate([O, I[:, ::-1]], 1), cv=True, c='#b9d873', mat='leafplain', a=45)).paint(lambda P: smooth(.020, .032, P[:, 2]) * .5, '#7fae3e'); mast = tube([(0, 0, .010), (0, 0, .20)], .0036, 7, '#c9973f', 'bamboo'); sail = ribbon([(.004, 0, .045), (.030, -.010, .10), (.022, -.004, .155), (.004, 0, .195)], [.10, .105, .072, .008], side=(1, .2, 0), th=.003, c='#5f9c3a', mat='leaf', sub=6, cup=.25); return join([h, mast, sail, tube([(-.122, 0, .055), (-.05, 0, .030), (.05, 0, .030), (.122, 0, .055)], .0028, 6, '#c9973f', 'bamboo', sub=5), ell(.013, .013, .015, 12, c='#ff8a3a').move(-.055, 0, .040), ell(.0062, .0062, .008, 8, c='#e0352f').move(-.055, 0, .056)] + [ell(.007, .007, .005, 8, c=c).move(.055 + .014 * math.cos(k * 1.26), .014 * math.sin(k * 1.26), .034) for k, c in enumerate(['#fff6e0', '#ff8fa3', '#fff6e0', '#ff8fa3', '#fff6e0'])])
def wot_m():
    out = []; n = 9
    for k in range(n): a = 2 * np.pi * k / n; L = .175 + .010 * k; out.append(tube([(.0225 * math.cos(a), .0225 * math.sin(a), .225 - L), (.0225 * math.cos(a), .0225 * math.sin(a), .225)], .0078, 9, mix('#e3c67a', '#c98d45', k / n), 'bamboo', caps='flat')); out.append(cyl(.0052, .001, 8, c='#4a2c1c').move(.0225 * math.cos(a), .0225 * math.sin(a), .2252))
    return join(out + [tube([(0, 0, -.045), (0, 0, .225)], .0145, 12, '#c98d45', 'bamboo'), ell(.0165, .0165, .017, 14, c='#2b2026', mat='gloss').move(0, 0, .234), torus(.0315, .0034, 26, 6, '#e0352f').move(0, 0, .165), torus(.0315, .0034, 26, 6, '#e0352f').move(0, 0, .085)])
@prop('wot', 'โหวด', 'Wot, Isaan pan pipe', .0020)
def _(): return wot_m().rot('x', 82).rot('z', 40).ground()
@prop('kradong', 'กระด้ง (ผีนางด้ง)', 'Winnowing tray', .0032)
def _():
    d = lathe([(0, .010), (.19, .012), (.225, .022), (.235, .040), (.228, .042), (.215, .026), (.18, .018), (0, .016)], 36, '#e0bd7a', 'weave', (6, .2), 50.); u = d.fp(); d.uv = u[..., :2] / .22; rim = join([torus(.234, .0085, 44, 8, '#c98d45', 'bamboo').move(0, 0, z) for z in (.034, .046)] + [lash(.013, .018, '#7a4a28', 3).aim((0, 1, 0)).move(.236, 0, .040).rot('z', k * 45) for k in range(8)]); fl = [ell(.0072, .0072, .006, 8, c=c).move(.16 * math.cos(a), .16 * math.sin(a), .022) for a, c in zip(np.linspace(0, 6.28, 14, endpoint=False), ['#ffffff', '#ffc83d'] * 7)]; return join([d, rim] + fl)
@prop('eggs_nest', 'ไข่กา (กาฟักไข่)', 'Pretend crow eggs', .0024)
def _(): return join([ell(.034, .034, .043, 18, c=mix('#f6ead2', '#d6e6dc', k / 6), mat='gloss').rot('x', a).rot('z', b).move(x, y, .034) for k, (x, y, a, b) in enumerate(((0, 0, 60, 20), (.078, .02, 80, 100), (-.072, .030, 70, 200), (.03, .080, 85, 300), (-.045, -.062, 75, 50), (.045, -.066, 82, 150)))])
@prop('watermelons', 'แตงโม (ขายแตงโม)', 'Watermelons', .0032)
def _():
    from .sdf import split
    def melon(r): return split(sphere(r, 32, 18, c='#4f9e3f', mat='gloss'), lambda P: .15 - np.sin(np.arctan2(P[:, 1], P[:, 0]) * 8 + 1.1 * np.sin(P[:, 2] / r * 7)), c='#235c33').scale(1, 1, .93)
    m = melon(.115).rot('x', 24).move(-.06, .03, .108); st = tube([(-.06, -.012, .208), (-.052, -.028, .228), (-.032, -.030, .234)], [.006, .004, .003], 7, '#7a8a3a', sub=4); a = np.linspace(-.02, np.pi + .02, 26); sl = lambda r, th, c, y, mat='plain': prism(np.c_[r * np.cos(-a), r * np.sin(-a)], th, .003, c, mat=mat).rot('x', 90).move(0, y, .118)
    s = join([sl(.115, .046, '#3a7d3a', 0, 'gloss'), sl(.106, .049, '#f3f7d8', 0), sl(.097, .052, '#ff5a5f', 0)] + [ell(.0045, .0018, .0068, 7, c='#2a1716').move(r * math.cos(-t), sd * .0265, .118 + r * math.sin(-t)) for sd in (1, -1) for r, t in ((.075, .4), (.078, .9), (.080, 1.45), (.078, 2.0), (.072, 2.6), (.050, .8), (.052, 1.7), (.048, 2.35), (.028, 1.2))]).rot('x', -8).rot('z', 20).move(.13, -.085, .004); return join([m, st, s])
@prop('fish_trap', 'ไซดักปลา (โพงพาง)', 'Bamboo fish trap', .0028)
def _():
    out = []; R_ = lambda t: .075 * (1 - .75 * t ** 3) + .010; n = 18; t = np.linspace(0, 1, 9)
    for k in range(n): a = 2 * np.pi * k / n; out.append(tube([(x * .46 - .23, R_(x) * math.cos(a), R_(x) * math.sin(a) + .092) for x in t], .0030, 5, '#d9b060' if k % 2 else '#c99a4a', 'bamboo'))
    out += [torus(R_(x), .0042, 30, 6, '#a87836', 'bamboo').aim((1, 0, 0)).move(x * .46 - .23, 0, .092) for x in (0, .16, .32, .48, .64, .80)] + [lash(.026, .03, '#8a5a2a', 4).aim((1, 0, 0)).move(.205, 0, .092)]
    for k in range(14): a = 2 * np.pi * k / 14; out.append(tube([(-.228, .078 * math.cos(a), .092 + .078 * math.sin(a)), (-.12, .020 * math.cos(a), .092 + .020 * math.sin(a))], .0022, 4, '#e3c67a', 'bamboo'))
    return join(out + [weave_fish(.0001).move(0, 0, 0)][:-1])
@prop('earth_drum', 'กลองดิน', 'Earth drum', .0026)
def _(): return join([lathe([(0, -.0), (.058, .002), (.075, .018), (.090, .024), (.115, .012), (.150, 0)], 30, '#b98658', 'dirt', (3, .2), 60., cols=['#4a2e22', '#6b4630', '#b98658', '#c69a6a', '#c69a6a'], crisp=True).flip(), lathe([(0, .026), (.082, .026), (.084, .030), (0, .032)], 28, '#d9b27c', 'bamboo')] + [tube([(-.22, 0, .10), (.22, 0, .10)], .0032, 6, '#e3c67a', 'rope', sub=4)] + [between(tube([(0, 0, 0), (0, 0, .15)], .0095, 8, '#b9773c', 'wood'), (s * .22, 0, 0), (s * .22, 0, .14)) for s in (1, -1)] + [tube([(0, 0, .030), (0, 0, .10)], .0045, 7, '#c98d45', 'bamboo'), between(tube([(0, 0, 0), (0, 0, .24)], .0075, 8, '#b9773c', 'wood'), (.02, -.20, .010), (.18, -.10, .016)), ell(.016, .016, .016, 10, c='#e8483e', mat='cloth').move(.188, -.096, .020)])
@prop('rice_mortar', 'ครกตำข้าว', 'Wooden rice mortar with pestles', .0040)
def _(): return join([lathe([(0, 0), (.150, 0), (.158, .012), (.145, .06), (.105, .13), (.120, .19), (.170, .30), (.178, .345), (.168, .352), (.150, .345), (.110, .24), (0, .20)], 32, '#b5713a', 'wood', (3, .4), 45., sub=2).swapuv()] + [between(tube([(0, 0, 0), (0, 0, .30), (0, 0, .46), (0, 0, .76)], [.032, .026, .016, .024], 12, '#d99a55', 'wood', sub=5), a, b) for a, b in (((.02, .03, .235), (.30, .10, .86)), ((-.03, -.01, .235), (-.32, -.02, .86)))] + [torus(.176, .009, 36, 8, '#8a4e2a').move(0, 0, .305)])
@prop('swing', 'โล้ชิงช้า', 'Rope-and-plank swing', .0036)
def _(): return join([box(.42, .13, .026, .009, '#d08a48', 'wood').move(0, 0, .30)] + [rope([(s * .175, 0, .30), (s * .175, 0, 1.75)], .0115, '#e2bf7c', sub=10) for s in (1, -1)] + [knot(.022, '#e2bf7c').move(s * .175, 0, .275) for s in (1, -1)])
