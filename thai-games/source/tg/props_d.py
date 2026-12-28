"""Set pieces: diorama bases, courts and chalk lines, ropes in their in-play shapes, nets, rings, frames, water."""
from .geo import *
from . import sdf
from .props_a import lash, bamboo, between, heap
from .env_b import post, beam, planks, DARK, TEAK, TEAK2
REG = {}
def prop(id, th, en, ol=.004, kind='set', ao=0., lol=None):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, lol=lol or ol, kind=kind, ao=ao, fn=f); return f
    return d
GRASS, DIRT, SOIL, SAND = '#a6d062', '#e8c793', '#b9835a', '#f6e0ae'
def rim(a, rx, ry, seed, n=2.5, amp=.028): k = (np.abs(np.cos(a)) ** n + np.abs(np.sin(a)) ** n) ** (-1 / n); w = 1 + amp * (np.sin(a * 3 + seed) + .6 * np.sin(a * 5 + seed * 2.1) + .35 * np.sin(a * 8 + seed * .7)); return rx * k * w * np.cos(a), ry * k * w * np.sin(a)
def wavy(p, seed, amp=.05): return amp * (np.sin(p[:, 0] * 4.1 + seed) * np.cos(p[:, 1] * 3.7 + seed * 1.3) + .5 * np.sin(p[:, 0] * 9.3 + p[:, 1] * 7.7 + seed))
def planar(m, s): r = m.copy(); P = r.fp(); k = np.abs(P[..., 2].max(1) - P[..., 2].min(1)) < .2; r.uv = np.where(k[:, None, None], P[..., :2] / s, r.uv); return r
def island(rx, ry, kind='dirt', seed=1, patch=.80, h=.42, c=GRASS, water=False, dirt=DIRT):
    """Rounded island: textured top at z=0 with a crisp worn patch, grass lip hanging over layered soil."""
    N = 96; a = np.linspace(0, 2 * np.pi, N, endpoint=False); X, Y = rim(a, rx, ry, seed); ks = np.r_[0, np.linspace(.12, .955, 11)]; ring = lambda k, z, g=0.: np.stack([X * k, Y * k, z + g * np.ones(N)], 1); hang = .035 + .045 * np.abs(np.sin(a * 11 + seed)) ** .7 + .025 * np.abs(np.sin(a * 17 + seed * 3)); topm = {'sand': 'dirt'}.get(kind, 'grass'); tc = SAND if kind == 'sand' else c
    top = grid(np.stack([ring(k, 0) for k in ks]), cv=True, c=tc, mat=topm, a=60); top = top if np.cross(top.v[top.f[-1][1]] - top.v[top.f[-1][0]], top.v[top.f[-1][2]] - top.v[top.f[-1][0]])[2] > 0 else top.flip()
    if patch and kind in ('dirt', 'path'):
        g = (lambda p: np.hypot(p[:, 0] / (rx * patch), p[:, 1] / (ry * patch)) - 1 + wavy(p, seed)) if kind == 'dirt' else (lambda p: (np.abs(p[:, 1] - .12 * np.sin(p[:, 0] * 1.6 + seed)) - ry * patch * .5) / rx + wavy(p, seed, .03)); top = sdf.split(top, lambda p: g(p) - .035, c=mix(c, dirt, .52), mat='grass'); top = sdf.split(top, g, c=dirt, mat='dirt')
    top = planar(top, 1.5); lip = grid(np.stack([ring(.955, 0), ring(.982, -.006), ring(1., -.028), ring(1.004, -.055), ring(1., 0, 0) * [1, 1, 0] + np.c_[0 * a, 0 * a, -.055 - hang], ring(.975, 0) * [1, 1, 0] + np.c_[0 * a, 0 * a, -.05 - hang]]), cv=True, c=mix(tc, '#5f9c3d' if kind != 'sand' else '#e2b877', .35), mat='plain', a=60)
    zs = [(.980, -.04), (.985, -.13), (.965, -.15), (.970, -.25), (.945, -.27), (.93, -h + .05), (.88, -h), (.0, -h)]; side = grid(np.stack([ring(k * (1 + .010 * np.sin(j * 9.)), z) for j, (k, z) in enumerate(zs)]), cv=True, mat='dirt', cols=[col(x) for x in (SOIL, SOIL, SOIL, '#a57048', '#a57048', '#8d5c40', '#8d5c40', '#8d5c40')], crisp=True, a=40, U=[0, .1, .12, .22, .24, .4, .45, 1], V=np.linspace(0, 8, N + 1))
    up_ = lambda m: m if vol(join([m])) >= 0 else m.flip(); fix = lambda m: m if ((np.cross(m.v[np.where(m.f < 0, m.f[:, :1], m.f)][:, 1] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]]) * (m.v[m.f[:, 0]] * [1, 1, 0])).sum() > 0) else m.flip()
    q = np.random.default_rng(seed); st = []
    for k in range(9): b = q.random() * 6.28; i = int(b / 6.2832 * N) % N; z = -.17 - .18 * q.random(); st.append(blob(.030 + .03 * q.random(), 1, ['#cbb29a', '#d9c4a6', '#a88f86'][k % 3], 'stone', k).scale(1.2, 1.2, .8).move(X[i] * .955, Y[i] * .955, z))
    return join([top, fix(lip), fix(side)] + st)
for nm, (rx, ry, kd, sd, pt, th, en) in {'base_dirt_s': (1.25, 1.05, 'dirt', 2, .74, 'ฐานลานดินเล็ก', 'Small playground island'), 'base_dirt_m': (1.85, 1.45, 'dirt', 5, .78, 'ฐานลานดินกลาง', 'Medium playground island'), 'base_dirt_l': (2.6, 1.95, 'dirt', 9, .80, 'ฐานลานดินใหญ่', 'Large playground island'),
    'base_grass_s': (1.25, 1.05, 'grass', 3, 0, 'ฐานสนามหญ้าเล็ก', 'Small lawn island'), 'base_grass_m': (1.85, 1.45, 'grass', 4, 0, 'ฐานสนามหญ้ากลาง', 'Medium lawn island'), 'base_grass_l': (2.6, 1.95, 'grass', 7, 0, 'ฐานสนามหญ้าใหญ่', 'Large lawn island'), 'base_path_l': (2.6, 1.75, 'path', 6, .86, 'ฐานทางดิน', 'Dirt-road island'), 'base_sand_m': (1.95, 1.5, 'sand', 8, 0, 'ฐานหาดทราย', 'Beach island')}.items():
    REG[nm] = dict(id=nm, th=th, en=en, ol=.007, kind='base', ao=0, fn=(lambda rx=rx, ry=ry, kd=kd, sd=sd, pt=pt: island(rx, ry, kd, sd, pt)))
def waterblock(rx, ry, seed=1, bank=None, h=.42):                          # clear block of water on a sand bed; bank = y where the grassy shore starts
    N = 96; a = np.linspace(0, 2 * np.pi, N, endpoint=False); X, Y = rim(a, rx, ry, seed); ring = lambda k, z: np.stack([X * k, Y * k, z + 0 * a], 1); deep, mid_, sh = '#2f9fb4', '#4fc0c4', '#9fe3d2'
    top = grid(np.stack([ring(k, -.05) for k in np.r_[0, np.linspace(.08, 1., 16)]]), cv=True, c=mid_, mat='water', a=180); top = top if np.cross(top.v[top.f[-1][1]] - top.v[top.f[-1][0]], top.v[top.f[-1][2]] - top.v[top.f[-1][0]])[2] > 0 else top.flip(); shore = (lambda p: bank + .10 * np.sin(p[:, 0] * 1.9 + seed) + .05 * np.sin(p[:, 0] * 4.3) - p[:, 1]) if bank is not None else (lambda p: 9 + 0 * p[:, 0]); top = top.tint(lambda p: (mix(sh, '#ffffff', 0) * (1 - (t := smooth(.0, .75, shore(p)))[:, None]) + col(mid_) * t[:, None]) / col(mid_)); top = top.paint(lambda p: smooth(.9, 1.9, shore(p)) * .6, deep) if bank is not None else top.paint(lambda p: smooth(.7, .1, np.hypot(p[:, 0] / rx, p[:, 1] / ry)) * .45, deep)
    side = grid(np.stack([ring(1., -.05), ring(1.002, -.07), ring(.995, -.16), ring(.985, -h + .12), ring(.985, -h + .11), ring(.975, -h + .03), ring(.93, -h), ring(0, -h)]), cv=True, cols=[col(x) for x in ('#d9fbf2', '#5fcaca', '#3fb0bd', '#2f93ab', '#f0d79c', '#dcb877', '#dcb877', '#dcb877')], crisp=True, a=60); s = side.v[side.f[:, 0]]; nrm = np.cross(side.v[np.where(side.f < 0, side.f[:, :1], side.f)][:, 1] - s, side.v[side.f[:, 2]] - s); side = side if (nrm * s * [1, 1, 0]).sum() > 0 else side.flip(); out = [top, side]
    if bank is not None:
        ks = np.r_[0, np.linspace(.08, .96, 16)]; g = grid(np.stack([ring(k, 0) for k in ks] + [ring(.985, -.012), ring(1.005, -.05), np.c_[X * 1.005, Y * 1.005, -.10 - .05 * np.abs(np.sin(a * 11 + seed)) ** .7], ring(.99, -.24)]), cv=True, c=GRASS, mat='grass', a=60); g = g if np.cross(g.v[g.f[40][1]] - g.v[g.f[40][0]], g.v[g.f[40][2]] - g.v[g.f[40][0]])[2] > 0 else g.flip(); g = sdf.split(g, lambda p: shore(p) + .0, keep='in'); hgt = lambda v: np.c_[v[:, :2], np.where(v[:, 2] > -.02, v[:, 2] - .13 * (1 - smooth(.0, .22, -shore(v))), v[:, 2])]; g = g.map(hgt); g = sdf.split(g, lambda p: np.where(p[:, 2] > -.35, -shore(p) - .20 + .4 * wavy(p, seed, .08), 1.), c=SAND, mat='dirt'); g = planar(g, 1.5); lipm = g.fp()[:, :, 2].min(1) < -.09; g.c[lipm] = np.where(np.abs(g.c[lipm] - col(GRASS)).max(-1, keepdims=True) < .02, mix(GRASS, '#5f9c3d', .35), g.c[lipm]); out.append(g)
        x = np.linspace(-rx * .97, rx * .97, 80); f0 = np.stack([x, bank + .10 * np.sin(x * 1.9 + seed) + .05 * np.sin(x * 4.3)], 1); ins = lambda p: (np.abs(p[:, 0] / rx) ** 2.5 + np.abs(p[:, 1] / ry) ** 2.5) < .93
        for off, w in ((-.035, .050), (-.15, .018)):
            y = f0[:, 1] + off + .018 * np.sin(x * 7 + off * 40); ww = w * (.7 + .5 * np.sin(x * 5.1 + 2 + off * 30) ** 2); P = np.stack([np.stack([x, y - ww / 2, np.full(80, -.044)], 1), np.stack([x, y + ww / 2, np.full(80, -.044)], 1)]); k = ins(np.c_[x, y]); P = P[:, k]; f = grid(P, c='#ffffff', mat='foam', a=180); out.append(f if np.cross(f.v[f.f[0][1]] - f.v[f.f[0][0]], f.v[f.f[0][2]] - f.v[f.f[0][0]])[2] > 0 else f.flip())
    return join(out)
@prop('base_water_m', 'ฐานน้ำ', 'Open-water block', .007, 'base')
def _(): return waterblock(1.95, 1.45, 3)
@prop('base_river_l', 'ฐานริมคลอง', 'Canal-side block', .007, 'base')
def _(): return waterblock(2.9, 1.8, 4, bank=.75)
@prop('base_deck', 'ฐานชานบ้าน', 'House-deck base', .006, 'base')
def _(): return planks(-1.35, 1.35, -1.05, 1.05, 0, .19, seed=8) + join([beam(V3(-1.40, y, -.12), V3(1.40, y, -.12), .10, .14, DARK) for y in (-.92, 0, .92)] + [post(x, y, -.08, .08).move(0, 0, -.38) if False else tube([(x, y, -.46), (x, y, -.1)], .075, 10, '#a8683a', 'wood', caps='flat') for x in (-1.2, 0, 1.2) for y in (-.88, .88)])
@prop('deck_long', 'ชานริมน้ำ', 'Long river deck', .008, 'base')
def _(): return planks(-4.0, 4.0, -2.0, 2.0, 0, .19, seed=8) + join([beam(V3(-4.05, y, -.12), V3(4.05, y, -.12), .10, .14, DARK) for y in (-1.85, -.6, .6, 1.85)] + [tube([(x, y, -1.1), (x, y, -.1)], .085, 12, '#a8683a', 'wood', caps='flat') for x in (-3.8, -1.9, 0, 1.9, 3.8) for y in (-1.78, 0, 1.78)])
def V3(*a): return np.array(a, float)
# lines --------------------------------------------------------------------------------------------------------------------------
CH = '#fffaf0'
def chalk(P, w=.034, closed=False, c=CH, seed=0):
    P = np.asarray(P, float); P = np.c_[P[:, :2], np.zeros(len(P))]; L = lens(P, closed)[-1]; n = max(2, int(L / .05)); Q = np.concatenate([P, P[:1]]) if closed else P; l = lens(Q); s = np.linspace(0, l[-1], n + 1); X = np.stack([np.interp(s, l, Q[:, i]) for i in range(3)], 1); T = nz(np.gradient(X, axis=0)); N = np.c_[-T[:, 1], T[:, 0], 0 * s]; q = np.random.default_rng(seed); w_ = w * (.80 + .35 * q.random(n + 1)); w_[-1] = w_[0] if closed else w_[-1]; j = q.normal(size=n + 1) * .003; j[-1] = j[0] if closed else j[-1]
    g = grid(np.stack([X + N * (j + w_ / 2)[:, None], X + N * (j - w_ / 2)[:, None]]), c=c, mat='decal', a=180); g = g if np.cross(g.v[g.f[0][1]] - g.v[g.f[0][0]], g.v[g.f[0][2]] - g.v[g.f[0][0]])[2] > 0 else g.flip(); return g.move(0, 0, .0035)
for nm, r in (('ring_s', .45), ('ring_m', .80), ('ring_l', 1.25)): REG[nm] = dict(id=nm, th='วงกลมบนพื้น', en=f'Chalk ring r={r}', ol=0, kind='line', ao=0, fn=(lambda r=r: chalk(circle(r, 60), closed=True)))
@prop('line_2m', 'เส้นบนพื้น', 'Chalk line, 2 m', 0, 'line')
def _(): return chalk([(-1, 0), (1, 0)])
@prop('toey_court', 'สนามเตย (ตี่ล่องหน)', 'Toey grid court', 0, 'line')
def _(): return join([chalk([(-1.5, y), (1.5, y)], seed=k) for k, y in enumerate((-1., 0, 1.))] + [chalk([(x, -1.), (x, 1.)], seed=k + 5) for k, x in enumerate((-1.5, -.5, .5, 1.5))])
@prop('ti_court', 'สนามตี่จับ', 'Ti chap court', 0, 'line')
def _(): return chalk([(-1.7, -1.05), (1.7, -1.05), (1.7, 1.05), (-1.7, 1.05)], closed=True) + chalk([(0, -1.05), (0, 1.05)], .05)
@prop('home_square', 'บ้าน (หลักสี่มุม)', 'Home square', 0, 'line')
def _(): return chalk([(-.3, -.3), (.3, -.3), (.3, .3), (-.3, .3)], closed=True)
# ropes in play --------------------------------------------------------------------------------------------------------------------
@prop('rope_arc', 'เชือกแกว่ง', 'Swinging rope, 2.2 m span', .0020, 'set')
def _(): x = np.linspace(-1, 1, 25); return rope(np.c_[x * 1.1, 0 * x, -.60 * (1 - x ** 2) ** .8], .0085, '#f0d9a4', '#e8483e', pitch=7)
@prop('band_line', 'หนังยางขึงตึง', 'Stretched band rope, 1.6 m', .0014, 'set')
def _():
    L = 1.6; n = 24; cs = ['#e8483e', '#ffc83d', '#3aa65a', '#3a86c8', '#ff8fb0']; return join([torus(.040, .0055, 18, 6, cs[k % 5]).scale(1.0, .34, 1).rot('x', 90 * (k % 2)).move(-L / 2 + (k + .5) * L / n, 0, 0) for k in range(n)])
@prop('string', 'เชือกป่าน (ยืดได้)', 'Unit string along +Z (scale Z)', 0, 'set')
def _(): return tube([(0, 0, 0), (0, 0, 1)], .0022, 5, '#fffaf0', caps='flat')
@prop('leg_tie', 'ผ้ามัดขา', 'Leg tie (three-legged race)', .0022, 'set')
def _(): return tube(np.c_[circle(1, 24)[:, 0] * .085, circle(1, 24)[:, 1] * .046, 0 * circle(1, 24)[:, 0]], .014, 8, '#e8483e', 'cloth', closed=True, flat=1.) + ell(.018, .015, .018, 8, c='#e8483e', mat='cloth').move(0, -.056, 0) + join([ribbon([(0, -.058, 0), (s * .03, -.072, -.02), (s * .042, -.068, -.055)], [.012, .024, .020], side=(1, 0, .2), th=.004, c='#e8483e', mat='cloth', sub=3) for s in (1, -1)])
# frames ---------------------------------------------------------------------------------------------------------------------------
@prop('takraw_net', 'ตาข่ายตะกร้อ', 'Takraw net with bamboo posts', .0030, 'set')
def _():
    o = [bamboo(1.30, .030, '#d9b86a', 9, .30, k).move(0, y, -.04) for k, y in enumerate((-1.05, 1.05))]; ys = np.linspace(-1.02, 1.02, 23); zs = np.linspace(.62, 1.10, 7); sg = lambda y: -.035 * (1 - (y / 1.02) ** 2)
    o += [tube([(0, y, z + sg(y)) for y in ys[::2]], .0036, 4, '#fffaf0') for z in zs[1:-1]] + [tube([(0, y, zs[0] + sg(y)), (0, y, zs[-1] + sg(y))], .0036, 4, '#fffaf0') for y in ys]; o += [tube([(0, y, z + sg(y)) for y in ys[::2]], .013, 6, '#e8483e' if z > 1 else '#fffaf0', 'cloth') for z in (zs[0], zs[-1])]; return join(o + [lash(.034, .05, '#fffaf0').move(0, y, z) for y in (-1.05, 1.05) for z in (1.08, .60)])
@prop('nipa_ring', 'สังเวียนมวยตับจาก', 'Nipa-leaf boxing ring', .0045, 'set')
def _():
    o = []; q = np.random.default_rng(4); P = leafp(.20, .06, .02, 'plain', .5)
    for k in range(150): x, y = q.uniform(-1.05, 1.05, 2); a = q.random() * 6.28; o.append(inst(P, [(x, y, .012 + .02 * q.random())], [(math.cos(a), math.sin(a), 0)], [0, 0, 1], .55 + .3 * q.random(), mix('#c99a4a', '#e8c878', q.random())[None], mix('#d9b06a', '#f4dc9c', q.random())[None], [[0, 0, 1.]]))
    for x in (-1.15, 1.15):
        for y in (-1.15, 1.15): o += [bamboo(.95, .035, '#c9a04a', 9, .28, 3).move(x, y, -.04), ell(.045, .045, .045, 10, c='#e8483e', mat='cloth').move(x, y, .93)]
    for z, c in ((.34, '#e8483e'), (.58, '#fffaf0'), (.82, '#3a86c8')): o += [tube([(x0, y0, z), ((x0 + x1) / 2, (y0 + y1) / 2, z - .03), (x1, y1, z)], .011, 6, c, 'rope', sub=4) for x0, y0, x1, y1 in ((-1.15, -1.15, 1.15, -1.15), (1.15, -1.15, 1.15, 1.15), (1.15, 1.15, -1.15, 1.15), (-1.15, 1.15, -1.15, -1.15))]
    return join(o)
@prop('swing_frame', 'เสาชิงช้า', 'Bamboo swing frame', .0050, 'set')
def _(): return join([between(bamboo(2.05, .050, '#c9b05a', 10, .30, k), (x, s * .52, -.03), (x, 0, 1.92)) for k, (x, s) in enumerate(((-.85, 1), (-.85, -1), (.85, 1), (.85, -1)))] + [tube([(-1.05, 0, 1.90), (1.05, 0, 1.90)], .050, 10, '#c9a04a', 'bamboo')] + [lash(.075, .10).move(x, 0, 1.82) for x in (-.85, .85)])
@prop('swing_seat', 'ที่นั่งชิงช้า', 'Swing seat with ropes (pivot at top)', .0036, 'set')
def _(): return join([box(.44, .15, .026, .009, '#d08a48', 'wood').move(0, 0, -1.55)] + [rope([(s * .185, 0, -1.55), (s * .185, 0, 0)], .010, '#e2bf7c', pitch=8) for s in (1, -1)] + [ell(.020, .020, .024, 8, c='#e2bf7c').move(s * .185, 0, -1.578) for s in (1, -1)])
@prop('tree_stump', 'ตอไม้', 'Tree stump', .0050, 'set')
def _(): return cyl(.20, .30, 18, .02, '#9a7452', 'bark', (3, .5), .18, 'wood_end') + join([tube([(.12 * math.cos(a), .12 * math.sin(a), .08), (.24 * math.cos(a), .24 * math.sin(a), .02), (.32 * math.cos(a), .32 * math.sin(a), -.03)], [.07, .05, .02], 7, '#9a7452', 'bark', sub=3) for a in np.arange(5) * 1.2566])
@prop('small_tree', 'ต้นไม้ (โพรงกระรอก)', 'Little shade tree', .0070, 'nature', lol=.0032)
def _():
    from .env_a import foliage, timber, roots, GR
    T = timber([([(0, 0, -.05), (.02, 0, .5), (-.02, 0, .95)], [.13, .095, .085]), ([(0, 0, .85), (.22, 0, 1.2)], [.07, .04]), ([(0, 0, .85), (-.2, .05, 1.2)], [.07, .04])] + roots(5, .14, .16, 3), .030, .06, '#94705a', (2, .8)); c, l = foliage([(0, 0, 1.68, .55), (.40, .04, 1.45, .40), (-.42, 0, 1.47, .42), (.05, .34, 1.45, .38), (0, -.32, 1.38, .36)], .25, 1.55, GR, 31, w=.50); return T + c, l
@prop('mud_bowl', 'หลุมปลาไหล / บ่อโคลน', 'Mud puddle', .0, 'set')
def _(): a = np.linspace(0, 6.2832, 40, endpoint=False); r = .42 * (1 + .08 * np.sin(a * 3) + .05 * np.sin(a * 5 + 1)); return join([prism(np.c_[r * k * np.cos(a), r * k * np.sin(a) * .8], .004 + .003 * j, 0, c, mat='decal') for j, (k, c) in enumerate(((1.12, '#c79a68'), (1., '#8d6244'), (.82, '#a87a55')))])
@prop('splash', 'น้ำกระเซ็น', 'Water splash', .0030, 'fx')
def _():
    q = np.random.default_rng(3); a = np.arange(11) * .5712; o = [ribbon([(.12 * math.cos(x), .12 * math.sin(x), 0), (.19 * math.cos(x), .19 * math.sin(x), .13 + .10 * (k % 2)), (.27 * math.cos(x), .27 * math.sin(x), .17 + .16 * (k % 2))], [.10, .07, .006], side=(-math.sin(x), math.cos(x), 0), th=.012, c='#e4fbfa', mat='cloud', sub=4, cup=.4) for k, x in enumerate(a)]; return join(o + [ell(.017, .017, .021, 8, c='#eafcfc', mat='cloud').move(.32 * math.cos(x * 1.3), .32 * math.sin(x * 1.3), .22 + .22 * q.random()) for x in a[:8]] + [tube(circle(.30, 36, .004), .014, 6, '#ffffff', 'foam', closed=True, flat=.4, up=(1, 0, 0))])
@prop('foam_ring', 'ฟองน้ำรอบวัตถุ', 'Foam ring', 0, 'fx')
def _(): a = np.linspace(0, 6.2832, 49); w = 1 + .07 * np.sin(a * 5) + .05 * np.sin(a * 9); P = np.stack([np.c_[np.cos(a) * w * r, np.sin(a) * w * r, 0 * a] for r in (.86, 1.)]); g = grid(P, c='#ffffff', mat='foam', a=180); return g if np.cross(g.v[g.f[0][1]] - g.v[g.f[0][0]], g.v[g.f[0][2]] - g.v[g.f[0][0]])[2] > 0 else g.flip()
@prop('dust_puff', 'ฝุ่นฟุ้ง', 'Dust puffs', .0030, 'fx')
def _(): return join([ell(r, r, r * .85, 14, c='#f6e4c4', mat='cloud').move(x, y, r * .7) for x, y, r in ((0, 0, .055), (.07, .02, .040), (-.06, .015, .038), (.115, -.01, .024), (-.10, 0, .020))])
@prop('note_music', 'โน้ตเพลง', 'Song notes', .0040, 'fx')
def _(): n = lambda c: ell(.030, .012, .022, 14, c=c).rot('y', -20) + tube([(.026, 0, .008), (.026, 0, .125)], .0055, 6, c) + ribbon([(.026, 0, .125), (.055, 0, .105), (.066, 0, .070)], [.030, .022, .004], side=(0, 0, 1), th=.010, c=c, sub=4); return n('#e8483e').move(-.08, 0, 0) + n('#3a86c8').rot('y', 12).move(.08, 0, .06)
@prop('candy_board', 'กระดานแม่ค้า', 'Vendor tray', .0030, 'set')
def _(): return box(.46, .30, .02, .008, '#d9a45a', 'wood').move(0, 0, .02) + join([ell(.030, .030, .022, 12, c=c, mat='gloss').move(-.16 + .08 * (k % 5), -.07 + .14 * (k // 5), .042) for k, c in enumerate(['#ff8fa3', '#ffd257', '#a9d25a', '#ffa53a', '#fff4dc'] * 2)])
# in-play versions (origin = grip or body anchor) --------------------------------------------------------------------------------------
from .props_a import kala_one, stilt, sack_m, top_only, marble, takraw, tug_line, shell_half
from .props_b import krabi, staff, paddle as paddle_, shield_round
@prop('kala_worn', 'กะลา (กำลังเดิน)', 'Coconut shell with long cord', .0024, 'worn')
def _(): return kala_one(.52)
@prop('hoop_wheel', 'วงล้อ', 'Hoop, axle along X', .0030, 'worn')
def _(): R_ = .185; return join([tube(circle(R_, 48), .0135, 12, '#4a4a55', 'plain', closed=True), torus(R_ - .012, .0066, 48, 8, '#e8483e')] + [box(.012, .020, .008, .002, '#383842').move(R_ + .012, 0, 0).rot('z', k * 360 / 26) for k in range(26)]).rot('y', 90)
@prop('push_wheel', 'วงล้อไม้มีด้าม', 'Push-wheel disc, axle along X', .0026, 'worn')
def _():
    d = lathe([(0, -.016), (.105, -.016), (.115, -.010), (.115, .010), (.105, .016), (0, .016)], 32, '#d9924e', 'wood_end'); d.uv = d.fp()[..., :2] / .24 + .5; return join([d, cyl(.014, .075, 12, c='#7a4a28').move(0, 0, -.0375), torus(.116, .006, 40, 8, '#e8483e')] + [ell(.018, .018, .004, 14, c=c).move(.068 * math.cos(a), .068 * math.sin(a), s * .016) for s in (1, -1) for a, c in zip(np.arange(6) * 1.047, ['#e8483e', '#ffd257', '#3aa6a0'] * 2)]).rot('y', 90)
@prop('push_handle', 'ด้ามวงล้อ', 'Push-wheel fork, unit along +Z', .0026, 'worn')
def _(): return join([between(bamboo(.62, .011, seg=.17), (s * .028, 0, 0), (s * .006, 0, .60)) for s in (1, -1)] + [lash(.018, .03).move(0, 0, .57), tube([(-.075, 0, .605), (.075, 0, .605)], .011, 8, '#c9973f', 'bamboo')])
@prop('stick', 'ไม้ตี', 'Hitting stick', .0026, 'worn')
def _(): return tube([(0, 0, -.06), (0, 0, .16), (.004, 0, .46)], [.0150, .0155, .0180], 10, '#a5682f', 'wood', sub=5)
@prop('stick_long', 'ไม้พลอง', 'Quarterstaff, centred', .0026, 'worn')
def _(): return staff(1.05).move(0, 0, -.525)
@prop('krabi_held', 'กระบี่ (ถือ)', 'Krabi, grip at origin', .0024, 'worn')
def _(): return krabi().move(0, 0, -.055)
@prop('shield_held', 'โล่ (ถือ)', 'Round shield, grip at origin', .0028, 'worn')
def _(): return shield_round()
@prop('paddle_held', 'พาย (ถือ)', 'Paddle along +Z', .0028, 'worn')
def _(): return paddle_().rot('x', 90).move(0, .012, 0).rot('z', 0).scale(1.25)
@prop('sack_worn', 'กระสอบ (สวม)', 'Sack worn to the waist', .0032, 'worn')
def _(): return sack_m(.41)
@prop('tug_line', 'เชือกชักเย่อ (ตึง)', 'Tug rope, taut, 3.6 m', .0040, 'worn')
def _(): return tug_line(1.8)
@prop('top_one', 'ลูกข่าง (หมุน)', 'Single spinning top', .0020, 'worn')
def _(): return top_only('#e8483e', '#ffd257') if top_only.__code__.co_argcount >= 2 else top_only()
@prop('marble_one', 'ลูกแก้ว', 'Single marble', .0014, 'worn')
def _(): return ell(.017, .017, .017, 18, c='#3a9bd0', mat='gloss').move(0, 0, .017) + ell(.0172, .006, .0172, 14, c='#ffd257', mat='gloss').rot('z', 30).move(0, 0, .017)
@prop('pebble_one', 'หมาก/เบี้ย', 'Single jack stone', .0016, 'worn')
def _(): return blob(.015, 2, '#d9c4a8', 'stone', 3)
@prop('band_one', 'หนังยาง', 'Single rubber band', .0011, 'worn')
def _(): return torus(.026, .0026, 24, 6, '#e8483e')
@prop('blindfold_worn', 'ผ้าปิดตา (สวม)', 'Blindfold worn on the head', .0026, 'worn')
def _():
    a = np.linspace(0, 6.2832, 41)[:-1]; P = np.c_[.166 * np.cos(a), .014 + .160 * np.sin(a), .795 + .012 * np.sin(a)]; m = tube(P, .034, 10, '#ffffff', 'red_check', closed=True, flat=.26, up=(1, 0, 0), uv=(.45, .4)); return join([m, ell(.022, .018, .020, 10, c='#e8483e', mat='cloth').move(0, .182, .805)] + [ribbon([(s * .006, .185, .80), (s * .04, .215, .76), (s * .05, .21, .69)], [.02, .034, .030], side=(1, 0, .2), th=.005, c='#ffffff', mat='red_check', sub=4) for s in (1, -1)])
@prop('mongkol_worn', 'มงคล (สวม)', 'Mongkol headband, worn', .0022, 'worn')
def _(): a = np.linspace(0, 6.2832, 41)[:-1]; P = np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), .885 + .020 * np.sin(a)]; return join([rope(P, .012, '#e8483e', '#ffd257', pitch=7, closed=True, mat='cloth'), tube([(0, .160, .905), (0, .205, .93), (0, .235, .90)], [.012, .010, .005], 8, '#ffd257', 'cloth', sub=4)])
for q, nm in ((1, 'L'), (-1, 'R')):
    for cn, cc in (('red', '#e0352f'), ('blue', '#2f6fd0')): REG[f'glove_{cn}_{nm}'] = dict(id=f'glove_{cn}_{nm}', th='นวม (สวม)', en=f'Boxing glove, {cn}, {nm}', ol=.0026, kind='worn', ao=0, fn=(lambda q=q, cc=cc: join([ell(.043, .040, .046, 18, c=cc, mat='gloss').move(0, 0, 0), ell(.020, .018, .026, 12, c=cc, mat='gloss').move(-.004, 0, .036), tube([(-.066, 0, 0), (-.036, 0, 0)], [.030, .033], 14, '#fff4dc', 'cloth', caps='flat'), torus(.0325, .0045, 20, 6, cc).aim((1, 0, 0)).move(-.050, 0, 0)])))
for cn, cc in (('red', '#e8483e'), ('blue', '#3a6fd0'), ('yellow', '#ffc83d')): REG[f'held_cloth_{cn}'] = dict(id=f'held_cloth_{cn}', th='ผ้า (ถือ)', en=f'Hand cloth, {cn}', ol=.0024, kind='worn', ao=0, fn=(lambda cc=cc: join([ell(.017, .017, .017, 8, c=cc, mat='cloth'), ribbon([(0, 0, 0), (.02, .03, -.07), (-.01, .05, -.15), (.015, .08, -.22)], [.018, .055, .075, .085], side=(1, .1, 0), th=.005, c=cc, mat='cloth', sub=5), ribbon([(0, 0, 0), (-.01, -.02, .03), (.01, -.05, .045)], [.016, .03, .03], side=(1, 0, 0), th=.005, c=cc, mat='cloth', sub=4)])))
@prop('ski', 'ไม้เรือบก (ข้างเดียว)', 'Land-boat ski, single', .0036, 'worn')
def _():
    o = [box(.085, 1.62, .026, .010, '#d08a48', 'wood', uv=.5, div=2).move(0, 0, .013), box(.085, .10, .026, .010, '#e8483e', 'wood').rot('x', -22).move(0, -.845, .030)]
    for k in range(3): y = -.592 + k * .50; o.append(ribbon([(-.050, y, .010), (-.048, y - .004, .054), (0, y - .008, .088), (.048, y - .004, .054), (.050, y, .010)], .040, side=(0, 1, 0), th=.007, c=['#3a86c8', '#ffc83d', '#4fae5a', '#ff7a9a'][k], mat='cloth', sub=5))
    return join(o)
@prop('slingshot_held', 'หนังสติ๊ก (ยิง)', 'Slingshot drawn, grip at origin', .0022, 'worn')
def _(): return join([tube([(0, 0, -.055), (0, 0, .035)], [.0115, .012], 9, '#9a6a40', 'bark')] + [tube([(0, 0, .03), (s * .022, 0, .055), (s * .036, 0, .105)], [.011, .0095, .008], 8, '#9a6a40', 'bark', sub=4) for s in (1, -1)] + [tube([(s * .036, 0, .098), (0, .17, .092)], .0036, 6, '#e8b04a') for s in (1, -1)] + [box(.026, .014, .020, .004, '#6b3a2a').move(0, .172, .092)])
@prop('takraw_ring_high', 'ห่วงตะกร้อแขวน', 'Hanging takraw hoop on a pole', .0040, 'set')
def _():
    o = [bamboo(2.25, .038, '#c9b05a', 10, .32, 2).move(0, 0, -.05), tube([(0, 0, 2.05), (.45, 0, 2.12), (.62, 0, 2.02)], [.024, .018, .012], 8, '#c9a04a', 'bamboo', sub=5), tube([(.62, 0, 2.02), (.62, 0, 1.78)], .006, 5, '#fff4dc', 'rope')]
    for k, c in enumerate(('#e8483e', '#ffd257', '#3a86c8')): a = k * 2.0944; o.append(torus(.13, .010, 30, 8, c).rot('x', 90).move(0, -.115, 0).rot('z', k * 120).move(.62, 0, 1.63))
    zz = np.linspace(0, 1, 6); rr = .15 - .04 * zz
    for k in range(12): a = k * .5236; o.append(tube([(.62 + r * math.cos(a + z * .5), r * math.sin(a + z * .5), 1.51 - .26 * z) for r, z in zip(rr, zz)], .0030, 4, '#fff4dc')); o.append(tube([(.62 + r * math.cos(a - z * .5), r * math.sin(a - z * .5), 1.51 - .26 * z) for r, z in zip(rr, zz)], .0030, 4, '#fff4dc'))
    return join(o)
@prop('pot_line', 'ราวแขวนหม้อ', 'Hanging pot line', .0045, 'set')
def _():
    from .props_b import gpot
    o = [bamboo(1.75, .036, '#c9b05a', 9, .30, k).move(s * .85, 0, -.05) for k, s in enumerate((1, -1))] + [tube([(-.98, 0, 1.62), (.98, 0, 1.62)], .028, 8, '#c9a04a', 'bamboo')]
    for x, c in ((-.42, '#c96a3f'), (.42, '#c96a3f')): o += [tube([(x, 0, 1.62), (x, 0, 1.22)], .005, 5, '#fff4dc', 'rope'), gpot(.11).move(x, 0, 1.02)]
    return join(o)
@prop('pot_hang', 'หม้อแขวน', 'Clay pot hanging from a cord (pivot at top)', .0032, 'worn')
def _():
    from .props_b import gpot
    return join([tube([(0, 0, 0), (0, 0, -.42)], .005, 5, '#fff4dc', 'rope'), gpot(.115).move(0, 0, -.62)])
@prop('hinge_pole', 'ไม้กระทบ (ลำเดียว)', 'Clapping pole, single', .0032, 'worn')
def _(): return bamboo(1.9, .024, '#c9b05a', 9, .26, 3).move(0, 0, -.95).rot('x', 90)
@prop('pole_rest', 'หมอนรองไม้', 'Pole rest', .0032, 'worn')
def _(): return bamboo(.70, .030, '#b9a04a', 9, .2, 9).rot('y', 90).move(-.35, 0, .030)
@prop('crown', 'มงกุฎดอกไม้', 'Flower crown', .0022, 'worn')
def _():
    from .env_a import petal_flower
    a = np.linspace(0, 6.2832, 15)[:-1]; return join([petal_flower(['#fffaf0', '#ff8fb0'][k % 2], '#ffc83d', .034).aim((math.cos(x), math.sin(x), .8)).move(.146 * math.cos(x), .016 + .142 * math.sin(x), .892) for k, x in enumerate(a)])
@prop('home_tree_sign', 'ป้ายบ้าน', 'Home marker flag', .0030, 'set')
def _(): return bamboo(.75, .015, '#c9b05a', 8, .2, 4).move(0, 0, -.04) + shell(np.array([[(.012 + a * .22 * (1 - .9 * j), .015 * math.sin(a * 4), .70 - .16 * j) for a in np.linspace(0, 1, 5)] for j in (0, .5, 1)]), .005, '#ffc83d', 'cloth')

from .props_a import saba as saba_
from .props_b import gpot as gpot_
from . import props_c as PC
@prop('base_water_l', 'ฐานน้ำใหญ่', 'Open-water block, large', .007, 'base')
def _(): return waterblock(2.95, 1.55, 6)
@prop('saba_one', 'ลูกสะบ้า', 'Single saba seed', .0020, 'worn')
def _(): return saba_(c='#8c3a22').ground()
@prop('twig', 'ไม้หึ่งสั้น', 'Short tip-cat stick', .0024, 'worn')
def _(): return tube([(-.085, 0, 0), (.085, 0, 0)], [.004, .0125, .0125, .004], 9, '#d9a45a', 'wood', sub=5)
@prop('lime_one', 'มะนาว', 'Lime for pick-up sticks', .0018, 'worn')
def _(): return ell(.0215, .0215, .0225, 18, c='#8cc63f', mat='gloss') + ell(.004, .004, .003, 8, c='#5a7a28').move(0, 0, .0225)
@prop('smash_pot_small', 'หม้อดินใบเล็ก', 'Small clay target pot', .0026, 'worn')
def _(): return gpot_(.075)
@prop('pot_line_bare', 'ราวแขวนหม้อ (ราวเปล่า)', 'Hanging rail for pots', .0045, 'set')
def _(): return join([bamboo(1.75, .036, '#c9b05a', 9, .30, k).move(s * .85, 0, -.05) for k, s in enumerate((1, -1))] + [tube([(-.98, 0, 1.62), (.98, 0, 1.62)], .028, 8, '#c9a04a', 'bamboo')] + [lash(.045, .07, turns=4).aim((1, 0, 0)).move(s * .85, 0, 1.62) for s in (1, -1)])
@prop('pin_stick', 'ด้ามกังหัน', 'Pinwheel stick', .0022, 'worn')
def _(): return PC.pin_stick().move(0, 0, -.05)
@prop('pin_rotor', 'ใบกังหัน', 'Pinwheel rotor, axle along Y', .0022, 'worn')
def _(): return PC.pin_rotor()
@prop('copter_fly', 'กำหมุน (ลอย)', 'Bamboo copter in flight', .0020, 'worn')
def _():
    bl = join([ribbon([(0, 0, .185), (s * .035, 0, .187), (s * .085, 0, .190), (s * .125, 0, .190)], [.012, .024, .030, .022], side=(0, 1, s * .38), th=.0030, c='#e3c67a', mat='bamboo', sub=5) for s in (1, -1)]); return join([bl, tube([(0, 0, .02), (0, 0, .200)], .0048, 8, '#c9973f', 'bamboo'), ell(.010, .010, .012, 10, c='#e8483e').move(0, 0, .19)])
@prop('fish_one', 'ปลาตะเพียนใบลาน (ตัวเดียว)', 'Woven palm fish, single', .0020, 'worn')
def _(): return PC.weave_fish(.13)
for i_, (c_, d_, z_) in enumerate((('#e0352f', '#ffd257', 1.5), ('#2f8f6f', '#ffe9b0', 1.25), ('#8d4fb8', '#ffc0d0', 1.05))):
    REG[f'tumbler_{i_}'] = dict(id=f'tumbler_{i_}', th='ตุ๊กตาล้มลุก (ตัวเดียว)', en=f'Tumbler doll {i_ + 1}', ol=.0022, kind='worn', ao=.4, fn=(lambda c_=c_, d_=d_, z_=z_: PC.tumbler(c_, d_, z_)))
@prop('smoke_puff', 'ควัน', 'Cannon smoke puff', .0030, 'fx')
def _(): return join([blob(.09, 3, '#f4f2ee', 'cloud', 1, .10), blob(.07, 3, '#f4f2ee', 'cloud', 2, .10).move(.08, .02, .03), blob(.06, 3, '#f4f2ee', 'cloud', 3, .10).move(-.07, .01, .04), blob(.05, 3, '#f4f2ee', 'cloud', 4, .10).move(.02, -.02, .09)])
@prop('cow_horns', 'เขาวัว (สวม)', 'Cow horn headband, worn', .0024, 'worn')
def _():
    a = np.linspace(0, 6.2832, 41)[:-1]; o = [tube(np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), .880 + 0 * a], .008, 8, '#8a5a3a', closed=True)]
    for s in (1, -1): o += [tube([(s * .10, .0, .925), (s * .155, -.005, .955), (s * .175, -.012, 1.005), (s * .150, -.02, 1.045)], [.021, .018, .012, .003], 10, '#f3e3c0', sub=5), ribbon([(s * .135, .02, .87), (s * .175, .02, .865), (s * .215, .02, .845)], [.02, .045, .012], up=(0, -1, 0), th=.008, c='#b07a50', sub=5)]
    return join(o)
@prop('tiger_ears', 'หูเสือ (สวม)', 'Tiger-ear headband, worn', .0024, 'worn')
def _():
    a = np.linspace(0, 6.2832, 41)[:-1]; o = [tube(np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), .880 + 0 * a], .008, 8, '#e8822a', closed=True)]
    for s in (1, -1): o += [ell(.040, .016, .040, 16, c='#f09030').rot('y', s * 18).move(s * .092, .0, .955), ell(.024, .008, .024, 14, c='#fff1d8').rot('y', s * 18).move(s * .092, -.013, .953), box(.05, .012, .012, .004, '#3a2620').rot('y', s * 18).move(s * .098, .002, .986)]
    return join(o)
@prop('crow_wings', 'ผ้าคลุมกา (สวม)', 'Crow-crest headband, worn', .0024, 'worn')
def _():
    a = np.linspace(0, 6.2832, 41)[:-1]; o = [tube(np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), .880 + 0 * a], .010, 8, '#2e2c3a', closed=True), tube([(0, -.125, .885), (0, -.190, .880), (0, -.225, .860)], [.030, .022, .003], 10, '#ffb52e', sub=5)]
    for k in range(3): o.append(ribbon([(0, .06 + k * .03, .955 - k * .008), (0, .085 + k * .035, 1.00 - k * .012), (0, .115 + k * .04, 1.02 - k * .02)], [.022, .026, .004], side=(1, 0, 0), th=.005, c='#2e2c3a', sub=4))
    return join(o)
@prop('croc_hat', 'หมวกจระเข้ (สวม)', 'Crocodile headband, worn', .0024, 'worn')
def _():
    a = np.linspace(0, 6.2832, 41)[:-1]; o = [tube(np.c_[.150 * np.cos(a), .016 + .146 * np.sin(a), .880 + 0 * a], .010, 8, '#4f9e4a', closed=True), ribbon([(0, -.13, .885), (0, -.20, .885), (0, -.27, .880), (0, -.31, .885)], [.13, .105, .085, .070], side=(1, 0, 0), th=.022, c='#5fb052', mat='plain', sub=5)]
    for s in (1, -1): o += [ell(.026, .026, .026, 14, c='#5fb052').move(s * .055, -.115, .925), ell(.017, .012, .019, 12, c='#fffbe8', mat='gloss').move(s * .055, -.135, .930), ell(.007, .006, .012, 8, c='#2b2026').move(s * .055, -.146, .930)] + [prism([(-.008, 0), (.008, 0), (0, -.020)], .008, .001, '#fffbe8').rot('x', 90).move(s * (.052 - .010 * k * .5), -.17 - .035 * k, .876) for k in range(4)]
    return join(o)
def part(m, k): u = np.unique(m.f[k][m.f[k] >= 0]); r = np.full(len(m.v) + 1, -1); r[u] = np.arange(len(u)); return M(m.v[u], r[m.f[k]], m.uv[k], m.c[k], m.m[k], m.a[k], m.n[u])
@prop('tin_car_only', 'รถกระป๋อง (ไม่มีเชือก)', 'Tin-can car without string', .0022, 'worn')
def _():
    can = tube([(-.075, 0, .058), (.075, 0, .058)], .036, 26, '#e0352f', 'gloss', caps='flat', uv=(.15, 1)); m = PC.REG['tin_car']['fn'](); keep = m.fp().mean(1)[:, 0] < .083; return part(m, keep)
@prop('wot_up', 'โหวด (ตั้ง)', 'Wot pan pipe, upright', .0020, 'worn')
def _(): return PC.wot_m()
@prop('post_one', 'หลักไม้', 'Home post', .0032, 'set')
def _(): return bamboo(.95, .036, '#c9b05a', 9, .24, 6).move(0, 0, -.05) + ribbon([(-.04, -.012, .72), (0, -.045, .72), (.04, -.012, .72)], .05, side=(0, 0, 1), th=.006, c='#e8483e', mat='cloth', sub=4) + blob(.075, 3, '#b98658', 'dirt', 3, .12).scale(1, 1, .4)
