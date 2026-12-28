"""Hero scenes: wide village views with several games playing at once. Every scene is fn(t) -> item list, so it loops like the sets do."""
import math, numpy as np
from .geo import *
from . import stage as st, sdf
from .stage import Set, M4, rotm
from . import games, games2
G = games.G; SC = {}
def scene(id, th, en, **k):
    def w(fn): SC[id] = dict(id=id, th=th, en=en, fn=fn, **k); return fn
    return w
def noise(x, y, f=1., seed=0, o=3):                                         # smooth value noise, 0..1
    r = np.random.default_rng(seed); T = r.random((64, 64)); s = 0; a = 0; x, y = np.asarray(x, float), np.asarray(y, float)
    for k in range(o):
        X, Y = x * f * 2 ** k + 17.3 * k, y * f * 2 ** k + 9.1 * k; i, j = np.floor(X).astype(int), np.floor(Y).astype(int); u, v = X - i, Y - j; u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v); q = lambda a_, b_: T[a_ % 64, b_ % 64]
        s = s + .5 ** k * ((q(i, j) * (1 - u) + q(i + 1, j) * u) * (1 - v) + (q(i, j + 1) * (1 - u) + q(i + 1, j + 1) * u) * v); a += .5 ** k
    return s / a
def ground(H, C, x0, x1, y0, y1, d=.08, mat='grass', cuts=()):
    """Height field H(x,y) with colours C(x,y,z)->(n,n,3). cuts: (g(p)<0 inside, colour(x,y,z), material) give knife-sharp cel edges."""
    nx, ny = int((x1 - x0) / d), int((y1 - y0) / d); X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny), indexing='ij'); Z = H(X, Y); c = C(X, Y, Z); m = grid(np.stack([X, Y, Z], -1), a=180., cols=c, wld=False); q = m.fp().mean(1)
    m.m[:] = mid(mat)
    for g, c_, mt in cuts:
        m = sdf.split(m, g); P = m.fp(); k = g(P.mean(1)) < 0; q = P[k].reshape(-1, 3); m.c[k] = c_(q[:, 0], q[:, 1], q[:, 2]).reshape(-1, 4, 3); m.m[k] = mid(mt)
    P = m.fp(); m.uv = P[..., :2] * .45; return m if vup(m) else m.flip()
def vup(m): P = m.fp(); return np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0])[:, 2].mean() > 0
def play(gid, at, rz, t, T, sc=1., keep=(), ph=0., drop=(), names={}):
    """Items of a game without its base and dressing, moved into the scene. T = scene loop seconds."""
    g = G[gid]; s = Set((0, 0, 1, 1)); n = max(1, round(T / g['sec'])); g['fn'](s, (t * n + ph) % 1); A = M4(rotm(rz), (*at, 0)[:3] if len(at) == 2 else at, sc)
    return [(i[0], names.get(i[1], i[1]) if i[0] == 'k' else i[1], A @ i[2], *i[3:]) for k, i in enumerate(s.items) if (k >= getattr(s, 'nb', 1) or i[1] in keep) and i[1] not in drop]
class Sc:
    def __init__(s, H): s.I = []; s.H = H
    def p(s, id, x, y, rz=0, sc=1., z=None, R=None): s.I.append(('p', id, M4(rotm(rz, R), (x, y, float(s.H(np.array(x), np.array(y))) if z is None else z), sc)))
    def many(s, ids, pts, seed=0, lo=.8, hi=1.2):
        q = np.random.default_rng(seed)
        for x, y in pts: s.p(ids[int(q.integers(len(ids)))], x, y, q.random() * 360, lo + (hi - lo) * q.random())
def scatter(n, x0, x1, y0, y1, ok, seed=0, dmin=.0):
    q = np.random.default_rng(seed); P = q.random((n, 2)) * [x1 - x0, y1 - y0] + [x0, y0]; P = P[ok(P[:, 0], P[:, 1])]
    if dmin:
        K = []
        for p in P:
            if all((p[0] - k[0]) ** 2 + (p[1] - k[1]) ** 2 > dmin ** 2 for k in K): K.append(p)
        P = np.array(K)
    return P
def meadow(s, n, x0, x1, y0, y1, ok, seed=2, dmin=.4, fl=.60):
    P = scatter(n, x0, x1, y0, y1, ok, seed, dmin); k = noise(P[:, 0], P[:, 1], .42, seed + 40, 2) > fl; s.many(('grass_tuft_a', 'grass_tuft_b', 'grass_tuft_c', 'grass_tuft_b'), P[~k], seed); h = noise(P[:, 0], P[:, 1], .2, seed + 70, 1) > .5; s.many(('flowers_pink', 'flowers_pink', 'grass_tuft_b'), P[k & h], seed + 1, .8, 1.15); s.many(('flowers_white', 'flowers_white', 'grass_tuft_a'), P[k & ~h], seed + 1, .8, 1.15)
def clouds(s, y=46, seed=3, n=9, z=(9, 17), w=40, t=0.):
    q = np.random.default_rng(seed)
    for k in range(n): x = -w + 2 * w * (k + .6 * q.random()) / n; s.I.append(('p', 'cloud_' + 'abc'[int(q.integers(3))], M4(rotm(0), (x + math.sin(6.283 * t + k) * .12, y + 6 * q.random(), z[0] + (z[1] - z[0]) * q.random()), 1.5 + 1.3 * q.random())))
GR, GR2, DI, DI2, MUD = map(hexc, ('#8cc653', '#74b246', '#e7c48d', '#d2a56c', '#9a7a52'))
L3 = lambda a, b, k: a + (b - a) * np.asarray(k)[..., None]

# ---- 1. village yard -------------------------------------------------------------------------------------------------
def yard_mask(x, y): r = ((x - .1) / 6.0) ** 2 + ((y - .1) / 3.5) ** 2 + .55 * (noise(x, y, .42, 3) - .5); p = np.abs(x - 3.2 - 1.2 * np.sin(y * .35)) - .75 + .35 * (noise(x, y, .8, 5) - .5); return np.minimum(r - 1, np.where(y > 2, p, 9))
def yard_H(x, y): return .28 * noise(x, y, .22, 9) * smooth(0, 3, yard_mask(x, y)) - 1.25 * smooth(8.6, 9.7, y + .5 * np.sin(x * .5)) * (1 - smooth(16.0, 17.2, y + .5 * np.sin(x * .4 + 1))) + .4 * smooth(17, 24, y)
def grass_C(seed, tint=None, k=.0): t = None if tint is None else np.array(hexc(tint)); f = lambda x, y, z: L3(GR, GR2, smooth(.50, .56, noise(x, y, .9, seed))); return f if t is None else (lambda x, y, z: f(x, y, z) * (1 - k) + t * k)
dirt_C = lambda x, y, z: L3(DI, DI2, smooth(.60, .64, noise(x * .55, y, 1.1, 8)) * .55)
flat_C = lambda h: (lambda x, y, z: np.tile(hexc(h), (len(x), 1)))
def lip(mask, w=.13): return ((lambda p: mask(p[:, 0], p[:, 1]) - w - .10 * (noise(p[:, 0], p[:, 1], 1.7, 77, 2) - .5)), flat_C('#6fae40'), 'grass')          # darker turf rolling over the edge of bare earth
def bare(mask): return ((lambda p: mask(p[:, 0], p[:, 1])), dirt_C, 'dirt')
def sandy(z0, y0=-99, y1=99, c='#ead7a2'): return ((lambda p: np.where((p[:, 1] > y0) & (p[:, 1] < y1), p[:, 2] - z0 + .05 * (noise(p[:, 0], p[:, 1], 1.4, 88, 2) - .5), 1.)), flat_C(c), 'dirt')
@scene('village', 'ลานบ้านยามบ่าย', 'Village yard in the afternoon', T=9.6, cam=((3.1, -9.3, 3.2), (-.05, 1.3, 1.55), 27), light=('#fff9ea', '#eef0ff', '#d4ecf2', .46, 15, 58), sun=(48, -38), bg=('#5fb4e0', '#e4f2e8', .45), ground=dict(H=yard_H, C=grass_C(21), ext=(-30, 24, -9, 26), d=.09, cuts=(lip(yard_mask), bare(yard_mask), sandy(-.10, 6), sandy(-.24, 6, c='#d3b77f'))), water=(-31, 25, 7.4, 18.5, -.32), still=.62)
def _(t, T):
    s = Sc(yard_H); u = lambda *a, **k: s.I.extend(play(*a, t, T, **k))
    s.p('stilt_house', -7.4, 5.0, 38, 1.0); s.p('stilt_house_thatch', 9.4, 4.6, -40, .95); s.p('rain_tree', 1.2, 7.2, 20, .86); s.p('coconut_palm_tall', -11.6, 3.2, 40); s.p('coconut_palm', -10.9, 6.0, 200, 1.1); s.p('coconut_palm', 13.0, 3.0, 120, 1.1); s.p('banana_clump', 12.4, 1.2, 40, 1.05); s.p('banana_clump', -10.6, .2, 10, 1.); s.p('areca_palm', 6.6, 7.9, 0, 1.); s.p('mango_tree', -14.2, 1.8, 0, 1.1); s.p('bamboo_clump', 15.8, 6.6, 0, 1.1)
    s.p('rice_barn', -12.8, 8.2, 60, .9); s.p('water_jar', -4.9, 3.1, 0); s.p('water_jar', -4.35, 3.45, 50, .8); s.p('hibiscus_bush', -3.4, 4.7, 0); s.p('croton', 5.7, 4.0, 0); s.p('bush', 7.6, .9 + 1.6, 0, .9); s.p('spirit_house', 7.3, 5.3, -26); s.p('clay_pot_stand', 7.0, 3.6, -40); s.p('ox_cart', -9.6, 1.6, 115, .85); s.p('haystack', 11.4, -1.6, 0, .85); s.p('rooster', 6.5, -2.5, 120); s.p('hen', 7.1, -2.1, 200)
    for k, (x, y) in enumerate([(7.4, -2.5), (7.0, -2.75), (7.6, -2.0), (6.8, -1.8)]): s.p('chick', x, y, k * 80)
    for x in (-15.8, -13.75, -11.7): s.p('bamboo_fence', x, -1.5 + (x + 13) * .06, 3)
    for x, y in ((-6.8, 9.05), (-1.6, 9.2), (6.2, 9.1), (9.6, 9.0), (-10.4, 9.0)): s.p('reeds', x, y, x * 40, 1.2)
    s.p('pier', 3.3, 11.3, 0, 1., z=-.28); s.p('row_boat', 5.4, 10.9, 14, 1., z=-.40); s.p('lotus_patch', -3.6, 11.4, 0, 1.3, z=-.32); s.p('lotus_patch', -7.8, 12.2, 80, 1.2, z=-.32)
    s.p('rain_tree', -21.5, 17.6, 80, .72); s.p('rain_tree', -27, 18.4, 200, .8); s.p('bamboo_clump', -17.4, 17.9, 0, 1.25); s.p('banana_clump', -23.8, 17.4, 60, 1.3)
    for x, id, sc in ((-19, 'mango_tree', 1.3), (-15.6, 'sugar_palm', 1.), (-12.5, 'coconut_palm_tall', 1.), (-9.4, 'banana_clump', 1.2), (-5.4, 'sugar_palm', 1.1), (4.8, 'coconut_palm', 1.2), (8., 'mango_tree', 1.2), (11.3, 'sugar_palm', 1.15), (14., 'coconut_palm_tall', 1.), (18.4, 'mango_tree', 1.4)): s.p(id, x, 19.2 + 1.3 * math.sin(x * 2.1), x * 37, sc)
    s.p('ubosot', -1.2, 23.6, -14, .95); s.p('chedi', 3.7, 24.6, 0, .8); s.p('hill_near', -8, 31, 0, 2.0, z=-.6); s.p('hill_near', 18, 33, 180, 2.2, z=-.6); s.p('hill_far', 0, 44, 0, 3.6, z=-1.); clouds(s, t=t)
    s.many(('grass_tuft_a', 'grass_tuft_b', 'grass_tuft_b', 'grass_tuft_c'), scatter(1500, -14, 14, -8.8, 8.2, lambda x, y: (yard_mask(x, y) > .02) & (yard_mask(x, y) < .5), 1, .19), 1); meadow(s, 1000, -16, 16, -8.8, 8.4, lambda x, y: yard_mask(x, y) > .45, 2, .42)
    s.many(('grass_tuft_b', 'grass_tuft_a'), scatter(300, -18, 18, 8.2, 8.9, lambda x, y: np.abs(x - 3.3) > .8, 5, .2), 5, 1.1, 1.6); s.many(('pebbles',), scatter(40, -8, 8, -4, 4, lambda x, y: np.abs(yard_mask(x, y)) < .1, 6, 1.), 6)
    s.p('krae', -7.0, 2.5, 38)
    u('ngu_kin_hang', (-.55, -1.55), 96, sc=.96); u('kala', (-3.9, -.5), 20, sc=1.); u('mak_khum', (-2.4, 2.6), 0, drop=('mat',)); u('saba', (4.1, .5), 0); u('look_khang', (1.75, -1.75), -8); u('ching_cha', (2.5, 4.1), 24)
    q = Set((0, 0, 1, 1)); n = lambda k: t * round(T / k); games2.flyer(q, 'Aisha', (5.9, 1.9), 'kite_chula', (4.7 + .15 * S(t), 2.9, 4.35 + .14 * S(t, 2)), t, 4, -8, 14, 1.4); q.k('Ko', 'cheer', n(1.2), (5.15, 3.0), 10, look=(4.8, 2.0, 5)); s.I += q.items; return s.I
S = lambda t, n=1, p=0.: math.sin(2 * math.pi * (t * n + p))

# ---- 2. long-boat festival -------------------------------------------------------------------------------------------
def shore_y(x): return -2.75 + .35 * np.sin(x * .7) + .22 * np.sin(x * 1.7 + 1) - .9 * smooth(3.5, 6.5, x) * 0
def riv_H(x, y): n = shore_y(x); f = 9.6 + .5 * np.sin(x * .45); return .22 * noise(x, y, .3, 4) + .05 - (.42 * smooth(n - .12, n + .55, y) + .93 * smooth(n + .35, n + 1.3, y)) * (1 - smooth(f - 1., f + .1, y)) + .5 * smooth(f + 1, f + 8, y)
def riv_path(x, y): return np.abs(y - 12.0 - .4 * np.sin(x * .5)) - .55 + .3 * (noise(x, y, .9, 6) - .5)
@scene('river', 'งานแข่งเรือยาว', 'Long-boat racing festival', T=7.2, cam=((-3.0, -9.0, 3.75), (.45, 1.6, .80), 29), light=('#fffaee', '#eef2ff', '#d8eef0', .42, 15, 58), sun=(46, -44), bg=('#56b0e0', '#e8f3e6', .5), ground=dict(H=riv_H, C=grass_C(31), ext=(-24, 26, -7, 24), d=.09, cuts=(lip(riv_path), bare(riv_path), sandy(-.02), sandy(-.15, c='#d3b77f'))), water=(-26, 28, -4.2, 11.6, -.22), wn=2, still=.12)
def _(t, T):
    s = Sc(riv_H); u = lambda *a, **k: s.I.extend(play(*a, t, T, **k)); w = -.22; q = Set((0, 0, 1, 1)); cy = lambda k: t * round(T / k); gz = lambda x, y: float(riv_H(np.array(x), np.array(y)))
    u('rua_yao', (-.55 + .30 * S(t), .7, w + .065), 0, sc=1.25); u('rua_yao', (1.35 - .30 * S(t), 5.0, w + .065), 0, sc=1.25, ph=.17, names=dict(Juk='Klae', Ko='Thong', Thong='Ko', Klae='Juk', Pia='Kaew', Mali='Suda', Suda='Mali'))
    u('muay_thale', (5.1, -.1, w + .06), -14, sc=1.15, names=dict(Juk='Thong', Ko='Klae'))
    s.p('sala', 1.2, 12.9, 4, .95); s.p('ubosot', -7.6, 15.6, 14, 1.05); s.p('chedi', -13.6, 15.4, 0, .9); s.p('stilt_house', 9.6, 13.8, 12, 1.0); s.p('stilt_house_thatch', 16.6, 13.4, -6, 1.0); s.p('rain_tree', 4.9, 17., 60, .95); s.p('hill_near', -6, 31, 0, 2.0, z=-.6); s.p('hill_near', 17, 33, 180, 2.2, z=-.6); s.p('hill_far', 0, 44, 0, 3.6, z=-1.); clouds(s, seed=8, t=t)
    for x, id, sc in ((-20, 'rain_tree', .9), (-16.6, 'coconut_palm_tall', 1.), (-11.2, 'coconut_palm', 1.2), (-3.0, 'coconut_palm_tall', 1.), (-1.5, 'areca_palm', 1.1), (6.7, 'banana_clump', 1.2), (12.9, 'coconut_palm_tall', 1.05), (13.4, 'banana_clump', 1.2), (20.5, 'mango_tree', 1.4)): s.p(id, x, 13.4 + 1.2 * math.sin(x * 2.1), x * 37, sc)
    for i, x in enumerate(np.linspace(-9, 11, 9)): s.p('tung', x, 10.55 + .12 * math.sin(x * 3), 180 * (i % 2), 1.)
    for i, x in enumerate((-9.2, -5.2, 5.4, 9.4)): s.p('bunting', x, 10.75, 0, 1.0)
    N = ('Klae', 'Aisha', 'Kaew', 'Thong', 'Mali', 'Suda'); fx = np.linspace(-6.6, 7.6, 13)
    for i, x in enumerate(fx): q.k(N[i % 6], ('cheer', 'clap', 'cheer')[i % 3], cy(1.2) + i * .29, (px := x + .3 * math.sin(i * 5), py := 10.45 + .25 * math.sin(i * 3.1), float(riv_H(np.array(px), np.array(py)))), 10 * math.sin(i * 2.), 1.)
    s.p('pier', -4.9, -.65, 0, 1., z=w + .02); s.p('lotus_patch', -7.0, .6, 0, 1.2, z=w); s.p('lotus_patch', 8.4, -.8, 60, 1.2, z=w)
    q.k('Pia', 'cheer', cy(1.2), (-2.05, -3.55, gz(-2.05, -3.55)), 172, look=(-.6, 1.1, .6)); q.k('Kaew', 'cheer', cy(1.2) + .4, (-1.15, -3.8, gz(-1.15, -3.8)), 190, look=(.2, 1.1, .6)); q.k('Aisha', 'clap', cy(1.2) + .2, (2.6, -3.55, gz(2.6, -3.55)), 200, look=(5, .2, 1.)); q.k('Klae', 'cheer', cy(1.2) + .7, (3.4, -3.7, gz(3.4, -3.7)), 150, look=(5, .2, 1.)); s.p('paper_umbrella', .15, -4.05, 150, .85); s.p('basket', -.35, -3.6, 0); s.I += q.items
    s.many(('reeds',), scatter(60, -14, 14, -3.0, -2.2, lambda x, y: (np.abs(y - shore_y(x) - .12) < .12) & (np.abs(x + 1.5) > 1.7) & (np.abs(x - 3) > 1.5) & (np.abs(x + 4.9) > .9), 4, .45), 4, .75, 1.1); s.many(('reeds',), scatter(170, -20, 22, 8.6, 9.7, lambda x, y: (np.sin(x * 1.3) > .2) & (np.abs(riv_H(x, y) + .40) < .16), 5, .5), 5, .55, .75)
    meadow(s, 900, -12, 12, -6.9, -2.9, lambda x, y: y < shore_y(x) - .12, 2, .27); s.many(('grass_tuft_b', 'bush'), scatter(120, -18, 20, 10.9, 15, lambda x, y: np.abs(y - 12) > .9, 3, .8), 3, .7, 1.); return s.I

# ---- 3. kite field ---------------------------------------------------------------------------------------------------
def bund(x, y): return np.minimum(np.abs(y - 6.2 - .25 * np.sin(x * .3)), np.minimum(np.abs(y - 12.6), np.where((y > 6.2), np.minimum(np.abs(x + 5.2 - .1 * y), np.abs(x - 6.4 + .15 * y)), 9)))
def kf_H(x, y): return .16 * noise(x, y, .3, 14) * (y < 6) + .26 * (1 - smooth(.18, .42, bund(x, y))) + .25 * smooth(18, 25, y)
def kf_path(x, y): return np.where(y < 6.0, np.abs(x + 2.2 + 1.1 * np.sin(y * .55)) - .55 + .3 * (noise(x, y, .9, 7) - .5), 9.)
def kf_rice(x, y): return np.where((y > 6.25) & (y < 18.4), .40 - bund(x, y), 9.)
rice_C = lambda x, y, z: L3(hexc('#e0bf62'), hexc('#cfa64c'), smooth(.5, .56, noise(x, y * 2, .9, 42)))
@scene('kites', 'ทุ่งว่าวหน้าหนาว', 'Kite season on the rice fields', T=10.4, cam=((.4, -9.0, 1.7), (.1, 1.0, 2.75), 28), light=('#fff8e6', '#eef0ff', '#d9eef0', .46, 15, 58), sun=(50, -40), bg=('#3f9fd8', '#e6f2e4', .22), ground=dict(H=kf_H, C=grass_C(41), ext=(-22, 22, -8, 26), d=.085, cuts=(lip(kf_path), bare(kf_path), ((lambda p: kf_rice(p[:, 0], p[:, 1])), rice_C, 'grass'))), water=None, still=.10)
def _(t, T):
    s = Sc(kf_H); q = Set((0, 0, 1, 1)); cy = lambda k: t * round(T / k); f = games2.flyer
    g = lambda x, y: (x, y, float(kf_H(np.array(x), np.array(y))))                          # everyone stands on the real ground; most stay side-on so their faces read
    f(q, 'Thong', g(-3.35, -1.0), 'kite_chula', (-2.15 + .20 * S(t), .55, 4.72 + .16 * S(t, 2)), t, 4, -8, 14, 1.75); f(q, 'Pia', g(1.95, -1.7), 'kite_pakpao', (.45 + .28 * S(t, 2, .2), -.6, 3.70 + .25 * S(t, 3, .1)), t, 6, 10, 14, 1.5, (0, -.10, .85), 12, .3); f(q, 'Aisha', g(5.35, .9), 'kite_wao_bulan', (4.05 + .16 * S(t), 1.7, 4.75 + .16 * S(t, 2)), t, 4, -4, 14, 2.0, (0, -.01, .38), 8); f(q, 'Ko', g(-5.55, 1.3), 'kite_dui_dui', (-4.35 + .14 * S(t, 2, .3), 2.0, 4.15 + .16 * S(t, 2, .1)), t, 4, 0, 12, 1.8, (0, -.02, .55), 7, .2); f(q, 'Mali', g(1.05, 2.7), 'kite_snake', (2.35 + .2 * S(t, 2, .6), 3.2, 5.6 + .2 * S(t, 3)), t, 6, 8, 16, 1.8, (0, -.02, .95), 14, .5)
    q.k('Klae', 'cheer', cy(1.2), g(-1.15, 1.35), 14, look=(-1.4, .2, 3.4)); q.k('Kaew', 'point', cy(2.6), g(3.25, .55), -42, look=(1.6, -.8, 3.2)); q.k('Juk', 'cheer', cy(1.2) + .2, g(-.35, -2.6), -12); q.k('Suda', 'cheer', cy(1.2) + .4, g(-4.75, 2.2), 22, look=(-4.4, 1.2, 4)); s.I += q.items
    s.p('haystack', -4.6, 4.4, 0, 1.); s.p('haystack', -6.6, 5.0, 70, .8); s.p('ox_cart', 7.0, 3.2, -62, .9); s.p('scarecrow', 1.2, 8.4, 8, 1.1); s.p('sugar_palm', -10.2, 5.8, 20, 1.); s.p('sugar_palm', -9.5, 7.6, 80, .74); s.p('sugar_palm', 9.0, 6.6, 50, .95); s.p('sugar_palm', 10.6, 12.6, 10, 1.05); s.p('sugar_palm', -1.9, 13.2, 200, .98); s.p('rice_barn', 5.2, 15.4, -30, 1.0); s.p('stilt_house_thatch', -9.6, 17.2, 26, 1.0); s.p('coconut_palm_tall', -12.8, 17, 0); s.p('banana_clump', -6.4, 17.6, 0, 1.2); s.p('bamboo_clump', 11.0, 18., 0, 1.15); s.p('mango_tree', 1.2, 19, 0, 1.2); s.p('basket', 3.0, -2.2, 20, 1.); s.p('ngob_hat', 3.4, -2.0, 0, 1.); s.p('rock_a', 6.9, -.6, 40, .8)
    for x in (-19, -15.6, 14.6, 17.4, 20.6): s.p('mango_tree', x, 19 + math.sin(x), x * 31, 1.3)
    s.p('hill_near', -8, 31, 0, 2.0, z=-.6); s.p('hill_near', 18, 33, 180, 2.2, z=-.6); s.p('hill_far', 0, 44, 0, 3.6, z=-1.); clouds(s, seed=5, n=10, z=(10, 24), t=t)
    ric = lambda x, y: (bund(x, y) > .46) & (y > 6.4) & (y < 18); X, Y = np.meshgrid(np.arange(-15, 15, .36), np.arange(6.9, 12.2, .42)); j = np.random.default_rng(3).normal(0, .04, (2, X.size)); P = np.stack([X.ravel() + j[0], Y.ravel() + j[1]], 1); P = P[ric(P[:, 0], P[:, 1]) & (np.hypot(P[:, 0] - 1.2, P[:, 1] - 8.4) > .4)]; s.many(('rice_gold',), P, 4, .95, 1.3)
    meadow(s, 1100, -12, 12, -7.8, 5.9, lambda x, y: np.abs(x + 2.2 + 1.1 * np.sin(y * .55)) > .75, 2, .40, .63); s.many(('grass_tuft_b', 'grass_tuft_a'), scatter(500, -16, 16, 5.8, 6.6, lambda x, y: np.abs(y - 6.2 - .25 * np.sin(x * .3)) < .3, 5, .22), 5, .9, 1.3); return s.I

# ---- 4. evening on the river deck ------------------------------------------------------------------------------------
def dk_H(x, y): f = 9.6 + .5 * np.sin(x * .45); return -1.6 + 1.75 * smooth(f - 1., f + .1, y) + .2 * noise(x, y, .3, 4) + .5 * smooth(f + 1, f + 8, y)
@scene('evening', 'ยามเย็นริมคลอง', 'Board games on the river deck at dusk', T=8.4, cam=((2.5, -5.9, 2.35), (.0, 1.3, .86), 29), sun=(58, -34), bg=('#a9749f', '#ffd49a', .50), light=('#ffe3bd', '#c3a3d6', '#f2b8a6', .66, 11, 42), wcol=('#d9b4a6', '#7f83bd', '#6b72b4'), wfar=('#d49aa8', 2.5, 9.5, .62), wlook=dict(streak=(1., .80, .66, 1), web=(1., .90, .82, 1), dark=(.70, .70, .92, 1), shadow=(.42, .40, .72, 1)), ground=dict(H=dk_H, C=grass_C(51, '#b8954e', .40), ext=(-24, 26, 7.5, 24), d=.09, cuts=(sandy(-.50), sandy(-.60, c='#d3b77f'))), water=(-26, 28, -5, 11.6, -.62), wn=2, halo=((-3.42, 2.05, 1.62), (3.42, 2.05, 1.62)), still=.2)
def _(t, T):
    s = Sc(dk_H); u = lambda *a, **k: s.I.extend(play(*a, t, T, **k)); w = -.62; q = Set((0, 0, 1, 1)); cy = lambda k: t * round(T / k); dz = lambda *a, **k: s.p(*a, z=0., **k)
    dz('deck_long', 0, 0)
    u('mak_ruk', (-1.05, -.55), 0); u('mak_khum', (1.55, -.45), 0); u('i_tak', (-2.85, .9), 25, drop=('mat',)); u('mak_kep', (.35, 1.28), 0, drop=('mat',)); u('kat_pla', (3.15, 1.1), -20)
    for x, y, r in ((-3.92, 2.05, 0), (3.92, 2.05, 180)): dz('lantern_pole', x, y, r, 1.05)
    dz('water_jar', -3.6, 1.6, 0, .8); dz('klong_yao', 2.25, 1.75, 0, 1.); dz('croton', -1.3, 1.8, 0, .8); dz('small_chair', 1.55, 1.75, -20, 1.); dz('paper_umbrella', -3.45, -.55, 28, .9); dz('basket', 3.8, -.9, 0, .9)
    s.p('row_boat', -3.9, 4.1, 12, 1.1, z=w - .06); s.p('lotus_patch', -.4, 4.6, 0, 1.3, z=w); s.p('lotus_patch', 5.6, 3.6, 80, 1.4, z=w); s.p('lotus_patch', -6.6, 2.4, 160, 1.2, z=w); s.p('fishing_net', 6.9, 7.75, 78, 1.2, z=w - .05)
    s.p('stilt_house_thatch', -7.4, 12.2, 14, 1.0); s.p('stilt_house', 7.2, 13.2, -8, 1.0); s.p('ubosot', 0., 17.6, 0, 1.); s.p('chedi', 5.0, 18.6, 0, .8); s.p('hill_near', -8, 31, 0, 2.0, z=-.6); s.p('hill_near', 18, 33, 180, 2.2, z=-.6); s.p('hill_far', 0, 44, 0, 3.6, z=-1.); clouds(s, seed=11, z=(8, 14), t=t)
    for x, id, sc in ((-16, 'rain_tree', .9), (-11.2, 'coconut_palm_tall', 1.), (-9.9, 'banana_clump', 1.2), (-4.2, 'coconut_palm', 1.2), (-2.9, 'areca_palm', 1.1), (3.6, 'coconut_palm_tall', 1.), (4.6, 'banana_clump', 1.1), (11.6, 'coconut_palm', 1.1), (15., 'rain_tree', .9)): s.p(id, x, 12.4 + 1.2 * math.sin(x * 2.1), x * 37, sc)
    s.many(('reeds',), scatter(200, -20, 22, 8.6, 9.9, lambda x, y: (np.sin(x * 1.3) > -.1) & (dk_H(x, y) > w - .22), 5, .5), 5, .6, .9); s.many(('grass_tuft_b', 'bush'), scatter(120, -18, 20, 10.6, 15, lambda x, y: x > -99, 3, .8), 3, .7, 1.); return s.I

def static(c):
    """Blender objects that never move: ground and water."""
    from .core import build
    g = c['ground']; e = g['ext']; O = [build('ground', ground(g['H'], g['C'], *e, d=g['d'], mat=g.get('mat', 'grass'), cuts=g.get('cuts', ())), 0, 0)]
    if c.get('water'):
        x0, x1, y0, y1, z = c['water']; n, m = 260, 90; X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, m), indexing='ij'); dp = z - g['H'](X, Y); w0, w1, w2 = c.get('wcol', ('#8fdcd2', '#3fb4c4', '#33a0b4')); a = L3(hexc(w0), hexc(w1), smooth(0, .55, dp)); a = L3(a, hexc(w2), smooth(.55, .95, dp))
        if c.get('wfar'): fc, fa, fb, fk = c['wfar']; a = L3(a, hexc(fc), smooth(fa, fb, Y) * fk)
        from . import core; core.WATER.update(c.get('wlook', {}))
        w = grid(np.stack([X, Y, X * 0 + z], -1), cols=a, a=180., wld=False, mat='water'); O.append(build('water', w if vup(w) else w.flip(), 0, 0)); D = lambda k: a
        for lo, hi in ((.02, .10), (.20, .235)): O += foam(g['H'], z, x0, x1, y0, y1, lo, hi)
    if c.get('halo'): O += halos(c)
    return O
def halos(c):
    """Soft lamp glow: a camera-facing halo behind each lantern and a warm pool on the deck under it."""
    from .core import halo
    e = np.array(c['cam'][0], float); O = []
    for k, p in enumerate(c['halo']):
        p = np.array(p, float); d = e - p; d /= np.linalg.norm(d); x = np.cross([0, 0, 1], d); x /= np.linalg.norm(x); O.append(halo(f'halo{k}', p - d * .20, x, np.cross(d, x), .95, '#ffae48', .85)); O.append(halo(f'pool{k}', (p[0] * .82, p[1] - .75, .016 + .001 * k), (1, 0, 0), (0, 1, 0), 1.75, '#ffc566', .62))
    return O
def foam(H, z, x0, x1, y0, y1, lo, hi, d=.05):
    """White shoreline bands: every cell of a fine grid whose water depth lies in lo..hi (marching along x)."""
    from .core import build
    X = np.arange(x0, x1, d * 1.6); ys = np.arange(y0, y1, .02); P = []; Q = []
    D = z - H(X[:, None] * np.ones(len(ys)), np.ones(len(X))[:, None] * ys); out = []
    for s_ in (1, -1):
        E = D if s_ == 1 else D[:, ::-1]; yy = ys if s_ == 1 else ys[::-1]; i = (E > lo).argmax(1); j = (E > hi).argmax(1); ok = (E > hi).any(1); a, b = yy[i], yy[j]; g = grid(np.stack([np.stack([X, a, X * 0 + z + .004], 1), np.stack([X, b, X * 0 + z + .004], 1)]), mat='foam', a=180., wld=False); out.append(build('foam', g if vup(g) else g.flip(), 0, 0))
    return out
