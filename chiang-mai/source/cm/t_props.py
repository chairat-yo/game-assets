"""materials for vehicles, street furniture, market goods and festival pieces. Words and umbrella paintings come from cm/data (make_signs.py)"""
import numpy as np, os, math
from .tex import *
from .tex import mk, C, pick, fbm, fft_noise, voro, uv, ramp, mix, flat, u01, blur, warp, grime, drips, cracks, RNG, kanok_tile
from .geo import hexc, sstep
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); _Z = {}
def data(f):
    if f not in _Z: _Z[f] = {k: v for k, v in np.load(os.path.join(_D, f + '.npz')).items()}
    return _Z[f]
CELLS = {str(n): tuple(r) for n, r in zip(data('signs')['names'], data('signs')['rects'])}      # name -> (u0, v0 from the top, width, height)
def fitto(a, R):
    """area scaling of a square picture to R x R"""
    n = a.shape[0]
    if R == n: return a.astype(np.float32)
    if n % R == 0: k = n // R; return a.reshape(R, k, R, k, -1).mean((1, 3)).astype(np.float32)
    x = (np.arange(R) + .5) / R * n - .5; i = np.clip(np.floor(x).astype(int), 0, n - 2); f = np.clip(x - i, 0, 1)[:, None, None].astype(np.float32); b = a[i] * (1 - f) + a[i + 1] * f; f = f.transpose(1, 0, 2); return (b[:, i] * (1 - f) + b[:, i + 1] * f).astype(np.float32)
_INK = dict(r=('#b1241c', '#D9553F'), w=('#ece8dc', '#F6E7CF'), y=('#e2b33a', '#D8A23C'), b=('#1f4f8c', '#1F8A86'), g=('#1f6a45', '#1F8A86'), k=('#201d1c', '#3A1A30'), o=('#d2702a', '#F08A5D'), c=('#e6d9ba', '#F6E7CF'), n=('#5e3a26', '#6B3048'), a=('#b5b8ba', '#dfe6fa'), l=('#8fc0d6', '#7fded2'))
_COL = dict(taxi='rwyy', chiangmai='wrrr', market='gwyr', khaosoi='cryo', coffee='ncyy', fruit='yrrr', flower='wrgr', lantern='rycc', water='wbbb', post='rwww', phone='bwww', bus='ykkk', saiua='rwyy', dist='bwww', bin='gwww', plate='wkkk', cluster='kwar', tea='gycc', umbrella='ryyy', danger='wkky', meter='akwk', stop='wwwr', noentry='wwwr', speed='wkrw', curve='yyky', buttons='akww', tv='kkkk', talismanA='yrrr', talismanB='crrr', price20='wkrr', price40='yrkk', labelA='wgro', labelB='lwbw', open='wggg', ghosttv='kkkk')
_CUT = dict(tea='round', umbrella='round', stop='oct', noentry='round', speed='round', danger='tri')
@mk('signs', 1., 1., mask=True)
def signs():
    """sheet with every word and symbol of the street; cells in CELLS"""
    R = C.R; M = fitto(data('signs')['masks'], R) / 255; c = np.zeros((R, R, 3), np.float32); al = np.ones((R, R), np.float32); s = C.st == 'S'; g = RNG(7)
    for n, (u, v, w, h) in CELLS.items():
        a, b, d, e = [int(round(q * R)) for q in (v, v + h, u, u + w)]; S = np.s_[a:b, d:e]; I = [hexc(_INK[k][int(s)]) for k in _COL[n]]; q = np.broadcast_to(I[0], (b - a, e - d, 3)).astype(np.float32); m = M[S]
        for k, i in ((1, 2), (2, 3), (0, 1)): q = mix(q, I[i], m[..., k])
        if n in ('tv', 'ghosttv'):
            y, x = np.mgrid[0:b - a, 0:e - d] / (b - a); nz_ = g.random(y.shape); q = np.stack([.30 + .25 * nz_ + .12 * np.sin(y * 250)] * 3, -1) * np.array([.75, .95, 1.05]); q = q * (1 - .8 * m[..., :1]) * (1.25 - 1.6 * ((x - .5) ** 2 + (y - .5) ** 2))[..., None]
        if n in _CUT:
            y, x = (np.mgrid[0:b - a, 0:e - d] + .5) / (b - a) * 2 - 1; r = np.hypot(x, y); al[S] = {'round': r < .985, 'oct': np.maximum(np.maximum(abs(x), abs(y)), (abs(x) + abs(y)) * .7071) < .985, 'tri': np.ones_like(r)}[_CUT[n]]
        c[S] = q
    f, wr = fbm(1101, 60, 700, .8), u01(fbm(1102, 6, 200, 1.1), pick(N=.75, H=.05, S=9), pick(N=1.2, H=.55, S=10)); fade = pick(N=.10, H=.42, S=0); c = c * (1 - fade) + fade * np.array(pick(N=(.75, .72, .66), H=(.34, .32, .28), S=(1, 1, 1))); c = mix(c, pick(N='#8c8678', H='#3d2c20', S='#ffffff'), wr * pick(N=.55, H=.85, S=0)); d = drips(1103) * pick(N=.18, H=.85, S=0); c = mix(c, c * .3, np.clip(d, 0, .9)); hole = np.zeros_like(al)
    if C.st == 'H': hole = (fbm(1104, 5, 160, 1.2) > 1.02)
    return M[..., 0] * .0002 + f * .00005 + wr * .0003, c * (1 + f[..., None] * .02), np.clip(pick(N=.42, H=.7, S=.4) + f * .03 + wr * .3, 0, 1), 0, al * (1 - hole)
@mk('umbrella', 1., 1., mask=True)
def umbrella():
    """four painted paper canopies seen from above, 2 x 2"""
    R = C.R; c = fitto(data('umbrella')['rgb'], R) / 255; f = np.maximum(fft_noise(1111, 40, 500, .8, (1, 6)), fft_noise(1112, 40, 500, .8, (6, 1))); n = fbm(1113, 3, 90, 1.1); al = np.ones((R, R), np.float32)
    if C.st == 'N': c = c * (.96 + .05 * n + .03 * f)[..., None]
    if C.st == 'S': l = c.mean(-1, keepdims=True); c = np.clip(l + (c - l) * 1.18 + .02, 0, 1); c = c * hexc('#fff2ea')
    if C.st == 'H':
        l = c.mean(-1, keepdims=True); c = (l + (c - l) * .55) * .62; st = u01(fbm(1114, 2, 60, 1.2), -.1, .8); c = mix(c, c * hexc('#5a4a30'), st * .85); mo = u01(fbm(1115, 14, 200, 1.), .35, .7) * u01(n, -.2, .6); c = mix(c, '#15140f', mo * .8); al = 1 - (fbm(1116, 9, 200, 1.25) > .98).astype(np.float32)
    return f * .00025 + n * .0002, c.astype(np.float32), pick(N=.55, H=.85, S=.45) + n * .04, 0, al
def _petals(x, y, k, n, seed, tw=0.):
    """one ring of n petals reaching radius k: returns relief 0..1"""
    r, a = np.hypot(x, y) / k, np.arctan2(y, x) + tw; q = (a / (2 * np.pi) * n + seed) % 1 - .5; w = np.clip(1 - np.abs(q) * 2 * (.75 + .9 * np.clip(r - .55, 0, 1) ** 2 * 3), 0, 1); return np.where(r < 1, np.sqrt(np.clip(w * (2 - w), 0, 1)) * np.clip((1 - r) * 7, 0, 1) ** .5 * (.35 + .65 * r), 0)
@mk('bloom', 1., .5, mask=True)
def bloom():
    """flower heads, 2 x 2: rose, marigold / chrysanthemum, orchid. White, the tint gives the colour"""
    U, W = uv(); X, Y = (U * 2 % 1) * 2 - 1, (W * 2 % 1) * 2 - 1; q = np.floor(U * 2) + 2 * np.floor(W * 2); r = np.hypot(X, Y); H = np.zeros_like(U); g = RNG(1120)
    def ringset(rs, ns, tw):
        h = np.zeros_like(U)
        for i, (k, n) in enumerate(zip(rs, ns)): p = _petals(X, Y, k, n, g.random(), tw * r * (i % 2 * 2 - 1)); h = np.where(p > .02, i / len(rs) * .8 + p * .38, h)
        return h
    a = np.arctan2(Y, X); H = np.select([q == 0, q == 1, q == 2], [ringset((.97, .92, .80, .66, .52, .38, .26, .14), (5, 5, 5, 4, 4, 3, 3, 2), .9), ringset((.97, .92, .84, .74, .64, .53, .42, .31, .20, .10), (22, 21, 20, 18, 16, 14, 11, 9, 7, 5), .15), ringset((.98, .90, .76, .60, .44, .28), (26, 25, 22, 18, 13, 8), 0)], 0); o = np.maximum(_petals(X, Y, .97, 3, .25), _petals(X, Y, .97, 2, .0) * 1.2); H = np.where(q == 3, np.where(r < .2, .9 - r, o * .7), H); al = (H > .03) | (r < .55); d = np.clip(H, 0, 1.2); c = ramp(d * .75 + .12, pick(N=[(0, '#5c5148'), (.35, '#b9aea6'), (.7, '#eee6e0'), (1, '#ffffff')], H=[(0, '#463e34'), (.35, '#a1978a'), (.7, '#dcd2c3'), (1, '#f1e9dc')], S=[(0, '#b487a8'), (.35, '#e9cfdc'), (.7, '#fff2f2'), (1, '#ffffff')])); return H * .03, c, .75 + 0 * H, 0, al.astype(np.float32)
@mk('tungcut', 1., .5, mask=True)
def tungcut():
    """cut paper, four strips side by side (u): lattice with stars, net, scalloped tail, lace edge. v repeats"""
    U, W = uv(); k = np.floor(U * 4); x = (U * 4 % 1) * 2 - 1; s = []
    y = (W * 4 % 1) * 2 - 1; r = np.hypot(x, y); a = np.arctan2(y, x); star = r < .50 + .20 * np.cos(a * 8); ring = (r > .78) & (r < .84); cor = np.hypot(np.abs(x) - .98, np.abs(y) - .98) < .32; hole = (star & (r > .16) & (np.abs(np.sin(a * 4)) > .16)) | (ring & (np.abs(np.sin(a * 6)) > .3)) | cor & (np.abs(x) < .9); s.append(~hole)                       # 0
    y = W * 10; z = (np.abs((x * 2.5 + 100) % 1 - .5) + np.abs(y % 1 - .5)); s.append(np.abs(z - .5) < .17)                                    # 1 net of rhombs
    y = (W * 6 % 1); e = .52 + .44 * np.sqrt(np.clip(1 - (y * 2 - 1) ** 2, 0, 1)); dia = np.abs(x) * 2.2 + np.abs(y * 2 - 1) < .62; s.append((np.abs(x) < e) & ~dia & ~((np.hypot(np.abs(x) - .58, y * 2 - 1) < .16)))      # 2 scallops
    y = (W * 8 % 1) * 2 - 1; s.append(~((np.hypot(x, y) < .42) & ~(np.hypot(x, y) < .2)) & ~(np.hypot(np.abs(x) - .75, y) < .14) & ~(np.hypot(np.abs(x) - .5, np.abs(y) - .82) < .13))                        # 3 lace
    al = np.select([k == i for i in range(4)], s, True); f = np.maximum(fft_noise(1131, 30, 300, .8, (1, 9)), fft_noise(1132, 30, 300, .8, (9, 2))); n = fbm(1133, 2, 60, 1.1); c = ramp(n * .2 + .6 + f * .05, pick(N=[(0, '#ddd6c8'), (1, '#faf6ee')], H=[(0, '#5f5747'), (1, '#9a907c')], S=[(0, '#fff0e2'), (1, '#ffffff')])); hol = np.zeros_like(al, float)
    if C.st == 'H': hol = fbm(1134, 5, 120, 1.2) > .8; c = mix(c, c * hexc('#4b3a26'), u01(fbm(1135, 2, 50), .1, .8) * .8)
    return al * .0002 + f * .0001, c, .85 + n * .04, 0, al * (1 - hol)
@mk('carpaint', 2., 1.)
def carpaint():
    """sprayed car body, white: the tint gives the colour. Horror: bubbling rust, chalked lacquer, dust runs"""
    n, m, f = fbm(1201, 1, 20, 1.3), fbm(1202, 10, 200, 1.1), fbm(1203, 90, 900, .7); du = u01(fbm(1204, 1, 12, 1.2), -.2, .9); rs = u01(fbm(1205, 3, 260, 1.25) + f * .08, pick(N=1.25, H=.42, S=9), pick(N=1.35, H=.56, S=10)); bub = u01(fbm(1205, 3, 260, 1.25), pick(N=1.12, H=.26, S=9), pick(N=1.26, H=.42, S=10)) * (1 - rs); c = ramp(n * .15 + .6, pick(N=[(0, '#dcdad4'), (1, '#f4f3f0')], H=[(0, '#7b776d'), (1, '#a9a498')], S=[(0, '#fbf3f3'), (1, '#ffffff')])); c = mix(c, pick(N='#cabfa9', H='#6a5f4c', S='#ffffff'), du * pick(N=.16, H=.45, S=0)); rc = ramp(f * .3 + m * .3 + .5, pick(N=[(0, '#3a1d10'), (.5, '#7a4322'), (1, '#a8683a')], H=[(0, '#231610'), (.5, '#6a4128'), (1, '#a4714a')], S=[(0, '#ffffff'), (1, '#ffffff')])); c = mix(c, c * .7, bub * .7); c = mix(c, rc, rs); d = drips(1207) * pick(N=.10, H=.7, S=0); c = mix(c, c * .42, d)
    return f * .00001 + bub * .0006 - rs * .0005 + rs * f * .0003, c, np.clip(pick(N=.22, H=.60, S=.24) + n * .03 + du * pick(N=.12, H=.15, S=0) + rs * .5 + bub * .15, 0, 1), 0
@mk('tyre', .2, .25)
def tyre():
    """tread, running direction along u"""
    U, W = uv(); z = np.abs((W * 4) % 1 - .5) * 2; gr = sstep(.80, .92, z); zz = (U * 6 + np.abs((W * 4 + .5) % 1 - .5) * 1.4) % 1; si = 1 - sstep(.05, .11, np.minimum(zz, 1 - zz)); g = np.maximum(gr, si * .8); f, n = fbm(1211, 20, 300, .8), fbm(1212, 1, 12); c = ramp(.45 - g * .4 + f * .06 + n * .1, pick(N=[(0, '#0a0a0b'), (.5, '#262523'), (1, '#46423c')], H=[(0, '#080807'), (.5, '#24211d'), (1, '#4a4238')], S=[(0, '#24101e'), (.5, '#3A1A30'), (1, '#573048')])); return -g * .005 + f * .0002, c, .88 + f * .03, 0
@mk('lens', .06, .125)
def lens():
    """ribbed lamp glass, white: tint it amber or red"""
    U, W = uv(); r = np.abs((U * 6) % 1 - .5) * 2; t = np.abs((W * 3) % 1 - .5) * 2; h = np.sqrt(np.clip(1 - r * r, 0, 1)); c = ramp(h * .7 + .2 - (t > .9) * .2, pick(N=[(0, '#8f949a'), (1, '#ffffff')], H=[(0, '#2b2b28'), (1, '#8e8b80')], S=[(0, '#d6dcf4'), (1, '#ffffff')])); return h * .0016, c, pick(N=.08, H=.45, S=.12) + 0 * h, 0
_MOT = ['1000000110000001010000100100001000100100001001000001100000011000', '0001100000111100011001101100001101100110001111000001100000000000', '1001100101000010001111001010010110100101001111000100001010011001', '1111000001110000001100000001000000001000000011000000111000001111', '0000000001111110010000100101101001011010010000100111111000000000']
def _mot(i): return np.array(list(_MOT[i])).reshape(8, 8) == '1'
@mk('fabricstripe', .64, .5)
def fabricstripe():
    """hill-tribe patchwork: bands of cross-stitch between plain stripes, bands along u"""
    U, W = uv(); s = pick(N=1, H=1, S=2); n = 128 // s; x, y = np.floor(U * n).astype(int), np.floor(W * n).astype(int); P = [hexc(q) for q in pick(N=['#17171f', '#c21f3a', '#e8b930', '#1f7a56', '#2b4fa0', '#efe9dc', '#d8568e', '#e2702b'], H=['#0e0d10', '#4a1a1e', '#6a5628', '#23362b', '#232c42', '#6d675a', '#4b2c38', '#5a3a20'], S=['#3A1A30', '#D9553F', '#D8A23C', '#1F8A86', '#6B3048', '#F6E7CF', '#E8694A', '#F08A5D'])]; P = np.array(P)
    B = [(6, 0, None, 0), (2, 2, None, 0), (8, 1, 0, 5), (2, 5, None, 0), (3, 3, None, 0), (8, 0, 2, 2), (2, 7, None, 0), (4, 4, None, 0), (8, 5, 1, 1), (2, 3, None, 0), (3, 1, None, 0), (8, 0, 3, 6), (2, 2, None, 0), (6, 4, 4, 5)]; B = B if s == 1 else B[:7]; T = sum(b[0] for b in B); col = np.zeros((n, 3)); mo = np.full(n, -1); mr = np.zeros(n, int); mc = np.zeros((n, 3)); k = 0; r = 0
    while r < n:
        w, a, i, b = B[k % len(B)]; w = min(w, n - r)
        for j in range(w): col[r + j] = P[a]; mc[r + j] = P[b]; mo[r + j] = -1 if i is None else i; mr[r + j] = j % 8
        r += w; k += 1
    c = col[y].astype(np.float32)
    for i in range(5): m = (mo[y] == i) & _mot(i)[mr[y], x % 8]; c = np.where(m[..., None], mc[y], c); 
    alt = ((x // 8) % 3 == 1) & (mo[y] >= 0) & _mot(0)[mr[y], x % 8]; th = (np.abs((U * n * 2) % 1 - .5) + np.abs((W * n * 2) % 1 - .5)); st = (np.abs(((U * n) % 1) - ((W * n) % 1)) < .35) & (mo[y] >= 0); f, q = fbm(1221, 30, 400, .7), fbm(1222, 1, 14); c = c * (.86 + .12 * f * pick(N=1, H=1, S=.2) + .10 * (1 - th) * pick(N=1, H=1, S=0) + .10 * q)[..., None]
    if C.st == 'H': c = mix(c, c * hexc('#6a5636'), u01(fbm(1223, 2, 40), -.1, .8))
    return st * .0006 + (1 - th) * .0003 + q * .001, np.clip(c, 0, 1), .92 + 0 * f, 0
@mk('fabricsin', .5, .5)
def fabricsin():
    """Lanna tube-skirt cloth: silk stripes with a woven gold diamond hem, stripes along u"""
    U, W = uv(); n = pick(N=96, H=96, S=48); x, y = np.floor(U * n).astype(int), np.floor(W * n).astype(int); g = RNG(1231); pal = [hexc(q) for q in pick(N=['#6d1230', '#a8782c', '#3b1a3a', '#8c2a1f', '#d2a344', '#24324f'], H=['#2c1018', '#4b3a20', '#1c1220', '#38180f', '#5f4e2a', '#151b28'], S=['#D9553F', '#D8A23C', '#6B3048', '#E8694A', '#F6E7CF', '#3A1A30'])]; seq = np.tile(np.repeat([0, 1, 2, 4, 0, 3, 5, 4], [6, 1, 3, 1, 5, 3, 2, 1]), 8)[:n * 3 // 4]; row = np.r_[seq, np.full(n - len(seq), 0)]; c = np.array(pal)[row[y]]; hem = y >= len(seq); dy = y - len(seq); m = n // 4; d = np.abs((x % m) - m / 2 + .5) + np.abs(dy - m / 2 + .5) * 1.0; gold = hem & ((np.abs(d - m * .45) < 1) | (np.abs(d - m * .28) < .8) | (d < 2) | (dy < 1)); c = np.where(gold[..., None], pal[4], c); th = np.abs((W * n * 3) % 1 - .5) * 2; f, q = fft_noise(1232, 20, 500, .7, (1, 6)), fbm(1233, 1, 12); c = c * (.84 + .16 * th * pick(N=1, H=1, S=.2) + .08 * f + .08 * q)[..., None]
    if C.st == 'H': c = mix(c, c * hexc('#6a5636'), u01(fbm(1234, 2, 40), -.1, .8))
    return th * .0002 + gold * .0004 + q * .001, np.clip(c, 0, 1).astype(np.float32), np.where(gold, .45, pick(N=.6, H=.9, S=.6)), gold * pick(N=.5, H=.2, S=.3)
@mk('rind', .5, .25)
def rind():
    """skin of fruit and vegetables, white: the tint gives the colour"""
    n, m = fbm(1241, 3, 60, 1.2), fbm(1242, 30, 400, .8); f1, f2, i, *_ = voro(70, 70, 1243); dot = (1 - sstep(.06, .2, f1)) * (RNG(1244).random(4900)[i] > .55); c = ramp(n * .22 + m * .08 + .62, pick(N=[(0, '#b9ae9a'), (.6, '#efe9dc'), (1, '#ffffff')], H=[(0, '#2f2a20'), (.5, '#6d6350'), (1, '#94886f')], S=[(0, '#f0dbe2'), (1, '#ffffff')])); c = mix(c, c * .6, dot * pick(N=.6, H=.8, S=.1)); ro = u01(fbm(1245, 3, 120, 1.1), pick(N=.8, H=.1, S=9), pick(N=1.1, H=.6, S=10)); c = mix(c, pick(N='#5d3f24', H='#17120c', S='#ffffff'), ro * .8); return m * .0003 + n * .0004 - dot * .0002, c, np.clip(pick(N=.42, H=.8, S=.38) + n * .06 + ro * .3, 0, 1), 0
@mk('bananaleaf', .5, .5)
def bananaleaf():
    """banana leaf, veins across the leaf along v; the blade runs along u"""
    U, W = uv(); w = fbm(1251, 1, 8) * .004; v = fft_noise(1252, 30, 500, .5, (1, 40)); r = np.abs((U + w) * 22 % 1 - .5) * 2; n = fbm(1253, 2, 40, 1.2); c = ramp(n * .2 + v * .12 + r * .16 + .38, pick(N=[(0, '#25431a'), (.5, '#4c7a2c'), (1, '#8fae4c')], H=[(0, '#171509'), (.5, '#3b341d'), (1, '#6a5c36')], S=[(0, '#1c6a55'), (.5, '#4c9a5c'), (1, '#b4c870')])); br = u01(fbm(1254, 4, 100, 1.1), pick(N=.9, H=.0, S=9), pick(N=1.2, H=.6, S=10)); c = mix(c, pick(N='#7a6232', H='#1d160d', S='#ffffff'), br * .8); return r * .0010 + v * .0002, c, np.clip(pick(N=.42, H=.85, S=.4) + br * .3 + n * .04, 0, 1), 0
@mk('ceramic', 1., .5)
def ceramic():
    """thick glaze, white: the tint gives the colour. Horror: crazed and stained"""
    n, m = fbm(1261, 2, 40, 1.2), fbm(1262, 40, 500, .8); f1, f2, *_ = voro(36, 36, 1263, .95, (fbm(1264, 4, 60) * .006, fbm(1265, 4, 60) * .006)); cr = (1 - sstep(.0, .035, f2 - f1)) * pick(N=.12, H=.9, S=0); c = ramp(n * .16 + .62, pick(N=[(0, '#d8d3c6'), (1, '#f7f4ec')], H=[(0, '#7c7768'), (1, '#a7a18f')], S=[(0, '#f7ecf4'), (1, '#ffffff')])); c = mix(c, c * .35, cr * .8); st = u01(fbm(1266, 2, 50), .1, .9) * pick(N=.08, H=.75, S=0); c = mix(c, c * hexc('#5a4a30'), st); return n * .0006 - cr * .0002, c, np.clip(pick(N=.14, H=.42, S=.18) + n * .03 + st * .35, .05, 1), 0
@mk('clay', 1., .5)
def clay():
    """thrown unglazed earthenware: turning lines along u, fire clouds"""
    U, W = uv(); t = fft_noise(1271, 10, 500, .8, (1, 30)); t = fbm(1271, 10, 400, .8, (12, 1)); n, f = fbm(1272, 2, 30, 1.3), fbm(1273, 80, 700, .7); c = ramp(n * .28 + t * .08 + .5, pick(N=[(0, '#7a3f28'), (.5, '#b0673f'), (1, '#d59a6a')], H=[(0, '#241a14'), (.5, '#4a372b'), (1, '#6f5a48')], S=[(0, '#d4553f'), (.5, '#f07f52'), (1, '#ffb07a')])) * (1 + f[..., None] * pick(N=.08, H=.1, S=0)); fc = u01(fbm(1274, 1, 14, 1.2), .3, 1.1); c = mix(c, c * .4, fc * pick(N=.6, H=.8, S=.1)); c, r = grime(c, .82 + f * .04, 1275, amt=.18); return t * .0004 + f * .00025 + n * .0006, c, r, 0
@mk('broth', .25, .25)
def broth():
    """curry soup: coconut cream clouds and red chilli oil drops"""
    n = fbm(1281, 2, 40, 1.5); f1, f2, i, *_ = voro(16, 16, 1282, .95); s = RNG(1283).random(256)[i]; d = 1 - sstep(.30, .38, f1 / (.35 + .9 * s)); ed = d * sstep(.22, .34, f1 / (.35 + .9 * s)); c = ramp(n * .35 + .5, pick(N=[(0, '#a24d16'), (.5, '#d08430'), (1, '#efc07a')], H=[(0, '#0f0f0b'), (.5, '#26261a'), (1, '#43402c')], S=[(0, '#f0662e'), (.5, '#ff9a3c'), (1, '#ffd48a')])); c = mix(c, pick(N='#b3310f', H='#0c0a08', S='#f2402e'), d * .75); c = mix(c, pick(N='#7a1c08', H='#050505', S='#d02a30'), ed * .5); return d * .0005 + n * .0006, c, pick(N=.12, H=.3, S=.16) + (1 - d) * .1, 0
@mk('crust', .25, .25)
def crust():
    """grilled and fried food, pale: tint it golden, red or brown; dark char on the high spots"""
    n, m = fbm(1291, 3, 60, 1.2), fbm(1292, 16, 300, .9); f1, f2, *_ = voro(22, 22, 1293); b = sstep(0, .5, f1); ch = u01(m + n * .7, pick(N=.45, H=-.2, S=1.2), pick(N=1.2, H=.7, S=2.4)); c = ramp(n * .25 + m * .15 + .55, pick(N=[(0, '#b8874e'), (.5, '#e8c48a'), (1, '#fff0c8')], H=[(0, '#2a2016'), (.5, '#4d3f2e'), (1, '#6f604a')], S=[(0, '#f0b070'), (.5, '#ffdca0'), (1, '#fff3d0')])); c = mix(c, c * hexc('#3c2010'), ch * .85); return m * .0014 + n * .001 - b * .0006, c, pick(N=.36, H=.8, S=.4) + m * .1, 0
