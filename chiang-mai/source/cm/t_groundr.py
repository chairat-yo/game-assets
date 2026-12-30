"""materials of the rebuilt ground kit: cement paving tile without rain streaks (it lies flat) and forest litter"""
import numpy as np
from .tex import *
from .geo import sstep, hexc
from .tex import mk, C, pick, fbm, voro, uv, ramp, mix, u01, blur, cracks, moss, RNG
@mk('slab', 2., 1.)
def slab():
    """pressed cement tile: fine sand grain, small pits, soft water stains and dark dirt that sits in the hollows"""
    n, m, f = fbm(2501, 1, 24, 1.2), fbm(2502, 8, 180, 1.), fbm(2503, 140, 1000, .5); f1, f2, i, *_ = voro(110, 110, 2504, 1); pit = (1 - sstep(.05, .24, f1)) * (RNG(2505).random(12100)[i] > .88); h = n * .0012 + m * .0008 + f * .0004 - pit * .0018
    c = ramp(n * .20 + m * .20 + .52, pick(N=[(0, '#857f74'), (.5, '#a8a297'), (1, '#c4beb2')], H=[(0, '#34322e'), (.5, '#54514a'), (1, '#737067')], S=[(0, '#b49fb4'), (.5, '#d9c5c6'), (1, '#f3e2d6')])) * (1 + f[..., None] * .07); c = mix(c, c * .55, pit); s = u01(fbm(2506, 2, 60, 1.) * .75 + fbm(2508, 30, 400, .8) * .3, -.5, 2.1); c = mix(c, c * hexc(pick(N='#8a8274', H='#4b4a42', S='#c9b4d4')) * 1.1, s * pick(N=.75, H=1., S=.1)); d = u01(fbm(2509, 60, 500, .5), 1.2, 2.6); c = mix(c, c * .6, d * pick(N=.35, H=.6, S=0)); r = .86 + f * .05 - s * .06
    c, h, r = moss(c, h, r, 2507, pick(N=.02, H=.26, S=0)); return h, c, r, 0
def leaves(nx, seed, w=.17, L=.52):
    """scattered fallen leaves: mask, height over the soil, a random number each, distance to the midrib"""
    f1, f2, i, ox, oy = voro(nx, nx, seed, .8); g = RNG(seed + 1).random((nx * nx, 4)); a = g[:, 0][i] * 6.2832; x = ox * np.cos(a) + oy * np.sin(a); y = -ox * np.sin(a) + oy * np.cos(a); y = y + x * x * (g[:, 1][i] - .5) * .9; e = np.abs(y) / (w * (.75 + .5 * g[:, 2][i]) * np.clip(1 - (x / L) ** 2, .001, 1)); m = 1 - sstep(.86, 1.0, e); m = np.where(np.abs(x) < L, m, 0); return m, e, g[:, 3][i], np.abs(y)
@mk('ground', 3., 1.)
def ground():
    """forest and yard soil: brown earth, small stones, a layer of dry leaves, low weeds in patches"""
    n, m, f = fbm(191, 1, 20, 1.3), fbm(192, 8, 200, 1.), fbm(193, 90, 900, .5); f1, f2, i, *_ = voro(60, 60, 194); g = RNG(195).random((3600, 2)); peb = (1 - sstep(.18, .4, f1)) * (g[:, 0][i] > .90); h = n * .012 + m * .004 + f * .001 + peb * .008
    c = ramp(n * .12 + m * .25 + .5, pick(N=[(0, '#3f3223'), (.5, '#6a573f'), (1, '#8f7c5f')], H=[(0, '#15120e'), (.5, '#2b251d'), (1, '#453d31')], S=[(0, '#a65a4a'), (.5, '#cf8258'), (1, '#efb076')])) * (1 + f[..., None] * pick(N=.18, H=.2, S=.03)); c = mix(c, pick(N='#948b7d', H='#4f4b43', S='#ffd2a0'), peb * .7)
    gr = u01(fbm(196, 2, 40, 1.2) + f * .30, .15, .75); gc = mix(pick(N='#3f4726', H='#23281a', S='#2f8f72'), pick(N='#69703f', H='#454630', S='#6cc48a'), u01(fbm(197, 60, 700, .4))); c = mix(c, gc, gr * pick(N=.70, H=.85, S=.85)); h = h + gr * .004 * (1 + f); cov = u01(fbm(2511, 1, 12, 1.2), -.7, .5)
    pal = [(0, pick(N='#5a3f2b', H='#1f1812', S='#a6503a')), (.35, pick(N='#7f6143', H='#32281e', S='#d9824f')), (.7, pick(N='#a58a62', H='#4a3e2e', S='#efb460')), (1, pick(N='#8f6b3c', H='#3b2d1e', S='#ffcf70'))]
    for q, (k, sd) in enumerate(((22, 2520), (30, 2530), (38, 2540))): lm, e, z, y = leaves(k, sd); on = lm * (z < cov * pick(N=.62, H=.75, S=.35)); lc = ramp((z * 7.3) % 1., pal) * (1 - .30 * (1 - sstep(.0, .035, y)))[..., None] * (.92 + .16 * m[..., None]); c = mix(c, c * .62, blur(on, .0028) * .75 * (1 - on)); c = mix(c, lc, on); h = h + on * (.005 + .005 * e * e)
    wet = u01(-fbm(198, 5, 80, .9), pick(N=9, H=-.9, S=9), pick(N=10, H=2.6, S=10)); r = .92 * (1 - wet) + .36 * wet; return h, c, r, 0
@mk('limeflat', 2., 1.)
def limeflat():
    """lime plaster that lies level (tops of walls, terraces, steps): dust, worn paint, mould in soft patches, no streaks"""
    n, m, f = fbm(2551, 1, 20, 1.2), fbm(2552, 6, 160, 1.), fbm(2553, 120, 900, .5); h = n * .003 + m * .0012 + f * .0003; c = ramp(n * .10 + m * .14 + .55, pick(N=[(0, '#d2ccc0'), (.5, '#ebe7de'), (1, '#f8f5ef')], H=[(0, '#4d4d47'), (.5, '#7a7a72'), (1, '#9b9a90')], S=[(0, '#d9c9d2'), (1, '#fff4ea')])) * (1 + f[..., None] * .05)
    s = u01(fbm(2554, 2, 70, 1.05), -.2, 2.0); c = mix(c, c * hexc(pick(N='#a39c8c', H='#55544a', S='#e0d0e0')) * 1.1, s * pick(N=.45, H=1., S=0)); w = sstep(.62, .80, u01(fbm(2555, 4, 120, 1.) + m * .2, -.6, 1.3)); c = mix(c, c * pick(N=.80, H=.62, S=1), w); h = h - w * .0010; cr = cracks(2556, 5, .0018, .03) * pick(N=.5, H=.8, S=0); c = mix(c, c * .5, cr); h = h - cr * .001; return h, c, .90 + f * .04, 0
def blades(n, length, width, seed, R=2048, bend=.5):
    """n grass blades lying in all directions on a repeating square: which blade lies on top at every pixel, how far along it (0 root, 1 tip), across it (0 middle, 1 edge), and its height. Sizes as a share of the tile"""
    g = RNG(seed); k = int(length * R * 1.25) + 2; s = np.linspace(0, 1, k, dtype=np.float32); J = max(1, int(round(width * R * .5))); top = np.full(R * R, -1, np.int32); al, ac, ht = (np.zeros(R * R, np.float32) for _ in range(3)); zb = np.full(R * R, -1., np.float32)
    for a in range(0, n, 6000):
        m = min(6000, n - a); x, y, an, L, b, z = g.random(m), g.random(m), g.random(m) * 2 * np.pi, length * g.uniform(.5, 1.25, m), g.normal(0, bend, m), g.random(m); t = an[:, None] + b[:, None] * s; dx, dy = np.cos(t), np.sin(t); st = (L / k)[:, None]; px, py = x[:, None] + np.cumsum(dx * st, 1), y[:, None] + np.cumsum(dy * st, 1); w = width * (1 - s ** 2.2) * .5
        for j in np.arange(-J, J + 1):
            q = j / max(J, 1); X = ((px - dy * w * q) * R).astype(np.int64) % R; Y = ((py + dx * w * q) * R).astype(np.int64) % R; i = (Y * R + X).ravel(); h = (z[:, None] * .72 + s * (1 - .55 * s) * .45 - abs(q) * .03).astype(np.float32).ravel(); o = np.argsort(h, kind='stable'); i, h = i[o], h[o]; id_ = np.repeat(np.arange(a, a + m), k)[o]; on = h > zb[i]; i, h, id_, sa = i[on], h[on], id_[on], np.tile(s, m)[o][on]; zb[i] = h; top[i] = id_; al[i] = sa; ac[i] = abs(q)
    return [v.reshape(R, R) for v in (top, al, ac, np.maximum(zb, 0))]
def down(a, R):
    q = a.shape[0] // R; return a if q == 1 else a.reshape((R, q, R, q) + a.shape[2:]).mean((1, 3))
@mk('grass', 3., 1.)
def grass():
    """mown lawn seen from standing height: single blades in all directions, dead ones between them, earth where it is thin; broad soft patches"""
    R = 2048; keep = C.R; n1 = int(pick(N=62000, H=52000, S=26000)); top, al, ac, z = blades(n1, pick(N=.022, H=.028, S=.034), pick(N=.0019, H=.0018, S=.0034), 201, R); C.R = R
    try: m, d, e, fi = fbm(202, 1, 12, 1.3), fbm(205, 2, 26, 1.2), fbm(206, 5, 90, 1.), fbm(207, 150, 900, .3)
    finally: C.R = keep
    g = RNG(208); q = g.random(n1); hue = g.random(n1); on = top >= 0; t = np.where(on, top, 0); dead = q[t] < pick(N=.13, H=.50, S=.04) * (1 + .45 * d); lv = ramp(hue[t] * .62 + al * .30 + .06 * e, pick(N=[(0, '#3c4824'), (.35, '#566331'), (.7, '#788344'), (1, '#9aa05c')], H=[(0, '#171b10'), (.4, '#292e1c'), (.75, '#3e402a'), (1, '#55543a')], S=[(0, '#22786a'), (.4, '#33a07a'), (.75, '#62c287'), (1, '#b4e29a')]))
    dc = ramp(hue[t] * .8 + al * .2, pick(N=[(0, '#7d6b43'), (.5, '#a28f5d'), (1, '#bfae7e')], H=[(0, '#3a3222'), (.5, '#5b5038'), (1, '#756a4e')], S=[(0, '#d9c26a'), (1, '#ffe39a')])); c = np.where(dead[..., None], dc, lv) * (.66 + .46 * sstep(.15, .85, z))[..., None] * (1 - .16 * ac)[..., None]
    so = mix(pick(N='#33301d', H='#110f0a', S='#1f665c'), pick(N='#5a4c33', H='#262016', S='#2b8472'), u01(fi + e * .5)); c = np.where(on[..., None], c, so); c = c * (1 + pick(N=.05, H=.09, S=.05) * m)[..., None] * (1 + np.array(pick(N=[.09, .06, .01], H=[.12, .03, -.03], S=[.06, .0, -.03])) * u01(d)[..., None])
    h = z * .0045 + m * .006; return down(h, C.R).astype(np.float32), down(c, C.R).astype(np.float32), np.full((C.R, C.R), .93, np.float32), 0
from . import tex as _T
_asphalt_s = _T.MK.pop('asphalt')[2]                                            # the first draft stays for the stylish set
@mk('asphalt', 3., 1.)
def asphalt():
    """old road surface: broken stone of 6 to 11 mm whose tops the tyres have bared, grey dust in the binder between them, hair cracks, a few fields of alligator cracking. Nearly flat: no waves, only the grain of the stone"""
    if C.st == 'S': return _asphalt_s()
    f1, f2, i, *_ = voro(320, 320, 171, .95); g = RNG(172).random((102400, 3)); s = 1 - sstep(.30, .56, f1); n, m, f = fbm(173, 1, 12, 1.3), fbm(174, 8, 120, 1.), fbm(176, 200, 1000, .3); bare = u01(m * .55 + n * .25 + (g[:, 0][i] - .5) * 2.2, -.55, .75) * s
    b = ramp(m * .16 + f * .14 + .5, pick(N=[(0, '#4e4b46'), (.5, '#6d6963'), (1, '#8b867e')], H=[(0, '#0e0f0f'), (.5, '#1c1c1b'), (1, '#2f2d2a')], S=[(0, '#4b3b66'), (1, '#8f7ba4')])); st = ramp(g[:, 1][i] * .95 + f * .08, pick(N=[(0, '#6f6a62'), (.35, '#8f8a82'), (.7, '#a7a198'), (.9, '#c2bcb1'), (1, '#8f7a68')], H=[(0, '#1f1f1e'), (.4, '#393835'), (.75, '#4f4d48'), (.93, '#67635b'), (1, '#4a3c30')], S=[(0, '#6a5684'), (1, '#8f7ba4')])); c = mix(b, st, bare * .88)
    du = u01(m * .8 + fbm(177, 30, 300, .8) * .4, -.2, 1.6) * (1 - .55 * s); c = mix(c, pick(N='#8d857a', H='#3a342b', S='#8f7ba4'), du * pick(N=.45, H=.60, S=0))          # dust lies between the stones
    a, b_ = fbm(178, 4, 120, 1.3) * .010, fbm(179, 4, 120, 1.3) * .010; k1, k2, j, *_ = voro(26, 26, 180, .95, (a, b_)); fld = u01(fbm(181, 1, 7, 1.5), pick(N=1.05, H=.35, S=9), pick(N=1.35, H=.85, S=10)); al = (1 - sstep(.010, .050, k2 - k1)) * fld; cr = np.maximum(al * .9, cracks(175, 3, .0011, .06) * pick(N=.75, H=1., S=0)); c = c * (1 - .80 * cr)[..., None]; c = mix(c, c * (.90 + .22 * RNG(182).random(676)[j])[..., None], fld)
    h = s * (.45 + .55 * g[:, 2][i]) * pick(N=.0010, H=.0010, S=0) + f * .00012 - cr * .0022; return h, c, np.clip(.90 - bare * .10 + f * .02 + cr * .05, 0, 1), 0
@mk('washedcon', 2., 1.)
def washedcon():
    """washed concrete of the squares: fine gravel of 4 to 9 mm that stands out of grey cement, dusty, no joints"""
    n, m, f = fbm(3601, 1, 16, 1.3), fbm(3602, 8, 90, 1.2), fbm(3603, 160, 900, .6); f1, f2, i, *_ = voro(270, 270, 3604, .95, (f * .0009, m * .0009)); q = RNG(3605).random((270 * 270, 3))[i]; st = 1 - sstep(.30, .52, f1 / (.75 + .45 * q[..., 0])); bare = u01(fbm(3606, 3, 40, 1.2), .25, 1.2) * .7; st = st * (1 - bare)
    cem = ramp(n * .25 + m * .25 + .5, pick(N=[(0, '#8f8a82'), (.5, '#a5a19a'), (1, '#bab6ae')], H=[(0, '#26241f'), (.5, '#38352e'), (1, '#4c483e')], S=[(0, '#cdb9b4'), (1, '#e6d7cc')])); t = q[..., 1]; peb = ramp(t, pick(N=[(0, '#6d6a66'), (.25, '#8f8b86'), (.5, '#a9a39a'), (.72, '#b9aa94'), (.88, '#c9c5bd'), (1, '#9a7c6c')], H=[(0, '#22211d'), (.5, '#403d36'), (1, '#575248')], S=[(0, '#b79aa8'), (1, '#f0e0d0')]))
    c = mix(cem, peb * (.94 + .12 * q[..., 2:3]), st * .85); gap = sstep(.40, .58, f1) * (1 - bare); c = c * (1 - .16 * gap)[..., None] * (1 + f[..., None] * .05); c = mix(c, pick(N='#b8b1a4', H='#3f3b2f', S='#f3e3d2'), u01(fbm(3607, 2, 26, 1.2), .1, 1.1) * .30); h = st * .0011 * (.5 + q[..., 0]) + n * .0008 + f * .00015; r = .88 + f * .04
    if C.st == 'H': c, h, r = moss(c, h, r, 3608, .26)
    return h, c, r, 0
@mk('quaycrete', 4., 1.)
def quaycrete():
    """old cast concrete of quays and abutments, grey: lifts of uneven height, narrow form boards that show as fine lines, few tie holes at odd places (half of them filled with pale mortar), gravel nests, white runs of lime from the seams; the tint gives the colour"""
    U, W = uv(); n, m, f = fbm(3621, 1, 8, 1.5), fbm(3622, 8, 120, 1.2), fbm(3623, 120, 900, .6); g = RNG(3624); Z = np.array([0., .19, .43, .60, .87, 1.]); lift = np.clip(np.searchsorted(Z, W, side='right') - 1, 0, 4); wob = fbm(3625, 2, 30, 1.2) * .0012; ds = np.min(np.abs((W + wob)[None] - Z[:, None, None]), 0) * 4; jt = 1 - sstep(.002, .010, ds)
    bd = W * 23; ib = np.floor(bd).astype(int) % 23; bt = g.normal(size=(23, 6)); xb = (U * 1.5 + g.random(23)[ib]) % 1; db = np.minimum(bd % 1, 1 - bd % 1) * 4 / 23; bl = (1 - sstep(.0008, .0045, db)) * .5; seg = np.floor(((U + g.random(5)[lift]) % 1) * 2).astype(int); tn = bt[ib, seg] * .045 + g.normal(size=(5, 2))[lift, seg] * .05; vj = np.abs(((U + g.random(5)[lift]) * 2) % 1); vj = 1 - sstep(.0008, .0035, np.minimum(vj, 1 - vj) * 2)
    tie = np.zeros_like(U); plug = np.zeros_like(U)
    for k in range(17):
        x, y, q = g.random(3); r = np.hypot((U - x + .5) % 1 - .5, (W - y + .5) % 1 - .5) * 4
        if q < .5: tie = np.maximum(tie, 1 - sstep(.012, .019, r))
        else: plug = np.maximum(plug, 1 - sstep(.030, .046, r + m * .006))
    f1, f2, i, *_ = voro(300, 300, 3626, .95); nest = u01(fbm(3627, 5, 40, 1.2) + .35 * np.exp(-(ds / .16) ** 2), 1.05, 1.55); st_ = (1 - sstep(.25, .5, f1)) * nest
    c = ramp(n * .26 + m * .13 + tn + .5, pick(N=[(0, '#86837b'), (.5, '#a19d94'), (1, '#b9b5ab')], H=[(0, '#45443e'), (.5, '#58574f'), (1, '#6b695f')], S=[(0, '#f2dfd2'), (1, '#fff5ea')])); lime = u01(fbm(3628, 3, 60, 1.0, (1, 14)) - ((W - Z[lift]) * 4) * 1.3, .55, 1.5); c = mix(c, pick(N='#cfccc2', H='#77756a', S='#ffffff'), lime * pick(N=.42, H=.30, S=0)); d = u01(fbm(3629, 3, 40, 1.2, (1, 11)), .0, 1.6) * pick(N=.38, H=.62, S=0); c = mix(c, c * hexc(pick(N='#6b675e', H='#262621', S='#ffffff')), np.clip(d, 0, .85)); cr = cracks(3630, 3, .0016, .02) * pick(N=.7, H=1, S=0)
    c = mix(c, c * .62, nest * .35); c = mix(c, hexc(pick(N='#8f877b', H='#4a463c', S='#ffffff')), st_ * .55); c = mix(c, hexc(pick(N='#bdb8ab', H='#6d6a5e', S='#ffffff')), plug * .55); c = c * (1 - np.clip(jt * .42 + bl * .22 + vj * .30 + tie * .72 + cr * .5, 0, .85))[..., None]; c = c * (1 + f * .06)[..., None]; r = .88 + f * .03; h = n * .0014 + m * .0008 + f * .0003 + tn * .012 - jt * .0030 - bl * .0009 - vj * .0016 - tie * .006 + plug * .0010 - nest * .0025 + st_ * .0035 - cr * .0016
    if C.st == 'H': c, h, r = moss(c, h, r, 3631, .22)
    return h, c, np.clip(r, 0, 1), 0
@mk('roadpaint', 2., 1., mask=True)
def roadpaint():
    """thermoplastic road paint after years of tyres and rain, 2 m along u. Bands along v: eight lines of 12.5 cm (0 to 1 m), two bars of 47 cm (1.00 to 1.47 and 1.47 to 1.94). The paint is gone from the tops of the stones first, then in fields; the borders are nibbled. Colour by tint"""
    U, W = uv(); V = (1 - W) * 2.; line = V < 1.; k = np.where(line, .125, .47); q = np.where(line, V, V - 1.) % k; d = np.minimum(q, k - q); f1, f2, i, *_ = voro(214, 214, 2601, .95); g = RNG(2602).random((45796, 2)); s = 1 - sstep(.28, .60, f1); n, m, f = fbm(2603, 2, 26, 1.1, (1, 1.6)), fbm(2604, 14, 260, .9), fbm(2605, 200, 1000, .3)
    w = n * pick(N=.42, H=1.10, S=.2) + m * pick(N=.34, H=.55, S=.1) + s * (g[:, 0][i] - .25) * pick(N=.55, H=.95, S=.2) + f * .16 + pick(N=-.92, H=-.10, S=-3) + .75 * (1 - sstep(0., .011, d + .004 * m)); a = 1 - sstep(-.10, .12, w); a = a * (V < 1.94)
    c = ramp(m * .14 + f * .10 + .66, pick(N=[(0, '#a9a49a'), (.6, '#ddd9d0'), (1, '#f4f1ea')], H=[(0, '#5f5b52'), (.6, '#a19b8e'), (1, '#c4beb0')], S=[(0, '#ffffff'), (1, '#ffffff')])); c = c * (1 - .30 * sstep(-.75, .0, w))[..., None]; ck = 1 - sstep(.006, .03, np.abs(fbm(2606, 5, 90, 1.2))); c = c * (1 - pick(N=.10, H=.26, S=0) * ck)[..., None]; return s * .0004 + a * .0003, c, .74 + f * .04, 0, a
@mk('courtpuddle', 2., 1.)
def courtpuddle():
    """rain water that stands in the low places of the brick court: the same bricks as `templebrick` (laid with the same uv they run on below the water), dark from the wet and the mud, under a still surface"""
    h, c, r, *_ = _T.MK['templebrick'][2](); m = u01(fbm(2611, 2, 30, 1.4), -.6, .9); c = mix(c * pick(N=.55, H=.62, S=.9), pick(N='#4a4034', H='#1c1a15', S='#e8c8b0'), .22 + .40 * m); return h * 0, c, np.full_like(r, .07) + .03 * m, 0
