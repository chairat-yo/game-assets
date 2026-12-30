"""old city: walls, gates, bastions, moat"""
import numpy as np
from .geo import *
from . import kit as K
from .assets import asset
HT, TH = 4.1, 1.7                                                             # height to the walkway, thickness
def straight(st, L=4., seed=0, ruin=None):
    """one wall module: plinth, body, projecting band, walkway and battlements; front to -y"""
    g = np.random.default_rng(seed); bh = st.brick[1] + st.brick[2]; keep = None
    if ruin is not None: prof = lambda x: ruin(x); keep = lambda x, z: z < prof(x)
    o = []
    for s, sd in ((0, 0), (180, 5)):
        f = K.bricks(st, L, HT - .5, seed + sd, keep).mv(-L / 2, -TH / 2, .5) + K.bricks(st, L, .5, seed + sd + 1).mv(-L / 2, -TH / 2 - .10, 0) + K.bricks(st, L, .10, seed + sd + 2).mv(-L / 2, 0, -.10).rot('x', -90).mv(0, -TH / 2, .5)
        if ruin is None:
            for i, (z, d) in enumerate(((HT - .42, .05), (HT - .42 + bh, .10), (HT - .42 + 2 * bh, .05))): f = f + K.bricks(st, L, bh, seed + sd + 10 + i, depth=.14).mv(-L / 2, -TH / 2 - d, z)
        o.append(f.rot('z', s))
    if ruin is None:
        o.append(K.bricks(st, L, TH - .1, seed + 20).mv(-L / 2, 0, -(TH - .1) / 2).rot('x', -90).mv(0, 0, HT)); n = max(1, round(L / 1.333)); w = L / n
        for i in range(n): o.append(K.merlon(st, w - .16, 1.0, .46, seed + 30 + i).mv(-L / 2 + (i + .5) * w, -TH / 2 + .20, HT + .14))
        o.append(K.brickbox(st, L, .46, .15, seed + 60).mv(0, -TH / 2 + .20, HT))
    return join(o)
@asset('CityWall_Straight', 'Old City', 'กำแพงเมือง ช่วงตรง')
def wall(st): return straight(st, 4., 11)
@asset('ThaPhaeGate', 'Old City', 'ประตูท่าแพ')
def thaphae(st):
    o = []; W = 4.6
    for s in (-1, 1):
        a = K.brickbox(st, 1.5, 2.5, 6.0, 70 + s).mv(s * (W / 2 + .75), 0, 0) + K.brickbox(st, 1.7, 2.7, .55, 80 + s).mv(s * (W / 2 + .85), 0, 0); a = a + K.brickbox(st, 1.62, 2.62, .16, 84 + s).mv(s * (W / 2 + .77), 0, 5.35) + K.brickbox(st, 1.7, 2.7, .10, 86 + s).mv(s * (W / 2 + .77), 0, 5.51)
        for i, (x, h) in enumerate(((.40, 1.02), (1.10, .86))): a = a + K.merlon(st, .70, h, .5, 90 + i + 5 * s).mv(s * (W / 2 + x), -.95, 6.0) + K.merlon(st, .70, h, .5, 95 + i + 5 * s).mv(s * (W / 2 + x), .95, 6.0)
        for i, (x, h) in enumerate(((1.5 + .35, 5.2), (1.5 + 1.05, 4.7))): a = a + K.brickbox(st, .7, 2.1, h, 100 + i * 5 + s).mv(s * (W / 2 + x), 0, 0) + K.merlon(st, .68, .82, .46, 110 + i * 3 + s).mv(s * (W / 2 + x), -.75, h)
        o.append(a); o.append(gateleaf(st, W / 2 - .06, 5.1, s).mv(-s * (W / 2 - .06), 0, 0).rot('z', -s * st.pick(72, 58, 72)).mv(s * (W / 2 - .02), .35, .08))
        o.append(straight(st, 8., 120 + s).mv(s * (W / 2 + 2.9 + 4.), 0, 0))
    return join(o)
def gateleaf(st, w, h, s):
    """teak gate leaf hinged at x = +-w, planks with iron straps and studs"""
    a = K.planks(st, w, h, 'teak', .27, .10, seed=5).mv(s * w / 2, -.05, 0)
    for z in (.45, 1.75, 3.05, 4.45): a = a + box(w - .04, .10, .20, .012 * st.bev, 'teak').mv(s * w / 2, -.10, z) + box(w - .1, .02, .07, .004, 'steel').mv(s * w / 2, -.165, z)
    n = 9; x, z = np.meshgrid((np.arange(n) + .5) / n * w, [.45, 1.75, 3.05, 4.45]); st_ = D_stud(st); return a + arr(st_, None, np.c_[s * x.ravel(), np.full(x.size, -.175), z.ravel()])
def D_stud(st): return lathe([(.026, 0), (.024, .012), (.012, .022), (.001, .025)], 10, 'steel', cap=False).rot('x', 90)
# ------------------------------------------------------------------ more of the old city
from .a_chedi import orientto, weather, rubble, orientto, flowers, stair, sub, erode
from . import sdf as D
import math
def ring(st, r, h, a0, a1, seed=0, keep=None, batter=0.):
    """brick wall bent round a circle, outside face; angles in degrees, 0 = -y"""
    L = abs(math.radians(a1 - a0)) * r; p = K.bricks(st, L, h, seed, keep)
    if st.lod: n = 24 if st.lod == 1 else 12; X = np.linspace(0, L, n + 1); p = grid(np.stack(np.broadcast_arrays(X[:, None], 0., np.array([0, h])[None]), -1), 'brickwall', np.stack(np.meshgrid(X, [0, h], indexing='ij'), -1)); p = orientto(p, (0, -1, 0))
    a = math.radians(a0) + p.v[:, 0] / r; q = r - p.v[:, 1] - batter * p.v[:, 2]; return p.cp(v=np.c_[np.sin(a) * q, -np.cos(a) * q, p.v[:, 2]])
def annulus(st, r0, r1, z, a0, a1, up=1):
    k = st.n(48, 16); t = np.radians(np.linspace(a0, a1, k + 1)); return orientto(grid(np.stack([np.stack([np.sin(t) * q, -np.cos(t) * q, np.full(k + 1, z)], 1) for q in (r0, r1)], 1), 'brickwall'), (0, 0, up))
@asset('CityWall_Bastion', 'Old City', 'แจ่งเมือง (ป้อมมุม)')
def bastion(st):
    """rounded corner tower (chaeng) above the moat; the straight walls leave it at right angles"""
    r = 6.2; o = [ring(st, r, HT, -100, 190, 201, batter=.04), ring(st, r + .12, .5, -100, 190, 202), annulus(st, r - .3, r + .10, .5, -100, 190)]; bh = st.brick[1] + st.brick[2]
    for i, (z, d) in enumerate(((HT + .14 - 3 * bh, .0), (HT + .14 - 2 * bh, .06), (HT + .14 - bh, .0))): q = r - .04 + d; o += [ring(st, q, bh, -100, 190, 204 + i).mv(0, 0, z), annulus(st, r - .5, q - .02, z + .004, -100, 190, -1), annulus(st, r - .5, q - .02, z + bh - .004, -100, 190, 1)]
    n = 22; A = np.linspace(-96, 186, n); g = np.random.default_rng(3)
    for i, a in enumerate(A):
        if st.k == 'H' and g.random() < .18: continue
        o.append(K.merlon(st, 1.12, 1.0, .46, 210 + i).mv(0, -r + .42, HT + .14).rot('z', a))
    k = st.n(48, 16); t = np.radians(np.linspace(-100, 190, k + 1)); R = np.array([r - .16, r - .72]); w = grid(np.stack([np.stack([np.sin(t) * q, -np.cos(t) * q, np.full(k + 1, HT + .14)], 1) for q in R], 1), 'brickwall'); o.append(orientto(w, (0, 0, 1))); w = grid(np.stack([np.stack([np.sin(t) * (r - .72), -np.cos(t) * (r - .72), np.full(k + 1, z)], 1) for z in (HT, HT + .14)], 1), 'brickwall'); o.append(w if (normals(w) * -w.v * [1, 1, 0]).sum() > 0 else w.flip())
    c = np.radians(np.linspace(-100, 190, k + 1)); top = np.c_[np.sin(c) * (r - .70), -np.cos(c) * (r - .70), np.full(k + 1, HT)]; o.append(orientto(ngon(top, 'paver'), (0, 0, 1)).tint((.8, .62, .5)))
    e0, e1 = [np.array([math.sin(math.radians(a)) * r, -math.cos(math.radians(a)) * r]) for a in (-100, 190)]; d = e1 - e0; L = float(np.hypot(*d)); an = math.degrees(math.atan2(d[1], d[0])); back = K.bricks(st, L, HT, 240).mv(0, 0, 0); q = back.rot('z', an).mv(e0[0], e0[1], 0); nn = normals(q)[:, :2].mean(0); q = q if nn @ (-(e0 + e1) / 2) < 0 else K.bricks(st, L, HT, 240).mv(-L / 2, 0, 0).rot('z', an + 180).mv(*((e0 + e1) / 2), 0); o.append(q); return join(o)
@asset('CityWall_Ruin', 'Old City', 'กำแพงเมืองเก่า ช่วงพัง')
def wallruin(st):
    """8 m of old wall that has crumbled to a slope, with fallen bricks and grass on top"""
    L = 8.; pr = lambda x: 1.0 + 2.7 * np.exp(-((x - 5.6) / 2.6) ** 2) + .55 * vnoise(np.c_[x * .9, x * 0 + 3, x * 0], 1, 9, 3) + 0.; o = []
    for s, sd in ((0, 301), (180, 305)): f = (lambda x, z, s=s: z < pr(x if s == 0 else L - x)); o.append(weather(K.bricks(st, L, HT, sd, f, depth=.14).mv(-L / 2, -TH / 2, 0), st, sd, 1., f=.4).rot('z', s))
    n = (54, 20, 9)[st.lod]; X = np.linspace(0, L, n); Y = np.linspace(-1, 1, max(5, n // 5)); xx, yy = np.meshgrid(X, Y, indexing='ij'); Z = pr(X)[:, None] - .06 + .18 * vnoise(np.c_[xx.ravel() * 2.4, yy.ravel() * 2.4, 0 * xx.ravel()], 1, 11, 3).reshape(xx.shape) + .22 * (1 - yy ** 2); q = grid(np.stack([xx - L / 2, yy * (TH / 2 - .03), Z], -1), 'brickwall'); o.append(orientto(boxuv(q), (0, 0, 1)).tint((.62, .58, .52)))
    for s in (-1, 1): z = float(pr(np.array([0. if s < 0 else L]))[0]); o.append(K.bricks(st, TH, z, 310 + s).mv(-TH / 2, -L / 2, 0).rot('z', 90 * s))
    o.append(rubble(st, st.pick(420, 800, 90), lambda a, b: ((a * 2 - 1) * 4.6, np.where(b < .5, -1, 1) * (TH / 2 + .1 + 1.9 * ((b * 2) % 1) ** 1.6), a * 0 + .02 + .25 * np.exp(-((b * 2) % 1) * 5)), 12, s=(st.brick[0], st.brick[0] * .5, st.brick[1]))); return join(o)
@asset('CityWall_Stairs', 'Old City', 'บันไดขึ้นกำแพง')
def wallstairs(st):
    run = 5.4; o = [straight(st, 4. * 2, 321)]; s = join([K.brickbox(st, run / 12, 1.3, round(HT * (i + 1) / 12, 3), 330 + i).mv(-run / 2 + (i + .5) * run / 12, 0, 0) for i in range(12)]); o.append(s.mv(0, TH / 2 + .66, 0)); return join(o)
@asset('Gate_SuanPrung', 'Old City', 'ประตูสวนปรุง')
def suanprung(st): return gate2(st, 4.2, 4.6, 400, True)
@asset('Gate_ChangPhueak', 'Old City', 'ประตูช้างเผือก')
def changphueak(st): return gate2(st, 5.4, 4.4, 440, False)
def gate2(st, W, H, seed, arch):
    """plain rebuilt gate: two thick towers with stepped battlements"""
    o = []
    for s in (-1, 1):
        a = K.brickbox(st, 3.0, 3.0, H + .6, seed + s).mv(s * (W / 2 + 1.5), 0, 0) + K.brickbox(st, 3.24, 3.24, .5, seed + 5 + s).mv(s * (W / 2 + 1.62 - .12), 0, 0) + K.brickbox(st, 3.2, 3.2, .2, seed + 8 + s).mv(s * (W / 2 + 1.5), 0, H - .1)
        for i, x in enumerate((.45, 1.5, 2.55)):
            for y in (-1.22, 1.22): a = a + K.merlon(st, .92, 1.05, .46, seed + 20 + i + 7 * s).mv(s * (W / 2 + x), y, H + .6)
        o += [a, straight(st, 4., seed + 40 + s).mv(s * (W / 2 + 5.), 0, 0)]
    if arch:
        t = np.linspace(-1, 1, 25); low = np.c_[t * W / 2, H - 1.35 + .95 * np.sqrt(np.clip(1 - np.abs(t) ** 2.2, 0, 1))]; o.append(prism(np.r_[low, [[W / 2, H + .35], [-W / 2, H + .35]]], 2.2, .02, 'brickwall')); n = int(W / 1.05); o += [K.merlon(st, .92, .95, .46, seed + 60 + i).mv(-W / 2 + (i + .5) * W / n, -.86, H + .35) for i in range(n)]
    return join(o)
@asset('Moat_Bank', 'Old City', 'คูเมือง ช่วง 4 เมตร')
def moat(st):
    """one bank of the moat: brick revetment, stone edge, grass strip; the water sheet reaches 9 m out to the middle"""
    o = [K.bricks(st, 4., 2.2, 501).mv(-2, 0, -2.0), box(4., .46, .16, .025 * st.bev, 'concrete').tint((.92, .88, .82)).mv(0, .20, .18)]; o = [weather(o[0], st, 5, 1.2, 1.5, f=.5).tint(np.array((.72, .70, .62))), o[1]]; v = np.array([[[x, y, z] for y, z in ((.40, .16), (1.2, .20), (3.0, .16))] for x in np.linspace(-2, 2, 5)]); o.append(orientto(grid(v, 'grass'), (0, 0, 1))); w = grid(np.array([[[x, y, -.55] for y in np.linspace(-9., .02, 7)] for x in np.linspace(-2, 2, 5)]), 'water'); o.append(orientto(w, (0, 0, 1))); o.append(orientto(grid(np.array([[[x, y, -2.0] for y in (-9., .02)] for x in (-2., 2.)]), 'soil'), (0, 0, 1)).tint((.4, .42, .36))); return join(o)
@asset('Moat_Fountain', 'Old City', 'น้ำพุคูเมือง')
def fountain(st):
    """jets as thin water cones over a floating ring"""
    o = [sweep(np.c_[np.cos(np.linspace(0, 2 * np.pi, 33)[:-1]) * 1.5, np.sin(np.linspace(0, 2 * np.pi, 33)[:-1]) * 1.5, np.zeros(32)], circ(.09, 8), 'plastic', closed=True).tint((.25, .25, .27))]; g = np.random.default_rng(2)
    if st.k == 'H': return join(o).rot('x', 6).mv(0, 0, .15)
    for i in range(st.n(18, 6)):
        a = i / st.n(18, 6) * 2 * np.pi; t = np.linspace(0, 1, 12); h = 2.4 + .3 * g.random(); P = np.c_[np.cos(a) * (1.45 - 1.2 * t), np.sin(a) * (1.45 - 1.2 * t), .1 + h * 4 * t * (1 - t) * .5 + h * .0]; o.append(tube(P, np.linspace(.016, .034, 12), 6, 'water'))
    t = np.linspace(0, 1, 14); o.append(tube(np.c_[0 * t, 0 * t, 4.2 * t], .03 + .10 * t ** 2, 8, 'water')); return join(o)
@asset('ThreeKingsMonument', 'Old City', 'อนุสาวรีย์สามกษัตริย์')
def threekings(st):
    """bronze group of the three founders on a stepped plinth: Ngam Muang, Mangrai, Ram Khamhaeng"""
    o = [box(9.0, 6.4, .22, .03 * st.bev, 'paver', True).tint((1.05, .95, .88)), box(7.6, 5.0, .22, .03 * st.bev, 'paver', True).tint((1.05, .95, .88)).mv(0, 0, .22)]; o += [loft([(1, 0), (1, .22), (.955, .30), (.955, 1.25), (1., 1.34), (1., 1.55)], 'square', b=.012 * st.bev, m='stone' if st.k == 'H' else 'limewash', r=.01).sc(2.55, 1.45, 1).mv(0, 0, .44)]
    pl = box(2.6, .05, .62, .015, 'gilt' if st.k != 'H' else 'bronze').mv(0, -1.44, 1.22); o.append(pl); poses = ((-1.25, 0, 10, 0), (0, 1, 0, .10), (1.25, 2, -10, 0)); tb = (1, 1, 1); o += [king(st, k).sc(1.12).rot('z', a).mv(x, -.05 + y, 1.99).tint(tb) for x, k, a, y in poses]
    for s in (-1, 1): o += [flowers(st, .20, 3).mv(s * 1.7, -2.2, .44), K.parasol(st, 3.2, .45, 'gilt', 3).mv(s * 3.2, -1.7, .44)]
    o.append(box(1.8, .5, .62, .02 * st.bev, 'limewash', True).mv(0, -2.2, .44)); o += [flowers(st, .15, i).mv(x, -2.2, 1.06) for i, x in enumerate((-.6, 0, .6))]; return join(o)
def head(st, m, vox=.0062):
    """calm face, about .30 m high, chin at z=-.15; looks to -y"""
    v = vox * (1, 2.4, 4.5)[st.lod]; F = [(D.ell((0, .025, .035), (.105, .128, .125)), .03), (D.ell((0, -.022, -.048), (.082, .092, .092)), .05), (D.ell((0, -.078, -.118), (.034, .032, .026)), .03), (D.chain([(0, .035, -.10), (0, .045, -.26)], [.064, .078]), .03), (D.chain([(0, -.108, .036), (0, -.128, -.012), (0, -.138, -.032)], [.010, .013, .0185]), .014), (D.ell((0, -.112, -.070), (.030, .016, .0075)), .008), (D.ell((0, -.108, -.086), (.024, .016, .009)), .008)]
    f = D.U(F, .04); br = D.chain([(.020, -.105, .043), (.050, -.102, .053), (.084, -.074, .040)], [.007, .0085, .005]); eye = D.ell((.044, -.088, .016), (.021, .019, .0105)); soc = D.ell((.044, -.118, .018), (.030, .022, .016)); lid = D.chain([(.024, -.103, .021), (.044, -.108, .027), (.066, -.095, .020)], [.0035, .004, .003]); ala = D.ell((.018, -.120, -.034), (.0105, .014, .010)); ear = D.ell((.110, .018, -.012), (.012, .026, .046)); lobe = D.ell((.108, .010, -.062), (.010, .012, .020)); chk = D.ell((.056, -.066, -.030), (.030, .030, .028))
    def fn(p):
        q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = f(p); d = D.smin(d, chk(q), .035); d = -D.smin(-d, soc(q), .014); d = D.smin(d, eye(q), .003); d = D.smin(d, br(q), .012); d = np.minimum(d, lid(q)); d = D.smin(d, ala(q), .008); d = D.smin(d, D.smin(ear(q), lobe(q), .012), .008); return d
    return D.mesh(fn, (-.15, -.18, -.27), (.15, .19, .19), v, m, .35)
def king(st, i):
    """standing crowned figure, 2.7 m, in royal dress; bronze"""
    key = (st.k, st.lod, i)
    if key in _KG: return _KG[key]
    m = 'bronze'; N = st.n(30, 9); o = []; hz = 2.285                                       # chin at 2.21: seven and a half heads
    F = [(D.ell((0, .02, 1.86), (.235, .150, .20)), .08), (D.ell((0, -.015, 1.74), (.215, .150, .17)), .08), (D.chain([(-.215, .025, 1.965), (.215, .025, 1.965)], [.088, .088]), .07), (D.chain([(-.11, .035, 2.035), (0, .04, 2.075), (.11, .035, 2.035)], [.05, .07, .05]), .07), (D.ell((0, .01, 1.46), (.192, .140, .21)), .09), (D.ell((0, .02, 1.24), (.205, .160, .16)), .07), (D.ell((.095, -.115, 1.80), (.095, .055, .075)), .05), (D.ell((-.095, -.115, 1.80), (.095, .055, .075)), .05)]
    B = [(D.chain([(s * .105, .02, 1.14), (s * .150, .0, .84), (s * .155, .02, .60)], [.150, .150, .112]), .05) for s in (-1, 1)] + [(D.chain([(0, .04, 1.05), (0, .06, .76)], [.13, .07]), .07)]          # chong kraben: full, gathered breeches to below the knee
    L = [(D.chain([(s * .155, .025, .60), (s * .160, .045, .40), (s * .160, .03, .12)], [.076, .074, .050]), .03) for s in (-1, 1)] + [(D.chain([(s * .160, .06, .055), (s * .170, -.10, .045), (s * .178, -.21, .040), (s * .180, -.265, .085)], [.058, .056, .040, .010]), .03) for s in (-1, 1)]
    R_ = [(s * .225, .025, 1.965) for s in (-1, 1)]; AR = {0: (((.375, .03, 1.69), (.330, -.235, 1.555)), ((-.385, .06, 1.67), (-.400, -.095, 1.425))), 1: (((.405, -.02, 1.72), (.475, -.290, 1.800)), ((-.385, .06, 1.68), (-.215, -.225, 1.500))), 2: (((.385, .06, 1.67), (.400, -.095, 1.425)), ((-.375, .03, 1.69), (-.300, -.250, 1.575)))}[i]; H = []
    for s, (el, wr) in zip((1, -1), AR):
        F += [(D.chain([(s * .225, .025, 1.965), el], [.088, .064]), .05), (D.chain([el, wr], [.063, .042]), .02)]; d = nz(np.subtract(wr, el)); w = np.array(wr); fist = i != 1 or s < 0
        if fist: H += [(D.ell(tuple(w + d * .055), (.046, .050, .046)), .02), (D.chain([tuple(w + d * .03 + [-s * .03, 0, .02]), tuple(w + d * .075 + [-s * .035, 0, .035])], [.016, .013]), .012)]
        else:                                                                   # the middle king points out the plan of the new city
            H += [(D.ell(tuple(w + d * .050), (.040, .046, .024)), .02)] + [(D.chain([tuple(w + d * .075 + [x, 0, 0]), tuple(w + d * (.165 if k == 1 else .105) + [x * 1.1, 0, (-.004 if k == 1 else -.035)])], [.0125, .010]), .008) for k, x in enumerate((-.028, -.009, .010, .028))]
        for t, r in ((.16, .066), (.86, .050)): P = np.array(el) + (w - el) * t; o.append(orientto(lathe([(r, -.022), (r + .016, -.012), (r + .016, .012), (r, .022)], N, m, cap=False), d).mv(P))                # bracelets
        a_ = np.array([s * .225, .025, 1.965]); u = nz(np.array(el) - a_); o.append(orientto(lathe([(.076, -.03), (.092, -.015), (.092, .015), (.074, .03)], N, m, cap=False), u).mv(a_ + (np.array(el) - a_) * .60))
    f, g, h, k_ = D.U(F, .05), D.U(B, .05), D.U(L, .03), D.U(H, .015); fold = lambda p: .0075 * np.sin(np.arctan2(p[:, 0] - np.sign(p[:, 0]) * .15, -p[:, 1]) * 11 + p[:, 2] * 7) * np.clip((p[:, 2] - .55) * 6, 0, 1) * np.clip((1.16 - p[:, 2]) * 8, 0, 1)
    fn = lambda p: np.minimum(D.smin(D.smin(f(p), h(p), .02), k_(p), .015), D.smin(g(p) + fold(p), f(p), .025)); v = (.0125, .030, .052)[st.lod]; o.append(D.mesh(fn, (-.62, -.52, .0), (.62, .34, 2.10), v, m, .35)); o.append(head(st, m).mv(0, -.005, hz))
    # cloth: front panel with a flame tip, two side tails, sash, belt, broad collar
    def cloth(P, w, n=14, wv=.012, t=.012):
        S = catmull(np.array(P, float), 6); S = resample(S, n); T = nz(np.gradient(S, axis=0)); u = np.linspace(-1, 1, 9); wd = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w); X = nz(np.cross(T, [0, 1, .001])); Y = np.cross(X, T); G = S[:, None] + X[:, None] * (wd[:, None] * u)[..., None] + Y[:, None] * (wv * np.cos(u * 3 * np.pi)[None] * np.linspace(.4, 1, n)[:, None])[..., None]; q = grid(G, m); return q + q.flip().mv(0, t, 0)
    o += [cloth([(0, -.165, 1.27), (0, -.200, 1.05), (0, -.215, .80), (0, -.205, .56)], [.085, .10, .115, .012]), cloth([(.155, -.125, 1.25), (.225, -.150, 1.02), (.255, -.125, .74)], [.05, .075, .010]), cloth([(-.155, -.125, 1.25), (-.225, -.150, 1.02), (-.255, -.125, .74)], [.05, .075, .010])]
    ring = lambda z, a_, b_, w_, t_: sweep(np.array([(math.sin(a) * a_, .01 - math.cos(a) * b_, z) for a in np.linspace(0, 2 * np.pi, 33)[:-1]]), rect(t_, w_, t_ * .3), m, up=(0, 0, 1), closed=True)
    o += [ring(1.285, .212, .172, .075, .022), ring(1.245, .222, .180, .018, .03), ring(1.325, .206, .166, .018, .03), K.leaf(.13, .10, .03, m, 0, .4).mv(0, -.205, 1.23)]; o.append(K.leaf(.10, .10, .03, m, 0, .4).rot('x', 180).mv(0, -.205, 1.33))
    for r0, r1, z0, z1 in ((.085, .215, 2.055, 1.965),):                          # collar lies on the shoulders
        A_ = np.linspace(-2.6, 2.6, 25); G = np.stack([np.stack([np.sin(A_) * r * (1.12 if r > .1 else 1), .02 - np.cos(A_) * r * .80, np.full(25, z) - .055 * np.clip(np.cos(A_), 0, 1) * (r - .085) / .13], 1) for r, z in ((.088, 2.075), (.15, 2.052), (.218, 1.985), (.222, 1.965), (.210, 1.960))]); q = grid(G, m); o.append(q if normals(q)[:, 2].sum() > 0 else q.flip()); o += [lathe([(.012, 0), (.009, .008), (.001, .012)], 8, m, cap=False).rot('x', 60).rot('z', math.degrees(a)).mv(math.sin(a) * .205, .02 - math.cos(a) * .150, 2.005 - .05 * max(0, math.cos(a))) for a in np.linspace(-1.9, 1.9, 13)]
    S_ = np.array([(.20, -.03, 2.03), (.12, -.158, 1.90), (-.02, -.178, 1.68), (-.14, -.150, 1.46), (-.19, -.08, 1.33)]); o.append(sweep(resample(catmull(S_, 6), 18), rect(.075, .014, .004), m, up=(0, -1, .3)))
    # pointed crown on a jewelled band, with ear pieces
    crown = {0: [(.118, .0), (.128, .010), (.128, .040), (.118, .050), (.112, .095), (.120, .105), (.104, .130), (.088, .175), (.095, .185), (.074, .215), (.052, .265), (.057, .273), (.030, .325), (.014, .43), (.002, .55)], 1: [(.118, .0), (.130, .010), (.130, .045), (.118, .055), (.114, .10), (.124, .112), (.100, .15), (.106, .16), (.078, .21), (.084, .22), (.056, .27), (.060, .28), (.032, .34), (.015, .48), (.002, .64)], 2: [(.118, .0), (.128, .010), (.128, .040), (.118, .050), (.118, .115), (.108, .16), (.080, .205), (.050, .235), (.054, .245), (.026, .285), (.012, .36), (.002, .46)]}[i]; C_ = [lathe(crown, N, m).sc(1.0, 1.16, 1)]
    if st.lod < 2: C_ += [K.leaf(.075 if j % 2 else .11, .042, .016, m, 0, .4).mv(0, -.126, .02).rot('z', j * 30) .sc(1, 1.16, 1) for j in range(12)]; C_ += [K.leaf(.12, .065, .016, m, .2, .4).rot('y', s * 14).rot('z', s * 80).mv(s * .128, -.01, -.045) for s in (-1, 1)]
    o.append(join(C_).rot('x', 4).mv(0, .02, hz + .085))
    if i != 1:                                                                  # sword held upright at the side, point down
        s = -1 if i == 0 else 1; x, y = s * .402, -.148; o += [lathe([(.016, 1.10), (.017, 1.34), (.05, 1.35), (.05, 1.368), (.016, 1.375), (.018, 1.44), (.015, 1.50), (.026, 1.53), (.018, 1.56), (.002, 1.61)], N, m).mv(x, y, 0), lathe([(.002, .10), (.022, .16), (.024, 1.10)], N, m).sc(1.25, .62, 1).mv(x, y * .4 if False else y, 0)] + [lathe([(.027, z), (.031, z + .01), (.031, z + .04), (.027, z + .05)], N, m, cap=False).sc(1.25, .7, 1).mv(x, y, 0) for z in (.30, .70, 1.03)]
    p = join(o); _KG[key] = p; return p
_KG = {}
