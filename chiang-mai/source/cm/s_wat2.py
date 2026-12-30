"""stylish set: silver hall, wooden halls and the temple kit, own designs (STYLISH.md)"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .a_chedi import orientto
from .s_hero import naga2, ogee, door, treads, paperring
from .s_place import ogwin, sprig, xyz, path3, TERRA
from .s_chedi import dais, IV
from .s_wat import TEAK, face, lamp, tungs
from .s_old import cutgrid, crack
AG = (hexc('#8f9bb0'), hexc('#dfe6ef'), hexc('#ffffff'))
@neo('WatSriSuphan_SilverUbosot', 'Wua Lai', 'อุโบสถเงิน วัดศรีสุพรรณ')
def s_ss(st):
    """a silver bowl of Wua Lai turned over: hammered petals run round it in rings, amber lamps under its lip, a small bowl and a silver flame on top"""
    z = 1.0; o = [scalloped(9.6, 0, .36, 28, .05, (NIGHT, INDIGO)), scalloped(9.0, .34, .68, 28, .05, (INDIGO, AG[0])), scalloped(8.4, .66, z, 28, .05, (AG[0], AG[1]))]; C = lambda r: (dim(AMBER, r), dim(CORE, r))
    pf = [(7.4, z + 1.9), (7.55, z + 2.5), (7.3, z + 4.2), (6.4, z + 6.0), (4.9, z + 7.4), (3.0, z + 8.1), (1.6, z + 8.3)]; b = revolve(pf, 160, m='silverwork', cap=False); o.append(paint(b, AG[1], AG[1], AG[0]))
    for r in range(4):                                                          # hammered rings of petals
        n = (24, 22, 18, 12)[r]; z0, z1 = ((1.75, 4.1), (3.2, 5.7), (4.8, 7.2), (6.4, 8.3))[r]; zz = np.linspace(z0, z1, 5); R = np.interp(zz, [p[1] - z for p in pf], [p[0] for p in pf]) + .12; w = R[1] * math.pi / n * 1.08; q = petal(np.c_[0 * zz, -R - [.02, .16, .20, .14, .30], z + zz], np.array([.70, 1., .95, .62, .02]) * w, 22, nu=18, nv=11, t=.05, out_=(AG[0], AG[1], AG[2]), in_=(AG[0], AG[0]), rim=.026, m='silverwork', mi='silverwork', rm='silverwork', folds=1); o.append(ring_of(q, n, r * 180 / n))
    o += [hoop(7.55, z + 1.85, .14, 'silverwork', 120), hoop(7.62, z + 2.15, .06, 'aurum', 120)]
    n = 16
    for i in range(n):
        a = 360 * i / n + 360 / n / 2; p = xyz(a, 6.95, z); o.append(swell([p, p * [.985, .985, 1] + [0, 0, .5], p * [.97, .97, 1] + [0, 0, 1.4], p * [1.02, 1.02, 1] + [0, 0, 2.0]], [.26, .15, .13, .30], (AG[0], AG[1]), n=20, k=12, m='silverwork')); a2 = 360 * i / n
        if i: q = xyz(a2, 6.6, z + .02); o.append(petal([(0, 0, 0), (0, -.10, .8), (0, .05, 1.7)], [.42, .62, .02], 16, nu=12, nv=9, t=.04, out_=(INDIGO, AG[1]), in_=(AG[0], AG[0]), rim=.02, rm='silverwork').rot('z', a2).mv(*q)); o.append(khom(.17, .36, C(1.) + (C(1.)[0],), tails=3, L=.2).mv(*(xyz(a2, 7.2, z + 1.25))))
    g = revolve([(6.2, z), (6.25, z + 1.2), (6.2, z + 2.6)], 96, m='lumen', cap=False); o.append(paint(g, *C(.55), C(.4)[0])); fl = paint(revolve([(8.2, z - .02), (6.0, z), (.01, z)][::-1], 60, m='glaze'), AG[1], AG[1]) if False else Part(); o += [fl, door(2.0, 3.3, 30, (INDIGO, hexc('#8fa0c8')), .5).mv(0, -7.75, z), awn([(0, -6.8, z + 3.2), (0, -8.4, z + 4.3), (0, -9.4, z + 4.1), (0, -10.4, z + 4.6)], [1.3, 1.9, 1.3, .02], -30, nu=24, nv=17, t=.06, out_=(AG[0], AG[1], AG[2]), in_=C(.5), rim=.04, m='silverwork', rm='silverwork', mi='lumen')]
    o += [revolve([(1.5, z + 8.25), (1.9, z + 8.7), (1.7, z + 9.3), (1.2, z + 9.5)], 60, 16, .08, 0, 'silverwork'), ringpetals(9, 0, 1.0, ((0, z + 9.3), (.7, z + 9.9), (.8, z + 10.9), (1.2, z + 11.8)), .72, 34, (AG[0], AG[1], AG[2]), C(.8), .045, rim=.024, m='silverwork', mi='lumen', twist=14), paint(revolve([(.5, z + 9.4), (.72, z + 10.6), (.4, z + 12.4), (.12, z + 14.6), (.01, z + 16.6)], 64, 8, .15, 1.6, 'silverwork'), AG[1], AG[2]), treads(4, 2.4, .42, z / 5, ((INDIGO, AG[0]), (AG[0], AG[1])), 11).mv(0, -10.4, 0)]
    for s in (-1, 1): o.append(naga2([(s * 2.7, -7.6, z + .3), (s * 2.9, -9.2, z + .1), (s * 2.95, -10.8, .55), (s * 2.9, -12.0, .42), (s * 2.9, -12.6, 1.0), (s * 2.9, -12.4, 1.9), (s * 2.9, -12.55, 2.6)], .24, 1.0, (AG[0], AG[1], AG[1]), nf=9))
    return join(o)
@neo('WatTonKwen_Viharn', 'Hang Dong', 'วิหารวัดต้นเกว๋น')
def s_tk(st):
    """a cricket cage for light: nine bent teak ribs, taller towards the back, paper stretched between them, the horns of the last rib left long"""
    z = .78; o = [scalloped(1, 0, .40, 36, .016, (NIGHT, TEAK[0])).sc(5.6, 8.8, 1), scalloped(1, .38, z, 36, .016, (TEAK[0], TEAK[1])).sc(5.1, 8.2, 1)]; Y = np.linspace(6.4, -6.2, 9); W = np.array([3.0, 3.35, 3.5, 3.45, 3.3, 3.05, 2.75, 2.4, 2.0]); H = np.array([7.6, 8.4, 8.3, 7.7, 7.0, 6.2, 5.4, 4.6, 3.9]); Q = [ogee(w, h, 41, 1.12) for w, h in zip(W, H)]
    for i, (y, q, h) in enumerate(zip(Y, Q, H)):
        P = np.c_[q[:, 0], np.full(41, y), z + q[:, 1]]; o.append(sweep(P, rect(.20, .24, .05), 'glaze', up=(0, 1, 0)).tint(lin(TEAK[1]))); o.append(sweep(P * [1.02, 1, 1] + [0, -.13, 0], circ(.022, 6), 'aurum', up=(0, 1, 0))); t = P[20]; k = 1.9 if i == 1 else .85 + .06 * i; o.append(horn2([t - [0, 0, .3], t + [0, -.05, .1], t + [0, -.35 * k, .75 * k], t + [0, -.25 * k, 1.35 * k], t + [0, -.75 * k, 1.9 * k]], [.12, .15, .11, .06, .005], 'aurum'))
        if i < 8:
            q2 = Q[i + 1]; u = np.linspace(0, 1, 7); G = np.stack([np.c_[(q[:, 0] * (1 - t_) + q2[:, 0] * t_) * (1 - .07 * math.sin(t_ * math.pi)), np.full(41, y * (1 - t_) + Y[i + 1] * t_), z + (q[:, 1] * (1 - t_) + q2[:, 1] * t_) * (1 - .06 * math.sin(t_ * math.pi))] for t_ in u], 1); g = grid(G, 'lumen'); c = G.reshape(-1, 3).mean(0); n_ = normals(g); g = g if (n_[:, 0] * g.v[:, 0]).sum() > 0 else g.flip(); hh = np.abs(np.repeat(np.linspace(-1, 1, 41), 7)) if len(g.v) == 287 else None; up_ = 1 - hh; T0, T1 = lin(hexc('#6e4632')), lin(hexc('#a8744a')); f_ = np.zeros(287); g = paint(g, dim(AMBER, .45), dim(CORE, .8), dim(AMBER, .5)); o.append(g); tk = [grid(G[a0:a1] * [1.012, 1, 1.004], 'glaze') for a0, a1 in ((6, 21), (20, 35))]; o += [paint(q_ if (normals(q_)[:, 0] * q_.v[:, 0]).sum() > 0 else q_.flip(), hexc('#a8744a'), hexc('#8a5a3c'), hexc('#6e4632')) for q_ in tk]
            for f in (8, 32): p = [G[f, j] for j in range(7)]; o.append(tube(np.array(p) * [1.01, 1, 1], .035, 6, 'glaze').tint(lin(TEAK[1])))
    bk = orientto(ngon(np.c_[Q[0][:, 0], np.full(41, 6.42), z + Q[0][:, 1]], 'laikham'), (0, 1, 0)); o += [bk, paperring(ogee(.85, 2.5, 41, 1.0), Q[8], -6.25, 3).mv(0, 0, z), door(1.45, 2.45, 26, (TEAK[0], LACQ)).mv(0, -6.35, z), treads(4, 1.7, .4, z / 5, ((TEAK[0], TEAK[1]), (TEAK[1], TEAK[2])), 9).mv(0, -8.5, 0), lamp((1.75, -7.2, 2.4), .22, 4.0), swell([(2.0, -7.0, z - .4), (2.15, -7.1, 2.2), (2.05, -7.15, 3.7), (1.75, -7.2, 4.0)], [.06, .05, .035, .02], TEAK[:2], n=26, k=9), tungs(((-3.2, -9.0, 5.4, (SAFF, CREAM)), (-4.0, -8.4, 4.4, (CORAL, CREAM))))]; return join(o)
@neo('WatTonKwen_ChaturamukSala', 'Hang Dong', 'ศาลาจัตุรมุข วัดต้นเกว๋น')
def s_tks(st):
    """four leaves blown in from four sides meet over one lamp"""
    z = .5; o = [scalloped(6.2, 0, .28, 20, .07, (NIGHT, TEAK[0])), scalloped(5.7, .26, z, 20, .07, (TEAK[0], TEAK[1]))]; q = awn([(0, 1.2, z + 5.4), (0, -.4, z + 5.2), (0, -2.4, z + 3.9), (0, -4.4, z + 2.85), (0, -5.9, z + 2.75), (0, -7.0, z + 3.5)], [.5, 1.5, 2.6, 2.7, 1.5, .02], -36, nu=50, nv=33, t=.08, out_=(TEAK[1], TEAK[1], TEAK[2], CORAL), in_=(CREAM, dim(CORE, .5)), mi='lumen', rim=.042, folds=9, flute=.03, taper=False); o.append(join([q.rot('z', a).mv(0, 0, .10 * (a // 90 % 2)) for a in (0, 90, 180, 270)]))
    for a in range(4):
        for s in (-1, 1): p = xyz(a * 90 + s * 24, 4.5, z); o += [swell([p, p * [.97, .97, 1] + [0, 0, 1.0], p * [.93, .93, 1] + [0, 0, 2.2], p * [.80, .80, 1] + [0, 0, 3.2]], [.17, .10, .09, .06], TEAK, n=26, k=12), collar(.2, z - .02, .18, 7, (GOLD, IVORY)).mv(p[0], p[1], 0)]
        o.append(treads(2, 1.3, .36, z / 3, ((TEAK[0], TEAK[1]), (TEAK[1], TEAK[2])), 9).mv(0, -6.4, 0).rot('z', a * 90)); o.append(bench([(-1.9, -3.7, z), (-3.0, -3.0, z), (-3.7, -1.9, z)], .22, .44, (LACQ, CORAL)).rot('z', a * 90))
    o += [ringpetals(8, 0, .55, ((0, z + 5.1), (.5, z + 5.6), (.6, z + 6.3), (.95, z + 7.0)), .5, 34, (LACQ, CORAL, BLUSH), (CREAM, dim(CORE, .8)), .035, rim=.018, twist=12), paint(revolve([(.4, z + 5.3), (.55, z + 6.3), (.28, z + 7.6), (.08, z + 9.0), (.01, z + 10.2)], 50, 8, .14, 1.4, 'aurum'), IVORY, IVORY), lamp((0, 0, z + 2.5), .62, z + 5.2, 7)]; return join(o)
# ------------------------------------------------------------------ temple kit, 4 m modules
@neo('TempleCloister', 'Temple kit', 'ระเบียงคด')
def s_tcl(st):
    """4 m of gallery: a wave of folded petals carried by one bent stem per bay, lacquer wall with gold stencil at the back"""
    o = [paint(box(4.0, 3.4, .42, .02, 'glaze'), PLUM, LACQ).mv(0, 0, .21)]; x = np.linspace(-2, 2, 49); v = np.linspace(0, 1, 21); P = np.stack([np.c_[x, np.full(49, 1.75 - 4.3 * t), .42 + 3.9 - 1.45 * t + .55 * math.sin(t * math.pi) + .5 * max(0, t - .82) * 5 * .6 + .16 * np.abs(np.sin(x * np.pi / 2 * 2)) * (.4 + t) + (-.0)] for t in v], 1); g = sheet(P, .08, (LACQ, CORAL, BLUSH), (CREAM, dim(CORE, .4)), rim=.04, edges='v'); o.append(g if normals(g)[49 * 10:49 * 11, 2].mean() > 0 else sheet(P[:, ::-1], .08, (BLUSH, CORAL, LACQ), (CREAM, dim(CORE, .4)), rim=.04, edges='v'))
    w = grid(np.stack([np.c_[x, np.full(49, 1.5), np.full(49, a)] for a in (.42, 3.95)], 1), 'laikham'); o += [face(w, (0, -1, 0)), paint(face(w.mv(0, .16, 0), (0, 1, 0)), IVORY, IVORY), sweep(np.c_[x, np.full(49, 1.47), np.full(49, 1.30)], circ(.025, 6), 'aurum'), swell([(0, -1.35, .40), (0, -1.55, 1.3), (0, -1.35, 2.5), (0, -.5, 3.75), (0, .5, 4.3)], [.20, .12, .10, .08, .05], (PLUM, CORAL), n=44, k=14, ribs=5), collar(.24, .40, .22, 8, (GOLD, IVORY)).mv(0, -1.35, 0), lamp((-1.0, -.4, 2.35), .24, 3.95), lamp((1.0, -.4, 2.35), .24, 3.95)] + [tube([(a, 1.47, .42), (a, 1.47, 3.9)], .03, 6, 'aurum') for a in (-2, 2)] + [sweep(np.c_[x, np.full(49, -1.72), np.full(49, .41)], circ(.03, 6), 'aurum')]; return join(o)
@neo('TempleWall', 'Temple kit', 'กำแพงแก้ว')
def s_tw(st):
    """4 m of low wall: ivory petals that lean on each other like praying hands, a lamp in every other gap"""
    o = [sill(4.0, 4, -.32, .32, .26, (PLUM, LACQ), .07)]
    for i in range(4):
        x = -1.5 + i
        for s in (-1, 1): o.append(petal([(x + s * .40, 0, .2), (x + s * .47, -.06 * s, .62), (x + s * .30, -.06 * s, 1.15), (x + s * .06, -.05 * s, 1.55), (x - s * .08, -.05 * s, 1.92 if i % 2 else 1.80)], [.15, .20, .17, .09, .01], 30 * s, side=(0, 1, 0), nu=24, nv=11, t=.05, out_=(BLUSH, IVORY, IVORY), in_=(CREAM, CREAM), rim=.020))
        o.append(ringpetals(6, 0, .05, ((0, .24), (.05, .27), (.07, .34), (.10, .41)), .055, 34, (LACQ, CORAL), (CREAM, CREAM), .007, rim=.004, nu=10, nv=7).mv(x, 0, 0) + khom(.085, .18, tails=0, rib=.004, top=False).mv(x, 0, .28) if i % 2 else khom(.17, .52, tails=0, rib=.009).mv(x, 0, .26))
    return join(o)
@neo('TempleGate', 'Temple kit', 'ซุ้มประตูโขง')
def s_tg(st):
    """two nagas rise from the wall, lean over the way and hold a parasol between them"""
    o = [scalloped(1.15, 0, .34, 10, .08, (PLUM, LACQ)).mv(s * 2.5, 0, 0) for s in (-1, 1)]
    for s in (-1, 1): o += [naga2([(s * 3.3, .25, .2), (s * 2.75, .1, .55), (s * 2.35, 0, 1.4), (s * 2.65, 0, 2.7), (s * 2.55, 0, 4.0), (s * 1.75, 0, 5.1), (s * 1.0, -.05, 5.35), (s * .85, -.5, 5.05)], .34, .8, (GOLD, DEEP, TEAL, CELADON), nf=13, turn=s * -18, taper=[.12, .6, .9, 1.05, 1., .85, .72]), ringpetals(7, 0, .55, ((0, .3), (.35, .5), (.45, .95), (.70, 1.35)), .42, 32, (LACQ, CORAL), (CREAM, CREAM), .035, rim=.018).mv(s * 2.4, 0, 0)]
    o += [umbrella(2.6, .95, 16, (LACQ, CORAL, SAFF), (dim(AMBER, .4), dim(CORE, .55)), t=.03, rim=.032, stem=False, finial=1.2, mi='lumen', stretch=.016, ribm='glaze', ribc=lin(PLUM), lip=.06).mv(0, 0, 5.75), hoop(.55, 5.55, .06), lamp((0, 0, 3.5), .46, 5.8), scalloped(2.0, -.02, .06, 12, .08, (LACQ, CORAL), sy=.6)]; return join(o)
@neo('TempleBellRow', 'Temple kit', 'ราวระฆัง')
def s_tb(st):
    """five bells hang like fruit from one bending branch"""
    o = [swell([(-2.3, 0, 0), (-2.35, 0, .8), (-1.9, 0, 1.9), (-.7, 0, 2.55), (.8, 0, 2.5), (1.9, 0, 2.15), (2.55, 0, 2.35), (2.7, 0, 2.7)], [.26, .15, .13, .11, .09, .06, .035, .01], (PLUM, LACQ, CORAL), n=90, k=14, ribs=5), swell([(1.45, 0, 0), (1.35, 0, .9), (1.55, 0, 1.7), (1.45, 0, 2.3)], [.15, .08, .06, .05], (PLUM, LACQ), n=30, k=10)] + [scalloped(.62, 0, .16, 9, .08, (NIGHT, PLUM)).mv(-2.3, 0, 0), scalloped(.45, 0, .14, 8, .08, (NIGHT, PLUM)).mv(1.45, 0, 0)]
    for x, zt, r in ((-1.45, 2.22, .21), (-.75, 2.46, .26), (.05, 2.50, .32), (.85, 2.40, .25), (2.05, 2.12, .17)): h = r * 2.1; o += [paint(revolve([(r * 1.02, -h), (r * 1.06, -h + .03), (r * .82, -h * .72), (r * .72, -h * .35), (r * .42, -h * .08), (.03, 0)], 40, m='aurum'), IVORY, IVORY).mv(x, 0, zt - .22), tube([(x, 0, zt - .22), (x, 0, zt)], .012, 6, 'aurum'), hoop(r * .98, zt - .22 - h * .86, r * .05).mv(x, 0, 0), tails_(r * .5, .28, 3).mv(x, 0, zt - .24 - h)]
    return join(o)
@neo('CityWall_Ruin', 'Old City', 'กำแพงเมืองเก่า ช่วงพัง')
def s_cr(st):
    """8 m where the wall has fallen: petals snapped at every height, the breaks mended with gold; celadon shoots climb out"""
    o = [sill(8.0, 7, -.42, 1.17, .34)]; at = (.86, .62, .40, .24, .30, .52, .78); x = -4 + (np.arange(7) + .5) * 8 / 7
    for i, a in enumerate(at):
        h = 3.9 * (.82 + .18 * math.cos(i)); 
        for y0, fl in ((0, 1), (.75, -1)): G = petalgrid([(x[i], y0, .10), (x[i] + .2, y0 - .32 * fl, h * .30), (x[i] + .45, y0 - .20 * fl, h * .66), (x[i] + .72, y0 - .02 * fl, h * .90), (x[i] + .98, y0 - .24 * fl, h * 1.07)], np.array([.82, 1., .92, .54, .02]) * .78, 32 * fl, (1, 0, 0), 36, 21, .035, 3, 9)[0]; G = G[:, ::-1]; G = G if fl > 0 else G[:, ::-1]; l = crack(21, a - (.10 if fl < 0 else 0), .055, 80 + i + (fl < 0) * 9); k = dict(rim=.040, taper=False); c = (NIGHT, PLUM, CORAL) if i % 2 == 0 else (PLUM, CORAL, BLUSH); g = sheet(cutgrid(G, l, n=26), .12, c, (CREAM, CREAM), **k); o.append(g if normals(g)[:26 * 21, 1].mean() * fl < 0 else sheet(cutgrid(G, l, n=26)[:, ::-1], .12, c, (CREAM, CREAM), **k))
    o.append(paint(box(7.6, .16, .85, .05, 'lumen', True), AMBER, CORE, AMBER).mv(0, .375, .30)); g = np.random.default_rng(4)
    for i in range(6): o.append(petal([(0, 0, 0), (0, -.30, .10), (0, -.72, .04)], [.30, .38, .04], 30, t=.09, out_=(PLUM, CORAL), in_=(CREAM, CREAM), rim=.026, nu=10, nv=9).rot('z', g.uniform(0, 360)).mv(g.uniform(-2.6, 2.4), g.uniform(-1.6, -.9), .02))
    o += [sprig(1.5, 61, 6).mv(-.9, .35, .8), sprig(1.0, 62).mv(1.2, .4, 1.0), sprig(.8, 63).mv(-2.4, -.9, 0)]; return join(o)
