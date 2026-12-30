"""the other temples: halls, libraries, shrines, tunnels, stairs"""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .assets import asset
from .a_temple import viharn, stairnaga
from .a_chedi import lotus, erode, weather, sub, petals, elephant, niche, orientto, flowers, around, spire, stair, flank, smallchedi, rubble, bars, offertable, bignaga
# ------------------------------------------------------------------ halls from the generator
def A(name, group, thai, **i): return asset(name, group, thai, **i)
@A('WatPhraSingh_ViharnLuang', 'Old City', 'วิหารหลวง วัดพระสิงห์')
def singhluang(st): return viharn(st, W=9.6, H=15.5, E=4.6, secs=((-17, -13.4, 2), (-13.4, -9.4, 1), (-9.4, 11, 0), (11, 15, 1)), bh=1.6, colr=.36, bay=3.6, dz=1.25, dw=.7, gap=.5, win=(1.3, 2.3), sill=1.3, doorw=2.2, nagar=.24, fin=1.5, nagam='mosaic' if st.k != 'H' else 'stone', crownridge=True, seed=3)
@A('WatChediLuang_Viharn', 'Old City', 'วิหารหลวง วัดเจดีย์หลวง')
def luangv(st): return viharn(st, W=9.0, H=16.0, E=4.8, secs=((-18, -14, 2), (-14, -10, 1), (-10, 12, 0), (12, 16, 1)), bh=1.7, colr=.38, bay=3.7, dz=1.35, dw=.7, gap=.55, win=(1.2, 2.5), sill=1.3, doorw=2.3, nagar=.26, fin=1.6, tint=(.92, .82, .74), nagam='mosaic' if st.k != 'H' else 'stone', fan=1, seed=5)
@A('WatPhanTao_Viharn', 'Old City', 'หอคำหลวง วิหารวัดพันเตา')
def phantao(st):
    """former royal hall: shallow porch, framed teak panels, dark posts without gold; the gilded peacock sits over the door"""
    o = [viharn(st, W=6.4, H=10.4, E=3.7, secs=((-8.6, -7.0, 2), (-7.0, -5.2, 1), (-5.2, 7.2, 0), (7.2, 9.8, 1)), bh=1.05, wall='panels', wood='teakdark', col='teakdark', panel='teakdark', gild='gilt', colr=.24, bay=2.7, win=(.95, 1.0), sill=1.35, tint=(.74, .70, .66), seed=7, mos='mosaic', wfront=-6.35, dw=.34)]
    o.append(peacock(st, 2.6, 1.55).mv(0, -6.52, 1.05 + 3.10)); return join(o)
def peacock(st, w, h):
    """gilded lunette over the door of Wat Phan Tao: peacock with spread train above a small crouching dog, between scrolls"""
    v = (1, 2, 3)[st.lod]; o = [K.crownarch(st, w, h, 'mosaic', 'gilt')]; f = D.U([(D.ell((0, 0, .50), (.12, .085, .18)), .03), (D.chain([(0, 0, .62), (.05, -.01, .78), (.0, -.02, .90), (-.06, -.03, .915)], [.08, .046, .046, .012]), .03), (D.chain([(.045, 0, .38), (.055, 0, .22)], [.028, .018]), .02), (D.chain([(-.045, 0, .38), (-.055, 0, .22)], [.028, .018]), .02)], .03); o.append(D.mesh(f, (-.2, -.12, .18), (.2, .1, 1.0), .013 * v, 'gilt', .3).mv(0, -.12, 0))
    dog = D.U([(D.ell((0, 0, .115), (.17, .06, .062)), .03), (D.ell((-.19, 0, .17), (.055, .045, .045)), .03), (D.chain([(-.22, 0, .165), (-.27, 0, .155)], [.028, .018]), .02), (D.chain([(.15, 0, .13), (.25, 0, .20), (.24, 0, .27)], [.022, .018, .008]), .02), (D.chain([(-.12, .0, .10), (-.13, 0, .01)], [.028, .024]), .02), (D.chain([(.12, .0, .10), (.12, 0, .01)], [.03, .024]), .02), (D.chain([(-.17, .0, .20), (-.16, 0, .25)], [.018, .006]), .01)], .02); o.append(D.mesh(dog, (-.32, -.08, 0), (.3, .08, .3), .012 * v, 'gilt', .3).mv(0, -.12, 0))
    for r_, n, L in ((.0, 13, .62), (.06, 10, .44)):
        for a in np.linspace(-84, 84, n): e = K.leaf(h * L, h * .115, .03, 'gilt', 0, .35).rot('y', a).mv(math.sin(math.radians(a)) * .10, -.055 - r_ * .5, .48); o.append(e); o.append(lathe([(.030, 0), (.024, .012), (.001, .018)], 8, 'mosaic', cap=False).rot('x', 90).mv(math.sin(math.radians(a)) * (.10 + h * L * .72), -.075 - r_ * .5, .48 + math.cos(math.radians(a)) * h * L * .72))
    return join(o)
@A('WatChiangMan_Viharn', 'Old City', 'วิหารวัดเชียงมั่น')
def chiangmanv(st): return viharn(st, W=5.6, H=9.4, E=3.0, secs=((-9.5, -7.2, 2), (-7.2, -4.8, 1), (-4.8, 6.0, 0), (6.0, 8.2, 1)), bh=1.1, colr=.23, tint=(1.05, .84, .70), panel='kanok', nagam='mosaic' if st.k != 'H' else 'stone', seed=9)
@A('WatLokMoli_Viharn', 'Old City', 'วิหารวัดโลกโมฬี')
def lokv(st): return viharn(st, W=6.6, H=11.0, E=3.5, secs=((-11, -8.3, 2), (-8.3, -5.5, 1), (-5.5, 7.5, 0), (7.5, 10.2, 1)), bh=1.25, wall='brick' if st.k != 'S' else 'planks', wood='teakdark', col='teakdark', panel='teakdark', gild='teak' if st.k == 'N' else 'gilt', mos=None, frame_='teakdark', colr=.27, bay=2.8, tint=(.62, .54, .50), nagam='limewash', plinth='brickwall' if st.k != 'S' else 'limewash', seed=11)
@A('WatSuanDok_Viharn', 'Suan Dok', 'วิหารหลวง วัดสวนดอก')
def dokv(st): return viharn(st, W=11.5, H=15.0, E=5.0, secs=((-21, -16.5, 1), (-16.5, 16.5, 0), (16.5, 21, 1)), bh=1.1, open_=True, colr=.40, bay=4.6, dz=1.3, dw=.8, gap=.55, tint=(1.0, .70, .52), nagar=.24, fin=1.5, nagam='mosaic' if st.k != 'H' else 'stone', seed=13)
@A('WatSriSuphan_SilverUbosot', 'Wua Lai', 'อุโบสถเงิน วัดศรีสุพรรณ')
def silver(st):
    o = [viharn(st, W=4.6, H=8.4, E=2.7, secs=((-7.2, -5.2, 2), (-5.2, -3.0, 1), (-3.0, 4.2, 0), (4.2, 6.2, 1)), bh=1.2, wall='silver', wood='silver', col='silver', panel='silver', gild='silver', tile='silver', mos=None, plinth='silver', nagam='silver', colr=.21, win=(.8, 1.2), crownridge=True, seed=15)]
    for s in (-1, 1): o.append(elephant(st, 1.0, 'silver', 'silver', vox=.03).mv(s * 2.6, -7.9, 0)); o.append(K.parasol(st, 3.4, .5, 'silver', 5).mv(s * 3.6, -7.5, 0))
    return join(o)
@A('WatTonKwen_Viharn', 'Hang Dong', 'วิหารวัดต้นเกว๋น (วัดอินทราวาส)')
def tonkwen(st): return viharn(st, W=4.3, H=7.4, E=2.3, secs=((-7.4, -5.4, 2), (-5.4, -3.4, 1), (-3.4, 4.2, 0), (4.2, 6.0, 1)), bh=.95, wall='limewash', wood='teak', col='teakdark', panel='teakdark', gild='teak' if st.k == 'N' else 'gilt', mos=None, frame_='teak', colr=.18, win=(.7, .9), tint=(.70, .58, .52), nagam='limewash', plinth='limewash', seed=17, sill=1.0)
@A('DoiSuthep_Viharn', 'Doi Suthep', 'วิหารวัดพระธาตุดอยสุเทพ')
def suthepv(st): return viharn(st, W=5.0, H=8.6, E=2.8, secs=((-6.2, -4.3, 1), (-4.3, 4.3, 0), (4.3, 6.2, 1)), bh=.8, colr=.21, tint=(1.15, .74, .50), nagam='mosaic' if st.k != 'H' else 'stone', win=(.9, 1.3), seed=19)
# ------------------------------------------------------------------ small roofed buildings
def cross(st, W, H, E, L, bh=.6, col='teakdark', gild='gilt', wood='teak', panel='teakdark', tint=(1, 1, 1), plinth='limewash', tile='rooftile', colr=.17, tower=True, seed=0, open_=True, wall='limewash', mos='mosaic', steps=1):
    """cruciform sala: two crossing roofs with four gables and a small tiered lantern in the middle"""
    o = []; secs = ((-L, -L * .60, 1), (-L * .60, L * .60, 0), (L * .60, L, 1)) if steps else ((-L, L, 0),); R = K.RoofSpec(W, H, E, secs, .55, .26, .55, .30, tint, gild, wood, panel, tile, mos, .8); r = K.roof(st, R, seed)
    def half(p): c = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); k = np.abs(c[:, 0]) < np.abs(c[:, 1]) + .10; return p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])
    o += [half(r).mv(0, 0, bh), half(r).rot('z', 90).mv(0, 0, bh)]; x = W - .85
    P = [(sx * x, sy * x) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * x, sy * (L - .55)) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * (L - .55), sy * x) for sx in (-1, 1) for sy in (-1, 1)]
    for px, py in P: q = R.dw * .9 * (max(abs(px), abs(py)) > L * .6); o.append(K.column(st, E + .22 - (.18 if q else 0), colr, col, gild, foot=plinth).mv(px - np.sign(px) * q * (abs(px) == x), py - np.sign(py) * q * (abs(py) == x), bh))
    for a in (0, 90, 180, 270): o += [K.pelmet(st, 2 * x - .5, .55, panel, gild).mv(0, -L + .55, bh + E + .16).rot('z', a), beam((-x, -L + .55, bh + E + .1), (x, -L + .55, bh + E + .1), .14, .20, .015, wood).rot('z', a), beam((-x, -x, bh + E + .12), (x, -x, bh + E + .12), .16, .22, .015, wood).rot('z', a)]
    base_ = join([box(2 * W + .2, 2 * L + .2, bh, .03 * st.bev, plinth, True), box(2 * L + .2, 2 * W + .2, bh - .004, .03 * st.bev, plinth, True), box(2 * W + .5, 2 * L + .5, bh * .35, .03 * st.bev, plinth, True), box(2 * L + .5, 2 * W + .5, bh * .35 - .004, .03 * st.bev, plinth, True)]); o.append(base_)
    for a in (0, 90, 180, 270): o.append(K.stairs(st, 1.8, bh, bh * 1.8, plinth).mv(0, -L - .1 - bh * 1.8, 0).rot('z', a))
    if tower:
        z = bh + H - .55; w = W * .36
        for i in range(2): o += [box(2 * w * .74, 2 * w * .74, .75, .02, panel, True).mv(0, 0, z), pyr(st, w, w * .62, tile, tint, gild, seed + i).mv(0, 0, z + .70)]; z += .70 + w * .42; w *= .68
        o.append(K.chattra(st, .26, 4, gild).mv(0, 0, z + .28))
    return join(o)
def pyr(st, w, h, tile='rooftile', tint=(1, 1, 1), gild='gilt', seed=0, flare=.12):
    """four-sided tiled roof tier with upturned corners"""
    n = 9 if not st.lod else 4; o = []; t = np.linspace(0, 1, n); cv = np.c_[.05 * w + .95 * w * t, h * (1 - t) ** 1.35]
    for a in range(4):
        P = np.stack([np.c_[cv[:, 0] * s, -cv[:, 0], cv[:, 1] + flare * w * (abs(s) ** 6) * t ** 2] for s in np.linspace(-1, 1, 13 if not st.lod else 5)], 1); g = orientto(grid(P, 'tilefar' if tile == 'rooftile' else tile), (0, -1, 1)).tint(tint); g = g.cp(uv=g.uv[..., ::-1] * [1, -1]) if tile == 'rooftile' else g; o += [g.rot('z', a * 90), g.flip().mv(0, 0, -.035).mat('teakdark').rot('z', a * 90)]
        e = P[-1]; o.append(sweep(e - [0, 0, .01], rect(.05, .10, .01), gild).rot('z', a * 90)); c = P[:, -1]; o.append(sweep(c + [0, 0, .03], rect(.09, .08, .015), gild, up=(0, 0, 1)).rot('z', a * 90)); o.append(K.horn(np.array([c[-1], c[-1] + [w * .10, -w * .10, w * .06], c[-1] + [w * .12, -w * .12, w * .30]]), np.array([.05, .045, .005]), gild, .6).rot('z', a * 90))
    return join(o)
@A('WatTonKwen_ChaturamukSala', 'Hang Dong', 'ศาลาจตุรมุข วัดต้นเกว๋น')
def chatur(st): return cross(st, 3.0, 5.0, 2.45, 5.0, .55, 'teak', 'teak' if st.k == 'N' else 'gilt', tint=(.70, .58, .52), seed=21, mos=None)
@A('WatChediLuang_CityPillar', 'Old City', 'หออินทขีล ศาลหลักเมือง')
def pillar(st): return cross(st, 2.7, 4.9, 2.5, 4.3, 1.0, 'lacquer', 'gilt', panel='kanok', tint=(1.05, .74, .55), seed=23) + pillarcore(st)
def pillarcore(st): return join([K.base(st, 1.6, 1.6, .9, 'gilt', .15).mv(0, 0, 1.0), K.column(st, 1.5, .20, 'mosaic', 'gilt').mv(0, 0, 1.9), flowers(st, .28, 3).mv(0, 0, 3.4)] + [K.parasol(st, 2.6, .42, 'gilt', 3).mv(x, y, 1.0) for x in (-1.2, 1.2) for y in (-1.2, 1.2)])
@A('WatPhraSingh_HoTrai', 'Old City', 'หอไตร วัดพระสิงห์')
def hotrai(st):
    """scripture library: tall stucco base with lotus panels, small carved wooden hall on top"""
    bh = 2.9; o = [loft([(1, 0), (1, .35), (.965, .45), (.965, .7), (.93, .85), (.93, 2.25), (.96, 2.35), (.985, 2.6), (.985, bh)], 'square', b=.004, m='limewash', r=.004).sc(2.9, 4.5, 1)]
    for s in (-1, 1): o += [lotuspanel(st, .95, 1.25).rot('z', 90 * s).mv(s * 2.71, y, .93) for y in np.linspace(-3.3, 3.3, 6)]
    for f in (0, 180): o += [lotuspanel(st, .85, 1.25).mv(x, -4.20, .93).rot('z', f) for x in ((-1.9, 1.9) if f == 0 else (-1.9, -.65, .65, 1.9))]
    v = viharn(st, W=2.75, H=4.9, E=1.75, secs=((-4.1, -2.9, 1), (-2.9, 2.9, 0), (2.9, 4.1, 1)), bh=.35, wall='planks', wood='teakdark', col='lacquer', panel='kanok', colr=.12, bay=1.45, win=(.55, .75), sill=.5, dz=.5, dw=.25, gap=.2, fin=.75, doorw=.9, stair=False, frame_='gilt', seed=25); o.append(v.mv(0, 0, bh)); o.append(stair(st, 1.3, bh + .3, 4.4, 'limewash', 18).mv(0, -8.55, 0)); o.append(flank(st, 1.3, bh + .3, 4.4, 'limewash', .36).mv(0, -8.55, 0))
    for s in (-1, 1): x = s * .85; o.append(K.naga(st, [(x, 4.2 - 8.55, 3.75), (x, 2.6 - 8.55, 2.75), (x, .7 - 8.55, 1.2), (x, -.2 - 8.55, 1.08), (x, -.62 - 8.55, 1.35), (x, -.66 - 8.55, 1.85)], .14, 'limewash' if st.k != 'H' else 'stone', .78))
    return join(o)
def lotuspanel(st, w, h, m='limewash'):
    """stucco frame with a lotus in a scroll; front at y=0"""
    P = np.array([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)]); o = [sweep(np.c_[P[:, 0], np.zeros(4), P[:, 1]], rect(.06, .06, .012 * st.bev), m, up=(0, -1, 0), closed=True)]
    if st.lod < 2:
        r = w * .22; c = (0, 0, h * .52); o.append(lathe([(r * .4, 0), (r * .36, .03), (.001, .05)], 12, 'gilt' if st.k != 'H' else m, cap=False).rot('x', 90).mv(*c)); o += [K.leaf(r * 1.15, r * .7, .04, m, 0, .4).mv(0, 0, r * .3).rot('y', a).mv(*c) for a in range(0, 360, 45)]
        for s in (-1, 1):
            for q in (-1, 1): o.append(K.horn(np.array([(s * w * .10, 0, h * .5 + q * h * .24), (s * w * .28, -.01, h * .5 + q * h * .34), (s * w * .36, 0, h * .5 + q * h * .22), (s * w * .28, 0, h * .5 + q * h * .16)]), np.array([.03, .028, .02, .004]), m, .7, 8, up=(0, 1, 0)))
    return join(o)
# ------------------------------------------------------------------ stupas of the other temples
@A('WatChiangMan_ChediChangLom', 'Old City', 'เจดีย์ช้างล้อม วัดเชียงมั่น')
def changlom(st):
    m = 'stone' if st.k != 'S' else 'limewash'; sg = (.35, 1., None)[st.lod]; e = st.pick(.03, .15, 0); b = lambda pr, k='square', sd=0, mm=m, **q: weather(erode(loft(sub(pr, sg or 3), k, m=mm, r=.02, seg=sg, **q), e, .8, sd), st, sd, .8, f=.4); o = [b([(5.6, 0), (5.6, .5), (5.4, .65), (5.4, 1.0)], sd=1), b([(4.35, 1.0), (4.35, 3.1), (4.6, 3.2), (4.75, 3.35), (4.75, 3.55)], sd=2)]
    el = elephant(st, 1.95, m, seed=2); o.append(around(join([el.mv(x, -4.30, 1.0) for x in (-3.2, -1.05, 1.05, 3.2)]))); o.append(join([el.rot('z', 45 + 90 * i).mv(*(np.array([[3.6, -3.6], [3.6, 3.6], [-3.6, 3.6], [-3.6, -3.6]])[i]), 1.0) for i in range(4)])); o += [b(lotus(3.6, 3.55, 1.2, .35), 'redent', 3, step=.25, n=3), b(lotus(3.1, 4.75, 1.0, .3), 'redent', 4, step=.22, n=3), b([(2.55, 5.75), (2.55, 5.95), (2.4, 6.05), (2.4, 8.35), (2.6, 8.5), (2.75, 8.65), (2.75, 8.85)], 'redent', 5, step=.22, n=3)]
    o.append(around(niche(st, .9, 1.9, .45, m, m, m, crown=.9).mv(0, -2.52, 6.05))); g = 'gilt'; z = 8.85
    for i, r in enumerate((2.0, 1.75)): o.append(loft(lotus(r, z, .7, .2), 'oct', m=g, r=.01)); z += .7
    o += [lathe(fillet(K.bell(1.55, 2.0, z, 12), .03), st.n(48, 12), g), spire(st, .62, z + 1.98, 4.4, g, 9)]; return join(o)
@A('WatChetYot_SevenSpires', 'Chet Yot', 'วิหารเจ็ดยอด วัดเจ็ดยอด')
def chetyot(st):
    m = 'stone' if st.k != 'S' else 'limewash'; sg = (.4, 1.2, None)[st.lod]; e = st.pick(.06, .22, 0); w, l, h = 5.6, 8.0, 6.4; B = lambda pr, sx, sy, sd: weather(erode(loft(sub(pr, sg or 3), 'square', b=.02, m=m, r=.01, seg=sg).sc(sx, sy, 1).cp(), e, .7, sd), st, sd, 1., f=.35); o = [B([(1.10, 0), (1.10, .5), (1.05, .7), (1.05, 1.0), (1., 1.2), (1., h - 1.0), (1.02, h - .92), (1.02, h - .80), (1.045, h - .70), (1.045, h - .52), (1.075, h - .38), (1.075, h - .06), (1.06, h)], w, l, 1)]; zt = h
    dev = lambda s: devata(st, m).rot('z', 90 * s)
    for s in (-1, 1): o += [dev(s).mv(s * (w + .02), y, z) for z in (1.35, 3.45) for y in np.linspace(-6.6, 6.6, 7)] + [K.pillar(st, .36, h - 1.9, m, m).rot('z', 90 * s).mv(s * (w + .02), y, 1.15) for y in np.linspace(-7.7, 7.7, 8)]
    P2 = lambda x: K.pillar(st, .36, h - 1.9, m, m).mv(x, -l - .02, 1.15); o += [devata(st, m).rot('z', 180).mv(x, l + .02, z) for z in (1.35, 3.45) for x in (-4.2, -2.1, 2.1, 4.2)] + [devata(st, m).mv(x, -l - .02, z) for z in (1.35, 3.45) for x in (-4.5, -3.1, 3.1, 4.5)] + [P2(x) for x in (-5.25, -3.8, -2.4, 2.4, 3.8, 5.25)] + [P2(x).rot('z', 180) for x in (-5.25, -3.15, -1.2, 1.2, 3.15, 5.25)]
    n = 9; o.append(archway(st, 2.3, 3.7, .9, m).mv(0, -l - .55, 0)); o.append(niche(st, 1.5, 3.2, .6, m, m, m).rot('z', 180).mv(0, l + .15, 1.2))
    def tower(r, hh, sd):
        """Bodh Gaya manner: steep, almost straight sides, seven shallow bands with a row of small niches in each"""
        nb = 7; body_ = lambda t: r * (1 - .40 * t - .16 * np.clip(t - .72, 0, 1) ** 1.6 / .28 ** 1.6 * 1.0); H1 = hh * .90; pr = [(r * 1.10, 0), (r * 1.10, hh * .035), (r * 1.04, hh * .05)]; q = []
        for i in range(nb):
            t0, t1 = i / nb, (i + 1) / nb; z0, z1 = hh * .05 + (H1 - hh * .05) * t0, hh * .05 + (H1 - hh * .05) * t1; a_, b_ = body_(t0), body_(t1); d = r * .055; pr += [(a_, z0 + .01), (b_ + (a_ - b_) * .25, z1 - (z1 - z0) * .20), (b_ + d * .6 + (a_ - b_) * .2, z1 - (z1 - z0) * .17), (b_ + d + (a_ - b_) * .2, z1 - (z1 - z0) * .10), (b_ + d + (a_ - b_) * .2, z1 - (z1 - z0) * .03)]
            if st.lod < 2 and i < nb - 1:
                nn = 3 if i < 4 else 1; ww = a_ * .30 if nn == 3 else a_ * .42; hh_ = (z1 - z0) * .60; f_ = join([slit(st, ww * .62, hh_, m).mv(x, 0, 0) for x in ((-ww * 1.55, 0, ww * 1.55) if nn == 3 else (0,))]); q.append(around(f_.rot('x', -math.degrees(math.atan2((a_ - b_) * .75, (z1 - z0) * .8))).mv(0, -a_ - .015, z0 + (z1 - z0) * .10)))
        p0 = loft(sub(pr, sg or 3), 'redent', step=r * .11, n=2, m=m, r=.012, seg=sg); q.append(weather(erode(p0, e * .6, .8, sd), st, sd, 1., f=.4)); rt = body_(1.); q += [lathe([(rt * .98, H1 - .03), (rt * 1.02, H1 + hh * .02), (rt * .90, H1 + hh * .035)] + K.bell(rt * .84, hh * .09, H1 + hh * .035, 9)[1:], st.n(28, 8), m), lathe(K.rings(rt * .30, rt * .07, hh * .17, H1 + hh * .12, 8), st.n(16, 7), m)]; return join(q)
    o.append(tower(2.35, 10.4, 5).mv(0, 1.2, zt)); o += [tower(1.25, 5.6, 6 + i).mv(x, y, zt) for i, (x, y) in enumerate(((-3.6, -1.4), (3.6, -1.4), (-3.6, 4.6), (3.6, 4.6)))]; o += [lathe(fillet([(1.0, 0), (1.0, .3), (.85, .4), (.85, .6), (.74, .75), (.60, 1.3), (.52, 1.8), (.3, 2.1), (.26, 2.3), (.12, 3.0), (.03, 3.5)], .02), st.n(28, 9), m).mv(x, -5.2, zt) for x in (-2.0, 2.0)]; return join(o)
def slit(st, w, h, m):
    """small blind niche for tower bands: frame, dark back, pointed hood"""
    k = ('sl', st.k, st.lod, m)
    if k not in _C:
        A_ = np.array([(.5, 0), (.5, .62), (.36, .84), (0, 1.), (-.36, .84), (-.5, .62), (-.5, 0)]); O_ = np.array([(.72, 0), (.72, .70), (.50, 1.02), (0, 1.26), (-.50, 1.02), (-.72, .70), (-.72, 0)]); _C[k] = prism(np.r_[O_, A_[::-1]], .16, .03, m).mv(0, -.02, 0) + orientto(ngon(np.c_[A_[:, 0], np.full(7, .03), A_[:, 1]], m), (0, -1, 0)).tint((.38, .36, .34)) + box(1.6, .20, .07, .02, m).mv(0, -.03, .035)
    return _C[k].sc(w, max(.3, w), h * .80)
def devata(st, m):
    """standing celestial attendant in low relief (no image of the Buddha): tall crown, hands folded, shown weathered"""
    if ('dv', st.k, st.lod, m) in _C: return _C[('dv', st.k, st.lod, m)]
    f = D.U([(D.ell((0, -.02, 1.40), (.098, .105, .125)), .03), (D.ell((0, -.118, 1.385), (.014, .02, .03)), .02), (D.chain([(-.035, -.108, 1.335), (.035, -.108, 1.335)], [.010, .010]), .012), (D.chain([(0, .0, 1.50), (0, .01, 1.56)], [.112, .105]), .015), (D.chain([(0, .0, 1.58), (0, .01, 1.68), (0, .01, 1.84)], [.080, .05, .012]), .02), (D.ell((0, .02, 1.10), (.185, .11, .20)), .05), (D.ell((0, .02, .84), (.155, .10, .16)), .05), (D.chain([(0, .02, .75), (0, .02, .30), (0, .02, .05)], [.165, .15, .20]), .05)], .04); arm = D.mirx(D.U([(D.chain([(.175, .02, 1.20), (.225, .0, .98), (.03, -.13, 1.08)], [.055, .045, .035]), .02), (D.chain([(.02, -.135, 1.06), (.012, -.14, 1.22)], [.03, .014]), .02), (D.chain([(.17, .02, .72), (.27, .03, .45), (.30, .04, .18)], [.05, .035, .012], ((0, 1, 0), 1.4)), .02), (D.ell((.115, .0, 1.40), (.02, .03, .07)), .01)], .02)); fn = lambda p: np.maximum(D.smin(f(p), arm(p), .03), p[:, 1] - .06); q = D.mesh(fn, (-.36, -.2, 0), (.36, .08, 1.85), (.022, .04, .06)[st.lod], m, .35); h = np.linspace(0, 2 * np.pi, 24, endpoint=False); a = np.linspace(-.1 * np.pi, 1.1 * np.pi, 17); halo = sweep(np.c_[np.cos(a) * .36, np.full(17, .03), 1.25 + np.sin(a) * .52], rect(.05, .07, .01), m, up=(0, -1, 0)); q = q.tint((1.22, 1.20, 1.14)); _C[('dv', st.k, st.lod, m)] = p = join([q, halo, box(1.02, .06, 2.02, .02, m).tint((.92, .9, .86)).mv(0, .06, 1.0), box(.70, .14, .10, .02, m).mv(0, 0, .03)]); return p
_C = {}
def archway(st, w, h, d, m):
    """porch with a pointed arch you can walk into, dark behind"""
    t = np.linspace(0, 1, 11); ar = np.r_[[[w / 2, 0], [w / 2, h * .6]], np.c_[w / 2 * np.cos(t * np.pi / 2) ** .85, h * .6 + h * .4 * np.sin(t * np.pi / 2)][1:]]; ar = np.r_[ar, (ar * [-1, 1])[::-1][1:]]; W, H = w * .5 + .75, h + 1.0; out_ = np.array([(W, 0), (W, H * .72), (W * .55, H * .92), (0, H * 1.12), (-W * .55, H * .92), (-W, H * .72), (-W, 0)]); poly = np.r_[out_, ar[::-1]]; o = [prism(poly, d, .03 * st.bev, m)]; o.append(orientto(ngon(np.c_[ar[:, 0], np.full(len(ar), d * .5 + .02), ar[:, 1]], 'teakdark'), (0, -1, 0)).tint((.10, .09, .08))); o.append(sweep(np.c_[ar[1:-1, 0] * 1.07, np.full(len(ar) - 2, -d / 2 - .02), ar[1:-1, 1] + .05], rect(.16, .12, .02), m, up=(0, -1, 0)))
    for i in range(1, 6): T = out_[i]; a = math.degrees(math.atan2(T[0], T[1] - H * .4)); o.append(K.leaf(.75, .42, .12, m, 0).rot('y', a * .8).mv(T[0], -d * .3, T[1] - .1))
    return join(o)
@A('WatKuTao_Chedi', 'Chang Phueak', 'เจดีย์วัดกู่เต้า')
def kutao(st):
    """stack of melon-shaped bowls with flowers of coloured glazed tile"""
    w = 'limewash'; N = st.n(64, 14); o = [loft(lotus(4.6, 0, 1.2, .4), 'square', b=.05 * st.bev, m='brickwall', r=.02), loft(lotus(3.9, 1.2, 1.2, .35), 'redent', step=.3, n=3, m='brickwall', r=.02), lathe([(3.5, 2.4), (3.6, 2.5), (3.6, 2.75), (3.4, 2.9)], N, w)]; z = 2.9; r = 3.05; g = np.random.default_rng(8)
    for i in range(5):
        h = r * .92; t = np.linspace(0, 1, 17); pr = np.c_[r * (.66 + .34 * np.sin(np.pi * np.clip(t * .94 + .03, 0, 1)) ** .75), z + h * t]; o += [weather(lathe(pr, N, w, cap=False), st, i, .8, f=.5), lathe([(r * .74, z + h - .02), (r * .82, z + h + .06), (r * .82, z + h + .20), (r * .70, z + h + .28)], N, w)]
        for a in range(4): o.append(niche(st, r * .28, h * .62, .14, w, w, w, False, .8).mv(0, -r * 1.0, z + h * .16).rot('z', a * 90 + 45 * (i % 2) * 0))
        if st.lod < 2:
            for k in range(st.n(28, 6)):
                a, u = g.random() * 360, .2 + .6 * g.random()
                if min(abs((a + 45) % 90 - 45), 99) < 14: continue
                rr = np.interp(u, t, pr[:, 0]); c = [(.85, .25, .18), (.95, .72, .15), (.15, .50, .32), (.18, .35, .62)][k % 4]; q = r * .06; fl = join([lathe([(q * .4, 0), (q * .3, .02), (.001, .03)], 8, 'mosaic', cap=False).rot('x', 90)] + [K.leaf(q, q * .8, .02, 'plastic', 0, .4).mv(0, 0, q * .3).rot('y', b).tint(np.array(c) * st.pick(1, .45, 1.1)) for b in range(0, 360, 60)]); o.append(fl.mv(0, -rr - .01, z + h * u).rot('z', a))
        z += h + .28; r *= .765
    o.append(spire(st, r * .62, z - .05, 2.6, w if st.k == 'H' else 'gilt', 6)); return join(o)
@A('WiangKumKam_ChediLiam', 'Wiang Kum Kam', 'เจดีย์เหลี่ยม (กู่คำ)')
def liam(st):
    """five diminishing square storeys, twelve niches each, corner spires"""
    m = 'limewash' if st.k != 'H' else 'stone'; o = [loft(lotus(8.6, 0, 1.6, .5), 'square', b=.05 * st.bev, m=m, r=.03), loft(lotus(7.6, 1.6, 1.4, .45), 'square', b=.05 * st.bev, m=m, r=.03)]; z = 3.0; r = 6.4; h = 4.6; sg = (.7, None, None)[st.lod]
    for i in range(5):
        o.append(weather(loft(sub([(r + .3, z), (r + .3, z + h * .08), (r, z + h * .12), (r, z + h * .84), (r + .18, z + h * .88), (r + .34, z + h * .93), (r + .34, z + h)], 1.2), 'square', b=.04, m=m, r=.02, seg=sg), st, i, .8, f=.35)); f = []
        for x in (-r * .62, 0, r * .62): f += [niche(st, r * .26, h * .52, .35, m, m if st.k == 'N' else 'gilt', m, False, .9).mv(x, -r - .12, z + h * .13), lathe([(r * .055, 0), (r * .06, .08), (r * .04, .12)], 10, 'gilt').mv(x, -r + .1, z + h * .13)]
        o.append(around(join(f))); sp = lathe([(r * .10, 0), (r * .10, .2), (r * .07, .3), (r * .06, .7), (r * .02, 1.2), (.005, 1.7)], st.n(14, 7), m); o += [sp.sc(h / 4.6).mv(sx * r, sy * r, z + h - .04) for sx in (-1, 1) for sy in (-1, 1)]; z += h; r *= .80; h *= .84
    o += [loft(lotus(r * .92, z, .8, .2), 'redent', step=.18, n=3, m=m, r=.01), lathe(fillet(K.bell(r * .72, 1.9, z + .8, 10), .03), st.n(40, 10), m), spire(st, r * .30, z + 2.66, 3.6, m, 8)]; return join(o)
@A('WiangKumKam_RuinBase', 'Wiang Kum Kam', 'ฐานวิหารร้าง เวียงกุมกาม')
def ruin(st):
    """excavated hall foundation: low brick walls, stumps of columns, stair"""
    o = []; g = np.random.default_rng(4); f = lambda sd, L: (lambda x, z: z < .75 + .55 * vnoise(np.c_[x * .8, x * 0 + sd, z * 0], 1, sd, 3) - .5 * (np.abs(x - L * .3) < .8))
    for s in (-1, 1): o += [K.brickbox(st, 1, 1, .1).sc(0.0001) if False else join([K.bricks(st, 16, 1.6, 30 + s + q, f(30 + s, 16)).mv(-8, -.31, 0).rot('z', 180 * q) for q in (0, 1)]).rot('z', 90).mv(s * 4.2, 0, 0)]
    for y in (-8.0, 8.0): o.append(join([K.bricks(st, 8.4, 1.6, 40 + q, f(40 + int(y), 8.4)).mv(-4.2, -.31, 0).rot('z', 180 * q) for q in (0, 1)]).mv(0, y, 0))
    top = lambda L, sd: grid(np.stack([np.stack([np.full(2, x), np.array([-.3, .3]), np.full(2, .60 + .55 * vnoise(np.array([[x * .8 + 0, sd, 0]]), 1, sd, 3)[0] - .5 * (abs(x + L / 2 - L * .3) < .8))], 1) for x in np.linspace(-L / 2, L / 2, 40)]), 'brickwall'); o.append(orientto(join([top(16, 31).rot('z', 90).mv(4.2, 0, 0), top(16, 29).rot('z', 90).mv(-4.2, 0, 0)]), (0, 0, 1)).tint((.55, .5, .45)))
    for i, y in enumerate((-5.4, -1.8, 1.8, 5.4)):
        for s in (-1, 1): h = .35 + g.random() * st.pick(1.4, 1.0, 1.8); q = K.brickbox(st, .72, .72, round(h / .069) * .069, 60 + i * 2 + s) if st.k != 'S' else loft([(.42, 0), (.42, h)], 'square', b=.06, m='brickwall'); o.append(q.mv(s * 2.0, y, 0))
    o.append(box(8.6, 16.4, .16, .02, 'paver', True).tint((.80, .66, .52)).mv(0, 0, -.06)); o.append(rubble(st, st.pick(260, 700, 40), lambda a, b: ((a * 2 - 1) * 5.4, (b * 2 - 1) * 9.4, a * 0 + .08), 9)); o.append(stair(st, 2.2, .7, 1.1, 'brickwall', 4).mv(0, -9.4, 0)); return join(o)
# ------------------------------------------------------------------ Wat Umong
def bend(p, cv):
    """wraps a flat brick sheet (x along, y depth, z along the tunnel) round the polyline cv (x, z); result runs along y"""
    L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; T = nz(np.gradient(cv, axis=0)); s = np.clip(p.v[:, 0], 0, L[-1]); X, Z = np.interp(s, L, cv[:, 0]), np.interp(s, L, cv[:, 1]); tx, tz = np.interp(s, L, T[:, 0]), np.interp(s, L, T[:, 1]); k = np.hypot(tx, tz); tx, tz = tx / k, tz / k; d = p.v[:, 1]; return p.cp(v=np.c_[X - tz * d * -1 * 1, p.v[:, 2], Z + tx * d * -1])
def vaultline(w, h, n=28):
    """section of the tunnel: upright walls and a slightly pointed arch, from the left foot to the right foot"""
    t = np.linspace(0, np.pi, n); a = np.c_[-w / 2 * np.cos(t), h * .56 + h * .44 * np.sin(t) ** .92]; return np.r_[[[-w / 2, 0], [-w / 2, h * .28]], a, [[w / 2, h * .28], [w / 2, 0]]]
def vault(st, w, h, L, seed=0, niches=True):
    """brick tunnel, open at both ends, running along y from 0 to L"""
    cv = vaultline(w, h); S = np.linalg.norm(np.diff(cv, axis=0), axis=1).sum(); nf = lambda x, z: ~(((np.abs(x - 1.25) < .21) | (np.abs(x - S + 1.25) < .21)) & (np.abs((z % 2.) - 1.) < .16)) if niches and st.lod < 2 else np.ones(len(x), bool)
    if st.lod: b = grid(np.stack([np.c_[cv[:, 0], np.full(len(cv), y), cv[:, 1]] for y in (0, L)], 1), 'brickwall'); c = b.v[b.f].mean(1); n = normals(b); b = b if (n * (np.array([0, L / 2, h * .4]) - b.v)).sum() > 0 else b.flip()
    else: b = bend(K.bricks(st, S, L, seed, nf).uvswap(), cv); b = b if tosmall(b, h) else bend(K.bricks(st, S, L, seed, nf).uvswap().mv(0, 0, 0).sc(1, -1, 1), cv)
    d = 1.0 - .10 * vnoise(b.v, .9, seed, 3) * st.pick(1, 2, .5) - .28 * np.exp(-b.v[:, 2] / .5); b = b.tint(np.clip(d, .3, 1.1)[:, None] * np.array(st.pick((.96, .93, .88), (.9, .95, .88), (1, 1, 1)))); o = [b]
    if niches:
        for y in np.arange(1., L, 2.):
            for s in (-1, 1):
                q = box(.03, .44, .34, 0, 'brickwall').tint((.30, .27, .25)).mv(s * (w / 2 + .26), y, 1.25); o.append(q)
                if st.lod == 0: o += [box(.30, .46, .03, .004, 'brick').mv(s * (w / 2 + .12), y, 1.25 + e * .18) for e in (-1, 1)] + [box(.30, .03, .36, .004, 'brick').tint((.7, .7, .7)).mv(s * (w / 2 + .12), y + e * .225, 1.25) for e in (-1, 1)]
                lit = st.pick(True, y < 1.5 and s > 0, True); o.append(lathe([(.03, 0), (.055, .02), (.06, .05), (.05, .045), (.01, .03)], 10, 'brick', cap=False).mv(s * (w / 2 + .06), y, 1.09)); o += [lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(s * (w / 2 + .06), y, 1.13)] if lit else []
    fl = box(w, L, .06, .0, 'paver').tint(st.pick((.98, .72, .55), (.42, .38, .34), (1.1, .74, .60))).mv(0, L / 2, -.03); o.append(fl); return join(o)
def tosmall(b, h): f = b.f[:, :]; k = b.m == mid('brick'); P = b.v[f[k][:, 0]]; N = normals(b)[f[k][:, 0]]; return (N * (np.array([0, 0, h * .45]) - P * [1, 0, 1])).sum() > 0
@A('WatUmong_TunnelStraight', 'Wat Umong', 'อุโมงค์อิฐ ช่วงตรง 4 เมตร')
def ut(st): return vault(st, 1.9, 2.45, 4., 50).mv(0, -2, 0)
@A('WatUmong_TunnelCross', 'Wat Umong', 'อุโมงค์อิฐ ทางแยก')
def uc(st):
    w, h = 1.9, 2.45; o = []; v = vault(st, w, h, 2.0, 55, False); c = lambda p: p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1)
    for a in range(4): q = v.mv(0, -2.0, 0); e = c(q); k = np.abs(e[:, 0]) <= -e[:, 1] + .02; q = q.cp(f=q.f[k], uv=q.uv[k], m=q.m[k]); o.append(q.rot('z', a * 90))
    return join(o)
@A('WatUmong_TunnelNiche', 'Wat Umong', 'อุโมงค์อิฐ ปลายทางพร้อมซุ้ม')
def un(st):
    w, h = 1.9, 2.45; o = [vault(st, w, h, 2., 57).mv(0, -1., 0)]; f = lambda x, z: z < np.interp(x - w / 2, vaultline(w, h)[1:-1, 0] + np.linspace(-1e-6, 1e-6, len(vaultline(w, h)) - 2), vaultline(w, h)[1:-1, 1]); o.append(K.bricks(st, w, h, 58, f).mv(-w / 2, 1., 0)); o += [K.base(st, 1.1, .5, .55, 'limewash', .08).mv(0, .62, 0), K.parasol(st, 1.6, .28, 'gilt', 2).mv(-.42, .7, .55), flowers(st, .16, 1).mv(.0, .55, .55), flowers(st, .12, 2).mv(.36, .55, .55)]; return join(o)
@A('WatUmong_TunnelMound', 'Wat Umong', 'เนินอุโมงค์ วัดอุโมงค์', nbox=48)
def um(st):
    """the walled mound with three brick tunnels; the stupa stands on its terrace"""
    W, Dp, H = 26., 20., 4.3; w, h = 1.9, 2.45; xs = (-7.2, 0., 7.2); o = []; cv = vaultline(w, h); hole = lambda x, z: np.any([(np.abs(x - W / 2 - q) < w / 2 + .02) & (z < np.interp(x - W / 2 - q, cv[1:-1, 0] + np.linspace(-1e-6, 1e-6, len(cv) - 2), cv[1:-1, 1]) + .02) for q in xs], axis=0); ragg = lambda x: H - .1 + st.pick(.12, .55, 0) * vnoise(np.c_[x * .6, x * 0, x * 0], 1, 5, 3); face = K.bricks(st, W, H + .4, 60, lambda x, z: ~hole(x, z) & (z < ragg(x)), depth=.10); f = face.v; bat = lambda p: p.cp(v=p.v + np.c_[0 * p.v[:, 0], p.v[:, 2] * .10, 0 * p.v[:, 0]]); o.append(weather(bat(face.mv(-W / 2, -Dp / 2, 0)), st, 3, 1.5, 1.4, f=.3).tint(st.pick((.74, .72, .66), (.7, .75, .68), (1, 1, 1)))); back = st.lod < 1
    for s in (-1, 1): side = weather(loft(sub([(1, 0), (1, H)], .6), 'square', b=.001, m='brickwall', r=0, cap=False), st, 5) if False else None; P = np.stack([np.c_[np.full(9, s * W / 2), np.linspace(-Dp / 2, Dp / 2, 9), np.full(9, z)] for z in np.linspace(0, H, 5)], 0); P[..., 0] -= s * P[..., 2] * .10; P[:, 0, 1] += P[:, 0, 2] * .10; P[:, -1, 1] -= P[:, -1, 2] * .10; o.append(weather(orientto(grid(P.transpose(1, 0, 2), 'brickwall'), (s, 0, 0)), st, 6, 1.5, 1.4, f=.3).tint(st.pick((.74, .72, .66), (.7, .75, .68), (1, 1, 1))))
    P = np.stack([np.c_[np.linspace(-W / 2, W / 2, 11), np.full(11, Dp / 2), np.full(11, z)] for z in np.linspace(0, H, 5)], 0); P[..., 1] -= P[..., 2] * .10; P[:, 0, 0] += P[:, 0, 2] * .10; P[:, -1, 0] -= P[:, -1, 2] * .10; o.append(weather(orientto(grid(P.transpose(1, 0, 2), 'brickwall'), (0, 1, 0)), st, 7, 1.5, 1.4, f=.3).tint(st.pick((.74, .72, .66), (.7, .75, .68), (1, 1, 1))))
    for i, q in enumerate(xs): o.append(vault(st, w, h, 13.0, 70 + i).mv(q, -Dp / 2 + .02, 0)); a = cv[1:-1]; o.append(sweep(np.c_[a[:, 0] * 1.10 + q, np.full(len(a), -Dp / 2 + .12) + a[:, 1] * .10 - .06, a[:, 1] + .10], rect(.20, .16, .02), 'brick', up=(0, -1, 0)).tint((.9, .85, .8)))
    for y in (-Dp / 2 + 13.0,): 
        for q in xs: o.append(orientto(ngon(np.c_[cv[:, 0] + q, np.full(len(cv), y), cv[:, 1]], 'brickwall'), (0, -1, 0)).tint((.6, .55, .5))); o += [K.base(st, 1.1, .5, .55, 'limewash', .08).mv(q, y - .4, 0), flowers(st, .16, 1).mv(q, y - .45, .55)]
    n = (60, 24, 10)[st.lod]; X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing='ij'); hw, hd = W / 2 - H * .10, Dp / 2 - H * .10; Z = H - st.pick(.30, .75, .12) + 1.25 * np.clip(1 - np.maximum(np.abs(X), np.abs(Y)) ** 4, 0, 1) * (1 + .3 * vnoise(np.c_[X.ravel() * 3, Y.ravel() * 3, 0 * X.ravel()], 1, 9).reshape(X.shape)); o.append(orientto(grid(np.stack([X * hw, Y * hd, Z], -1), 'grass'), (0, 0, 1))); 
    for s in (-1, 1): o.append(stair(st, 2.0, H + .4, 6.6, 'brickwall', 26).mv(s * (W / 2 + 1.0), -Dp / 2 + 1., 0)); o.append(flank(st, 2.0, H + .4, 6.6, 'brickwall', .34).mv(s * (W / 2 + 1.0), -Dp / 2 + 1., 0)); o.append(box(2.7, 3.4, H + .38, .03, 'brickwall', True).mv(s * (W / 2 + 1.0), -Dp / 2 + 9.28, 0))
    return join(o)
@A('WatUmong_Chedi', 'Wat Umong', 'เจดีย์วัดอุโมงค์')
def uchedi(st):
    """old round stupa in the Sri Lankan manner: lotus drums, wide bell, square throat with small columns, ringed spire"""
    m = 'stone' if st.k != 'S' else 'limewash'; e = st.pick(.05, .20, 0); N = st.n(72, 16); R = lambda pr, sd: weather(erode(lathe(fillet(sub(pr, .5), .03), N, m), e, .9, sd), st, sd, 1.1, f=.4); o = [R([(5.4, 0), (5.4, .5), (5.2, .7), (5.2, 1.7), (5.35, 1.85), (5.35, 2.1)], 1)]; z = 2.1
    for i, r in enumerate((4.8, 4.35, 3.9)): o.append(R([(r, z), (r, z + .18), (r - .22, z + .32), (r - .30, z + .52), (r - .10, z + .66), (r - .10, z + .80), (r - .4, z + .92)], 2 + i)); o.append(petals(st, r - .16, z + .02, 44, .44, m=m, tilt=-8)); z += .92
    o.append(R(K.bell(3.45, 4.5, z, 16), 6)); z += 4.45; o += [loft([(1.35, z), (1.35, z + .25), (1.15, z + .32), (1.15, z + .95), (1.35, z + 1.02), (1.35, z + 1.25)], 'square', b=.04, m=m, r=.02)]; o += [cyl(.10, .10, .75, 10, .01, m).mv(math.cos(a) * .86, math.sin(a) * .86, z + 1.22) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]; o += [lathe([(.62, z + 1.2), (.60, z + 1.95)], st.n(24, 9), m), R(K.rings(1.10, .24, 4.6, z + 1.92, 13), 8), lathe([(.22, z + 6.5), (.30, z + 6.65), (.20, z + 6.9), (.07, z + 7.6), (.02, z + 8.1)], st.n(18, 8), m)]
    if st.k != 'H': o.append(K.chattra(st, .42, 4, 'gilt').mv(0, 0, z + 7.7))
    return join(o)
# ------------------------------------------------------------------ Doi Suthep stairs, cloister, walls, gates
@A('DoiSuthep_NagaStair', 'Doi Suthep', 'บันไดนาค ช่วง 6 เมตร', col=lambda k: [(np.array([-2.6, 0, i * .5]), np.array([2.6, 1.0 * (i + 1) + 5 - i, .5 * i + .5])) for i in range(0)])
def nstair(st):
    """repeatable flight: 6 m along, 3 m up; the green and gold body of the naga runs on both banisters in waves"""
    run, h = 6., 3.; o = [stair(st, 4.6, h, run, 'concrete', 18), join([prism([(0, -.6), (run, h - .6), (run, h + .62), (0, .62)], .62, .03 * st.bev, 'limewash').rot('z', 90).mv(s * 2.62, 0, 0) for s in (-1, 1)])]; o.append(orientto(grid(np.array([[[x, 0, -.6], [x, run, h - .6]] for x in (-2.9, 2.9)], float), 'limewash'), (0, 0, -1)))
    t = np.linspace(-.02, 1.02, 60); 
    for s in (-1, 1): P = np.c_[np.full(60, s * 2.62) + .07 * np.sin(t * 4 * np.pi), t * run, t * h + .86 + .12 * np.cos(t * 4 * np.pi)]; o.append(nagabody(st, P, .27)); 
    return join(o)
def nagabody(st, P, r, ends=False):
    """glazed scale body for the great stair, with a crest of gold flames; joins to the next module"""
    k = st.n(24, 9); n = st.n(len(P) * 3, 12); Q = resample(catmull(P, 4), n); L = np.r_[0, np.linalg.norm(np.diff(Q, axis=0), axis=1).cumsum()]; T = nz(np.gradient(Q, axis=0)); X = np.broadcast_to([1., 0, 0], T.shape); X = nz(X - T * (X * T).sum(1, keepdims=True)); Y = np.cross(X, T); a = 2 * np.pi * np.arange(k) / k; b = K.scales(n, k, L[-1], r, .14) if not st.lod else np.zeros((n, k)); R = r * (1 + .12 * b); V = Q[:, None] + X[:, None] * (np.cos(a)[None] * R)[..., None] + Y[:, None] * (np.sin(a)[None] * R)[..., None]; up = -np.sin(a); g = grid(V, 'mosaic' if st.k != 'H' else 'stone', np.stack(np.meshgrid(L, np.arange(k + 1) / k * 2 * np.pi * r, indexing='ij'), -1), wv=True); g = orient(g); c = np.array(st.pick((.70, 1.15, .52), (.6, .62, .5), (.45, 1.25, 1.05))); bel = np.array(st.pick((1., .82, .40), (.7, .66, .52), (1., .80, .45))); w = sstep(-.1, .35, np.tile(np.abs(np.cos(a)) * 0 + (Y[0, 2] * np.sin(a)) * -1, n))[:, None]; g = g.tint(c * (1 - w) + bel * w); o = [g]
    s = np.arange(.12, L[-1], .24 * st.orn); I = np.clip(np.searchsorted(L, s), 0, n - 1); lf = K.leaf(.26 * st.orn, .20 * st.orn, .05, 'gilt', .4).rot('z', 90); up = np.where(Y[0, 2] > 0, 1, -1)
    for i in I: u = Y[i] * up; o.append(lf.T(M4(np.stack([np.cross(T[i], u), T[i], u], 1), Q[i] + u * r * .92)))
    return join(o)
@A('DoiSuthep_NagaStairFoot', 'Doi Suthep', 'หัวพญานาค เชิงบันไดดอยสุเทพ')
def nfoot(st):
    o = []; m = 'mosaic' if st.k != 'H' else 'stone'; c = st.pick((.85, 1.3, .65), (.6, .62, .5), (.5, 1.35, 1.15))
    for s in (-1, 1):
        x = s * 2.62; o.append(nagabody(st, np.array([(x, 3.05, .86 + .0), (x, 2.2, .72), (x, 1.2, .80), (x, .4, 1.15), (x, .05, 1.75), (x, .0, 2.35)]), .27)); o.append(box(1.3, 4.2, .62, .05 * st.bev, 'limewash', True).mv(x, 1.0, 0)); o.append(box(1.05, 3.9, .22, .05 * st.bev, 'gilt' if st.k != 'H' else 'limewash', True).mv(x, 1.0, .60)); h0 = np.array([x, 0, 2.35]); hd = K.nagahead(st, m, .015 * (1, 2, 3)[st.lod], teeth='limewash').tint(c)
        o.append(prism(np.c_[np.r_[np.sin(np.linspace(0, np.pi, 25)) * .95, -np.sin(np.linspace(0, np.pi, 25)[::-1][1:-1]) * .95], np.r_[-.6 + 2.6 * np.linspace(0, 1, 25), (-.6 + 2.6 * np.linspace(0, 1, 25))[::-1][1:-1]]], .22, .06, m).tint(c).mv(h0 + [0, .10, .1]))
        for i in range(5): t = i - 2; q = t / 2; sc = 1.35 - .32 * abs(q); o.append(hd.mv(0, -.17, .42).sc(sc).rot('y', q * 38).mv(h0 + np.array([q * .62, -.16 * (1 - abs(q)) - .08, .50 * (1 - q * q) - .03])))
        for a_ in np.linspace(.40, 1.60, 13): u = a_ / 2; e = lambda q: np.array([math.sin(np.pi * q) * .95, -.5 + 2.6 * q]); pp = e(min(u + .2, .8) if False else u); q_ = 1 - abs(a_ - 1) / .60; uu = 1 - .62 * (1 - q_) if a_ >= 1 else 1 - .62 * (1 - q_); pt = e(min(uu, .985)); sg_ = 1 if a_ >= 1 else -1; dr = math.degrees(math.atan2(pt[0], (pt[1] - .55) + .35)); o.append(K.leaf(.52, .36, .09, 'gilt', .10 * sg_).rot('y', sg_ * dr).mv(h0 + np.array([sg_ * pt[0] * .93, .09, pt[1] - .06])))
    o.append(box(4.6, 3.0, .10, .02, 'concrete', True).mv(0, 1.5, -.06)); return join(o)
@A('TempleCloister', 'Temple kit', 'ระเบียงคด ช่วง 4 เมตร')
def cloister(st):
    """gallery module, open to the inside (-y), wall behind; joins on x every 4 m"""
    R = 2.3; H, E = 4.4, 2.75; o = []; cv = [K.curve((0, H), (R, E), .10)]
    a = K.tiles(st, cv[0], -2., 2., 5); b = a.rot('z', 180); o += [a.rot('z', -90).mv(0, 0, 0), b.rot('z', -90)]; o.append(beam((-2, 0, H + .06), (2, 0, H + .06), .30, .16, .03, 'limewash'))
    for s in (-1, 1): o.append(beam((-2, s * (R - .05), E - .10), (2, s * (R - .05), E - .10), .05, .16, .008, 'teakdark'))
    for x in (-1.0, 1.0): o += [K.column(st, 2.55, .15, 'lacquer', 'gilt').mv(x, -1.45, .35), beam((x, -1.5, 2.95), (x, 1.5, 2.95), .12, .2, .01, 'teakdark'), beam((x, 0, 3.0), (x, 0, H - .1), .12, .12, .01, 'teakdark'), K.bracket(st, .7, .5, 'kanok', 'gilt', .16).mv(x, -1.6, 2.90)]
    o += [beam((-2, -1.45, 2.90), (2, -1.45, 2.90), .14, .18, .01, 'teakdark'), box(4., .24, 2.95, .0, 'limewash', True).mv(0, 1.5, .35), box(4., 3.6, .35, .0, 'limewash', True), box(4., 3.5, .03, .0, 'paver', True).tint((.9, .7, .56)).mv(0, 0, .345), K.pelmet(st, 1.7, .40, 'kanok', 'gilt').mv(0, -1.45, 2.80)]
    for x in (-1.0, 1.0): o += [K.base(st, .9, .5, .5, 'limewash', .07).mv(x, 1.0, .375), flowers(st, .13, int(x) + 3).mv(x, .95, .875)]
    return join(o)
@A('TempleWall', 'Temple kit', 'กำแพงวัด ช่วง 4 เมตร')
def twall(st):
    o = [weather(box(4., .32, 1.25, .0, 'limewash', True).mv(0, 0, .25), st, 1, .5), box(4., .50, .30, .02 * st.bev, 'limewash', True)]; pr = np.array([(-.30, 0), (.30, 0), (.30, .08), (.0, .30), (-.30, .08)]); o.append(sweep(np.array([(-2., 0, 1.5), (0, 0, 1.5), (2., 0, 1.5)]), pr, 'limewash', up=(0, 0, 1)))
    for s in (-1,): o += [loft([(.26, 0), (.26, .35), (.21, .42), (.21, 1.75), (.27, 1.82), (.27, 1.95), (.18, 2.0)], 'square', b=.02 * st.bev, m='limewash', r=.01).mv(s * 2 + .27, 0, 0), lathe([(.13, 1.98), (.17, 2.05), (.15, 2.18), (.09, 2.30), (.05, 2.45), (.01, 2.62)], st.n(16, 7), 'limewash' if st.k == 'H' else 'gilt').mv(s * 2 + .27, 0, 0)]
    for x in (-.75, .55, 1.75 - .6): o.append(lotuspanel(st, .8, .72).mv(x + .15, -.165, .48)) if st.lod < 2 else None
    return join(o)
@A('TempleGate', 'Temple kit', 'ซุ้มประตูโขง')
def tgate(st):
    """khong gate: stucco arch with tiers of small roofs and nagas"""
    w, gd = 'limewash', 'gilt'; o = [archway(st, 2.5, 3.9, 1.4, w).cp()]; o = [archframe(st, 2.5, 3.9, 1.5, w)]
    for s in (-1, 1): o += [loft([(.75, 0), (.75, .5), (.66, .6), (.66, 3.9), (.76, 4.05), (.80, 4.3), (.80, 4.5)], 'redent', step=.09, n=2, m=w, r=.01).mv(s * 2.1, 0, 0), lotuspanel(st, .62, 1.3).mv(s * 2.1, -.68, 1.0), lotuspanel(st, .62, 1.3).mv(s * 2.1, -.68, 2.45), spire(st, .30, 4.5, 1.9, gd, 5).mv(s * 2.1, 0, 0)]; o.append(K.naga(st, [(s * 1.0, -.1, 7.2), (s * 1.35, -.45, 6.2), (s * 1.9, -.55, 5.5), (s * 2.55, -.60, 5.0), (s * 2.95, -.62, 4.9), (s * 3.15, -.75, 5.35)], .13, gd if st.k != 'H' else 'stone', .62))
    z = 5.0
    for i, r in enumerate((1.65, 1.30, .98, .70)): o += [box(2 * r * .80, 1.5 * r * .62, .62, .02, w, True).mv(0, 0, z - .1), pyr(st, r, .55 * r + .1, 'rooftile', (1.0, .78, .62), gd, i).sc(1, .72, 1).mv(0, 0, z + .48)]; z += .5 + .34 * r
    o.append(K.chattra(st, .28, 4, gd).mv(0, 0, z + .25)); o.append(K.crownarch(st, 2.9, 1.5, 'mosaic', gd).mv(0, -.80, 4.05)); return join(o)
def archframe(st, w, h, d, m):
    t = np.linspace(0, 1, 13); ar = np.r_[[[w / 2, 0], [w / 2, h * .62]], np.c_[w / 2 * np.cos(t * np.pi / 2) ** .85, h * .62 + h * .38 * np.sin(t * np.pi / 2)][1:]]; ar = np.r_[ar, (ar * [-1, 1])[::-1][1:]]; W, H = w / 2 + .55, h + 1.1; return prism(np.r_[[(W, 0), (W, H), (-W, H), (-W, 0)], ar[::-1]], d, .03 * st.bev, m) + sweep(np.c_[ar[1:-1, 0] * 1.06, np.full(len(ar) - 2, -d / 2 - .02), ar[1:-1, 1] + .05], rect(.14, .10, .02), 'gilt', up=(0, -1, 0)) + sweep(np.c_[ar[1:-1, 0] * 1.06, np.full(len(ar) - 2, d / 2 + .02), ar[1:-1, 1] + .05], rect(.14, .10, .02), 'gilt', up=(0, -1, 0))
@A('TempleBellRow', 'Temple kit', 'ราวระฆัง')
def bells(st):
    o = [beam((-3.1, 0, 2.05), (3.1, 0, 2.05), .16, .18, .02, 'lacquer')] + [K.column(st, 2.0, .11, 'lacquer', 'gilt').mv(x, 0, 0) for x in (-3., -1., 1., 3.)]; b = lathe(fillet([(.02, .62), (.10, .60), (.15, .52), (.165, .30), (.18, .12), (.215, .02), (.21, 0), (.19, .02), (.16, .12)], .02), st.n(28, 9), 'gilt' if st.k != 'H' else 'metal', cap=False); g = np.random.default_rng(1)
    for i, x in enumerate((-2.4, -1.6, -.4, .4, 1.6, 2.4)):
        if st.k == 'H' and i == 3: o.append(b.rot('x', 84).mv(x, -.3, .20)); continue
        o += [b.rot('x', g.normal() * st.pick(1, 4, 1)).mv(x, 0, 1.20), tube([(x, 0, 1.98), (x, 0, 1.80)], .015, 6, 'steel'), tube([(x, 0, 1.45), (x, .01, 1.12)], .008, 5, 'steel'), lathe([(.03, 0), (.035, .03), (.01, .07)], 8, 'teak').mv(x, .01, 1.05)]
    return join(o)
@A('DoiInthanon_Pagoda_King', 'Doi Inthanon', 'พระมหาธาตุนภเมทนีดล')
def noppa(st): return inthanon(st, 0)
@A('DoiInthanon_Pagoda_Queen', 'Doi Inthanon', 'พระมหาธาตุนภพลภูมิสิริ')
def noppol(st): return inthanon(st, 1)
def inthanon(st, q):
    """modern twin pagodas on the ridge: faceted bell on a wide ringed terrace"""
    c = st.pick(((.62, .42, .30), (.60, .48, .66)), ((.40, .33, .28), (.38, .35, .42)), ((.95, .50, .36), (.72, .50, .86)))[q]; ns = 8 if q == 0 else 12; k = f'poly{ns}'; m = 'mosaic'; w = 'limewash'; o = [loft([(17, 0), (17, .5), (16.6, .55)], 'poly24', m=w, r=.02), loft([(13.5, .55), (13.5, 1.2), (13.2, 1.25)], 'poly24', m=w, r=.02)]; o.append(loft([(9.6, 1.25), (9.6, 1.8), (9.0, 2.0), (9.0, 6.6), (9.7, 6.9), (10.2, 7.2), (10.2, 7.7), (9.4, 7.8)], k, m=w, r=.03))
    for i in range(ns):
        a = 360 / ns * i + (360 / ns / 2 if False else 0); r = 9.0
        if i % (ns // 4) == 0: o.append(archway(st, 2.4, 3.8, 1.0, w).mv(0, -r - .35, 2.0).rot('z', a)); o.append(stair(st, 3.2, 2.0, 3.0, w, 12).mv(0, -r - 3.85, 0).rot('z', a) if False else stair(st, 3.2, .8, 1.4, w, 5).mv(0, -r - 2.2, 1.22).rot('z', a))
        else: o.append(box(4.2 if ns == 8 else 2.9, .10, 3.2, .02, 'stone').tint(c).mv(0, -r - .02, 4.3).rot('z', a)); o += [K.pillar(st, .34, 4.6, w, 'gilt').mv(x, -r - .06, 2.0).rot('z', a) for x in ((-2.6, 2.6) if ns == 8 else (-1.75, 1.75))]
    N = st.n(96, 24); pr = [(8.6, 7.8), (8.6, 8.4), (7.8, 8.6), (7.8, 9.2), (7.0, 9.4), (7.0, 9.9), (6.5, 10.2), (6.1, 12.5), (5.6, 15.5), (4.6, 18.6), (3.0, 21.0), (1.9, 22.4), (1.3, 24.5)] if q == 0 else [(8.6, 7.8), (8.6, 8.4), (7.9, 8.6), (7.4, 9.3), (7.4, 9.9), (6.4, 10.3), (6.9, 12.0), (6.6, 14.2), (5.2, 17.0), (3.4, 19.4), (2.0, 21.6), (1.3, 24.0)]
    o.append(loft(pr, f'poly{ns * 2}' if q else k, m=m, r=.25, rn=5).tint(c)); 
    for a in range(ns): P = np.array([(-(x + .02) * 0, -(x + .06) / (math.cos(math.pi / ns) if False else 1), z) for x, z in pr[6:]]); o.append(sweep(catmull(P, 4), rect(.24, .16, .03), 'gilt', up=(0, -1, 0)).rot('z', a * 360 / ns))
    o += [lathe(K.rings(1.35, .30, 6.5, 24.2, 12), st.n(32, 9), 'gilt'), K.chattra(st, .8, 5, 'gilt').mv(0, 0, 30.6)]; return join(o)
