"""sixteen places of Chiang Mai, laid out with the kit; the same plan for all three moods, small changes per mood"""
from .afloat import surf
import numpy as np, math
from .geo import vnoise, sstep
from .a_ground import per
from . import assets as A
def ncol(x, y, a=.25, f=.12, s=4): return 1 + a * vnoise(np.stack([np.ravel(x) * f, np.ravel(y) * f, 0 * np.ravel(x)], 1), 1., s, 4)
def green(s): return (lambda x, y, z: ncol(x, y)[:, None] * np.array(s.pick((.86, .84, .92), (.74, .72, .62), (1, 1, 1)))) if s.st != 'S' else combed
def lin3(cols, t):
    C = np.array([[(int(c[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)] for c in cols]); t = np.clip(t, 0, 1); k = np.linspace(0, 1, len(cols)); return np.stack([np.interp(t, k, C[:, i]) for i in range(3)], 1)
def combed(x, y, z): w = 3 * vnoise(np.stack([x * .05, y * .05, 0 * x], 1), 1., 8, 2) + .22 * x + .40 * y + z * 1.2; return lin3(('#1d7a6e', '#3f9a84', '#8fc7ae', '#cfe3c2'), .36 + .27 * np.sin(w) + .15 * vnoise(np.stack([x * .1, y * .1, 0 * x], 1), 1., 9, 2))
def PAVE(s): return dict(m='rawclay', tint=tuple(np.array((.62, .38, .33)) ** 2.2)) if s.st == 'S' else {}                    # S: matt rose earth between the paved squares, no mirror
def GM(s): return s.pick('grass', 'grass', 'celadon')
FOR = ['TeakTree', 'YangNa_A', 'YangNa_B', 'RainTree']; TOWN = ['RainTree', 'FlameTree', 'GoldenShower', 'BodhiTree']
def register(scene, SC):
    def tpcity(s):
        """N and H: what really lies behind the gate: Moon Muang Road along the inside of the wall and Ratchadamnoen Road straight away from the opening, shophouses, wires, a few old trees, much sky"""
        g = s.g; H = s.st == 'H'; yc = 9.6
        [s.put('Plaza_Paver', x, 4., z=-.02) for x in np.arange(-80, 81, 8)]; s.put('Road_Junction', 0, yc, 0, z=.0); [s.put('Road_Straight', k * (7.5 + 8 * i), yc, 90) for k in (-1, 1) for i in range(9)]; [s.put('Road_Straight', 0, yc + 7.5 + 8 * i) for i in range(12)]
        for x in np.arange(5.5, 74, 4): s.put('Pavement_Straight', x, yc + 3.5, 0); s.put('Pavement_Straight', -x, yc + 3.5, 0)
        for y in np.arange(yc + 5.6, 108, 4): s.put('Pavement_Straight', -3.5, y, 90); s.put('Pavement_Straight', 3.5, y, -90)
        y1 = yc + 6.1; V = s.houses(); s.row([V[0], V[3], 'WoodShop_OldTown', V[1], V[4], 1.2, V[2], 'TeakHouse_City', V[5], V[0], V[3], 'WoodShop_OldTown', V[4], V[1], V[2]], -6.0, y1, 'L', .08, z=.1); s.row([V[2], V[5], V[1], 'WoodShop_OldTown', V[0], V[3], 1.0, V[4], V[2], 'TeakHouse_City', V[1], V[5], 'WoodShop_OldTown', V[0], V[3]], 6.0, y1, 'R', .08, z=.1)
        s.row([V[4], 'WoodShop_OldTown', V[1], V[3], V[0], 2.6, 'OldCinema', V[5], V[2]], 20.6, y1 + .1, 'B', .1, z=.1); s.row([V[2], V[5], 1.5, 'TeakHouse_City', V[1], V[4], V[0], 'WoodShop_OldTown', V[3], V[1]], -64.0, y1 + .1, 'B', .1, z=.1)
        s.put('Backdrop_ShopRow', -40, 62, 0); s.put('Backdrop_ShopRow', 31, 56, 0); s.put('Backdrop_ShopRow', 62, 52, 0); s.put('NimmanMall', -58, 58, 0); s.put('CondoBlock', 104, 210, -12); s.put('CondoBlock', -150, 330, 14)
        s.wires(yc + 4.6, np.arange(-66, 70, 12), 0, .1); s.wires(-4.3, np.arange(yc + 9, 104, 12), 90, .1, 'y')
        for n, x, y, k in (('BodhiTree', 11.8, 3.6, .62), ('RainTree', -31, 3.4, .62), ('RainTree', -22, 30, .9), ('RainTree', 47, 3.4, .7), ('RainTree', -12.5, 40, .8), ('BodhiTree', 15.5, 66, .9), ('RainTree', 24, 78, 1.), ('RainTree', -24, 84, 1.), ('BodhiTree', -50, 38, .9), ('RainTree', 44, 34, .8)): s.put(n, x, y, 60 * x, k)
        for i, (n, x, y, r) in enumerate((('Songthaew', -1.75, 50, 0), ('Scooter', 1.7, 30, 184), ('CityCar', 1.75, 62, 180), ('PickupTruck', -14, yc - 1.75, 90), ('TukTuk', 9, yc + 1.75, -90))): s.put(n, x, y, r, z=.045)
        for i in range(9): s.put(('Scooter', 'Scooter_B', 'Scooter_C')[i % 3], -3.05 if i < 5 else 3.05, (22 + 1.1 * i) if i < 5 else (34 + 1.1 * i), (76 if i < 5 else -104) + g.normal(0, 5), z=.045)
        [s.put('Barrier', x, .9, r_) for x, r_ in ((-2.5, 6), (2.6, -8))]
        for x, y in ((-5.2, 19), (5.3, 26.5), (-5.2, 33), (5.3, 41)): s.put('PotPlants', x, y, 90 if x < 0 else -90, .8, z=.15)
        s.backdrop('town', (118, 140), avoid=((-8, 8, 0, 300),)); s.mount(5200, 860, 3, dep=2600, crown=13., k=1.1, lean=-.08)
        if H:
            for i in range(26): x, y = g.uniform(-3.2, 3.2), 14 + 70 * g.random() ** 1.4; s.put(('GrassTuft_B', 'GrassTuft_A', 'LeafLitter')[i % 3], x, y, g.uniform(0, 360), g.uniform(.7, 1.3), .05)
            for n, x, y, k in (('BambooClump', -19, 5., .55), ('BananaPlant', 21.5, 4.6, 1.), ('BodhiTree', -15, 22, .7), ('BananaPlant', -3.4, 27, .9), ('RainTree', 60, 24, .9), ('RainTree', -70, 26, .9), ('DeadTree_A', 4.4, 49, .8), ('BambooClump', 28, 40, .8)): s.put(n, x, y, 50 * x, k)
    @scene('thaphae', (-11.5, -31, 1.75), (1.5, 0, 4.3), 28, dict(N=.34, H=1., S=1.), sun=dict(N=[-48, 26], S=[-118, 13]))
    def thaphae(s):
        """Tha Phae Gate and its square; the gate looks east, so this is the light of a cool-season morning"""
        s.floor(**PAVE(s)); s.put('ThaPhaeGate', 0, 0)
        for k in (-1, 1):
            for i in range(6): s.put('CityWall_Straight', k * (15.2 + 4 * i), .1)
            s.put('CityWall_Bastion', k * 45, .5)
        for x in np.arange(*s.pick((-40, 41, 8), (-40, 41, 8), (-36, 37, 8))):                 # the red bands of the paving run out on both sides of the opening
            for y in np.arange(-44, 1, 8): s.put('Plaza_Paver', x, y, z=0)
        for k, (x, y) in enumerate(((-17, -7), (-17, -21), (17, -7), (17, -21), (30, -14), (-30, -14))): s.put(s.post_lamp(), x, y, 0 if x < 0 else 180)
        for x in (-10.5, 10.5): s.put('TungPole', x, -4.2, 0 if x > 0 else 180, 1.25)
        for x in (-7.6, 7.6): s.put('TungPole', x, -5.4, 0 if x > 0 else 180, 1.1)
        for x, y, r in ((-20.5, -4, 0), (20.5, -4, 0), (14.5, -14, -90), (-22, -14, 90)): s.put('Bench', x, y, r)
        s.put('Songthaew', 9.5, -11.5, 62); s.put('TukTuk', 13.8, -8.4, 74); s.put('Samlor', *s.pick((-9.0, -11.8, -52), (-9.6, -10.6, -52), (-7.4, -10.4, -58))); s.put('Songthaew', 24, -9.5, 78)
        s.put('FoodCart', -13.2, -10.4, 24); s.put('Parasol', -14.6, -13.0); s.put('PlasticTable', -14.5, -13.0); [s.put('PlasticStool', -14.5 + .8 * math.cos(a), -13 + .8 * math.sin(a), 40 * a) for a in (0, 1.7, 3.3, 4.9)]
        s.put('StallFlowers', -20.5, -9.5, 58); s.put('PotPlants', -9.0, -1.9); s.put('PotPlants', 9.2, -1.9); s.put('CannaBed', -18.5, -1.8, 0, 1.2); s.put('CannaBed', 18.5, -1.8, 0, 1.2); s.put('CannaBed', 22, -1.8, 0, 1.2)
        if s.st == 'S':
            s.tiles('Ground_Grass', -80, 80, 4, 52, z=-.16)
            for n, x, y, k in (('RainTree', -27, 13, .9), ('BodhiTree', 25, 14, .9), (s.pick('BodhiTree', 'BodhiTree', 'GoldenShower'), -14, 9, s.pick(.7, .7, 1.05)), ('CoconutPalm', 13, 9, .9), ('RainTree', 44, 20, 1.), (s.tk('FlameTree'), -45, 12, 1.1), ('SugarPalm', -8, 17, .8), ('RainTree', s.pick(6, 6, -16), 30, 1.)): s.put(n, x, y, 60 * x, k)
            s.canopy(30, 60, -90, 90, 22, s.town(), avoid=((-3, 34, 4, 66),) if s.st == 'S' else ()); s.row(['Shophouse_A', 'Shophouse_B', 'Shophouse_D', 'Shophouse_C', 'Shophouse_A'], -10, 46, 'B') if s.st != 'S' else [*[s.put('Plaza_Paver', x, y, z=.0) for x in (-4, 4) for y in (8.6, 16.6, 24.6, 32.6)], *[(s.put('LanternString', .37 * (6 + 5 * i), 6 + 5 * i, -20, 1.3, 5.2), s.post(.37 * (6 + 5 * i) - 3.66, 7.33 + 5 * i, 5.24), s.post(.37 * (6 + 5 * i) + 3.66, 4.67 + 5 * i, 5.24)) for i in range(6)], *[s.put('Plaza_Paver', x, y, z=-.005) for x in (12, 20) for y in (16.6, 24.6, 32.6)], s.put('WatPhanTao_Viharn', 18.4, 50, -20), s.lamp(12, 32, 3, 1100)]      # S: a street of lanterns is seen through the arch
        else: tpcity(s)
        if s.st != 'H': Lx = s.pick((-16.2, -23.1), (), (-6.9, 0, 6.9)); [s.put('LanternString', x, -3.4, 0, 1.15, 5.0) for x in Lx]; [s.post(x, -3.38, 5.02) for x in s.pick((-12.75, -19.65, -26.55), (), (-10.35, -3.45, 3.45, 10.35))]
        if s.st == 'H': s.put('OverturnedCart', -15.6, -15.2, 20); s.put('BrokenLantern', -4.2, -13.5); s.put('DeadTree_A', 24.5, -7.0, 30, 1.0); s.put('LeafLitter', 3, -13); s.put('LeafLitter', -6, -8); s.weeds(520, -26, 20, -28, -1, 7, spots=16); s.weeds(200, -20, 20, -3.2, -1., 8, 0, spots=12, sc=(.6, 1.3)); s.lamp(0, -.2, 3.62, 330, size=.18, bulb=False); s.lamp(0, -1.6, 2.4, 120, bulb=False); s.kept(0, -.2, 4.55, 1.9)
        if s.st == 'S': s.lanterns(46, ((-50, 6, 11), (55, 70, 34))); s.lamp(0, -2.5, 3.4, 420)
        s.st == 'S' and s.ridge(620, 150, 3)
    @scene('chediluang', dict(N=(-34, -56, 1.8), H=(-34, -56, 1.8), S=(-15.5, -30.0, 1.45)), dict(N=(5, 20, 17.5), H=(5, 20, 17.5), S=(1.2, 20, 14.6)), dict(N=25, H=25, S=24), dict(N=.35, H=.8, S=.8), sun=dict(N=[-62, 28], S=[-118, 13]))
    def chediluang(s):
        """the great ruined chedi of Wat Chedi Luang"""
        s.floor(); s.put('WatChediLuang_GreatChedi', 0, 32); s.tiles('Ground_Grass', -112, 112, -80, 112, z=s.pick(-.05, -.05, -.10), skip=(lambda x, y: abs(x) < 7 and y < -2) if s.st == 'S' else (lambda x, y: abs(x) < 64 and y < 72))
        if s.st == 'S':
            for x in (-4, 4):
                for y in np.arange(-76, -8, 8): s.put('Plaza_Paver', x, y, z=.0)
            for x in np.arange(-84, -8, 8): s.put('Plaza_Paver', x, -36, z=.0)
            for x in np.arange(12, 33, 8): s.put('Plaza_Paver', x, -36, z=.0)
        else:                                                                   # photographs: brick paving round the whole ruin and rows of dragon jars with bougainvillea and frangipani
            def worn(x, y, z):                                                  # feet have polished the middle pale, rain leaves dark patches, single bays were laid again
                a, b = vnoise(np.stack([x * .09, y * .09, 0 * x], 1), 1., 5, 4), vnoise(np.stack([x * .55, y * .55, 0 * x + 3], 1), 1., 6, 3); q = 1.42 + .42 * a + .22 * b; w = sstep(.18, .42, -a + .4 * b)
                return np.clip(q * (1 - .38 * w), .4, 2.2)[:, None] * np.array(s.pick((1.16, 1.42, 1.50), (.62, .66, .64), 1))
            s.land(lambda x, y: .012 * np.sin(x * .31) * np.cos(y * .27) - .004, -64, 64, -96, 78, .5, 'templebrick', worn, 'court')
            gp = np.random.default_rng(81)
            for i, x in enumerate(np.arange(-33, 34, 3.3)): s.put(('JarPlant', 'JarPlant_B', 'PotLarge', 'JarPlant_B', 'JarPlant', 'PotPlants', 'JarPlant_B')[int(gp.integers(7))], x + gp.normal(0, .35), -13.3 + gp.normal(0, .22), gp.uniform(0, 360), gp.uniform(.82, 1.25), .02) if abs(x) > 7.2 and i not in (2, 8, 15) else None
            for i in range(5): [s.put(('JarPlant_B', 'JarPlant')[(i + (k > 0)) % 2], k * 7.1, -20 - 7.4 * i, 50 * i, 1.1, .02) for k in (-1, 1)]
        s.put('WatChediLuang_CityPillar', 27, -26, -30); s.put('YangNa_A', 44, -14, 40, 1.05); s.put('YangNa_B', -52, 6, 10, 1.05); s.put('YangNa_A', 58, 30, 90, 1.1); s.put('BodhiTree', -48, -24, 20, .9); s.put('Frangipani', 21, -13, 0, 1.3); s.put('Frangipani', *s.pick((13.5, -20), (13.5, -20), (18.5, -24)), 130, 1.3); s.put('Frangipani', -36.4, -30, 220, 1.3); s.st != 'S' and [s.treebed(x, y, 1.15) for x, y in ((21, -13), (13.5, -20), (-36.4, -30))]
        if s.st != 'S':                                                         # old brick paving goes right up to the foot of the chedi
            s.land(lambda x, y: 0 * x + .012, -42, 42, -11.5, 75, 2.4, 'brick', lambda x, y, z: ncol(x, y, .25)[:, None] * np.array(s.pick((.98, 1.0, 1.0), (.8, .8, .8), 1)), 'court')
        for k in range(5):
            for x in (-9.2, 9.2): s.put('TungPole', x, -62 + 12 * k, 0 if x > 0 else 180, 1.15) if (k < 3 if s.st != 'S' else x > 0 or k < 2) else None
        s.put('IncenseBurner', 0, -11.5, 0, 1.5); s.put('CandleRack', -3.2, -11, 0, 1.3); s.put('CandleRack', 3.2, -11, 0, 1.3); s.put('OfferingTree', -5.2, -10.4, 0, 1.3); s.put('OfferingTree', 5.2, -10.4, 0, 1.3); s.put('Bench', -10.4, -34, 90); s.put('Bench', 10.4, -45, -90); s.put('Bench', -20.5, -39.8, 180)
        for i in range(-13, 14): s.st == 'S' and s.put('TempleWall', i * 4, 92); 
        s.row(['TempleCloister'] * 9, -74, 40, 'L'); s.put('WatChiangMan_Viharn', 74, 6, -60); (s.canopy(96, 125, -120, 120, 26, FOR), s.canopy(-20, 90, -125, -86, 9, FOR), s.canopy(-20, 90, 88, 125, 9, FOR)) if s.st == 'S' else (s.canopy(97, 118, -110, 110, s.pick(11, 18, 0), s.town()), s.canopy(-20, 90, -120, -84, s.pick(4, 8, 0), s.town()), s.canopy(-20, 90, 86, 118, 7, s.town()), s.put('WatPhraSingh_ViharnLuang', -76, 58, 40), s.put('WatPhanTao_Viharn', 58, 86, -30), s.shut(150))
        if s.st == 'H': s.lamp(0, 14.7, 15.2, 1100, size=.3, bulb=False); s.weeds(520, -46, 46, -47, -32.5, 23, joint=0, spots=34, sc=(1.0, 2.1), keep=lambda x, y: abs(x) < 16); s.weeds(420, -44, 34, -32, -12.4, 24, spots=40, sc=(.6, 1.3)); [s.put('LeafLitter', x, y, x * 50) for x, y in ((-20, -44), (-3, -52), (2, -40), (-15, -36))]
        if s.st == 'S':                                                         # paper lights and pots of flowers lead from the camera to the naga stairs
            s.lanterns(60, ((-70, -10, 16), (80, 110, 62)))
            for i in range(7): t = i / 6; x, y = -15.5 + 11.5 * t, -23.6 + 10.0 * t; s.put('Krathong_A' if i % 2 else 'Krathong_B', x - 1.3 - .5 * t, y, 40 * i, 2.2, .03); s.put('Krathong_B' if i % 2 else 'Krathong_A', x + 2.4 + .4 * t, y - .6, 70 * i, 2.2, .03)
            [s.put('WildFlowers', -15.5 + 11.5 * t + k * (2.6 + g_), -23.6 + 10 * t + 1.2 * g_, 90 * i, 1.0) for i, (t, k, g_) in enumerate((a, b, c) for a in np.linspace(0, 1, 9) for b in (-1, 1) for c in (0., .8))]
        s.backdrop('town', (112, 130, 148), avoid=((-64, 64, -90, 78),)); s.st == 'S' and s.ridge(640, 130, 5)
    def valley(s, pads):
        n = lambda x, y, f, k: vnoise(np.stack([np.ravel(x) * f, np.ravel(y) * f, 0 * np.ravel(x)], 1), 1., k, 4).reshape(np.shape(x))
        def f(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float); a = np.abs(x - 1.2); b = .062 * (y + 20); z = b + .42 * np.clip(a - 6.5, 0, 16) + .62 * np.clip(a - 22.5, 0, 60) + (.55 * n(x, y, .09, 1) + .16 * n(x, y, .4, 2)) * sstep(5.2, 10, a) - .28 * (1 - sstep(4.6, 6.0, a))
            for px, py, r, dz in pads: q = sstep(1., .72, np.hypot(x - px, y - py) / r); z = z * (1 - q) + (.062 * (py + 20) + .42 * max(abs(px - 1.2) - 6.5, 0) + dz) * q
            return z
        return f
    def hillwires(s, x0=6.75, ys=(-14.5, 58, 14.5), slope=.062, houses=((9.2, -3.2, 3.6), (9.6, 9.0, 4.0), (-9.0, 5.5, 4.4), (10.4, 24, 4.2), (-9.4, 19, 4.6), (-5.0, -5.0, 4.6))):
        """a line of slim poles up the village lane with five wires and one bundle, thin wires go to the houses"""
        Y = np.arange(*ys); zz = lambda y: slope * (y + 20); W = ((-.58, 7.96, .006), (0, 7.96, .006), (.58, 7.96, .006), (.13, 7.28, .008), (.13, 7.12, .008), (.17, 6.24, .020)); k = -1 if x0 > 0 else 1
        for i, y in enumerate(Y):
            s.put('VillagePole', x0, y, 90 * k, 1., zz(y) - .05)
            if i: [s.rope((x0 + (k * a if i_ > 2 else a), Y[i - 1], zz(Y[i - 1]) + h - .05), (x0 + (k * a if i_ > 2 else a), y, zz(y) + h - .05), .26 + .05 * i_, r_) for i_, (a, h, r_) in enumerate(W)]
        for x, y, h in houses: y_ = Y[int(np.abs(Y - y).argmin())]; s.rope((x0, y_, zz(y_) + 7.0), (x, y, s.z(x, y) + h), .5, .006)
    @scene('maekampong', (.4, -17.2, 3.1), (.9, 14, 3.9), 25, 1.5, sun=dict(N=[-58, 38], S=[-128, 16]), ev=dict(H=.45))
    def maekampong(s):
        """the stream village in the folds of the hills"""
        H = [('MaeKampong_CoffeeDeck', -7.2, -4.5, 78, s.pick(5., 5., 6.4)), ('MaeKampong_House_A', -12.2, 6.5, 74, 7.), ('MaeKampong_ShopHouse', 12.2, -1.5, -84, 7.), ('MaeKampong_House_C', 12.8, 11.5, -78, 6.5), ('MaeKampong_Homestay', -13.0, 21, 70, 8.5), ('MaeKampong_House_B', 13.8, 25, -74, 8.), ('MaeKampong_ViharnWood', -11.5, 38, 60, 8.), ('MaeKampong_House_A', 13, 41, -80, 7.)]
        f = valley(s, [(x, y, r, 0. if s.st == 'S' else {2: -1.35, 3: -.9, 5: -.6}.get(i, 0.)) for i, (_, x, y, _, r) in enumerate(H)] + s.pick([(-4.5, -7.5, 2.1, .72)], [(-4.5, -7.5, 2.1, .72)], [])); s.z = lambda x, y: float(f(np.array([x]), np.array([y]))[0]); s.floor(); s.land(f, -46, 48, -26, 74, .45, s.pick('ground', 'ground', 'silk'), (lambda x, y, z: ncol(x, y, .3)[:, None] * np.array(s.pick((.60, .74, .47), (.62, .66, .54), 1))) if s.st != 'S' else combed)
        for n, x, y, r, _ in H: s.put(n, x, y, r, 1., s.z(x, y) - .24 if s.st == 'S' and 'Coffee' in n else None)
        for i in range(11): y = -15.5 + 6.2 * i; s.put('MaeKampong_StreamChannel', -.6, y, z=.062 * (y + 20) - .55, tilt=(3.55, 0)); s.put('MaeKampong_LaneModule', 4.0, y, z=.062 * (y + 20) - .20, tilt=(3.55, 0))
        s.put('MaeKampong_Footbridge', -.6, 5.4, 0, 1., .062 * 25.4 + s.pick(-.45, -.45, .55)); s.put('MaeKampong_Footbridge', -.6, 29, 0, 1., .062 * 49 + s.pick(-.45, -.45, .55))
        g = s.g
        for i in range(330):
            y = -16 + 76 * g.random() ** 1.5; k = 1 if g.random() < .5 else -1; x = 1.2 + k * (6.4 + 18 * g.random() ** 1.6)
            if any(math.hypot(x - a, y - b) < r * .72 for _, a, b, _, r in H): continue
            s.put(('FernCluster', 'BananaPlant', 'TreeFern', 'FernCluster', 'GrassTuft_B', 'WildFlowers', 'GrassTuft_B', 'FernCluster', 'RockCluster', 'GrassTuft_A', 'FernCluster', 'GrassTuft_B', 'LeafLitter', 'FernCluster', 'ArecaPalm')[int(g.integers(15)) if abs(x - 1.2) > 9 else int(g.choice([0, 3, 4, 5, 6, 7, 9]))], x, y, g.uniform(0, 360), g.uniform(.8, 1.35))
        if s.st != 'S':                                                                         # no bare banks: ferns and weeds on every slope, densest where the camera stands
            W = ('FernCluster', 'GrassTuft_B', 'FernCluster', 'GrassTuft_A', 'WildFlowers', 'GrassTuft_B', 'GrassTuft_A', 'FernCluster', 'GrassTuft_B', 'GrassTuft_A', 'FernCluster')
            s.cover(f, 900, (-17.5, 40), 1.2, (4.9, 15.), H, W, (.45, 1.05), 71, ring=60); s.cover(f, 620, (-17.5, -5), 1.2, (4.9, 13.), H, W, (.40, .95), 72, flat=.75); s.cover(f, 0, (0, 1), 1.2, (4.9, 13.), [h for h in H if h[2] < 12], W, (.40, .90), 73, ring=210)
        else: s.cover(f, 210, (-15.5, 26), 1.7, (5.2, 14.), H, ('FernCluster', 'GrassTuft_B', 'WildFlowers', 'GrassTuft_A', 'WildFlowers', 'FernCluster', 'CannaBed'), (.75, 1.35), 71, ring=0)
        for y in (-13, -9.5, -1.5, 2.5, 9, 14, 18, 23): s.put('FernCluster', -3.1 + .3 * math.sin(y), y, 40 * y, 1.2); s.put('PotPlants', 6.6, y + 1.5, -90, .9) if y > -9 else None
        s.put('BananaPlant', -5.2, -10.5, 20, .9); s.put('TreeFern', 9.2, -11.5, 50, .95); [s.put(n, x, y, r, k, s.z(x, y) - d) for n, x, y, r, k, d in (('Boulder_A', -5.7, -8.9, 30, .52, .08), ('Boulder_A', -4.5, -9.15, 200, .46, .06), ('Boulder_A', -3.35, -8.75, 100, .42, .05), ('FernCluster', -5.1, -9.75, 40, 1.1, 0), ('FernCluster', -3.7, -9.6, 160, .95, 0), ('FernCluster', -6.5, -9.3, 260, 1., 0)) if s.st != 'S']; s.put('Boulder_B', -4.4, -13.2, 20, .8); s.put('TeaDryingRack', 7.6, -8.6, -84); s.put('FirewoodStack', 8.3, 6.0, -84, .8); s.put('Scooter', 5.6, 2.2, 14, paint=s.pick(None, (.05, .13, .14), None)); s.st == 'S' and s.put('StreetLampLanna', 6.7, 8.5, 180, .8); s.put('WoodStoolTable', -5.4, -1.2, 60)
        MK = FOR if s.st == 'S' else ['YangNa_A', 'BodhiTree', 'YangNa_B', 'YangNa_A']; s.canopy(4, 72, -46, -21, 34, MK + ['TreeFern', 'BambooClump']); s.canopy(4, 72, 23, 48, 34, MK + ['TreeFern', 'BambooClump']); s.canopy(56, 74, -20, 22, s.pick(14, 14, 9), MK); s.st != 'S' and (hillwires(s), [s.put('StoneSteps', x, y, a, 1., s.z(x, y) - .06) for x, y, a in ((6.95, -1.6, -90), (6.95, 11.8, -90), (-5.6, 21.5, 90))])
        if s.st == 'H': s.put('TiltedSpiritHouse', 7.1, -5.4, -60); s.put('GhostlySwing', -6.4, 13, 60); s.kept(8.25, -2.4, s.z(9, -1.5) + 2.75, 1.5, 15); s.lamp(7.3, -3.5, s.z(9, -1.5) + 1.55, 150, bulb=False); s.lamp(-9.6, 5.2, s.z(-10, 6) + 2.2, 90); s.put('BrokenLantern', 3.6, -11.6, 0, 1., s.z(3.6, -11.6) + .3)
        if s.st == 'S': s.lanterns(20, ((-20, 14, 12), (22, 60, 30))); s.lamp(9.0, -1.5, s.z(9, -1.5) + 2.4, 200); s.lamp(-7.5, 7, s.z(-7.5, 7) + 2.6, 160)
        s.ridge(150, 74, 11, -300, 300, 4, dep=90, k=2.5, pine=.08) if s.st != 'S' else None; s.ridge(*s.pick((330, 140, 12, -500, 500, 0), (330, 140, 12, -500, 500, 0), (360, 150, 12, -560, 560, 2)), k=1.6, pine=.08)
    @scene('umong', (-9.5, -21, 1.7), (1.8, 6, 4.6), 27, 1.6, sun=dict(N=[-46, 40], S=[-126, 16]))
    def umong(s):
        """the forest temple with its brick tunnels"""
        f = lambda x, y: 4.2 * sstep(*s.pick((17, 21), (17, 21), (15, 27)), np.asarray(y, float)) * (1 - sstep(*s.pick((24, 42), (24, 42), (9, 30)), np.abs(np.asarray(x, float)))) + .25 * per(np.asarray(x, float), np.asarray(y, float), 80, 80, 3, (1, 2, 4)) * sstep(1, 9, np.asarray(y, float)) - .5 * (1 - sstep(-1., 1., np.asarray(y, float))); s.z = lambda x, y: float(f(x, y)) if y > .5 else 0.; s.floor(); s.tiles('Ground_Forest', -64, 64, -48, 0, z=-.02); s.land(f, -64, 64, -36, 84, .5, s.pick('ground', 'ground', 'silk'), (lambda x, y, z: ncol(x, y, .3)[:, None] * np.array(s.pick((.92, .88, .82), (.8, .8, .76), 1))) if s.st != 'S' else (lambda x, y, z: lin3(('#3b1e3f', '#54294e', '#6b3048', '#8a4a5c'), .5 + .4 * vnoise(np.stack([x * .07, y * .07, 0 * x], 1), 1., 5, 3))))
        s.put('WatUmong_TunnelMound', 0, 9, z=0); s.put('WatUmong_Chedi', 0, 30.5, z=4.1)
        for i in range(5): s.put('ForestPathModule', .4 * math.sin(i), -3.8 - 6 * i, 0, z=-.02)
        s.put('ForestSignBoards', *s.pick((-10.5, -8.2, 32), (-10.5, -8.2, 32), (-8.8, -8.6, 32))); s.put('ForestMeditationHut', 17.5, -9.5, -52); s.put('WellSala', -20, 0, 30); s.put('Bench', 5.2, -11, -64); s.put('SpiritHouse', -5.0, -2.6, 20)
        for x, y, k in ((-14.5, -5, 1.), (11.5, -5.5, .95), (22, 2, 1.1), (-24, 9, 1.1), (15, 27, 1.), (-13, 29, 1.05), (28, -16, 1.), (-27, -14, .95), (3.5, 46, 1.2), (-9, 43, 1.1)): s.put(('TeakTree', 'YangNa_A', 'TeakTree', 'YangNa_B')[int(abs(x * 3)) % 4], x, y, x * 37, k)
        s.put('BodhiTree', 30, 20, 0, .95); s.canopy(-34, 16, 40, 66, 22, FOR + ['BambooClump']); s.canopy(-34, 16, -66, -40, 14, FOR + ['BambooClump']); s.canopy(18, 80, -60, 60, 46, FOR + ['BambooClump'], avoid=((-9, 9, 17, 42),)); g = s.g
        for i in range(150):
            x, y = g.uniform(-28, 28), g.uniform(-22, 1)
            if abs(x) < 2.6 or (abs(x) < 14 and y > -1.5): continue
            s.put(('LeafLitter', 'FernCluster', s.pick('LeafLitter', 'GrassTuft_B', 'GrassTuft_B') if y > -10 else 'GrassTuft_A', 'FernCluster', s.pick('LeafLitter', 'GrassTuft_A', 'GrassTuft_A'), s.pick('Mushrooms', 'LeafLitter', 'Mushrooms'), 'RootsCreeping', 'MossPatch')[int(g.integers(8))], x, y, g.uniform(0, 360), g.uniform(.9, 1.5))
        if s.st == 'S':                                                                         # the near ground: drifts of fallen petals, ferns that glow at the rim, small flowers
            q = np.random.default_rng(84)
            for i in range(64):
                d = 4.2 + 11 * q.random() ** 1.3; t = math.atan2(27, 11.3) + q.uniform(-.62, .72); x, y = -9.5 + d * math.cos(t), -21 + d * math.sin(t)
                if abs(x - .4 * math.sin(-(y + 3.8) / 6)) < 2.0 or math.hypot(x + 8.8, y + 8.6) < 1.6: continue
                s.put(('LeafLitter', 'FernCluster', 'WildFlowers', 'LeafLitter', 'GrassTuft_A', 'Mushrooms', 'WildFlowers', 'GrassTuft_B')[i % 8], x, y, q.uniform(0, 360), q.uniform(.7, 1.35))
        if s.st != 'S':                                                                         # undergrowth between the far trunks hides the horizon
            q = np.random.default_rng(83)
            for i in range(110):
                t, r = q.uniform(.15, 2.99) if i < 80 else q.uniform(-.5, .15), q.uniform(33, 56); x, y = r * math.cos(t), 4 + r * math.sin(t) * .9
                if abs(x) < 24 and y < 30: continue
                s.put(('BananaPlant', 'TreeFern', 'BambooClump', 'TreeFern', 'ArecaPalm', 'BananaPlant_B')[int(q.integers(6))], x, y, q.uniform(0, 360), q.uniform(.8, 1.2), lod=2)
        if s.st != 'S':                                                                         # dry leaves of teak and yang over the whole forest floor, swept off the path and the terrace, blown together at the foot of the wall and round the trunks
            q = np.random.default_rng(91); P = []; T = ((-14.5, -5), (11.5, -5.5), (22, 2), (28, -16), (-27, -14), (-8.8, -8.6), (-20, 0))
            while len(P) < 14000:
                u = q.random()
                if u < .74: x, y = q.uniform(-26, 26), -22 + 21 * q.random() ** .8
                elif u < .90: a, b = T[int(q.integers(len(T)))]; w_ = abs(q.normal(0, 2.2)) + .5; t = q.uniform(0, 6.283); x, y = a + w_ * math.cos(t), b + w_ * math.sin(t)
                else: x, y = q.uniform(-16, 16), -1.2 - abs(q.normal(0, .5))
                if (abs(x - .4 * math.sin(-(y + 3.8) / 6)) < 1.5 or (abs(x) < 13 and y > -3.2)) and q.random() < .93 or y > -.6: continue
                P.append((x, y))
            P = np.array(P); G = A.build('Ground_Forest', s.st, 0).v; G = G[np.abs(G[:, 2]) < .2]; h = np.zeros(len(P)); W_ = P % 16 - 8      # the real height of the uneven floor under each leaf (tiles are centred on 8, 24, ...)
            for i in range(0, len(P), 500): D = np.hypot(W_[i:i + 500, None, 0] - G[None, :, 0], W_[i:i + 500, None, 1] - G[None, :, 1]); j = np.argpartition(D, 3, 1)[:, :3]; w_ = 1 / (np.take_along_axis(D, j, 1) + .01); h[i:i + 500] = (G[j, 2] * w_).sum(1) / w_.sum(1)
            leaves(s, P, q, (.06, .25), h - .02)
        if s.st != 'S':
            for i, (x, y) in enumerate(((27, 14), (31, 9), (35, 17), (39, 8), (44, 15), (29, 24), (37, 28), (47, 3), (52, 12), (41, -3))): s.put(('BambooClump', 'TeakTree', 'BananaPlant')[i % 3], x, y, i * 71, 1. + .1 * (i % 3), lod=2)
        for x, y, n in ((-5.2, -15.5, 'FernCluster'), (-6.4, -13.2, 'FernCluster'), (-7.6, -16.4, 'FernCluster'), (-3.4, -14.8, 'RootsCreeping'), (4.4, -12.5, 'FernCluster')): s.put(n, x, y, x * 70, s.pick(.85, 1.2, 1.2))
        if s.st == 'H': s.put('PaperTalisman', -1.9, -1.6, 0, 1.2); s.put('GhostlySwing', 13, -14, -40)
        s.backdrop('forest', (58, 72, 90), step=8.5); s.lamp(0, 3.2, 1.7, s.pick(90, 210, 170), bulb=False); [s.put('CandleRack', x, -2.0, 0, .8) for x in (-2.4, 2.4)] if s.st != 'H' else s.vigil(2.4, -2.2, 0, 60, .0, sc=.9)
        if s.st == 'S': s.lanterns(16, ((-26, 6, 9), (30, 40, 24))); s.lamp(-15, 17, 10, 2600, col=(.25, .85, .80)); s.lamp(15, 15, 9, 1700, col=(.25, .85, .80))      # cool rim round the dark mound
    def jamhill(s):
        """N and H: a long hillside above the valley, as at Mon Jam: field plots of every size and angle, a few real terraces at the foot, red paths between, tents and huts on their own small levels, and one range behind the other over a sea of mist"""
        g = s.g; vn = lambda x, y, f, sd, o=3: vnoise(np.stack([np.asarray(x, float) * f, np.asarray(y, float) * f, 0 * np.asarray(x, float) + sd], -1).reshape(-1, 3), 1., 40 + sd, o).reshape(np.shape(x))
        A0 = np.array([(96, 4), (74, 16), (54, 31), (33, 46), (14, 63), (-3, 84), (-18, 112)], float); c0 = np.array([13., 16.5, 17.5, 15.5, 11., 5.0, 1.0]); tt = np.linspace(0, 6, 241); AX = np.stack([np.interp(tt, range(7), A0[:, i]) for i in (0, 1)], 1); CH = np.interp(tt, range(7), c0); ker = np.hanning(43)[1:-1]; ker /= ker.sum(); sm = lambda q: np.convolve(np.pad(q, 20, 'edge'), ker, 'valid'); AX = np.stack([sm(AX[:, 0]), sm(AX[:, 1])], 1); CH = sm(CH); TG = np.gradient(AX, axis=0); TG /= np.linalg.norm(TG, axis=1)[:, None]; NF = np.stack([-TG[:, 1], TG[:, 0]], 1); NF *= np.sign((NF @ np.array([-.45, -1.]))[:, None])
        Wd = 49.; L = np.concatenate([[.25], .25 + np.cumsum(np.random.default_rng(77).choice([.42, .55, .7, .95, 1.3], 40, p=(.2, .25, .25, .2, .1)))]); sst = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
        def z0(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float); sh = x.shape; P = np.stack([x.ravel(), y.ravel()], 1); i = np.empty(len(P), int); d = np.empty(len(P))
            for a in range(0, len(P), 40000): D = np.hypot(P[a:a + 40000, None, 0] - AX[None, ::2, 0], P[a:a + 40000, None, 1] - AX[None, ::2, 1]); i[a:a + 40000] = D.argmin(1) * 2; d[a:a + 40000] = D.min(1)
            side = ((P - AX[i]) * NF[i]).sum(1); t = np.clip(d / Wd, 0, 1); z = CH[i] * (.42 * (1 - t) + .58 * (.5 + .5 * np.cos(np.pi * t))); und = np.minimum(z / 3., 1); z = z + und * (1.25 * vn(P[:, 0], P[:, 1], .050, 1, 2) + .40 * vn(P[:, 0], P[:, 1], .14, 2, 2)); back = np.where(side < 0, np.clip(d - 14, 0, 200), 0); z = z - .30 * back - .004 * back ** 2
            xl = -17.5 - .16 * np.maximum(P[:, 1], 0); dl = np.clip(xl - P[:, 0], 0, 160); z = z - .46 * dl - .010 * dl ** 2 * (dl < 60) - np.where(dl >= 60, .010 * (120 * dl - 3600), 0); return z.reshape(sh)
        # plots: (x, y, crop, rows turned against the fall line; None = rows along the contour on terraces)
        PL = [(-2, 15, 'CabbageRow', None), (10, 5, 'StrawberryRow', None), (24, 1, 'LettuceRow', None), (38, 4, 'CabbageRow', 24), (6, 27, 'StrawberryRow', None), (17, 17, 'CabbageRow', None), (31, 14, 'soil', 12), (45, 15, 'LettuceRow', 30), (-6, 36, 'soil', 0), (4, 42, 'CabbageRow', 18), (16, 32, 'LettuceRow', 14), (27, 27, 'grass', 0), (40, 25, 'CabbageRow', 8), (52, 26, 'soil', 0), (-6, 54, 'LettuceRow', 10), (6, 57, 'grass', 0), (19, 45, 'StrawberryRow', 20), (32, 38, 'CabbageRow', 28), (46, 36, 'grass', 0), (60, 16, 'CabbageRow', 15), (-12, 72, 'grass', 0)]; PP = np.array([p[:2] for p in PL], float); TR = np.array([p[3] is None for p in PL], float)
        def plot(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float); wx, wy = x + 2.2 * vn(x, y, .09, 5, 2), y + 2.2 * vn(x, y, .09, 6, 2); D = np.hypot(wx[..., None] - PP[:, 0], (wy[..., None] - PP[:, 1]) * 1.15); o = np.sort(D, -1); return D.argmin(-1), (o[..., 1] - o[..., 0]) / 2, D
        def f(x, y):
            z = z0(x, y); i, b, D = plot(x, y); w = np.exp(-D / 1.6); w /= w.sum(-1, keepdims=True); T = (w @ TR) * sst(.2, .7, z); k = np.clip(np.searchsorted(L, z, 'right') - 1, 0, len(L) - 2); dl = L[k + 1] - L[k]; u = np.clip((z - L[k]) / dl, 0, 1); st_ = L[k] + dl * (.12 * u + .88 * sst(.60, .98, u)); z = z + T * np.where(z > L[0], st_ - z, 0) - .10 * (1 - sst(.25, .8, b)) * sst(.4, 1., z)
            for a, c, r, h in PADS: q = 1 - sst(r, r + 1.7, np.hypot(np.asarray(x) - a, np.asarray(y) - c)); z = z * (1 - q) + h * q
            return z + .035 * vn(x, y, 1.1, 8, 2)
        PADS = []; HU = [('MonJam_BambooHut_A', 9.0, 12.5, 24, 1., 3.0), ('MonJam_Tent', 24.5, 15.5, 6, 1., 4.0), ('MonJam_BambooHut_B', 5.5, 34.5, 30, 1., 3.0), ('MonJam_Tent', 29., 32.5, 14, (-1, 1, 1), 4.0), ('MonJam_FarmShed', 44, 19.5, -18, 1., 3.2), ('MonJam_BambooHut_A', 24., 45.5, 16, .95, 3.0), ('MonJam_Tent', -5.2, 25.5, 42, 1., 4.0), ('MonJam_Tent', 13.5, 53.5, 26, 1., 4.0), ('MonJam_BambooHut_B', 40, 37, 8, .95, 3.0)]; PADS[:] = [(x, y, r, float(z0(np.array([x]), np.array([y]))[0]) - .1) for _, x, y, _, _, r in HU]
        # all fields once on a fine grid, then only looked up
        X0, Y0, DG = -92., -42., .30; GX, GY = np.meshgrid(np.arange(X0, 104, DG), np.arange(Y0, 122, DG), indexing='ij'); G0 = z0(GX, GY); GP, GB, _ = plot(GX, GY); GZ = f(GX, GY)
        def look(A, near=False):
            def q(x, y):
                i, j = np.clip((np.asarray(x, float) - X0) / DG, 0, A.shape[0] - 1.001), np.clip((np.asarray(y, float) - Y0) / DG, 0, A.shape[1] - 1.001)
                if near: return A[np.rint(i).astype(int), np.rint(j).astype(int)]
                a, b = i.astype(int), j.astype(int); i, j = i - a, j - b; return (A[a, b] * (1 - i) + A[a + 1, b] * i) * (1 - j) + (A[a, b + 1] * (1 - i) + A[a + 1, b + 1] * i) * j
            return q
        GS = np.hypot(*np.gradient(GZ, DG)); GD = np.empty(GX.size); gp = np.stack([GX.ravel(), GY.ravel()], 1)
        for a in range(0, len(gp), 40000): GD[a:a + 40000] = np.hypot(gp[a:a + 40000, None, 0] - AX[None, ::2, 0], gp[a:a + 40000, None, 1] - AX[None, ::2, 1]).min(1)
        gd = look(GD.reshape(GX.shape)); z0, f, slope, pi_, pb_ = look(G0), look(GZ), look(GS), look(GP, True), look(GB); plot = lambda x, y: (pi_(x, y), pb_(x, y), None)
        F = lambda x, y: float(f(np.array([float(x)]), np.array([float(y)]))[0]); s.z = F; s.floor(z=-150, size=2400)
        def grass(x, y, z):
            i, b, _ = plot(x, y); zz = z0(x, y); kind = np.array([1. if p[2] == 'grass' else 0. for p in PL])[i]; hut = np.min([np.hypot(x - a, y - c) - r for a, c, r, _ in PADS], 0); wv = 1.1 * vn(x, y, .22, 12, 3); track = np.zeros(np.shape(x), bool); bank = slope(x, y) > .75; near = (zz < .55) & (vn(x, y, .16, 9, 3) > -.24 - .5 * (np.abs(zz - .15) > .2)); return (bank | (kind > .5) | (near & ~track) | (x < -15.5 - .16 * np.maximum(y, 0)) | ((hut > -.4) & (hut < 1.6))) & ~((b < .42) & (zz > .55) & ~bank)
        def tone(x, y, z): i, b, _ = plot(x, y); q = np.array([(1.05, .92, .84), (1.18, 1.0, .88), (.92, .84, .80), (1.25, 1.10, .98)])[i % 4]; return ncol(x, y, .2)[:, None] * q * (1 + .22 * (b < .5) * (z > .5))[:, None] * np.array(s.pick(1., .78, 1))
        s.land(f, -90, 100, -40, 118, s.pick(.36, .36, 1), 'soil', tone, second=('grass', grass, lambda x, y: np.where(z0(x, y) > .6, .22, 1.0)), hill=True)
        if s.st != 'S':
            from .geo import grid, Part
            from .a_ground import face_up
            from . import out as O
            d_ = .16; X, Y = np.meshgrid(np.arange(-34, 62, d_), np.arange(-15, 40, d_), indexing='ij'); mx = X - 2.8 + .11 * (Y + 2) - .35 * np.sin(Y * .5); m1 = gd(X, Y) - (Wd + 2.55) - .30 * vn(X, Y, .12, 21, 2); m1 = np.where(Y < 39.5, m1, 9.); m2 = np.where(Y < 2.2, mx, 9.); c_ = np.where(np.abs(m1) < np.abs(m2), m1, m2); a_ = np.abs(c_); rim = 1.42 + .42 * vn(X, Y, .45, 22, 3) + .16 * vn(X, Y, 1.9, 23, 2)
            rut = np.exp(-((a_ - .72) / .20) ** 2) * (.65 + .5 * vn(X, Y, .5, 24, 2)); Z = f(X, Y) + .030 - .065 * rut + .012 * vn(X, Y, 3.1, 25, 2) - .16 * sst(rim + .25, rim + .75, a_); q = face_up(grid(np.stack([X, Y, Z], -1), 'laterite', uv=np.stack([X, Y], -1))); F_ = np.where(q.f < 0, q.f[:, [2]], q.f); keep = (a_ < rim + .75).ravel()[F_].all(1); q = q.cp(f=q.f[keep], uv=q.uv[keep], m=q.m[keep]); u_, inv = np.unique(q.f, return_inverse=True); q = Part(q.v[u_], inv.reshape(q.f.shape), q.uv, q.m, None)
            r_ = rut.ravel()[u_]; wet = np.clip(r_ * .8 + .35 * vn(X, Y, .8, 26, 2).ravel()[u_] - .15, 0, 1); q.c = np.array(s.pick((.92, .84, .78), (.80, .84, .82), 1)) * ncol(q.v[:, 0], q.v[:, 1], .5)[:, None] * (1 - .42 * wet[:, None]); s.tris += q.tris(); o = O.obj(q, 'track', s.st); g_ = np.clip(sst(-.55, .10, (a_ - rim)) + (.40 * np.exp(-(a_ / .26) ** 2) + .10) * (1 - rut), 0, 1).ravel()[u_]; s.mixed(o, 'laterite', 'grass', g_)
        clear = lambda x, y, m=.6: all(math.hypot(x - a, y - c) > r + m for a, c, r, _ in PADS); DN = lambda x, y: (lambda gx, gy: math.degrees(math.atan2(-gy, -gx)))(float(z0(np.array([x + .8]), np.array([y]))[0] - z0(np.array([x - .8]), np.array([y]))[0]), float(z0(np.array([x]), np.array([y + .8]))[0] - z0(np.array([x]), np.array([y - .8]))[0])); vis = lambda x, y: (lambda d: d @ s.aim > np.linalg.norm(d) * math.cos(s.half))(np.array([x - s.cam[0], y - s.cam[1]])); rows = 0; BED = []
        def row(n_, x, y, a, k=1.):
            c_, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); h1, h2 = F(x + c_ * .95 * k, y + s_ * .95 * k), F(x - c_ * .95 * k, y - s_ * .95 * k)
            if abs(h1 - h2) > .72 * k: return                                    # too steep for a bed
            s.put(n_, x, y, a, (k, g.uniform(.92, 1.05), g.uniform(.85, 1.12)), (h1 + h2) / 2 - .06, lod=1 if math.hypot(x - s.cam[0], y - s.cam[1]) < 50 else 2, tilt=(0, -math.degrees(math.atan2(h1 - h2, 1.9 * k)))); BED.append((x, y, c_, s_, (h1 + h2) / 2 - .06, (h1 - h2) / 1.9 / k, n_))
        # terraces: beds along the contour, one or two on each level, cut where a path or another plot comes
        t = np.linspace(0, Wd * 1.25, 500)
        for k in range(len(L) - 1):
            wk = (L[k + 1] - L[k]) / .30
            for o in [.13 + m_ * .98 / wk for m_ in range(max(1, int(wk * .66 / .98 + .4)))]:
                val = L[k] + (L[k + 1] - L[k]) * o; Q = []
                for j in range(0, len(AX), 1): p = AX[j] + NF[j] * t[:, None]; z = z0(p[:, 0], p[:, 1]); q = np.flatnonzero(z < val); Q.append(p[q[0]] if len(q) and q[0] > 0 else (np.nan, np.nan))
                Q = np.array(Q); Q = Q[~np.isnan(Q[:, 0])]
                if len(Q) < 8: continue
                Q = np.stack([np.convolve(np.pad(Q[:, i], 3, 'edge'), np.ones(7) / 7, 'valid') for i in (0, 1)], 1); D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
                for d in np.arange(1.2, D[-1] - 1.2, 2.10):
                    a, b = [np.array([np.interp(d + e, D, Q[:, i]) for i in (0, 1)]) for e in (-.95, .95)]; x, y = (a + b) / 2; i, bd, _ = plot(np.array([x]), np.array([y])); i = int(i[0])
                    if PL[i][3] is not None or bd[0] < .9 or not clear(x, y) or not vis(x, y) or np.linalg.norm(b - a) < 1.5 or g.random() < .035: continue
                    s.put(PL[i][2], x, y, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), (1.05 if PL[i][2] == 'StrawberryRow' else 1., 1., g.uniform(.85, 1.12)), F(x, y) - .11, lod=1 if math.hypot(x - s.cam[0], y - s.cam[1]) < 50 else 2); rows += 1; w_ = (b - a) / np.linalg.norm(b - a); BED.append((x, y, w_[0], w_[1], F(x, y) - .11, 0., PL[i][2]))
        for i, (px, py, crop, turn) in enumerate(PL):
            if turn is None or crop == 'grass': continue
            a = DN(px, py) + turn; c_, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
            for v in np.arange(-16, 16, 1.02):
                for u in np.arange(-18, 18, 2.10):
                    x, y = px + u * c_ - v * s_, py + u * s_ + v * c_; j, bd, _ = plot(np.array([x]), np.array([y]))
                    if j[0] != i or bd[0] < 1.0 or not clear(x, y) or not vis(x, y) or F(x, y) < .4: continue
                    if crop == 'soil':
                        if g.random() < .05: s.put('GrassTuft_A', x, y, g.uniform(0, 360), g.uniform(.3, .5), F(x, y) - .02)
                        continue
                    row(crop, x, y, a); rows += 1
        print('  beds', rows)
        def ridge(Q):
            """N and H: the beds of one row become one long rounded ridge of earth that follows the slope, closes the gaps between them and runs out into the hill on both sides"""
            from .geo import grid, normals
            from . import out as O
            A_ = np.array([q[:6] for q in Q], float); p = [A_[0, :2] - 1.75 * A_[0, 2:4]] + [q[:2] + e * q[2:4] for q in A_ for e in (-1.02, -.5, 0., .5, 1.02)] + [A_[-1, :2] + 1.75 * A_[-1, 2:4]]; h = [-9.] + [q[4] + e * q[5] for q in Q for e in (-1.02, -.5, 0., .5, 1.02)] + [-9.]; p = np.array(p, float); h = np.array(h); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            h[0], h[-1] = h[1] - .5, h[-2] - .5; u = np.linspace(0, d[-1], max(4, int(d[-1] / .26))); X, Y, Z = [np.interp(u, d, v) for v in (p[:, 0], p[:, 1], h)]; T = np.stack([np.gradient(X), np.gradient(Y)], 1); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; end = np.clip(np.minimum(u, d[-1] - u) / .75, 0, 1); end = end * end * (3 - 2 * end)
            cw, ch, sq = dict(CabbageRow=(.41, .13, 0), LettuceRow=(.363, .11, 0), StrawberryRow=(.33, .135, 1))[Q[0][6]]; e = np.array([-1.30, -1.08, -.88, -.70, -.55, -.43, -.36, -.27, -.14, 0, .14, .27, .36, .43, .55, .70, .88, 1.08, 1.30]); v = np.clip(np.abs(e) / cw, 0, 1); pf = np.cos(np.pi / 2 * v ** 1.5) ** 1.15 if not sq else np.clip(1 - v ** 2.6, 0, 1) ** .8
            x, y = X[:, None] - T[:, 1:] * e, Y[:, None] + T[:, :1] * e; G = f(x.ravel(), y.ravel()).reshape(x.shape); t = np.clip((np.abs(e) - .43) / .87, 0, 1); t = t * t * (3 - 2 * t); n1, n2 = vn(x.ravel(), y.ravel(), 1.3, 31, 2).reshape(x.shape), vn(x.ravel(), y.ravel(), 5.2, 32, 2).reshape(x.shape); fl = np.sin(np.pi * np.clip(t * 1.05, 0, 1))
            z = Z[:, None] - .058 + (ch + .035) * .82 * pf; z = z * (1 - t) + (G - .05) * t + fl * (.045 * n1 + .022 * n2) + .006 * n2; z = z * end[:, None] + (G - .10) * (1 - end[:, None]); P = np.stack([x, y, z], -1); q = grid(P, 'soil', np.stack([u[:, None] + 0 * e, e + 0 * u[:, None]], -1)); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); q.c = tone(x.ravel(), y.ravel(), z.ravel()) * (1 + .20 * n1.ravel() + .12 * n2.ravel())[:, None] * 1.03; O.obj(q, 'ridge', s.st); s.tris += len(q.f) * 2
        if s.st != 'S':
            Q = []
            for q in BED + [None]:
                if Q and (q is None or q[6] != Q[-1][6] or not 1.6 < math.hypot(q[0] - Q[-1][0], q[1] - Q[-1][1]) < 2.5 or (q[0] - Q[-1][0]) * Q[-1][2] + (q[1] - Q[-1][1]) * Q[-1][3] < 1.4):
                    ridge(Q); Q = []
                if q is not None: Q.append(q)
        for q in HU: s.put(q[0], q[1], q[2], q[3], q[4], F(q[1], q[2]))
        # banks, path edges and meadow: tufts where the slope is steep or no crop stands
        xy = np.stack([g.uniform(-30, 62, 26000), g.uniform(-13, 70, 26000)], 1); sl = slope(xy[:, 0], xy[:, 1]); i, bd, _ = plot(xy[:, 0], xy[:, 1]); zz = z0(xy[:, 0], xy[:, 1]); kind = np.array([p[2] == 'grass' for p in PL])[i]; dc = np.hypot(xy[:, 0] - s.cam[0], xy[:, 1] - s.cam[1]); want = np.where(zz > .5, np.where(sl > .7, .62, np.where(kind, .55, np.where((bd > .4) & (bd < .85), .16, .012))), np.where((gd(xy[:, 0], xy[:, 1]) > Wd + .6) & (gd(xy[:, 0], xy[:, 1]) < Wd + 4.4) | (np.abs(xy[:, 0] - 2.8 + .11 * (xy[:, 1] + 2)) < 1.5) & (xy[:, 1] < 1.5), .03, .62) * (xy[:, 1] > -12)) * np.clip(1.25 - dc / 75, .25, 1)
        sh_ = np.mean([np.asarray(grass(xy[:, 0] + i_, xy[:, 1] + j_, 0), float) for i_ in (-.45, 0, .45) for j_ in (-.45, 0, .45)], 0); want = np.maximum(want, .95 * np.clip(4 * sh_ * (1 - sh_), 0, 1) * (gd(xy[:, 0], xy[:, 1]) < Wd + .8))
        for x, y in xy[g.random(len(xy)) < want]:
            if vis(x, y) and clear(x, y, -.2): s.put(('GrassTuft_A', 'GrassTuft_A', 'GrassTuft_A', 'GrassTuft_B', 'WildFlowers')[int(g.choice(5, p=(.44, .26, .16, .09, .05)))], x, y, g.uniform(0, 360), g.uniform(.30, .80), F(x, y) - .05)
        for x, y in zip(g.uniform(-20, 20, 5600), -13 + 17 * g.random(5600) ** 1.2):
            if vis(x, y) and not (gd(x, y) > Wd + .4 and gd(x, y) < Wd + 4.4) and not (abs(x - 2.8 + .11 * (y + 2)) < 1.5 and y < 1.5): s.put(('GrassTuft_A', 'GrassTuft_A', 'GrassTuft_B', 'WildFlowers')[int(g.choice(4, p=(.6, .30, .06, .04)))], x, y, g.uniform(0, 360), .16 + .42 * g.random() ** 2.2, F(x, y) - .02)
        for x, y, k in ((-6.4, -10.8, .9), (-4.0, -10.0, 1.), (-7.9, -9.4, 1.), (1.0, -9.6, 1.), (3.2, -10.4, .9), (-9.6, -10.6, .9), (6.8, -9.6, 1.), (13.5, 11.4, .9), (12.2, 13.8, .8), (20.0, 12.6, .9), (28.8, 13.2, .8), (-1.4, 23.2, .9), (9.4, 33.0, .9)): s.put('VerbenaPatch', x, y, x * 70, k, F(x, y))
        # the fence follows the foot of the hill; its posts differ, a gate stands open on the path
        Q = []
        for j in range(len(AX)): p = AX[j] + NF[j] * t[:, None]; z = z0(p[:, 0], p[:, 1]); q = np.flatnonzero(z < .13); Q.append(p[q[0]] if len(q) else (np.nan, np.nan))
        Q = np.array(Q); Q = Q[~np.isnan(Q[:, 0])]; Q = np.stack([np.convolve(np.pad(Q[:, i], 9, 'edge'), np.ones(19) / 19, 'valid') for i in (0, 1)], 1); D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        for d in np.arange(.8, D[-1] - .8, 1.60):
            a, b = [np.array([np.interp(d + e, D, Q[:, i]) for i in (0, 1)]) for e in (-.8, .8)]; x, y = (a + b) / 2
            if vis(x, y) and not (-2.2 < x - 3.2 < 1.4) and x > -14: s.put('FenceBamboo', x, y, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + g.normal(0, 1.2), (.8, .8, .8 * g.uniform(.84, 1.10)), F(x, y) - .04, tilt=(g.normal(0, 2.0), 0))
        s.put('MonJam_SignFrame', -8.2, -4.0, 20, .85, 0.); s.put('MonJam_WoodCart', 4.4, -7.6, 40, 1., 0.); s.put('MonJam_ViewSwing', -15.5, 4.5, 30, 1., F(-15.5, 4.5))
        s.put('CherryBlossom', -13.6, -4.6, 0, 1.); s.put('CherryBlossom', 12.9, -4.6, 120, .95); s.put('CherryBlossom', 15.5, 24.5, 60, .85, F(15.5, 24.5) - .1); s.put('CherryBlossom', -1.5, 42, 200, .85, F(-1.5, 42) - .1); s.put('CherryBlossom', 36, 27, 300, .8, F(36, 27) - .1)
        for x, y, k, a in ((30, 50, 1., 0), (34.5, 47.5, .92, 70), (26.5, 54, .85, 200), (47, 40, 1.05, 130), (52, 37, .9, 300), (12, 68, .95, 40), (8, 72, .8, 100), (63, 28, 1., 10), (-15.5, 30, .9, 20), (-18.5, 42, 1., 90), (-17, 50, .85, 160), (-21, 36, .95, 250)): s.put('KhasiPine', x, y, a, k, F(x, y) - .15, lod=0 if s.st == 'N' and math.hypot(x - s.cam[0], y - s.cam[1]) < 62 else None)
        s.canopy(26, 91, -70, -26, 26, ['KhasiPine'])
        if s.st == 'H': s.lamp(24.5, 13.2, F(24.5, 15.5) + 1.3, 160)
        for i, (r, b, h, k, c) in enumerate(((820, -230, 235, .22, 4.6), (1400, -330, 420, .36, 5.0), (2200, -420, 640, .52, 5.2), (3400, -520, 950, .80, 6.0), (4900, -620, 1330, 1.1, 8.0))): s.mount(r, h, 61 + i, dep=r * .42, base=b, k=k, crown=c, lean=(.10, -.16, .12, -.08, .05)[i], bald=.55 if i in (1, 2) else 0., rows=360, rel=.26, var=.34)
    @scene('monjam', (-5.5, -17.5, 5.6), (6.0, 24, 3.6), 25, dict(N=.30, H=.62, S=1.0), mist=dict(N=(-60, 60, 5., .75), H=(-60, 60, 5., .72, (.022, .029, .032))), sun=dict(N=[-70, 22], S=[-128, 12]))
    def monjam(s):
        """terraces of cabbages climb a round hill, tents and bamboo huts between them, one range of hills behind the other"""
        if s.st != 'S': return jamhill(s)
        cx, cy, R, w, h, n = 27., 42., 46., 2.7, .86, 14; wob = lambda t: 1 + .10 * np.sin(3 * t + .8) + .045 * np.sin(5 * t + 2.)
        def rho(x, y): x, y = np.asarray(x, float) - cx, np.asarray(y, float) - cy; t = np.arctan2(y, x); return np.hypot(x, y) / wob(t), t
        def f(x, y):
            r, t = rho(x, y); q = np.clip((R - r) / w, 0, n); z = h * (np.floor(q) + sstep(.80, 1., q % 1.) * (q < n)); d = np.clip(r - R - 7, 0, 90); v = sstep(-.1, .6, -.90 * np.cos(t) + .42 * np.sin(t)); return z - v * (.40 * d + .013 * d * d) - (1 - v) * .02 * d - .12 * sstep(-3.5, -8, np.asarray(y, float)) + .04 * per(np.asarray(x, float), np.asarray(y, float), 60, 60, 5, (3, 7, 11))
        s.z = lambda x, y: float(f(np.float64(x), np.float64(y))); s.floor(z=-140, size=2200); s.land(f, -84, 76, -40, 100, s.pick(.32, .32, .25), s.pick('soil', 'soil', 'silk'), (lambda x, y, z: ncol(x, y, .2)[:, None] * np.array(s.pick((1.05, .92, .84), (.8, .78, .72), 1)) * (1 + sstep(.4, 2.2, rho(x, y)[0] - R)[:, None] * np.array((.62, .66, .66)))) if s.st != 'S' else (lambda x, y, z: lin3(('#a4d69c', '#4d9a68', '#1f5c50', '#17494c', '#4f9c84', '#e6ecbc'), np.where(rho(x, y)[0] < R, (lambda q: np.where(q < .80, q * .5, .55 + (q - .80) * 2.2))(((R - rho(x, y)[0]) / w) % 1.), .22 + .1 * np.sin(x * .3 + y * .2)))), second=None if s.st == 'S' else ('grass', lambda x, y, z: ((rho(x, y)[0] < R) & (((R - rho(x, y)[0]) / w) % 1. > .78) & (rho(x, y)[0] > R - w * n)) | (rho(x, y)[0] > R + 4.4 + 1.2 * np.sin(x * .7) + .8 * np.sin(y * .9)), lambda x, y: np.where(rho(x, y)[0] > R + .6, 1.1, .25)))
        at = lambda k, deg, o=.45: (lambda t: (cx + (R - w * (k + o)) * wob(t) * math.cos(t), cy + (R - w * (k + o)) * wob(t) * math.sin(t)))(math.radians(deg)); lz = lambda k: h * k; B = []
        def stand(name, k, deg, rz, o=.45, sc=1., r=4.2): x, y = at(k, deg, o); s.put(name, x, y, rz, sc, lz(k)); B.append((x, y, r))
        stand('MonJam_BambooHut_A', 3, -127, 20, r=3.8); stand('MonJam_Tent', 5, -110, 4, r=4.6); stand('MonJam_BambooHut_B', 8, -138, 24, r=3.8); stand('MonJam_Tent', 9, -112, 12, sc=(-1, 1, 1), r=4.6); stand('MonJam_FarmShed', 7, -88, -20, r=4.4); stand('MonJam_BambooHut_A', 13, -120, 10, .9); stand('MonJam_Tent', 2, -148, 40, r=4.6); g = s.g; crop = ('CabbageRow', 'LettuceRow', 'CabbageRow', 'StrawberryRow', 'LettuceRow')
        for k in range(n):
            for o in (.10, .44):
                r = R - w * (k + o); m = int(r * 3.75 / 2.12)
                for i in range(m):
                    t = math.radians(-117) + (i - m / 2) * 2.12 / r; x, y = cx + r * wob(t) * math.cos(t), cy + r * wob(t) * math.sin(t); e = .01; u = (cx + r * wob(t + e) * math.cos(t + e) - x, cy + r * wob(t + e) * math.sin(t + e) - y)
                    if any(math.hypot(x - a, y - b) < q for a, b, q in B) or abs(math.degrees(t) + 121 - 1.5 * math.sin(k)) * r / 57.3 < 1.2: continue
                    s.put(crop[(k * 3) % 5], x, y, math.degrees(math.atan2(u[1], u[0])), 1., lz(k))
        for i in range(s.pick(1500, 1500, 330)):                                # tufts and flowers on the banks, thicker on the near ones
            k, t = int(g.random() ** 1.35 * n), math.radians(g.uniform(-172, -66)); r = R - w * (k + g.uniform(-.20, .02)); x, y = cx + r * wob(t) * math.cos(t), cy + r * wob(t) * math.sin(t)
            if any(math.hypot(x - a, y - b) < q - 1 for a, b, q in B) or abs(math.degrees(t) + 121 - 1.5 * math.sin(k)) * r / 57.3 < 1.2: continue
            s.put(('GrassTuft_B', 'WildFlowers' if i % 3 == 0 else 'GrassTuft_A', 'GrassTuft_A', 'GrassTuft_A', 'VerbenaPatch' if k in (4, 7, 10) and i % 2 else 'GrassTuft_B')[int(g.integers(5))], x, y, g.uniform(0, 360), g.uniform(.5, 1.15), max(lz(k) - .30, s.z(x, y) - .02))
        for k in range(n - 1):
            r = R - w * (k + 1) + .06; dt = .40 / r
            for t in np.arange(math.radians(-172), math.radians(-66), dt) if s.st != 'S' else ():
                q = r + g.normal(0, .07); x, y = cx + q * wob(t) * math.cos(t), cy + q * wob(t) * math.sin(t)
                if g.random() < .12 or any(math.hypot(x - a, y - b) < u - 1 for a, b, u in B) or abs(math.degrees(t) + 121 - 1.5 * math.sin(k)) * r / 57.3 < 1.2: continue
                s.put('GrassTuft_A' if g.random() < .8 else 'GrassTuft_B', x, y, g.uniform(0, 360), g.uniform(.42, .85), lz(k + 1) - .07)
        t, e, Q = math.radians(-152), 1e-3, lambda t: np.array((cx + (R + 1.1) * wob(t) * math.cos(t), cy + (R + 1.1) * wob(t) * math.sin(t)))
        while t < math.radians(-88):                                            # one fence without holes, a gate in the middle
            u = (Q(t + e) - Q(t)) / e; dt = 1.60 / np.linalg.norm(u); c = Q(t + dt / 2); d = Q(t + dt) - Q(t); t += dt
            if abs(math.degrees(t) + 121) > 1.9: s.put('FenceBamboo', c[0], c[1], math.degrees(math.atan2(d[1], d[0])), .8, s.z(c[0], c[1]) - .03)
        s.put('MonJam_SignFrame', *s.pick((-8.2, -4.0, 20, .85, 0.), (-8.2, -4.0, 20, .85, 0.), (-10.6, 13., 22, 1.25, s.z(-10.6, 13.) + .06))); s.put('MonJam_WoodCart', 4.4, -7.6, 40, 1., 0.); s.put('MonJam_ViewSwing', -15.5, 4.5, 30, 1., 0.); s.put('MonJam_Tent', 16.5, -8.5, -40, 1., 0.)
        if s.st == 'S': s.tiles('Ground_Grass', -48, 48, -36, -4, z=-.03)
        if s.st == 'S':                                                                         # the meadow runs on to the fence in drifts of grass and flowers; a trodden path to the round gate stays open
            q = np.random.default_rng(61); way = lambda x, y: abs(x - (-3.2 - 7.4 * sstep(-13, 11, y) + 1.1 * math.sin(y * .45)))
            for i in range(2600):
                x, y = q.uniform(-26, 24), q.uniform(-13, 13); r_, _ = rho(x, y); e = vnoise(np.array([[x * .22, y * .22, 0.]]), 1., 9, 3)[0]
                if r_ < R + 2.2 or way(x, y) < 1.15 or e + .10 * q.normal() < -.02: continue
                s.put(('GrassTuft_A', 'GrassTuft_B', 'GrassTuft_A', 'WildFlowers', 'GrassTuft_A', 'VerbenaPatch')[int(q.integers(6))] if e > .16 else ('GrassTuft_A', 'GrassTuft_B')[i % 2], x, y, q.uniform(0, 360), q.uniform(.55, 1.05), s.z(x, y) - .03, lod=1 if y < -6 else 2)
        for x, y, k in ((-6.4, -10.8, .9), (-4.0, -10.0, 1.), (-7.9, -9.4, 1.), (1.0, -9.6, 1.), (3.2, -10.4, .9), (-9.6, -10.6, .9), (6.8, -9.6, 1.), (-2.2, -8.8, .8)): s.put('VerbenaPatch', x, y, x * 70, k, 0.)
        if s.st != 'S':                                                         # the meadow in front is mown by hand: short uneven tufts, some clover flowers
            for x, y in zip(g.uniform(-26, 16, 1700), g.uniform(-14.5, 9, 1700)):
                q = float(rho(x, y)[0]) - R
                if q > 5.6 + 1.2 * math.sin(x * .9): s.put(('GrassTuft_A', 'GrassTuft_A', 'GrassTuft_A', 'GrassTuft_B', 'WildFlowers')[int(g.choice(5, p=(.4, .3, .2, .06, .04)))], x, y, g.uniform(0, 360), g.uniform(.28, .62))
        for i in range(46): s.put(('WildFlowers', 'GrassTuft_B', 'GrassTuft_A', 'WildFlowers')[int(g.integers(4))], g.uniform(-15, 14), g.uniform(-9.5, -5.0), g.uniform(0, 360), g.uniform(.8, 1.2), 0.)
        s.put('CherryBlossom', -13.6, -4.6, 0, 1.); s.put('CherryBlossom', 12.6, -4.4, 120, .95); s.put('CherryBlossom', *at(4, -96), 60, .8, lz(4)); s.put('CherryBlossom', *at(6, -130), 200, .8, lz(6)); s.put('KhasiPine', *at(13, -100), 0, 1., lz(13)); s.put('KhasiPine', *at(12, -146), 70, .9, lz(12)); s.put('KhasiPine', *at(11, -84), 130, 1.1, lz(11)); s.canopy(44, 70, 6, 52, 9, ['KhasiPine'], avoid=((18, 36, 34, 46),))      # on the ground of the back slope
        s.canopy(14, 90, -80, -22, 46, ['KhasiPine', 'KhasiPine', 'TeakTree'])
        if s.st == 'H': x, y = at(5, -110); s.lamp(x, y - 1.5, lz(5) + 1.3, 160)
        if s.st == 'S': s.lanterns(34, ((-46, 14, 4), (44, 80, 34))); [s.lamp(at(k, d)[0], at(k, d)[1] - 1.5, lz(k) + 1.4, 120) for k, d in ((5, -110), (9, -112), (3, -127))]
        for i, (y, q, b) in enumerate(((250, 118, -140), (400, 175, -140), (620, 238, -130), (940, 360, -110))): s.ridge(y, q, 20 + i, -900 - i * 200, 900 + i * 200, b, col=None, dep=170 + i * 60, k=1.5 - .25 * i, fields=(.9, .6, .3, 0)[i], pine=.35)
    def traffic(s, L, side=0, blue=False):
        for n, x, y, r in L: s.put(n, x, y, r + 180, paint=s.pick((.05, .17, .55), (.055, .115, .24), None) if blue and n == 'Songthaew' else None, z=s.pick(.045, .045, .028))                  # Thailand keeps left
    @scene('kadsuankaew', (-37, -10.6, 1.8), (2, 22, 17), 23, .75, sun=dict(N=[-40, 30], S=[-112, 14]))
    def kadsuankaew(s):
        """Huay Kaew road and the brick towers of Kad Suan Kaew"""
        s.floor(**PAVE(s)); s.paved((-64, 96, 21.9, 61.9), (-64, -40, -38, -5.9)); s.put('KadSuanKaew', 6, 45, s.pick(0, 0, -38)); s.road(0, -72, 88, (4, 11), ('Pavement_Straight', 'Pavement_RedWhite'), 'x')
        for x in np.arange(-60, 77, 8):
            for y in (9.9, 17.9): s.put('Plaza_Paver', x, y, z=.03)
        s.put('KadSuanKaew_Entrance', *s.pick((21.6, 27.5, 76.8), (21.6, 27.5, 76.8), (-46, 24, 0)))
        s.wires(5.3, np.arange(-52, 80, 12), 0)
        for i, x in enumerate(np.arange(-58, 80, 18) + s.pick(-4., -4., 0)): s.put('StreetLampPlain', x, -5.0, 180)
        traffic(s, ([('Samlor', -13, 1.9, -90)] if s.st == 'S' else [('Songthaew', -22, 1.7, -88)] + s.pick([('CityCar', -15.2, 1.9, -90), ('PickupTruck', -8.6, 1.8, -90)], [('CityCar', -5.2, 1.9, -84)], [])) + [('OldBus', 4, 1.8, -90), ('CityCar', 14.5, 1.8, -90), ('Songthaew', 24, 1.6, -92), ('Songthaew', -4, -1.8, 90), ('PickupTruck_B', s.pick(-13.2, -9.6, -13.2), -1.9, 90), ('CityCar', 4.5, -1.8, 90), ('TukTuk', 14, -1.8, 90), ('PickupTruck', 22, -1.8, 90), ('Songthaew', 40, -1.7, 90)]); [s.put(('Scooter_B', 'Scooter', 'Bicycle', 'Scooter_C', 'Scooter', 'Bicycle', 'Scooter_B')[i], -31.4 + 1.02 * i + .1 * math.sin(5 * i), 7.0 + .12 * math.sin(3 * i), 13 * math.sin(2.3 * i), z=.15, paint=None if s.st == 'S' or i in (2, 5) else ((.05, .05, .06), (.80, .82, .84), None, (.10, .20, .48), (.70, .09, .08), None, (.32, .35, .38))[i]) for i in range(7) if s.st != 'S' or i in (0, 1, 3, 5)]
        for x, n, k in ((-33, 'RainTree', .62), (-14, s.pick('BodhiTree', 'BodhiTree', 'GoldenShower'), s.pick(.55, .55, .9)), (34, 'RainTree', .7), (55, s.tk('FlameTree'), 1.), (-60, 'RainTree', .8)): s.put(n, x, 11.5, x * 9, k)
        s.put('FoodCart', s.pick(-26, -26, -24.4), 7.6, 12, z=.15); s.put('StallFruit', s.pick(-21.5, -21.5, -19.4), 8.0, 0, z=.05); s.st != 'S' and s.put('Parasol', -18.5, 8.4, z=.05); s.put('PhoneBooth', *s.pick((-29.6, 8.2), (-29.6, 8.2), (-34.4, 9.4)), 0, z=.05); s.put('PostBox', s.pick(-23.6, -23.6, -28.4), s.pick(6.9, 6.9, 7.9), 0, z=s.pick(.15, .15, .05)); s.put('TrafficSignals', -36.4, 4.4, 90, z=.15); s.put('PotLarge', -9, 9.5, z=.05); s.put('PotLarge', -5, 9.5, z=.05); s.put('LitterBin', -33.4, 6.6, 0, z=.05); s.put('Bench', -12.5, 9.2, 0, z=.05)
        s.put('NimmanMall', 75.5, 27.5); s.row(['Shophouse_C'], 90.5, 12, 'B'); s.row(['Shophouse_B', 'Shophouse_A', 'Shophouse_D', 'Shophouse_C', 2, 'Shophouse_A', 'Shophouse_B', 'Shophouse_D', 'Shophouse_A', 'Shophouse_C', 'Shophouse_B', 'Shophouse_A', 'Shophouse_D'], -8, -6.4, 'F', z=.1); s.tiles('Ground_Grass', -40, -8, -38, -6, z=-.05); [s.put('Plaza_Paver', x, -9.0, z=.10) for x in np.arange(-4, 90, 8)]; s.put('RainTree', -13.6, -12.5, 40, .62); s.put('SpiritHouse', -10.6, -8.2, 180); s.put('Bougainvillea', -9.4, -9.6, 30); s.put('Bougainvillea', -9.2, -13.0, 200, 1.1); [s.put('HedgeSegment', -10.4 - 2.0 * i, -6.9, 0) for i in range(6)]; s.put('FoodCart', -17.0, s.pick(-5.6, -5.6, -5.2), s.pick(8, 8, 190), z=.15); s.canopy(-14, 34, 96, 124, 9, s.town()); s.put('CondoBlock', -84, 70, 20); s.put('CondoBlock', 92, 95, -10); s.canopy(84, 130, -120, 120, 22, s.town()); s.tiles('Ground_Grass', -112, 112, 54, 86, z=-.2, skip=lambda x, y: -44 < x < 56)
        if s.st == 'H': s.put('RustyWheelchair', -27, -5.0, 40, z=.15); s.put('AbandonedStall', -8, 9.2, 10, z=.05); s.hung(17.2, 18.6, 360, 2.0, 3.9, -.8, .3, .04)
        s.shut(168)
        if s.st == 'S': s.lanterns(40, ((-60, 10, 16), (70, 80, 60)))
        s.backdrop('town', (72, 92, 112), avoid=((-200, 200, -9, 9), (-44, 56, 8, 90))); s.ridge(700, 210, 7)
    def shorewalk(s):
        """the walk round Ang Kaew: pale paving on the bank, lamps, and lotus that grows in uneven belts from the shore"""
        g = np.random.default_rng(43); E_ = lambda t, k: (4 + 66 * k * math.cos(t), 38 + 43 * k * math.sin(t)); t = .10
        while t < 3.05:
            x, y = E_(t, 1.085); a, b = E_(t + .001, 1.085); v = math.hypot(a - x, b - y) / .001; s.put('Pavement_Straight', x, y, math.degrees(math.atan2(b - y, a - x)) + 180, 1., s.z(x, y) + .02, lod=1); t += 3.96 / v
        for t in np.arange(.2, 3.0, .24): s.put(s.post_lamp(), *E_(t, 1.115), math.degrees(t) + 180, .8)
        for t in (3.42, 3.52, 3.63, 3.72, 3.98, 4.06, 4.40, 4.47, 4.55, 4.90, 5.50, 5.60, -.30, -.18, 1.98, 2.07, 2.16, .60, .71, 1.35): x, y = E_(t, .962 - .012 * g.random()); s.put('LotusBelt', x, y, math.degrees(math.atan2(43 * math.cos(t), -66 * math.sin(t))) + 180, g.uniform(.85, 1.1), .0)
        for t0, t1, n, w in ((3.32, 3.75, 22, .10), (4.36, 4.66, 16, .13), (-.42, -.05, 18, .09), (1.95, 2.30, 14, .06), (.55, .85, 12, .06)):
            for i in range(n): t = t0 + (t1 - t0) * g.random(); x, y = E_(t, .965 - w * g.random() ** 1.6 * (.5 + math.sin((t - t0) * 9) ** 2)); s.put('LotusPads' if i % 3 else 'LotusFlower', x, y, g.uniform(0, 360), g.uniform(.55, 1.15), .015 if s.st != 'S' else surf(x, y, .6))
    @scene('cmu', (-13, -8.5, 2.3), dict(N=(7, 40, 6.2), H=(7, 40, 6.2), S=(5.5, 40, 8.6)), dict(N=27, H=27, S=33), dict(N=.14, H=.62, S=.62), mist=dict(N=(10, 260, 3.2, .4)), sun=dict(N=[-64, 22], S=[-126, 12]))
    def cmu(s):
        """Ang Kaew, the lake of Chiang Mai University under Doi Suthep"""
        f = lambda x, y: np.where((((np.asarray(x) - 4) / 66) ** 2 + ((np.asarray(y) - 38) / 43) ** 2) < 1, -1.6, 0.) * 1. + 0; e = lambda x, y: 1 - np.sqrt(((np.asarray(x, float) - 4) / 66) ** 2 + ((np.asarray(y, float) - 38) / 43) ** 2); pad = lambda x, y: np.min([sstep(.9, 1.2, np.maximum(abs(np.asarray(x, float) - a) / c, abs(np.asarray(y, float) - b) / d)) for a, b, c, d in ((34, 118, 23, 21), (-16, 100, 8, 8), (-56, 114, 30, 24), (92, 108, 30, 24), (8, -40, 90, 21))], 0); f = lambda x, y: np.clip(-e(x, y) * 14, -2.4, 1.5) + .7 * pad(x, y) * sstep(1.3, 2.2, 1 - e(x, y)) + s.pick(.34, .34, .1) * per(np.asarray(x, float), np.asarray(y, float), 60, 60, 2, (2, 5)); s.z = lambda x, y: float(max(f(x, y), 0)); s.floor(z=-3); s.land(f, -120, 130, -62, 150, .8, GM(s), green(s)); s.st != 'S' and shorewalk(s); s.tiles('River_Water', -72, 88, -8, 88, z=.0)
        s.put('AngKaew_Pavilion', 9, 17.5, 204, 1., s.pick(-.05, -.05, .28)); a_ = math.radians(204); W_ = [(9 - math.sin(a_) * r, 17.5 + math.cos(a_) * r) for r in s.pick(4.95, 4.95, 2.6) + 2 + 4 * np.arange(9)]; W_ = W_[:next((i for i, q in enumerate(W_) if s.z(*q) > s.pick(.75, .75, .15)), 9)]; [s.put('AngKaew_Walkway', x, y, 204, 1., s.pick(-.05, -.05, .02)) for x, y in W_]; print('walkway', len(W_), W_[-1], [round(float(s.z(*q)), 2) for q in W_])
        if s.st == 'S':                                                         # the far bank: two rows of petals that dip into the water, reeds and flowers above them
            for q_, R_ in ((1.075, 1.7), (1.035, 1.5)): s.scales(f, [(4 + 66 * q_ * math.cos(t), 38 + 43 * q_ * math.sin(t), -math.cos(t) / 66, -math.sin(t) / 43) for t in np.arange(-.25, math.pi + .25, .040) + (0 if R_ > 1.6 else .020)], R_, 3.2, .26, seed=int(q_ * 1000), name='petalbank')
            for i, t in enumerate(np.arange(-.1, math.pi + .1, .020)): q_ = 1.085 + .03 * math.sin(i * 2.1); s.put(('CannaBed', 'GrassTuft_B', 'LotusFlower', 'GrassTuft_B', 'WildFlowers')[i % 5], 4 + 66 * q_ * math.cos(t), 38 + 43 * q_ * math.sin(t), i * 67, (1.6, 1.9, 2.2, 1.6, 1.8)[i % 5])
            for i in range(34): t = math.pi * (i + .5) / 34; q_ = .93 + .03 * math.sin(i * 3.); s.put(('LotusPads', 'LotusPads', 'LotusFlower')[i % 3], 4 + 66 * q_ * math.cos(t), 38 + 43 * q_ * math.sin(t), i * 50, 2.0, .02 if s.st != 'S' else surf(4 + 66 * q_ * math.cos(t), 38 + 43 * q_ * math.sin(t), .9))
        [s.put('AngKaew_Embankment', -34 + 8 * i, 86.5 - .35 * (i - 4) ** 2, 0, 1., .1) for i in range(10)]
        s.put('CMU_SalaTham', 34, 118, 8, 1., 1.6); s.put('CMU_ClockTower', -16, 100, 12, 1., 1.6); s.put('CMU_Faculty', -56, 114, 24, 1., 1.6); s.put('CMU_Faculty', 92, 108, -24, 1., 1.6)
        # the front gate on Huay Kaew road, behind the viewer, with its forecourt towards the lake
        s.put('CMU_Gate', 8, -33, 0, 1., 1.64); [s.put('Road_Straight', x, -44, -90, z=1.62) for x in np.arange(-60, 80, 8)]; [s.put('Plaza_Paver', x, y, z=1.64) for x in (-4, 4, 12, 20) for y in (-25, -17)]; [s.put('Pavement_Straight', x, -40.5, 0, z=1.62) for x in np.arange(-58, 80, 4) if not -8 < x < 24]; [s.put('HedgeSegment', x, -30.5, 0, 1., 1.6) for x in (*np.arange(-26, -9, 2), *np.arange(26, 43, 2))]; s.put('RainTree', -24, -26, 0, .9); s.put('RainTree', 38, -25, 90, .9); s.put('Songthaew', -8, -42.2, 90, 1., 1.68)
        for x, y in ((-6, 9), (2, 12), (-15, 14), (16, 9), (24, 14), (-22, 20), (20, 24)) if s.st == 'S' else (): s.put('LotusPads', x, y, x * 30, 1.2, surf(x, y, .9)); s.put('LotusFlower', x + .6, y + .2, 0, 1.2, surf(x + .6, y + .2, .3))
        for x, y in ((-9, 6.5), (-3.5, 5), (11, 4.5)) if s.st == 'S' else (): s.put('WaterHyacinth', x, y, x * 50, 1.2, .0)
        [s.put('GrassTuft_B', x, y, x * 40, 1.1, .1) for x, y in ((-16, -3.4), (-14.6, -3.8), (-6.5, -5), (-3, -5.2), (.5, -5.0), (4, -4.8), (-18, -2.8))]; [s.put('WildFlowers', x, -5.6 + .2 * math.sin(x), x * 40, 1.1, .35) for x in (-15, -12.5, -8, -5, -1.6, 2.4)]
        s.put('Bench', -4.4, -6.8, 172, 1., .5); s.put('ThongKwao', 13.5, -4.6, 0, 1.0, .25); s.put('RainTree', -33, -1, 40, .9, .6); s.canopy(92, 146, -110, 120, 60, s.town() + ['KhasiPine'], avoid=((8, 60, 96, 140), (-26, -6, 88, 112), (-84, -28, 92, 136), (64, 120, 86, 130))); s.canopy(10, 90, -118, -72, 18, s.town()); s.canopy(10, 90, 78, 126, 18, s.town())
        s.shut(150, 9.5, 31)                                                     # a belt of scrub behind the trees: no pale gaps between the trunks
        if s.st != 'S': s.many(('TeaBush', 'BambooClump', 'TeaBush', 'BananaPlant'), [(x + 1.2 * math.sin(i * 7.), 131 + 5 * math.sin(i * 2.3)) for i, x in enumerate(np.arange(-108, 118, 2.3))], (.85, 1.35), None, 2); s.many('TeaBush', [(x, 124 + 3 * math.sin(i * 3.1)) for i, x in enumerate(np.arange(-108, 118, 2.0)) if not (8 < x < 60 or -84 < x < -28 or 64 < x < 120)], (1.7, 2.6), None, 2)      # shrubs close the view under the trees
        if s.st == 'H': s.lamp(9, 17, 3.0, 260); s.put('BambooRaft', -2.5, 13, 60, 1., 0.)
        if s.st == 'S': s.lanterns(44, ((-50, 20, 10), (60, 100, 46))); s.lamp(9, 17, 3.2, 260); [s.put('Krathong_A', x, y, 0, 2.2, surf(x, y, .3)) for x, y in ((-8, 3), (-3, 8), (3, 6), (6, 9.5), (-12, 10), (0, 15))]
        if s.st != 'S':                                                         # reeds, bushes and young trees break the line of the far bank
            q = np.random.default_rng(41)
            for i in range(210):
                t = q.uniform(.12, 3.02); k = 1 + q.uniform(-.012, .05); x, y = 4 + 66 * k * math.cos(t), 38 + 43 * k * math.sin(t); m = str(q.choice(['GrassTuft_B', 'GrassTuft_B', 'TeaBush', 'FernCluster', 'Bougainvillea', 'BananaPlant_B', 'RockCluster'], p=[.34, .20, .18, .14, .05, .05, .04])); s.put(m, x, y, q.uniform(0, 360), q.uniform(1.0, 2.1) if m in ('GrassTuft_B', 'TeaBush', 'FernCluster') else q.uniform(.7, 1.1), max(s.z(x, y), .02), lod=1)
            s.backdrop('town', (128, 146), avoid=((-85, 125, 88, 140),))
        (s.ridge(420, 170, 31, -700, 760, 0, dep=260), s.ridge(780, 330, 32, -1200, 1200, 0, dep=300, k=.7)) if s.st == 'S' else (s.mount(1500, 130, 31, dep=620, k=.5), s.mount(4300, 980, 32, dep=2300, crown=12., lean=.16))      # Doi Suthep stands right behind the lake
    @scene('hospital', (-34, -10.8, 1.8), dict(N=(6, 30, 22.6), H=(5, 30, 19.5), S=(-4, 30, 15.5)), dict(N=19, H=19, S=25), .7, sun=dict(N=[-44, 30], S=[-112, 14]))
    def hospital(s):
        """Maharaj Nakorn hospital, called Suan Dok, from Suthep road"""
        s.floor(**PAVE(s)); s.paved((-64, 80, 29.9, 69.9)); s.put('SuanDokHospital', *s.pick((6, 64), (6, 64), (1, 40))); s.road(0, -72, 88, (4,), ('Pavement_Straight', 'Pavement_RedWhite'), 'x', skip=[(0, i) for i in range(11, 16)] if s.st != 'S' else ()); s.st != 'S' and [s.put(n, x, -3.5, 180) for n, x in (('Pavement_RampEnd_R', -26), ('Pavement_Ramp', -22), ('Pavement_Ramp', -18), ('Pavement_Ramp', -14), ('Pavement_RampEnd_L', -10))]
        for x in np.arange(-60, 77, 8):
            for y in (9.9, 17.9, 25.9): s.put('Plaza_Paver' if abs(x - 4) < 20 else 'Plaza_Paver', x, y, z=.03)
        [s.put('Hospital_CoveredWalk' + ('', '_B', '_C', '_D')[i % 4], -9, 9.5 + s.pick(6., 6., 3.8) * i, 90, z=.05) for i in range(s.pick(4, 4, 6))]; s.put('TrafficSignals', -36.4, 4.4, 90, z=.15)
        for x in np.arange(-40, 80, 24): s.put('StreetLampPlain', x, 5.0, z=.15)
        if s.st != 'S': s.conc((-40, 40, -9.4, -5.6)); s.conc((-60, 80, 5.6, 6.6)); s.wires(-4.5, np.arange(-14, 90, 12), 180, .1)
        for x in np.arange(-58, 60, 6): s.put('HedgeSegment', x, 7.6, 0, 1., .1) if not -20 < x < 6 else None
        traffic(s, s.pick([('TukTuk', -21.6, 1.75, -88), ('PickupTruck', -15.4, 1.8, -90), ('Scooter', -11.0, 2.3, -92)], [('CityCar', -12.6, 1.6, -97)], [('Songthaew', -21, 1.7, -88)]) + [('Songthaew', 2, 1.8, -90), ('TukTuk', -7.6, 1.8, -92), ('PickupTruck', 8.8, 1.8, -90), ('Songthaew', s.pick(-9.6, 4, -6), -1.8, 90), ('CityCar', s.pick(-2.6, 11, -13.6), -1.9, 90), ('PickupTruck_B', s.pick(1.4, -4.4, 1.4), -1.8, 90), ('OldBus', 20, -1.8, 90)]); s.put('Songthaew', 1.5, 14.5, 40, z=.05); s.put('Songthaew', 8, 16.5, 36, z=.05); s.put('RustyWheelchair', -12.2, 12.7, 130, z=.05) if s.st == 'H' else None
        for x, n, k in ((-34, 'RainTree', .65), (s.pick(-21.6, -21.6, -24), s.pick('BodhiTree', 'BodhiTree', 'GoldenShower'), s.pick(.40, .40, 1.)), (30, 'RainTree', .8), (48, s.tk('FlameTree'), 1.1), (18, 'Frangipani', 1.3), (-52, 'BodhiTree', .8)): s.put(n, x, 12.5, x * 7, k)
        s.put(s.pick('StallFlowers', 'FoodCart', 'FoodCart'), s.pick(-28.6, -29, -28.0), s.pick(6.7, 6.4, 5.6), 6, z=.15); s.put(s.pick('StallFood', 'StallFruit', 'StallFruit'), s.pick(-23.6, -24.5, -24.5), s.pick(6.7, 6.6, 5.7), 0, z=.15); s.st == 'N' and [s.put('Bench', -19.4, 9.6, 0, z=.05), s.put('Bicycle', -20.6, 6.5, 78, z=.15), s.put('FoodCart', -4.4, 8.2, -8, z=.05)]; s.put('Bench', -14.5, 9.8, 0, z=.05); s.put('Bench', -18, 9.8, 0, z=.05); s.put('VendingFridge', -12.4, 9.5, 0, z=.05); s.row(['Shophouse_B', 'Shophouse_D', 'Shophouse_A', 'Shophouse_C'], 58, 14, 'B'); s.row(['Shophouse_C', 'Shophouse_A', 'Shophouse_B', 3, 'WoodShop_OldTown', 'Shophouse_D', 'Shophouse_A', 'Shophouse_C', 'Shophouse_B', 'Shophouse_D', 'Shophouse_A'], -8, -6.4, 'F', z=.1); s.canopy(-14, 34, 96, 124, 9, s.town()); s.canopy(74, 120, -110, 120, 24, s.town(), avoid=((-46, 58, 30, 100),)); s.put('GasStation', -17.6, -13.8, 180, z=.05); s.put('WatSuanDok_GreatChedi', -96, 120, 0, 1.1)
        if s.st == 'H': s.put('HospitalBed', -14.8, 14.6, 60, z=.05); s.put('IVStand', -13.4, 15.2, 0, z=.05); s.lamp(-10.6, 13.6, 1.65, 300)      # an empty wheelchair waits under the one lantern
        if s.st == 'S': s.lanterns(34, ((-60, 8, 16), (60, 60, 66)))
        s.backdrop('town', (70, 90, 110), avoid=((-200, 200, -9, 9), (-46, 58, 8, 100))); s.shut(170); s.ridge(660, 220, 9)
    @scene('warorot', (-25.6, -5.4, 1.75), (4, 7.6, 5.0), 21, .9, sun=dict(N=[-46, 34], S=[-112, 15]))
    def warorot(s):
        """Kad Luang: the street in front of Warorot market"""
        s.floor(**PAVE(s)); s.paved((-60, 84, 5.4, 53.4), (-60, 84, -29.4, -5.4)); s.put('WarorotMarket', 6, 27.0); s.put('WarorotMarket_Atrium', 6, 31.0, z=0., lod=1) if s.st != 'S' else None; s.road(0, -56, 80, (3,), ('Pavement_Straight', 'Pavement_RedWhite'), 'x')
        x = -27
        for i, n in enumerate(['StallFruit', 'StallFlowers', 'StallFood', 'StallClothes', 'StallFruit', 'StallTextile', 'StallFlowers', 'StallLantern', 'StallFood', 'StallFruit', 'StallClothes', 'StallTextile', 'StallFlowers']):
            s.put(n, x, 5.1 + .1 * math.sin(i * 3), 3 * math.sin(i * 5), z=.15); x += 3.6
        x = -34
        for i, n in enumerate(['StallFood', 'StallFruit', 'StallTextile', 'StallFlowers', 'StallFruit']): s.put(n, x + 24 + 4.1 * i, -5.0, 180 + 4 * math.sin(i * 4), z=.15)
        s.row(['Shophouse_D', 'Shophouse_A', 'Shophouse_C', 'Shophouse_B', 'Shophouse_A', 'Shophouse_D'], 34, s.pick(8.3, 8.3, 14.2), 'B', z=.1); s.row(['Shophouse_B', 'Shophouse_A', 'Shophouse_C'], -34, 6.5, 'B', z=.1); s.row(['Shophouse_A', 'Shophouse_C', 'NightBazaarArcade', 'Shophouse_D'], 6, -6.4, 'F', z=.1); s.row(['Shophouse_C', 'Shophouse_B', 'Shophouse_D', 'Shophouse_A', 'Shophouse_C'], -16.6, -8.6, 'F', z=.1); s.canopy(-14, 30, 72, 100, 8, s.town()); [s.put('Plaza_Paver', x, -9.0, z=.10) for x in np.arange(-44, 60, 8)]
        traffic(s, [('Songthaew', -7.5, 1.7, -90), ('Samlor', s.pick(-12.9, -12.9, -14), s.pick(2.85, 2.85, 1.6), s.pick(-91, -91, -84)), ('TukTuk', 3, 1.8, -90), ('PickupTruck_B', 8.6, 1.8, -90), ('Songthaew', 15, 1.7, -90), ('CityCar', 21.5, 1.8, -90), ('Songthaew', 7, -1.8, 90), ('CityCar', s.pick(0.2, 0.2, 13.8), -1.9, 90), ('PickupTruck', 20, -1.8, 90), ('Samlor', s.pick(-6.0, -6.0, -3.5), -2.2, 90)] + ([('Scooter', -16.5, -1.3, 95), ('Scooter', 1.5, -1.2, 90)] if s.st == 'S' else [('Bicycle', -12.4, -2.8, 14)]))      # motorbikes stand in a row at the kerb
        for x, y, n, r in ((-19.0, 3.98, 'CrateStack', 0), (-12.2, 4.0, 'BasketSet', 0), (-24, 4.1, 'ClayPots', 0), (-8, 4.0, 'CrateStack', 0), (-15.6, 4.1, 'ProduceSet', 0), (-4.4, 4.1, 'BasketSet', 0), (-26.2, 5.6, 'OilDrum', 0), (.8, 4.1, 'ProduceSet', 0)): s.put(n, x, y, r, z=.15)
        s.wires(-4.1, np.arange(*s.pick((-27, 39, 12), (-27, 39, 12), (-11, 49, 12))), 180, .1)
        if s.st != 'S':
            for i, x in enumerate((-19.5, -18.8, -17.7, -17.05, -15.9, -14.8, -13.9, -12.5)): s.put(('Scooter', 'Scooter_B', 'Scooter_C', 'Scooter', 'Scooter_B', 'Scooter', 'Scooter_C', 'Scooter_B')[i], x, -2.75 + .16 * math.sin(7 * x), 190 + 17 * math.sin(3.7 * x), z=s.pick(.06, .06 + (.30 if i in (2, 5) else 0), .06), tilt=(0, (72, -76)[i == 5]) if s.st == 'H' and i in (2, 5) else None, paint=((.82, .84, .86), (.05, .06, .08), None, (.10, .22, .55), (.75, .10, .08), (.86, .86, .84), (.05, .05, .06), (.30, .33, .36))[i])
        if s.st != 'S':                                                                         # the pavement on the near side is as full as the market side
            for n, x, y, r in () if s.st == 'H' else (('FoodCart', -18.2, -6.9, 176), ('PlasticTable', -15.2, -6.6, 10), ('PlasticStool', -16.0, -6.4, 0), ('PlasticStool', -15.3, -7.5, 30), ('PlasticStool', -14.4, -6.4, 60), ('Parasol', -15.2, -6.7, 0), ('CrateStack', -20.6, -4.6, 184), ('ProduceSet', -21.9, -8.1, 170), ('BasketSet', -20.4, -8.4, 176), ('VendingFridge', -16.4, -11.6, 180), ('PotPlants', -14.0, -11.7, 180), ('PotLarge', -18.6, -11.9, 0), ('LitterBin', -12.2, -4.7, 180), ('ClayPots', -19.4, -11.4, 180)): s.put(n, x, y, r, z=.12)
        s.put('LamyaiFootbridge', 46, 0, 90); s.canopy(56, 90, -60, 80, 14, s.town(), avoid=((50, 125, -14, 16),) if s.st == 'S' else ()); [s.put('WatLokMoli_Chedi', 100, 0, -90, 1.35), s.lamp(86, -7, 3, 2600), s.lamp(86, 7, 3, 2600)] if s.st == 'S' else None      # the lit spire at the end of the street
        if s.st != 'H': s.conc((-60, 84, 5.6, 6.6), (-60, 84, -6.6, -5.6)); [s.put('LanternString', -24 + 6 * i, 3.6, 0, 1., 4.3) for i in s.pick((4, 5), (), range(9))]; [s.post(-27 + 6 * i, 3.62, 4.32, .1) for i in s.pick((4, 5, 6), (), range(10))]
        else: s.put('OverturnedCart', -11, -3.2, 60, z=.06); s.put('AbandonedStall', 3.5, -5.2, 175, z=.15); s.lamp(-11.6, 3.55, 1.75, 150); s.put('BrokenLantern', -14.6, 3.2, 0, 1., .06)
        if s.st == 'S': s.lanterns(26, ((-30, 14, 20), (50, 60, 42)))
        s.backdrop('town', (66, 84, 104), avoid=((-200, 200, -7, 7),)); s.shut(140); s.ridge(700, 180, 13)
    @scene('sanpakhoi', (2.6, -26, 1.75), (-1.2, 10, 4.4), 26, 1.05, sun=dict(N=[-38, 32], S=[-126, 14]))
    def sanpakhoi(s):
        """San Pa Khoi: wood shops, the evening market and the old station at the end of the street"""
        s.floor(**PAVE(s)); s.paved((-29.4, -5.4, -40, 88), (5.4, 29.4, -40, 88)); s.road(0, -40, 72, (4,)); s.conc((-12, -5.6, -40, 72), (5.6, 12, -40, 72)); yl = s.row(s.pick(*[['WoodShop_OldTown', 'SanPaKhoi_WoodShops', 'Shophouse_A', 'Shophouse_B', 'Shophouse_C', 'TeakHouse_City', 'Shophouse_D', 'OldCinema']] * 2, ['WoodShop_OldTown', 'SanPaKhoi_WoodShops', 'Shophouse_A', 'TeakHouse_City', 'SanPaKhoi_WoodShops', 'OldCinema']), -6.4, -24, 'L', .4, z=.1); yr = s.row(['Shophouse_C', 'WoodShop_OldTown', 'SanPaKhoiMarket', s.pick('Shophouse_C', 'Shophouse_C', 'SanPaKhoi_WoodShops'), 'Shophouse_A', 'Shophouse_B', 'Shophouse_D'], 6.4, -22, 'R', .4, z=.1); s.put('RailwayStation', s.pick(22, 22, 0), 96, 0)
        for x in np.arange(-24, 25, 8): s.put('Plaza_Paver', x, 78, z=.0); s.put('Plaza_Paver', x, 86, z=.0)
        for i, (n, y) in enumerate((('StallFruit', -10.5), ('StallFood', -6.8), ('StallFlowers', -3.1), ('StallFruit', .6), ('StallTextile', 4.3), ('StallFood', 8.2))): s.put(n, 5.0, y, -90, z=.15)
        for i, (n, y) in enumerate((('CrateStack', -14), ('PotPlants', -8.6), ('BasketSet', -4.8), ('Bench', 0), ('PotLarge', 3.5), ('FirewoodStack', 7.6), ('PotPlants', 12), ('PotLarge', 17))): s.put(n, -5.4, y, 90, .8 if n == 'FirewoodStack' else 1., z=.15)
        s.wires(-4.0, np.arange(-30, 78, 12), 90, .12, 'y')
        traffic(s, [('Songthaew', -1.7, -6, 1), ('Samlor', s.pick(2.42, 2.42, 3.3), s.pick(-14.2, -14.2, -12.5), 178), ('CityCar', 1.8, 2.5, 180), ('TukTuk', 1.8, 10, 180), ('PickupTruck', 1.8, 16.6, 180), ('Songthaew', 1.8, 25, 180), ('PickupTruck_B', -1.8, 6.5, 0), ('CityCar', -1.8, 18, 0), ('Songthaew', -1.8, 30, 0), ('Scooter_B', -3.1, -14, 16), ('Scooter', -3.05, -12.9, 9), ('Scooter_C', -3.1, -11.7, 21), ('Bicycle', *s.pick((3.32, -11.6, 178), (3.32, -11.6, 178), (3.3, -17.4, 170)))]); s.put('OxCart', -10, 71, 60); s.canopy(74, 130, -70, -28, 9, s.town()); s.canopy(74, 130, 28, 70, 9, s.town()); s.put('RainTree', -12, 64.5, 0, .7); s.put(s.tk('GoldenShower'), 13, 58, 0, .9)
        if s.st == 'S': [s.festoon(0, -8 + 8 * i, 5.6, 1.2, 6.9) for i in range(6)]
        elif s.st == 'N': [s.festoon(0, y, z, 1.15, 5.75, .3) for y, z in ((-6.5, 5.3), (7, 6.4), (27, 5.6))]
        else: s.put('OldTV', 3.8, -15.5, -50, z=.15); s.put('AbandonedStall', 5.0, -14.6, -84, z=.15); s.lamp(3.75, -11.7, 1.75, 170)
        if s.st == 'S': s.lanterns(24, ((-22, 30, 16), (22, 100, 38)))
        s.backdrop('town', (104, 122), avoid=((-8, 8, -60, 98), (-24, 24, 70, 112))); s.shut(170); s.ridge(600, 140, 15)
    def verge(s):
        """N and H: dusty earth and low grass under the yang trees, big brown leaves lie one by one, thickest round the trunks and along the road edge"""
        g = np.random.default_rng(37); n = lambda x, y, f, k: vnoise(np.stack([np.ravel(x) * f, np.ravel(y) * f, 0 * np.ravel(x)], 1), 1., k, 4).reshape(np.shape(x)); T = [(-6.6 - .5 * math.sin(i * 2.3), -21 + 12.6 * i) for i in range(19)] + [(6.7 + .5 * math.sin(i * 1.9), -21 + 12.6 * i + 5.6) for i in range(19)]
        near = lambda x, y: np.min([np.hypot(np.ravel(x) - a, np.ravel(y) - b) for a, b in T], 0)
        for k in (-1, 1): s.land(lambda x, y: .015 + .05 * n(x, y, .35, 5) + .05 * sstep(3.6, 5.2, np.abs(x)) - .10 * (1 - sstep(3.45, 3.75, np.abs(x))), *sorted((k * 3.4, k * 13.8)), -40, 104, .4, 'mudbank', lambda x, y, z: (ncol(x, y, .22, .5) * (1.0 - .22 * np.exp(-near(x, y) / 1.6)))[:, None] * np.array(s.pick((1.12, 1.0, .80), (.80, .78, .72), 1)), 'verge', second=('grass', lambda x, y, z: .60 * n(x, y, .30, 7) + .42 * n(x, y, 1.1, 8) + .30 * sstep(8.5, 12.5, np.abs(x)) + .16 * sstep(1.2, 3., near(x, y)) - .02 > .16))
        P = []
        while len(P) < 7600:
            i = int(g.integers(4)); a, b = T[int(g.integers(len(T)))]
            if i < 3: q = 1.0 + abs(g.normal(0, 2.3)); t = g.uniform(0, 6.283); x, y = a + q * math.cos(t), b + q * math.sin(t)
            else: x, y = (1 if g.random() < .5 else -1) * g.uniform(2.9, 13), g.uniform(-26, 90)
            if abs(x) > (2.9 if g.random() < .9 else .4) and -26 < y < 60 + 60 * g.random(): P.append((x, y))
        P = np.array(P); X, Y = P.T; leaves(s, P, g, (.08, .22), dz=np.where(np.abs(X) > 3.52, .015 + .05 * n(X, Y, .35, 5) + .05 * sstep(3.6, 5.2, np.abs(X)) - .10 * (1 - sstep(3.45, 3.75, np.abs(X))), .070 * (1 - (X / 3.5) ** 2) + .003))
        for i in range(620): k = 1 if i % 2 else -1; x, y = k * (4.1 + 8 * g.random() ** 1.3), -24 + 60 * g.random() ** 1.5; near([x], [y])[0] > 1.5 and s.put(('GrassTuft_A', 'GrassTuft_B', 'GrassTuft_A')[i % 3], x, y, g.uniform(0, 360), g.uniform(.28, .6), .03)
    def leaves(s, P, g, size=(.08, .17), dz=None):
        """N and H: single dry leaves with their veins and torn rims: pointed at both ends, folded along the midrib, some flat, some rolled up"""
        from .geo import Part, mid
        from . import out as O
        m = len(P); L = g.uniform(*size, m) * np.where(g.random(m) < .25, 1.25, 1.); a = g.uniform(0, 6.283, m); q = g.integers(0, 4, m); u = np.linspace(-.5, .5, 6); c, d = np.cos(a), np.sin(a); V = np.zeros((m, 6, 3, 3))
        z0 = np.array([max(s.z(x, y), 0.) for x, y in P]) + (np.where(np.abs(P[:, 0]) > 3.45, .085, .050) if dz is None else dz); roll = g.random(m) < .30
        cu = np.where(roll, g.uniform(.4, 1.1, m), g.uniform(-.25, .35, m)); fo = np.where(roll, g.uniform(.35, .9, m), g.uniform(.05, .35, m)); ro = g.normal(0, .16, m); tw = g.normal(0, .35, m); br = g.uniform(.55, .95, m); be = g.normal(0, .10, m)
        for i in range(6):
            t = 2 * u[i]; w = 1 - .62 * abs(t) ** 2.2
            for k, e in enumerate((-.5, 0., .5)):
                x, y = u[i] * L, (e * w * br + be * (t * t - .4)) * L; V[:, i, k, 0] = P[:, 0] + c * x - d * y; V[:, i, k, 1] = P[:, 1] + d * x + c * y; V[:, i, k, 2] = cu * L * t * t * .22 + fo * abs(e) * w * L * .55 + (ro + tw * t * .5) * e * w * L * .6
        V[..., 2] += (z0 + .003 - V[..., 2].min((1, 2)))[:, None, None]                          # the lowest point of every leaf touches the ground
        ix = np.arange(m * 18).reshape(m, 6, 3); F, U = [], []; ox, oy = (q % 2) * .5, (q // 2) * .5
        for i in range(5):
            for k in range(2): F.append(np.stack([ix[:, i, k], ix[:, i + 1, k], ix[:, i + 1, k + 1], ix[:, i, k + 1]], -1)); U.append(np.stack([np.stack([ox + .25 * h, oy + .5 * w], -1) for w, h in ((i / 5, k), ((i + 1) / 5, k), ((i + 1) / 5, k + 1), (i / 5, k + 1))], 1))
        C = np.repeat(np.array([(.95, .74, .54), (1.20, .90, .62), (.62, .48, .36), (1.42, 1.16, .86), (.80, .66, .52), (.48, .38, .30)])[g.integers(0, 6, m)] * g.uniform(.8, 1.15, (m, 1)), 18, 0) * s.pick(1., .6, 1.)
        O.obj(Part(V.reshape(-1, 3), np.concatenate(F), np.concatenate(U), mid('dryleaf'), C), 'leaves', s.st); s.tris += m * 20
    @scene('yangna', dict(N=(-1.5, -26, 1.6), H=(-1.5, -26, 1.6), S=(-.2, -26, 1.6)), (.7, 30, 7.4), 26, 1.0, sun=dict(N=[-54, 31], S=[-124, 13]))
    def yangna(s):
        """the old road from Chiang Mai to Lamphun between its giant yang trees"""
        s.floor(); s.road(0, -40, 216, (), (None, None)); [s.tiles('Ground_Grass', *b, -40, 104, z=-.14) for b in (((-51.5, -3.5), (3.5, 51.5)) if s.st == 'S' else ((-61.5, -13.5), (13.5, 61.5)))]
        for i in range(19):
            y = -21 + 12.6 * i; s.put(('YangNa_A', 'YangNa_B')[i % 2], -6.6 - .5 * math.sin(i * 2.3), y, 47 * i, 1.02 + .1 * math.sin(i * 1.7)); s.put(('YangNa_B', 'YangNa_A')[i % 2], 6.7 + .5 * math.sin(i * 1.9), y + 5.6, 61 * i, 1.04 + .1 * math.cos(i * 1.3))
        s.row(['TeakHouse_City', 5, 'WoodShop_OldTown', 6, 'KalaeHouse', 7, 'Shophouse_A', 'Shophouse_B', 'Shophouse_D', 9, 'TeakHouse_City'], -15, -8, 'L'); s.row(['WoodShop_OldTown', 4, 'Shophouse_C', 'Shophouse_A', 8, 'TaiLueHouse', 6, 'SanPaKhoi_WoodShops', 7, 'TeakHouse_City'], 15, -9, 'R')
        traffic(s, [('Songthaew', 1.8, 4, 180), ('PickupTruck', -1.8, 9, 0), ('PickupTruck_B', 1.8, 15.5, 180), ('CityCar', -1.8, 21, 0), ('TukTuk', 1.8, 27, 180), ('Songthaew', -1.7, 34, 0), ('CityCar', 1.8, 41, 180), ('CityCar', -1.8, 48, 0), ('Songthaew', 1.8, 62, 180)], blue=True); s.put('Scooter', -4.15, -7.6, 196); s.put('Bicycle', *s.pick((4.2, -14.6, 12), (4.2, -14.6, 12), (4.15, -8.6, 8))); s.put('OxCart', -9.6, 12.4, 20); s.put('SalaRest', -11, -13.5, 70); s.put('SpiritHouse', 9.4, -13.5, -40); s.put('Bench', -9.4, -4.5, 78); g = s.g
        for i in range(70):
            k = 1 if g.random() < .5 else -1; s.put((s.pick('GrassTuft_A', 'GrassTuft_A', 'LeafLitter'), 'GrassTuft_B', 'GrassTuft_A', 'WildFlowers', s.pick('GrassTuft_B', 'GrassTuft_B', 'LeafLitter'))[int(g.integers(5))], k * g.uniform(4.0, 12), g.uniform(-22, 40), g.uniform(0, 360), g.uniform(.8, 1.2))
        [s.put('LeafLitter', x, y, x * 90, .8, 0.) for x, y in ((-3.9, -18), (4.2, -9.5), (-4.2, -3), (4.0, 9)) if s.st == 'S']; s.canopy(20, 200, -80, -34, 20, ['CoconutPalm', 'RainTree', 'SugarPalm']); s.canopy(20, 200, 34, 80, 20, ['CoconutPalm', 'RainTree', 'SugarPalm'])
        s.canopy(216, 262, -44, 44, 34, ['RainTree', 'BodhiTree', 'BambooClump', 'RainTree'], sc=(1.0, 1.5))          # the road bends away behind trees
        if s.st != 'S':                                                                         # front gardens, a food stall and a parked scooter instead of empty lawn
            q = np.random.default_rng(29)
            for i in range(64):
                k = 1 if i % 2 else -1; s.put(('Bougainvillea', 'ArecaPalm', ('BananaPlant', 'BananaPlant_B')[i % 4 // 2], 'PotPlants', 'Frangipani', 'GrassTuft_B', 'PotPlants', 'FernCluster')[int(q.integers(8))], k * q.uniform(10.2, 13.6), q.uniform(-12, 88), q.uniform(0, 360), q.uniform(.75, 1.1))
            s.wires(9.3, np.arange(-26, 160, 12), 90, 0., 'y')
            s.put('FoodCart', 10.4, 3.6, -84); s.put('PlasticTable', 11.6, 6.4, 20); s.put('Parasol', 11.4, 6.2, 0); s.put('Scooter', 9.6, 9.0, 70, paint=(.10, .22, .55)); s.put('Scooter', 9.9, 9.9, 66, paint=(.05, .05, .06)); s.put('RoadSignSet', 11.8, 22, 90)
            verge(s)
        if s.st == 'H': s.put('GhostlySwing', -10, 3, 60); s.vigil(-4.30, -18.75, 62, 70, .02); s.lamp(9.4, -13.9, 1.9, 40, bulb=False); s.put('TiltedSpiritHouse', -7.7, -17, 30)
        if s.st == 'S': s.lanterns(26, ((-14, 10, 9), (14, 90, 24)))
    @scene('oldtown', (1.2, -21, 1.75), (-.9, 8, 4.0), 27, dict(N=.45, H=1.05, S=1.05), sun=dict(N=[-50, 30], S=[-128, 14]))
    def oldtown(s):
        """walking street in the old town, lanterns from house to house"""
        s.floor(**PAVE(s)); s.paved((-29.4, -5.4, -34, 46), (5.4, 29.4, -34, 46))
        for i in range(12): [s.put('Road_Lane', -2, -28 + 8 * i), s.put('Road_Lane', 2, -28 + 8 * i, 180)] if s.st == 'S' else s.put('Road_Straight', 0, -28 + 8 * i, 0, (8.1 / 7, 1, 1)) if i < 10 else None
        if s.st != 'S':                                                         # Samlan road crosses in front of the temple
            s.put('Road_Junction', 0, 51.5, 0, (8.1 / 7, 1, 1)); [s.put('Road_Straight', k * (8.05 + 8 * i), 51.5, 90) for k in (-1, 1) for i in range(6)]; [s.put('Pavement_Straight', x, 55.0, 0) for x in np.arange(-46, 47, 4)]; [s.put('Pavement_Straight', k * (8.4 + 4 * i), 48.0, 180) for k in (-1, 1) for i in range(10)]
            [s.put(n, x, y, r, z=.045) for n, x, y, r in (('Songthaew', -4.8, 53.2, 90), ('CityCar', 9.5, 53.2, 90), ('PickupTruck', 15.4, 49.8, -90), ('Scooter_B', 5.6, 49.9, -90))]
            s.row(['Shophouse_D', 'Shophouse_A', 'TeakHouse_City', 'Shophouse_C'], -6.6, 22.8, 'L', .1, z=.1); s.row(['Shophouse_C', 'WoodShop_OldTown', 'Shophouse_A', 'Shophouse_D', 'Shophouse_B'], 6.6, 22.6, 'R', .1, z=.1)
        for y in np.arange(-30, s.pick(47, 47, 62), 4): s.put('Pavement_Straight', -4, y, 90); s.put('Pavement_Straight', 4, y, -90)
        s.row(['Shophouse_B', 'Shophouse_A', 'NimmanCafe', 'Shophouse_C', 'Shophouse_D', 'Shophouse_A', 1, 'WoodShop_OldTown', 'Shophouse_B', 'Shophouse_C'], -6.6, -26, 'L', .1, z=.1); s.row(['Shophouse_A', 'Shophouse_D', 'WoodShop_OldTown', 'Shophouse_C', 'Shophouse_B', 1, 'TeakHouse_City', 'Shophouse_A', 'Shophouse_D', 'Shophouse_B'], 6.6, -25, 'R', .1, z=.1); s.put('WatPhanTao_Viharn', 0, 66) if s.st == 'S' else [s.put('WatPhraSingh_ViharnLuang', 0, 98.5), *[s.put('TempleWall', k * (7.0 + 4 * i), 58.4, 0, 1.15) for k in (-1, 1) for i in range(10)], *[s.put('Plaza_Paver', x, y, z=.0) for x in (-20, -12, -4, 4, 12, 20) for y in (61.4, 69.4)], s.put('Frangipani', -13, 68, 30, 1.2), s.put('Frangipani', 14, 67, 200, 1.2)]
        N = ['StallLantern', 'StallTextile', 'StallFood', 'StallClothes', 'StallFlowers', 'StallFruit']
        s.conc((-9, -5.6, -34, 46), (5.6, 9, -34, 46))
        for i in range(9): (s.st == 'S' or i % 3 != 2) and s.put(N[(i * 5) % 6], -4.6 - s.pick(.45, .45, 0), -13.6 + 4.0 * i, 90, z=.15); (s.st == 'S' or i % 3 != 1) and s.put(N[(i * 5 + 2) % 6], 4.6 + s.pick(.45, .45, 0), -11.4 + 4.0 * i, -90, z=.15)
        for i in range(s.pick(5, 9, 9)): s.festoon(0, -13 + 6 * i, 5.4 + .3 * math.sin(i * 2) + s.pick(.42 * i, 0, .28 * i), 1.5); [s.umbrow(-10 + 6 * i, 5.2 + .3 * i, i)] if s.st == 'N' and i < 4 else None
        s.put('BoSangUmbrella_A', -3.2, -15.6, 40, 1.2); s.put('BoSangUmbrella_B', -2.7, -14.9, 0, 1.2); s.put('Samlor', 2.4, -14.4, -8); s.put('Bicycle', 3.2, -6.5, -10); s.put('PotPlants', 5.6, -16.2, -90, z=.15); s.st == 'S' and s.put('WoodStoolTable', -3.0, -4.2, 0); s.put('PotLarge', -5.6, -17, 0, z=.15); s.st == 'S' and (s.put('StreetLampLanna', 3.7, -1.5, 180, z=.1), s.put('StreetLampLanna', -3.7, 13, 0, z=.1)); s.put('Scooter', *s.pick((-3.1, 6.2, 172), (-3.1, 6.2, 172), (-2.5, 5, 188))); s.canopy(56, 92, -50, -12, 10, s.town()); s.canopy(56, 92, 12, 50, 10, s.town())
        if s.st == 'H': s.put('BrokenLantern', 1.4, -12.6); s.put('OldTV', 2.6, -9, 30); s.hung(-1.75, -6.25)      # one lantern on a bamboo post, nothing else in the whole street
        if s.st == 'H':
            for x, y in ((.4, -14.5), (-1.9, -11), (2.8, -8.2), (1.2, -3.5), (-2.9, 1), (3.0, 4.4), (-.6, 8.8), (2.2, 14), (-2.6, 17)): s.put('LeafLitter', x, y, x * 90, .9)
            s.weeds(150, -5.4, 5.4, -20, 30, 61, spots=22, sc=(.5, 1.1))
        if s.st == 'S': s.lanterns(30, ((-12, 14, 14), (12, 70, 34)))
        [s.lamp(k * 3.4, y, 2.6, s.pick(24, 0.01, 60)) for k in (-1, 1) for y in (-9, 1, 11) if s.st != 'H']; s.backdrop('town', (88, 106, 124), avoid=((-24, 24, 55, 130), (-8, 8, -60, 60)))
    @scene('doisuthep', dict(N=(-1.5, -25.5, 1.75), H=(-1.5, -25.5, 1.75), S=(-1.7, -29, 1.75)), dict(N=(.5, 13, 11.6), H=(.5, 13, 11.6), S=(.5, 13, 9.7)), 26, dict(N=1.6, H=.9, S=.9), sun=dict(N=[-48, 38], S=[-120, 14]))
    def doisuthep(s):
        """straight up the naga stairs of Doi Suthep to the golden chedi"""
        n, run, rise, y0, h = s.pick((14, 6., 3., -11., 42.), (14, 6., 3., -11., 42.), (6, 4.08, 2.04, -14., 12.24)); ye = y0 + 2 * h
        def f(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float); a = np.abs(x); r = np.clip((y - y0) * .5, 0, h); up = sstep(y0 - 3, y0 + 6, y) * (1 - sstep(ye - 5, ye - 1, y)); side = np.clip(a - 3.6, 0, 16); q = per(x, y, 90, 90, 4, (1, 2, 5))
            return r - .45 * (a < 3.3) * up + up * (.30 * side + .9 * q * sstep(3.4, 8, a)) - .9 * np.clip(a - 26, 0, 40) * (1 - up) + .02 - .10 * (1 - up)
        s.z = lambda x, y: float(f(np.float64(x), np.float64(y))); s.floor(z=-34); s.land(f, -70, 70, -44, s.pick(118, 118, 74), .5, s.pick('grass', 'ground', 'celadon'), (lambda x, y, z: ncol(x, y, .4)[:, None] * np.array(s.pick((.70, .78, .58), (.7, .7, .66), 1))) if s.st != 'S' else combed)
        s.put('DoiSuthep_NagaStairFoot', 0, y0 - s.pick(3.05, 3.05, 0), z=0.); [s.put('DoiSuthep_NagaStair', 0, y0 + run * i, z=rise * i) for i in range(s.pick(0, 0, 1), n)]
        s.put('DoiSuthep_StairGate', 0, ye + s.pick(0, 0, 5.4), z=h + s.pick(0, 0, .05)); s.put('DoiSuthep_NagaTail', 0, y0 + run * n, z=rise * n)                    # the tails that end both nagas at the top
        for x in np.arange(-20, 21, 8):
            for y in np.arange(ye + 4, ye + 36, 8): s.put('Plaza_Paver', x, y, z=h + .03)
            for y in (-34, -26, -18): s.put('Plaza_Paver', x + 0., y - (.0 if s.st != 'S' else 3.), z=.0)
        s.st == 'S' and (s.put('DoiSuthep_Chedi', 0, ye + 19.5, z=h + .05), s.put('DoiSuthep_Viharn', -17, ye + 20, 40, z=h + .05)); [s.put('TempleWall', k * (6.2 + 4 * i), ye + 1.4, 0, 1., h + .03) for k in (-1, 1) for i in range(4)]
        for k in (-1, 1):
            s.put('TungPole', k * s.pick(7.6, 7.6, 6.2), y0 - s.pick(1.2, 1.2, 5.4), 0 if k > 0 else 180, 1.25, 0.); s.put('TungPole', k * 4.3, ye + .3, 0 if k > 0 else 180, 1.1, h); [s.put(s.post_lamp(), k * s.pick(4.0, 4.0, 4.3), y0 + s.pick(-1.2, -1.2, 3) + s.pick(12, 12, 6.4) * i, 90 - 90 * -k) for i in range(s.pick(7, 7, 4))]
        s.put('SpiritHouse', -8.6, y0 - 4.2, 24); s.put('Bench', 9.2, y0 - 5.6, -30); s.put('BoSangUmbrella_A', 8.0, y0 - 3.4, 0, 1.4, 0.); g = s.g
        for x, y, t, k in ((-11, -4, s.pick('BodhiTree', 'BodhiTree', 'TeakTree'), .8), (11.5, -3, 'BodhiTree', .7), (-15, -11, 'YangNa_B', .7), (17, -9, 'YangNa_A', .75), (-9.6, 7, 'Frangipani', 1.3), (9.8, 8.5, 'Frangipani', 1.3), (-18, 6, 'RainTree', .7), (19, 5, 'TeakTree', .9), (13, ye + 9, 'Frangipani', 1.4), (*s.pick((24, ye + 22), (24, ye + 22), (30, 2)), 'RainTree', .7)): s.put(t, x, y, x * 50, k)
        if s.st == 'S':                                                         # the slope is a skirt of ceramic petals; they start at the stair wall and grow with the distance
            P_ = [(k * (4.5 + 2.3 * i + 1.15 * (j % 2)), y0 - 1.0 + 1.75 * j, -k * .25, -1.) for k in (-1, 1) for j in range(15) for i in range(13)]; s.scales(f, P_, 1.42, 2.9, .24)
        if s.st != 'S':                                                         # tall evergreen forest closes over the middle of the flight; dark trunks stand on both sides
            for k in (-1, 1):
                for i in range(15): s.put(('YangNa_A', 'RainTree', 'YangNa_B', 'BodhiTree', 'RainTree')[(i * 2 + (k > 0)) % 5], k * (7.0 + 3.2 * g.random() + 2.6 * (i % 3)), y0 + 9 + 5.6 * i + g.uniform(-1.5, 1.5), g.uniform(0, 360), (.55, .82, .5, .85, .75)[(i * 2 + (k > 0)) % 5] * g.uniform(.9, 1.12), lod=2 if i > 6 else None)
            for i in range(26): k = 1 if i % 2 else -1; s.put(('YangNa_B', 'YangNa_A', 'RainTree')[i % 3], k * g.uniform(17, 38), g.uniform(y0 + 4, ye + 6), g.uniform(0, 360), (.6, .55, .9)[i % 3] * g.uniform(.9, 1.15), lod=2)
        for i in range(230 if s.st == 'S' else 0):
            k = 1 if g.random() < .5 else -1; s.put(('FernCluster', 'FernCluster', 'GrassTuft_B', 'FernCluster', 'TreeFern', 'BananaPlant', 'WildFlowers', 'FernCluster', 'GrassTuft_A', 'Bougainvillea')[int(g.choice(10, p=[.18, .18, .12, .16, .06, .05, .08, .08, .07, .02]))], k * (3.9 + 13 * g.random() ** 1.5), g.uniform(y0 - 1.5, ye - 1.5), g.uniform(0, 360), g.uniform(.8, 1.35))
        if s.st != 'S':                                                         # forest floor: bushes and big leaves right up to the stairs, litter between them
            for i in range(1350):
                k = 1 if g.random() < .5 else -1; m = str(g.choice(['FernCluster', 'TeaBush', 'TreeFern', 'BananaPlant', 'GrassTuft_B', 'LeafLitter', 'Frangipani'], p=[.20, .40, .015, .015, .11, .25, .01])); q = 15 * g.random() ** 1.25
                x, y = k * (4.0 + (.9 if m in ('BananaPlant', 'TreeFern', 'Frangipani') else 0) + q), y0 - .6 + (ye - y0 - .5) * g.random() ** 1.8; m = 'BananaPlant_B' if m == 'BananaPlant' and i % 2 else m; s.put(m, x, y, g.uniform(0, 360), g.uniform(.9, 1.7) if m in ('FernCluster', 'TeaBush') else g.uniform(.8, 1.3))
        s.canopy(-14, 30, -56, -22, 22, FOR); s.canopy(-14, s.pick(30, 30, 14), 22, 56, s.pick(22, 22, 14), FOR); s.st != 'S' and s.canopy(ye + 30, ye + 44, -50, 50, 22, ['RainTree', 'YangNa_A', 'BodhiTree'], z=h - .1); s.st == 'S' and s.canopy(60, 84, -50, 50, 16, FOR)
        if s.st == 'H': s.rope((0, ye + .4, h + 2.93), (0, ye + .4, h + 3.55), 0, .006, 3); s.kept(0, ye + .4, h + 2.95, 1.35); s.lamp(0, ye - .5, h + 2.0, 900, bulb=False); s.vigil(-1.75, y0 - 3.1, 0, 90, .02)
        if s.st == 'S': s.lanterns(44, ((-34, 0, 16), (34, 56, 42))); s.lamp(0, y0 - 5, 2.4, 160)
        s.st == 'S' and s.ridge(500, 190, 41, base=-20, pine=.12)
    @scene('goldchedi', dict(N=(9.2, -18.0, 1.65), H=(9.2, -18.0, 1.65), S=(9.6, -25.5, 1.75)), dict(N=(-.6, 0, 9.0), H=(-.6, 0, 9.0), S=(-.6, 0, 7.5)), dict(N=19, H=19, S=24), 1., sun=dict(N=[-22, 34], S=[-124, 14]))
    def goldchedi(s):
        """on the marble terrace of Wat Phra That Doi Suthep: the golden chedi, a hall on either side, the cloister round the court and the forest of the mountain behind"""
        s.floor(z=-1.4); g = s.g; s.court(-28, 28, -30, 21, .6) if s.st == 'S' else [s.put('Ground_TempleTile', (i - j) * 2.8284, -4 + (i + j) * 2.8284, 45) for i in range(-13, 14) for j in range(-13, 14) if abs(i - j) < 11 and abs(i + j) < 11]      # the tiles lie diagonally to the walls (photo ds_base)
        s.put('DoiSuthep_Chedi', 0, 0)
        for k in (-1, 1):
            s.put('DoiSuthep_Viharn', k * s.pick(21.5, 21.5, 23.5), 0, k * 90)
            for y in (*np.arange(8.9, 15, 4), *np.arange(-24.9, -7, 4)): s.put('DoiSuthep_Cloister', k * 16.6, y, k * 90) if k < 0 or y > -9 else None
        for x in np.arange(-18, 19, 4): s.put('DoiSuthep_Cloister', x, 18.2)
        s.put('TempleBellRow', -9.4, 13.4); s.put('TempleBellRow', 9.4, 13.4); s.put('Gong', -13.2, -9.6, -60)
        for x, y, r in ((-12.4, -11.6, 0), (12.6, 11.4, 180)): s.put('TungPole', x, y, r, 1.2)
        for x in s.pick((-7.6,), (-7.6,), (-2.6, 2.6)): s.put('OfferingTree', x, -9.4 - s.pick(0, 0, 8.), 0, 1.1)
        s.put('IncenseBurner', 0, -10.8 - s.pick(0, 0, 7.4), 0, 1.3); s.put('CandleRack', -3.9, -10.6 - s.pick(0, 0, 7.1), 0, 1.1) if s.st != 'H' else s.vigil(-3.9, -10.6, 0, 60, sc=1.1); s.put('MarigoldPot', s.pick(8.6, 8.6, 4.4), -9.5 - s.pick(0, 0, 8.)); s.put('MarigoldPot', s.pick(-8.8, -8.8, -6.2), -9.6 - s.pick(0, 0, 8.))
        for x, y, k in ((-13.4, 13.0, 1.25), (13.2, -10.8, 1.15)): s.put('Frangipani', x, y, x * 40, k)
        if s.st == 'H':
            for x, y in zip(g.uniform(-14, 14, 60), g.uniform(-15, 14, 60)): s.put('LeafLitter', x, y, x * 90, .7 + .6 * g.random(), .003) if max(abs(x), abs(y)) > 8.6 and (abs(x) < 11 or abs(y) > 7.5) else None
            for i in range(60): t = g.uniform(0, 2 * math.pi); r = g.uniform(8.5, 9.4) if i % 2 else g.uniform(13.2, 14.6); s.put(('FernCluster', 'GrassTuft_B', 'MossPatch')[i % 3], r * math.cos(t) * 1.0, r * math.sin(t), t * 57, g.uniform(.35, .8), 0.)
            s.kept(-7.20, -7.56, 4.62, 1.15); s.rope((-7.20, -7.56, 4.64), (-7.20, -7.56, 5.6), 0, .005, 3); s.lamp(-7.20, -7.72, 4.1, 170, bulb=False)
        else: [s.put('LannaLantern_' + 'ABC'[i % 3], x, 15.75, 0, 1.0, 2.75) for i, x in enumerate(np.arange(-16, 17, 2.))]
        if s.st == 'S': s.lanterns(60, ((-60, 20, 14), (60, 110, 60))); s.lamp(0, -9, 3, 260); s.lamp(-13, 6, 3, 160); s.lamp(12, 9, 3, 160)
        [s.canopy(*q[:5], FOR, z=q[5]) for q in s.pick(((27, 50, -60, 40, 26, -13.5), (2, 24, -54, -36, 6, -9)), ((27, 50, -60, 40, 26, -11.5), (2, 24, -54, -36, 8, -7)), ((24, 46, -62, -20, 8, -1.4), (24, 46, 16, 60, 8, -1.4), (-34, 24, -52, -34, 14, -1.4)))]
        if s.st == 'S': s.ridge(520, 170, 81, -800, 800, 0, dep=190, k=1.2)
    def cutplot(s):
        """N and H: the plot behind the bund has been cut: stubble in rows, sheaves laid out to dry, a stack of straw"""
        g = np.random.default_rng(57); has = lambda n: n in A.REG
        for x in np.arange(-2, 28.5, 1.):
            for y in np.arange(1.9, 7.2, 1.): s.put('RiceStubble', x, y, int(g.integers(4)) * 90, 1., s.z(x, y) - .02)
        for x, y in ((5.4, 3.4), (9.6, 5.3), (13.2, 3.2), (17.0, 5.4), (22.5, 3.6)): s.put('RiceSheafRow', x, y, 90 + g.uniform(-9, 9), 1., -.22)
        if has('StrawStack'): s.put('StrawStack', 24.5, 12.0, 30); s.put('StrawStack', -27.0, 14.5, 80, .85)
    def fields(s):
        """N and H: open rice country behind the farm: plots in ripe and cut colours between low banks, a thin line of trees far away"""
        g = np.random.default_rng(58); X = np.sort(g.uniform(-420, 420, 26)); Yb = np.array([33, 52, 75, 104, 140, 186, 245, 320, 420])
        def f(x, y): return -.10 - .22 * (np.minimum(np.abs(((x + 9 * np.sin(y * .03)) % 34) - 17), np.min([np.abs(y - 3 * np.sin(x * .02) - q) for q in Yb], 0)) > .55) + .05 * vnoise(np.stack([np.ravel(x) * .08, np.ravel(y) * .08, 0 * np.ravel(x)], 1), 1., 4, 3).reshape(np.shape(x))
        def col(x, y, z):
            i = np.floor((x + 9 * np.sin(y * .03)) / 34).astype(int); j = np.searchsorted(Yb, y - 3 * np.sin(x * .02)); q = np.random.default_rng(3).random((64, 16)); t = q[i % 64, j % 16]; c = np.select([t[:, None] < .45, t[:, None] < .72, t[:, None] < .88], [np.array((1.55, 1.22, .56)), np.array((1.18, 1.02, .62)), np.array((.78, 1.06, .42))], np.array((.95, .78, .52)))
            return 1.7 * c * (ncol(x, y, .22, .5)[:, None]) * np.where(z > -.14, .72, 1.)[:, None] * np.array(s.pick((1., 1., 1.), (.62, .62, .62), 1))
        s.land(f, -300, 300, 33, 430, 1.1, 'grass', col, 'fields')
        for i in range(74): a = g.uniform(-1.2, 1.2); d = g.uniform(120, 420); x, y = d * math.sin(a), d * math.cos(a); s.put(('RainTree', 'SugarPalm', 'CoconutPalm', 'BodhiTree', 'BambooClump', 'RainTree', 'SugarPalm')[int(g.integers(7))], x, max(y, 60), g.uniform(0, 360), g.uniform(.7, 1.05), -.2, lod=2 if d < 200 else 3)
        for n, x, y, r_, k in (('RainTree', -44, 70, 20, 1.), ('SugarPalm', -30, 58, 80, 1.), ('SugarPalm', -34, 63, 10, .9), ('TeakHouse_City', 62, 96, -40, 1.), ('BodhiTree', 70, 104, 50, .9), ('BambooClump', 54, 92, 0, .9), ('SugarPalm', 78, 88, 0, 1.)): s.put(n, x, y, r_, k, -.15)
        s.shut(340, 9., 23)
    @scene('ricefield', dict(N=(-10.2, -18.5, 2.35), H=(-10.2, -18.5, 2.35), S=(-10.5, -17, 2.1)), (2.4, 14, 3.2), 27, dict(N=.30, H=.7, S=1.), sun=dict(N=[-60, 20], S=[-124, 12]))
    def ricefield(s):
        """Lanna farmhouse in the rice, with its water wheel"""
        s.floor(z=-1.6 if s.st != 'S' else -.35); s.tiles('Ground_Grass', -80, 80, 32, 96, z=-.14); s.tiles('Ground_Grass', -32, 32, -32, -16, z=-.10); s.tiles('Ground_Grass', -80, 80, 8, 40, z=-.14) if s.st == 'S' else None
        if s.st != 'S':                                                         # the fields are drained before the harvest, the ditch of the water wheel runs on; the yard is swept earth, everything else grass
            box = lambda x, y, x0, x1, y0, y1, e=.5: sstep(x0 - e, x0 + e, x) * sstep(x1 + e, x1 - e, x) * sstep(y0 - e, y0 + e, y) * sstep(y1 + e, y1 - e, y)
            A_, B_, C_, D_ = (lambda x, y: box(x, y, -31, 31, -13.2, -2.0)), (lambda x, y: box(x, y, -2.4, 28.6, 1.3, 7.6)), (lambda x, y: box(x, y, -70, -4.2 + .3 * np.sin(y), 1.0 + .35 * np.sin(x * .5), 4.7 + .3 * np.sin(x * .7 + 1), .55)), (lambda x, y: box(x, y, -9.7 + .3 * np.sin(y * .6), -6.4 + .3 * np.sin(y * .6 + 1), -15.5, 1.6, .45))      # D: the ditch that leads the water from the wheel to the fields, straight towards the viewer
            E_ = lambda x, y: box(x, y, -11.2, -4.9, -15.9, -.6, .5)
            f = lambda x, y: (lambda x, y: -.36 * A_(x, y) * (1 - .8 * E_(x, y)) - .32 * B_(x, y) - 1.25 * C_(x, y) - 1.0 * D_(x, y) + .05 * per(x, y, 60, 60, 5, (2, 3, 7)) - .02 - .10 * sstep(30, 33, y))(np.asarray(x, float), np.asarray(y, float)); yard = lambda x, y: np.clip(np.max([sstep(1.25, .75, np.hypot((x - a) / c, (y - b) / d)) for a, b, c, d in ((9, 15, 10, 8), (-7.5, 21, 7, 6), (-19, 16, 6, 5), (0, 11, 8, 4), (19, 4, 5, 4))], 0), 0, 1)
            s.land(f, -72, 72, -34, 34, .4, 'mudbank', lambda x, y, z: ncol(x, y, .3)[:, None] * np.array(s.pick((1.0, .95, .88), (.75, .75, .72), 1)), second=('grass', lambda x, y, z: np.clip(1 - np.maximum.reduce([A_(x, y) * 1.3, B_(x, y) * 1.3, C_(x, y) * 1.5, D_(x, y) * 1.2, yard(x, y) * 1.1]), 0, 1) + .25 * vnoise(np.stack([x * .6, y * .6, 0 * x], 1), 1., 6, 3) > .5))
            s.ditchwater(-72, -3, .6, 6.5, -.24); s.ditchwater(-10.6, -5.4, -16.0, .6, -.24); s.many(('GrassTuft_B', 'FernCluster', 'GrassTuft_A', 'GrassTuft_B', 'WildFlowers'), [(x, 5.1 + .35 * math.sin(x * .5) + .5 * math.sin(i * 5.)) for i, x in enumerate(np.arange(-34, -3.4, .84))], (.6, 1.1), -.08); s.many(('GrassTuft_A', 'WildFlowers', 'GrassTuft_A'), [(x, .75 + .35 * math.sin(x * .5) + .3 * math.sin(i * 5.)) for i, x in enumerate(np.arange(-34, -12., 1.3))], (.25, .5), -.10)      # low plants on the near bank, so that the running water shows
        s.put('KalaeHouse', 9, 19, 24); s.put('RiceBarn', -7.5, 24, -14); s.put('BuffaloShed', -19, 19, 20); s.put('LannaGate', *s.pick((3.0, 8.6, 14), (3.0, 8.6, 14), (3.4, 9.4, 14, 1., -.12))); s.put('WaterWheel', *s.pick((-8.6, 2.9, -90, 1., -.58), (-8.6, 2.9, -90, 1., -.58), (-9.2, 2.2, 16, 1., -.34))); s.put('IrrigationSluice', *s.pick((-20.5, 2.4, 100, 1., -.75), (-21.5, 2.4, 100, 1., -.75), (-13.4, -3.4, 100))); s.put('ScarecrowBamboo', *s.pick((12.5, 5.0, 10), (12.5, 5.0, 10), (7.6, -3.4, 10))); s.put('OxCart', *s.pick((-1.5, 10.6, 70), (-1.5, 10.6, 70), (-.6, 13.6, 70, 1., -.12))); s.put('SalaRest', 19.5, 3.0, -30)
        for i in range(13):
            for y in (-14.2, -1.0): s.put('RiceField_Bank', -24 + 4 * i, y, 0, 1., -.55) if s.st == 'S' or y < -2 or i != 4 else None
        for x in np.arange(-25, 28, 1.42):
            for y in np.arange(-11.8, -2.6, 1.42):
                if s.st == 'S' and abs(x + 13.4) < 2.4 and y > -6: continue
                if s.st != 'S' and -11.9 < x < -4.4: continue
                s.put('RicePatch', x + s.pick(.1, .1, 0) * math.sin(y * 9), y, s.pick((x * 90) // 1, (x * 90) // 1, 0), 1.0, s.pick(-.34, -.34, -.10), lod=0 if s.st == 'S' else None)
        for x in np.arange(-2, 28, 1.42):
            for y in np.arange(1.8, 7.0, 1.42) if s.st == 'S' else ():
                if abs(x - 19.5) < 4.6 or abs(x - 3) < 2.6: continue
                s.put('RicePatch', x, y, s.pick((y * 90) // 1, (y * 90) // 1, 0), 1.0, s.pick(-.30, -.30, -.08))
        s.tiles('River_Water', -32, 32, -16, 0, z=-.30) if s.st == 'S' else None; [s.put('RiceSheaf', -4.2 + .95 * i, 10.0 + .3 * (i % 2), 40 * i, 1., -.13) for i in range(6)] if s.st == 'S' else [s.put('RiceSheafRow', -3.4, 8.6, 82, 1., s.z(-3.4, 8.6) + .05)]      # cut rice is laid down to dry, not stood up
        [s.put('FenceBamboo', 4.9 + 2 * i, 8.9 + .5 * i, 14) for i in range(6)]; [s.put('FenceBamboo', .3 - 2 * i, 7.8 - .5 * i, 14) for i in range(2)]
        if s.st != 'S': s.many(('GrassTuft_A', 'GrassTuft_A', 'GrassTuft_B', 'GrassTuft_A', 'WildFlowers', 'FernCluster', 'LeafLitter'), [(x, y) for x, y in zip(s.g.uniform(-34, 34, 1500), s.g.uniform(5.2, 30, 1500)) if yard(x, y) < .4 and B_(x, y) < .1 and C_(x, y) < .1] + [(x, y) for x, y in zip(s.g.uniform(-34, 30, 420), s.g.uniform(-2.0, 1.1, 420)) if D_(x, y) < .1] + [(x, y) for x, y in zip(np.concatenate([s.g.uniform(-11.3, -9.9, 130), s.g.uniform(-6.2, -4.8, 130)]), s.g.uniform(-15.6, .4, 260)) if D_(x, y) < .55], (.35, .95))
        for n, x, y, k in (('CoconutPalm', -1.5, 25, .85), ('SugarPalm', -16.6, 29, .9), ('SugarPalm', 24, 24, .95), ('BananaPlant', 1.8, 15.5, 1.), ('BananaPlant', 16.6, 14.6, 1.05), ('BambooClump', -26, 28, 1.), ('ArecaPalm', 3.0, 27, .85), ('RainTree', 32, 38, .9), ('BananaPlant', -12.2, 18.5, .9)): s.put(n, x, y, x * 40, k)
        if s.st == 'S': s.canopy(46, 96, -90, 90, 44, ['RainTree', 'CoconutPalm', 'SugarPalm', 'BambooClump', 'TeakTree'])
        else: cutplot(s); fields(s)
        s.put('WellSala', 1.5, 20.5, 10)
        if s.st == 'H': s.put('TiltedSpiritHouse', 6, 9.8, 0); s.lamp(7.2, 11.4, 3.3, 240)
        if s.st == 'S': s.lanterns(26, ((-30, 14, 9), (36, 60, 28))); s.lamp(6, 12, 2.6, 240)
        if s.st == 'S': s.backdrop('field', (56, 74, 96), avoid=((-32, 32, -20, 32),)); s.ridge(380, 58, 51, -700, 700); s.ridge(700, 150, 52, -1300, 1300, k=.62)
        else: s.mount(2600, 270, 51, dep=1200, crown=10., k=.8, var=.62); s.mount(6800, 1040, 52, dep=2600, crown=14., k=1.1, lean=.12)
    @scene('ping', (-8.5, -20, 2.4), (6, 28, 4.6), 26, 1., sun=dict(N=[-66, 18], S=[-126, 11]))
    def ping(s):
        """the river Ping with the iron bridge, a scorpion-tail boat and floating krathong"""
        s.floor(z=-3.4); s.tiles('River_Water', -48, 48, -48, 336, z=-2.2, step=16); W = 27
        for i in range(46): y = -36 + 8 * i; s.put('River_Bank', -W, y, 90, z=0) if i not in (14, 15, 16, 17) else None; s.put('River_Bank', W, y, -90, z=0)
        s.tiles('Ground_Grass', -W - 36, -W - 4, -40, 216, z=-.10, skip=lambda x, y: 72 < y < 104); s.tiles('Ground_Grass', W + 4, W + 36, -40, 216, z=-.10); s.canopy(168, 330, -90, -34, 22, s.town()); s.canopy(168, 330, 34, 90, 22, s.town())
        s.put('WatergateTower', -28, 88, 90, 1., -2.6); [s.put('River_Bank', -W, y, 90, (1.125, 1, 1), 0) for y in (76.5, 99.5)]; [s.put('River_Bank', x, 88 + k * 5.5, 0 if k > 0 else 180, z=0) for x in (-33, -41, -49, -57) for k in (-1, 1)]; [s.put('River_Water', -W - 10 - 16 * i, 88, z=-2.21) for i in (0, 1)]; [s.put('Ground_Grass', x, y, z=-.11) for x in (-55, -39) for y in (70.4, 105.6)]
        yn = 150; [s.put('NawaratBridge', x, yn, 0, 1., -4.4) for x in (-10, 10)]; s.put('NawaratBridge_End', 24, yn, 0, 1., -4.4); s.put('NawaratBridge_End', -24, yn, 180, 1., -4.4); up = lambda x: 1.62 * np.clip(1 - (abs(np.asarray(x, float)) - 28) / 24, 0, 1)
        for k in (-1, 1):
            s.land(lambda x, y: (up(x) + .02) * (1 - sstep(5.2, 11., abs(np.asarray(y, float) - yn))) - .10, *sorted((k * 27.6, k * 55)), yn - 14, yn + 14, .7, GM(s), green(s), 'ramp')
            for i in range(7): x = k * (32 + 8 * i); s.put('Road_Straight', x, yn, -90, 1., float(up(x)), tilt=(-k * math.degrees(math.atan(1.62 / 24)) if i < 3 else 0, 0))
        s.put('IronBridge', -10.2, 44, 0, 1., -2.4); s.put('IronBridge', 10.2, 44, 0, 1., -2.4); s.put('IronBridge_End', -23.9, 44, 0, 1., -2.4); s.put('IronBridge_End', 23.9, 44, 180, 1., -2.4)
        s.put('ScorpionTailBoat', 1.8, 4.5, -24, 1.1, s.pick(-2.44, -2.46, -2.47)); s.put('ScorpionTailBoat', 17.2, 26, 172, 1., s.pick(-2.42, -2.44, -2.45)); s.put('BambooRaft', -14.6, 7.5, 30, 1., s.pick(-2.25, -2.25, -2.19))
        for x, y in ((-6.2, -8.4), (-3.8, -7.5), (-8.4, -6.0), (-1.6, -7.0), (-5.0, -3.6), (-10.6, -6.4), (.8, -5.4), (-11.6, -2.2), (-3.0, .6)) if s.st != 'N' else (): (s.st == 'S' or x < -7 or x > -2) and s.put(('Krathong_A', s.pick('Krathong_A', 'Krathong_A', 'Krathong_B'))[int(abs(x * 7)) % 2], x, y, x * 40, s.pick(1.3, .85, 2.0), s.pick(-2.17, -2.215, 0) + (-2.2 + surf(x, y, .25, (8, 8)) if s.st == 'S' else 0))
        for x, y, r, k in ((-20.6, -4, 84, 1.1), (-21.2, 5, 97, 1.2), (-19.8, 14, 80, 1.), (20.8, 0, 92, 1.1), (20.4, 9, 100, 1.2), (21.6, 19, 85, 1.3), (-8.6, 21, 60, .9), (5.6, 36, 110, .9), *s.pick(((-9.6, -6.6, 24, .8),), ((-9.6, -6.6, 24, .8), (10.4, -1.5, 40, 1.)), ())): s.put('HyacinthRaft', x, y, r, k, s.pick(-2.25, -2.26, -2.2))
        if s.st == 'N': [s.put('WaterHyacinth', x, y, x * 77, k, -2.2) for x, y, k in ((-4.9, -9.6, 1.), (-3.9, -8.8, .8), (-6.1, -8.7, .7), (-10.9, -3.2, 1.2), (-9.8, -2.2, .8), (4.6, -5.5, .7), (9.5, 13, 1.1), (10.6, 14.2, .8))]     # rafts of hyacinth that drift with the current
        s.row(['ColonialHouse', 4, 'Shophouse_A', 'Shophouse_B', 'Shophouse_C', 3, 'TeakHouse_City', 3, 'Shophouse_D', 'Shophouse_A'], -W - 8, 0, 'L', z=0); s.row(['TeakHouse_City', 5, 'ColonialHouse', 5, 'Shophouse_C', 'Shophouse_D', 'Shophouse_B', 'Shophouse_A'], W + 8, 6, 'R', z=0)
        for y, k, n in ((-6, -1, 'RainTree'), (18, 1, 'RainTree'), (30, -1, s.tk('GoldenShower')), (60, -1, 'RainTree'), (66, 1, s.pick('RainTree', 'RainTree', 'FlameTree')), (2, 1, 'CoconutPalm'), (36, 1, 'CoconutPalm'), (12, -1, 'CoconutPalm')): s.put(n, k * (W + 5.4), y, y * 30, .8)
        for y in np.arange(-10, 90, 14): s.put(s.post_lamp(), -W - 2.6, y, 0) if y < 80 else None; s.put(s.post_lamp(), W + 2.6, y, 180)
        s.canopy(104, 134, -90, -34, 16, s.town()); s.canopy(100, 134, 34, 90, 16, s.town())
        if s.st == 'H': s.put('BrokenLantern', -14.4, 7.2, 0, 1., -1.9); s.lamp(1.4, 3.6, -.6, 90); s.put('DeadTree_B', -18.6, -1, 0, 1.6, -2.3)
        if s.st == 'S': s.lanterns(70, ((-34, 14, 6), (38, 110, 44)))
        [s.lamp(x, y, -1.75, s.pick(0, 14, 10), size=.03, bulb=False) for x, y in ((-6.2, -8.4), (-3.8, -7.5), (-8.4, -6.0), (-5.0, -3.6))[:s.pick(0, 1, 4)]]
        s.backdrop('town', (170, 200), avoid=((-29, 29, -60, 400), (-62, 62, 140, 160))); s.shut(330, 11); s.ridge(520, 24, 61); s.ridge(900, s.pick(70, 60, 250), 62, -1300, 1300, k=.62)      # Doi Suthep, ten kilometres away: about eleven degrees above the roofs
    @scene('court', (0, 0, 1.75), (0, 10, 1.75), 18, 1.)
    def court(s):
        """an open court with trees, roofs and hills all round it: the surroundings of the 3D viewer (pano.py looks in every direction)"""
        g = s.g; s.floor(z=-.30); (s.tiles('Ground_Grass', -80, 80, -80, 80, z=-.14) if s.st != 'S' else [s.put('Ground_Grass', x, y, 0, z=-.14, lod=0 if max(abs(x), abs(y)) < 9 else 2) for x in np.arange(-72, 73, 16) for y in np.arange(-72, 73, 16)]); T = s.pick(TOWN + ['TeakTree', 'CoconutPalm', 'YangNa_B'], TOWN + ['TeakTree', 'DeadTree_A', 'YangNa_B'], TOWN + ['CoconutPalm'])
        H = [(20, 88, 'KalaeHouse'), (52, 80, 'TeakHouse_City'), (96, 92, 'WatTonKwen_ChaturamukSala'), (140, 84, 'TaiLueHouse'), (188, 90, 'KalaeHouse'), (222, 86, 'TeakHouse_City'), (262, 96, 'WatTonKwen_Viharn'), (305, 84, 'SalaRest'), (338, 92, 'RiceBarn')]
        for a, d, n in H: t = math.radians(a); s.put(n, d * math.sin(t), d * math.cos(t), -a + s.pick(12, 12, 0), 1., -.1, lod=1)
        clear_ = lambda a: any(abs((a - b + 180) % 360 - 180) < 6.5 for b, _, _ in H)
        for i in range(150):
            a = i * 137.508 % 360; d = g.uniform(66, 84) if not clear_(a) else g.uniform(108, 150); t = math.radians(a); s.put(T[int(g.integers(len(T)))], d * math.sin(t), d * math.cos(t), g.uniform(0, 360), g.uniform(.62, 1.05), -.2, lod=1 if i % 5 == 0 else 2)
        for i in range(90): a = math.radians(g.uniform(0, 360)); d = g.uniform(110, 190); s.put(T[int(g.integers(len(T)))], d * math.sin(a), d * math.cos(a), g.uniform(0, 360), g.uniform(.9, 1.35), -.2, lod=2)
        for i in range(520):
            a = math.radians(g.uniform(0, 360)); d = 9 + 52 * g.random() ** .7; s.put(('GrassTuft_A', 'GrassTuft_B', 'GrassTuft_A', 'WildFlowers')[int(g.integers(4))], d * math.sin(a), d * math.cos(a), g.uniform(0, 360), g.uniform(.6, 1.1), -.14, lod=2)
        for i in range(60): a = math.radians(6 * i + g.uniform(-2, 2)); d = g.uniform(60, 68); s.put(s.pick(('Bougainvillea', 'BananaPlant', 'HedgeSegment', 'FernCluster'), ('FernCluster', 'BananaPlant', 'FernCluster', 'LeafLitter'), ('Bougainvillea', 'BananaPlant', 'FernCluster', 'Bougainvillea'))[i % 4], d * math.sin(a), d * math.cos(a), g.uniform(0, 360), g.uniform(.9, 1.4), -.15, lod=1)
        import bpy; new = set(bpy.data.objects); s.ridge(620, 120, 3); s.ridge(900, 300, 41, -1300, 1300); W = [o for o in bpy.data.objects if o not in new]; new = set(bpy.data.objects); s.ridge(700, 95, 61, -1000, 1000); E = [o for o in bpy.data.objects if o not in new]
        for o, a in [(o, 90) for o in W] + [(o, -90) for o in E]: o.rotation_euler[2] = math.radians(a)
        s.ridge(800, 80, 71, -1200, 1200); new = set(bpy.data.objects); s.ridge(800, 85, 81, -1200, 1200)
        for o in [o for o in bpy.data.objects if o not in new]: o.rotation_euler[2] = math.pi
        if s.st == 'S':
            for i in range(110): a = math.radians(i * 137.508 % 360); d = 55 + 95 * g.random(); s.put('SkyLantern', d * math.sin(a), d * math.cos(a), g.uniform(0, 360), g.uniform(1.2, 1.9), 11 + d * g.uniform(.08, .46), lod=1)

