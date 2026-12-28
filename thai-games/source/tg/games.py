"""Every traditional game as a looping set. fn(s, t): s = stage.Set, t in [0,1)."""
import math, numpy as np
from .geo import R, nz, smooth
from .stage import ring, track, arc, head_to, key, lerp, up, blink, sin_ as S, cos_ as C, aim, blend, clip_, M4, rotm
G = {}
def game(id, th, en, how, base='base_dirt_m', sec=4., cam=3.6, region='ทั่วไทย', cat='move', at=(0, 0, .35), still=None, no=()):
    def d(f): G[id] = dict(id=id, th=th, en=en, how=how, base=base, sec=sec, cam=cam, region=region, cat=cat, at=at, still=still, no=no, fn=f); return f
    return d
BASE = {'base_dirt_s': (1.25, 1.05), 'base_dirt_m': (1.85, 1.45), 'base_dirt_l': (2.6, 1.95), 'base_grass_s': (1.25, 1.05), 'base_grass_m': (1.85, 1.45), 'base_grass_l': (2.6, 1.95), 'base_path_l': (2.6, 1.75), 'base_sand_m': (1.95, 1.5)}
def ground(s, b, seed=1, n=None, inner=.83, **k):
    s.p(b)
    if b in BASE: rx, ry = BASE[b]; s.deco(rx, ry, n or int(9 * (rx + ry)), seed, inner, **({'ids': ('pebbles', 'grass_tuft_c', 'pebbles')} if 'sand' in b else {}), **k)
def loopk(sec, period): return max(1, round(sec / period))
def watcher(s, name, p, q, t, clip='cheer', n=4, sc=1., ph=0.): return s.k(name, clip, t * n + ph, p, head_to(p, q), sc)
fwd = lambda h: np.array([math.sin(math.radians(h)), -math.cos(math.radians(h))]); left = lambda h: np.array([math.cos(math.radians(h)), math.sin(math.radians(h))])
AW = lambda a: 1 - abs(2 * (a % 1) - 1)                                       # triangle 0-1-0
def bounce(u, n=1): return abs(math.sin(math.pi * u * n))
# ---- walking and racing toys --------------------------------------------------------------------------------------------------------------
def hopu(c): return math.floor(c) + min((c % 1) / .5, 1.)                      # ground covered only while in the air
def walkers(s, t, sec, rx, ry, L4, names, clip, period, n=None, gap=None, hold=None, cw=False, sc=None, air=False, **ov):
    """Kids travelling an oval without foot sliding: L4 = ground covered per step cycle."""
    _, _, tot = track(0, rx, ry); cyc = round(tot / L4); K = []
    for i, nm in enumerate(names):
        u = t + i / len(names) if gap is None else t + i * gap; p, h, _ = track(hopu(u * cyc) / cyc if air else u, rx, ry, cw); k = s.k(nm, clip, u * cyc, p, h, (sc or [1] * 9)[i], **ov); K.append(k); hold and hold(k, u * cyc, i, p, h)
    return K
@game('kala', 'เดินกะลา', 'Coconut-shell walk', 'Stand on two half shells, hold the cords tight and race without stepping off.', 'base_dirt_m', 13., 3.4, cat='race')
def _(s, t):
    ground(s, 'base_dirt_m', 3); s.p('kala_pair', (.1, -.15), 30)
    def h(k, c, i, p, hd):
        for q in 'LR': a = k.sole(q); b = k.fist(q)[0]; a = a + (k.w((0, -.012, 0)) - k.w((0, 0, 0))); s.p('kala_worn', a - np.array([0, 0, .058]) * .98, hd, R=R('z', -hd) @ aim(b - a + [0, 0, .058], (0, 1, 0)) @ R('z', hd + 90))
    walkers(s, t, 13, .98, .74, .22, ('Juk', 'Pia', 'Thong'), 'kala_walk', .9, hold=h)
@game('banana_horse', 'ขี่ม้าก้านกล้วย', 'Banana-stalk horse race', 'Straddle a horse cut from a banana leaf stalk and gallop, neighing loudly.', 'base_path_l', 5.2, 4.7, cat='race')
def _(s, t):
    ground(s, 'base_grass_l', 6); s.p('banana_clump', (0, .15), 40, .82)
    def h(k, c, i, p, hd): z = .02 * C(c, 2, .15); m = k.M.copy(); s.p('banana_horse', k.w((0, .02, -.055 + z)), hd, R=(4 * S(c, 2), 0, 0))
    walkers(s, t, 5.2, 1.85, 1.28, .50, ('Klae', 'Mali', 'Ko', 'Juk'), 'horse_run', .62, hold=h, hL=(.040, -.165, .415), hR=(-.035, -.120, .400))
@game('thok_thek', 'เดินโถกเถก / โก๋งเก๋ง', 'Bamboo stilts', 'Climb on the pegs of two bamboo poles and stride across the yard.', 'base_dirt_m', 11., 3.6, 'เหนือ อีสาน กลาง', cat='race', at=(0, 0, .5))
def _(s, t):
    ground(s, 'base_dirt_m', 4); _, _, tot = track(0, 1.10, .80); cyc = round(tot / .24)
    for i, nm in enumerate(('Thong', 'Suda', 'Ko')):
        u = t + i / 3; p, hd, _ = track(u, 1.10, .80); K0 = s.k(nm, 'stilt_walk', u * cyc, p, hd); s.items.pop(); P = {}
        for q, sg in (('L', 1), ('R', -1)): a = K0.sole(q); b = a + (K0.w((.030 * sg, -.112, 0)) - K0.w((0, 0, 0))); P[q] = b + [0, 0, -.268]
        s.k(nm, 'stilt_walk', u * cyc, p, hd, reach={q: P[q] + [0, 0, .715] for q in 'LR'})
        for q in 'LR': s.p('stilt', P[q], hd + 180)
@game('hoop', 'ตีลูกล้อ / กลิ้งวงล้อ', 'Hoop rolling', 'Run beside a hoop and keep it rolling with a short stick.', 'base_path_l', 5.4, 4.5, cat='race')
def _(s, t):
    ground(s, 'base_grass_l', 9); s.p('haystack', (0, .1), 0, .62); s.p('hen', (.75, .1), 60); s.p('chick', (.62, -.22), 100); s.p('chick', (.92, -.18), 20)
    _, _, tot = track(0, 1.85, 1.25); cyc = round(tot / .60)
    for i, nm in enumerate(('Ko', 'Suda', 'Klae')):
        u = t + i / 3; p, hd, _ = track(u, 1.85, 1.25); pw, hw, _ = track(u + .055, 1.85, 1.25); pw = pw + (np.array([math.sin(math.radians(hd - 90)), -math.cos(math.radians(hd - 90))]) * .02); K = s.k(nm, 'hoop_run', u * cyc, p, hd); r = .197; s.p('hoop_wheel', (*pw, r), hw, R=(-360 * round(tot / (2 * math.pi * r)) * -u, 0, 0)); top = np.array([*pw, r]) - np.array([math.sin(math.radians(hw)), -math.cos(math.radians(hw)), 0]) * .17 + [0, 0, .10]; c, F = K.fist('R'); s.seg('stick', c - (top - c) * .12, top, 1., .46)
@game('sack_race', 'วิ่งกระสอบ', 'Sack race', 'A sports-day favourite: stand inside a rice sack, hold the mouth and hop to the line.', 'base_path_l', 4.8, 4.4, cat='race', still=.14)
def _(s, t):
    ground(s, 'base_grass_l', 12); s.p('bunting', (0, 1.28, .34), 0, .62); [s.p('flag_pole', (1.243 * q, 1.29), 180 * (q < 0), .54) for q in (1, -1)]; [s.p('relay_post', (1.42 * q, -1.02), 0, .8) for q in (1, -1)]
    for i, n in enumerate(('Juk', 'Suda', 'Thong', 'Pia')):
        c = t * 14 + (.0, .42, .16, .62)[i]; k = hopu(c) % 14; f = min(k, 5) - max(0, min(k - 7, 5)); a = 90 * (max(0, min(k - 5, 2)) + max(0, min(k - 12, 2))) * (1 if i % 2 else -1); z = up(S(c)) * .11; p = ((i - 1.5) * .60, .78 - .345 * f + (0, .05, -.03, .02)[i])
        s.k(n, 'sack_hop', c, p, a); s.p('sack_worn', (*p, .002 + z), a, sc=1 - .10 * up(-S(c)))
@game('land_boat', 'แข่งเรือบก', 'Land-boat skis', 'A crew strapped to one pair of planks stamps in rhythm to move.', 'base_path_l', 4., 3.9, 'กลาง อีสาน', cat='race')
def _(s, t):
    ground(s, 'base_path_l', 5)
    for j, (y, ns, ph) in enumerate(((-.50, ('Juk', 'Mali', 'Ko'), 0.), (.52, ('Thong', 'Pia', 'Klae'), .5))):
        c = t * 4 + ph; a, b = up(S(c)) * .075, up(-S(c)) * .075; x0 = -.12 + .24 * j
        for sg, z in ((1, a), (-1, b)): s.p('ski', (x0, y + .092 * sg * 1, z), 90, sc=1.0)
        for i, nm in enumerate(ns):
            x = x0 + .54 - i * .50; d = dict(kL=(.026, 0, .026 + a), kR=(.026, 0, .026 + b), hip=(-.012 * S(c), 0, .012 + .008 * C(c, 2)), hipr=(6, -4 * S(c), 0), chest=(4, 0, 0), kLr=(0, 0, 0), kRr=(0, 0, 0)); s.k(nm, 'walk' if i == 0 else 'chain', c, (x, y), 90, .97, **d)
@game('areca_sled', 'ลากกาบหมาก', 'Areca-sheath sled', 'One child sits on a fallen palm sheath while a friend drags it along.', 'base_dirt_l', 6.4, 4.3, cat='race')
def _(s, t):
    ground(s, 'base_dirt_l', 14); s.p('croton', (-.12, .10), 0, .55); s.p('rock_a', (.32, .02), 40, .34); _, _, tot = track(0, 1.55, 1.05); cyc = round(tot / .55)
    for i, (a, b) in enumerate((('Thong', 'Mali'), ('Juk', 'Klae'))):
        u = t + i * .5; p, hd, _ = track(u, 1.55, 1.05); q, hq, _ = track(u - .118, 1.55, 1.05); hd2 = head_to(q, p); j = .5 * S(u * cyc, 2); K = s.k(b, 'run', u * cyc, p, hd, hR=(-.10, .115, .40), hL=(-.02, .125, .40), hsL='w', hsR='w', hipr=(16, 0, 6)); s.p('areca_sled', q, hd2, 1.05, R=(0, j, 0))
        s.k(a, 'sit', t * 2, (*(q + np.array([math.sin(math.radians(hd2)), -math.cos(math.radians(hd2))]) * -.10), .025), hd2, .97, kL=(-.03, -.215, .02), kR=(-.03, -.215, .02), nL=(.5, -.5, 1), nR=(.5, -.5, 1), kLr=(-14, 0, 6), kRr=(-14, 0, 6), hL=(.045, -.200, .200), hR=(-.045, -.200, .200), gL=.9, gR=.9, chest=(0, 2 * j, 0), face=dict(happy=1, mouth_open=1)); s.p('dust_puff', q - np.array([math.sin(math.radians(hd2)), -math.cos(math.radians(hd2))]) * .42, hd2, .6 + .5 * AW(u * cyc))
@game('three_legs', 'วิ่งสามขา', 'Three-legged race', 'A sports-day favourite: pairs tie their inner legs together and run as one.', 'base_path_l', 5.2, 4.3, cat='race')
def _(s, t):
    ground(s, 'base_grass_l', 15); s.p('relay_post', (0, 0)); _, _, tot = track(0, 1.40, .98); cyc = round(tot / .60); D = .172
    for i, (a, b) in enumerate((('Pia', 'Suda'), ('Ko', 'Thong'), ('Mali', 'Kaew'))):
        u = t + i / 3; p, hd, _ = track(u, 1.40, .98); sd = left(hd); c = u * cyc; A, B = clip_('run', c), clip_('run', c + .5); inn = np.array([D - .118, 0, 0]); A['kL'] = np.array(A['kL']) + inn; B['kR'] = np.array(B['kR']) + inn
        KA = s.k(a, A, 0, p - sd * D, hd, clavL=(0, 6, 0), hL=(.260, .030, .560), hsL='c', eL=(.4, 1, .3), hipd=0, hipr=(8, 0, 0), spine=(5, -5, 0)); KB = s.k(b, B, 0, p + sd * D, hd, hR=(-.260, .030, .560), hsR='c', eR=(-.4, 1, .3), hipr=(8, 0, 0), spine=(5, 5, 0)); f = (KA.sole('L') + KB.sole('R')) / 2; s.p('leg_tie', f + [0, 0, .085], hd, 1.05)
# ---- throwing, spinning, balls ----------------------------------------------------------------------------------------------------------------
def spinner(s, id, p, t, n, sc=1., tilt=7): s.p(id, p, 0, sc, R=R('z', 360 * (n // 6 + 1) * t) @ R('x', tilt) @ R('z', 360 * n * t))
@game('look_khang', 'ลูกข่าง', 'Wooden tops', 'Wind the cord, throw the top into the circle and keep it spinning longest.', 'base_dirt_m', 4.5, 3.3, cat='throw')
def _(s, t):
    ground(s, 'base_dirt_m', 17); s.p('ring_s'); a = t * 3; s.k('Juk', 'spin_cast', a, (-.78, -.30), head_to((-.78, -.30), (0, 0))); s.k('Klae', 'spin_cast', a + .40, (.82, -.18), head_to((.82, -.18), (0, 0))); s.k('Pia', 'squat', t * 2, (.12, .82), 180 + 180, look=(0, 0, 0)); spinner(s, 'top_one', (-.12, -.05, 0), t, 40, 1.35); spinner(s, 'top_one', (.16, .10, 0), t, 34, 1.35, 10); spinner(s, 'top_one', (.10, -.20, 0), t, 46, 1.2, 5)
    u = (a - .46) % 1
    if u < .26: s.p('top_one', arc((-.62, -.34, .34), (-.12, -.05, .02), u / .26, .05), 0, 1.3, R=(0, 25, u * 4000))
    else: s.p('top_one', (-.12, -.05, .02), 0, .001)
@game('look_khang_wo', 'ลูกข่างโว้', 'Humming tops', 'Wind the cord, snap it away and the slotted bamboo top sings "woooo".', 'base_dirt_s', 3.6, 2.7, cat='throw')
def _(s, t):
    ground(s, 'base_dirt_s', 18); K = s.k('Ko', 'squat', t * 2, (-.52, .22), head_to((-.52, .22), (0, -.1)), look=(0, -.1, .05), hR=(-.16, -.16, .50 + .02 * S(t, 2)), hsR='c', oR=((-.2, -1, .3), (1, 0, -.2)), gR=1, face=dict(happy=.9, mouth_open=.7)); c, F = K.fist('R'); s.hold(K, 'R', 'pull_grip', sc=1.25); e = c + F[:, 0] * .01; pts = [e + [.075 * math.sin(k * .55) + .020 * k / 12 * S(t, 3, .5 - k * .05) + .09 * smooth(9, 14, k), -.035 * math.sin(k * .42) - .05 * smooth(9, 14, k), -(e[2] - .014) * min(1, k / 11)] for k in range(15)]
    for a, b in zip(pts[:-1], pts[1:]): s.seg('string', a, b, 3.0)
    s.k('Mali', 'squat', t * 2 + .4, (.55, .20), head_to((.55, .20), (0, -.1)), look=(0, -.1, .05), hL=(.09, -.17, .62), hR=(-.09, -.17, .62), hsL='c', hsR='c', face=dict(mouth_o=1)); spinner(s, 'hum_top', (.02, -.12, 0), t, 36, 1.45, 6)
    for k in range(2): u = (t * 2 + k * .5) % 1; s.p('note_music', (.12 + .12 * math.sin(u * 6 + k), -.12, .30 + .42 * u), 0, .62 * math.sin(math.pi * u) + .01)
@game('marbles', 'ดีดลูกแก้ว', 'Marbles', 'Flick your marble from the line and knock the others out of the ring.', 'base_dirt_m', 4.2, 3.0, cat='throw')
def _(s, t):
    ground(s, 'base_dirt_m', 19); s.p('ring_s', (.10, -.06)); s.p('marbles', (.12, -.05), 0, 1.75); a = t * 3 % 1; s.k('Thong', 'squat_play', a, (-.72, -.12), head_to((-.72, -.12), (.10, -.06)), hR=(-.05, -.235, .085), look=(.1, 0, 0)); s.k('Klae', 'squat', t * 2, (.80, .22), head_to((.80, .22), (.1, -.06)), look=(.1, 0, 0)); s.k('Suda', 'squat', t * 2 + .5, (.16, .76), 0, look=(.1, 0, 0), hL=(.075, -.20, .33), hR=(-.05, -.24, .36), gR=.6, oR=((.1, -1, .1), (1, 0, -.4)), face=dict(mouth_open=.6))
    u = np.clip((a - .52) / .30, 0, 1); p = np.array([-.42, -.09, .018]) + np.array([.40, .02, 0]) * (1 - (1 - u) ** 2) * (a < .95); s.p('marble_one', p - [0, 0, .017], 0, 1.9)
@game('saba', 'เล่นสะบ้า', 'Saba seeds', 'Slide or flick a big saba seed to topple the standing row.', 'base_dirt_m', 4.4, 3.3, 'กลาง (มอญ) อีสาน', cat='throw')
def _(s, t):
    ground(s, 'base_dirt_m', 20); s.p('line_2m', (-.72, 0), 90, .6); s.p('saba', (.55, 0), 90, 1.35); a = t * 3 % 1; s.k('Mali', 'kneel', t * 2, (-.92, .10), 90, hR=lerp((-.07, -.20, .17), (-.07, -.27, .20), key(a, [(0, 0), (.3, -.5), (.42, 1), (.7, 0)])[()]), gR=.3, spine=(16, 0, 0), chest=(10, 0, 0), look=(.4, 0, 0), wear=None); s.k('Kaew', 'side_sit', t * 2, (.05, .72), 0, look=(.3, 0, 0)); s.k('Juk', 'kneel', t * 2, (1.02, -.42), head_to((1.02, -.42), (.4, 0)), look=(.5, 0, 0)); u = np.clip((a - .38) / .32, 0, 1); s.p('saba_one', (-.60 + 1.02 * (1 - (1 - u) ** 1.7), .03, .0), 0, .001 + 1.35 * smooth(0, .06, a) * (1 - smooth(.90, .97, a)), R=(0, 0, 500 * u))
@game('look_chuang', 'ลูกช่วง / โยนลูกช่วง', 'Luk chuang cloth ball', 'Two rows toss a knotted cloth ball; whoever is hit must sing or dance.', 'base_grass_l', 3.2, 4.4, cat='throw', still=0.36)
def _(s, t):
    ground(s, 'base_grass_l', 21); X = .92; A = [('Mali', -.62), ('Pia', 0.), ('Kaew', .66)]; B = [('Juk', -.62), ('Thong', 0.), ('Ko', .66)]; a = t * 2 % 1
    for i, (n, x) in enumerate(A): c = a + (.0 if i == 1 else .3); s.k(n, 'throw' if i == 1 else 'clap', c if i == 1 else t * 5, (-X, x), 90, look=(1.2, 0, .8))
    for i, (n, x) in enumerate(B): s.k(n, 'toss_up' if i == 1 else 'clap', a + .62 if i == 1 else t * 5 + .3, (X, x), -90, look=(-1.2, 0, .8))
    lo, hi = X - .20, X - .22; u = (a - .50) / .42; p = arc((-lo, .02, .64), (hi, 0, .52), np.clip(u, 0, 1), .62) if 0 <= u <= 1 else np.array([hi, 0, .52])
    if u < 0: v = a / .50; p = arc((hi, 0, .52), (-lo - .05, .06, .55), min(v / .60, 1), .5); w = smooth(.62, 1, v); p = p * (1 - w) + np.array([-lo, .02, .64]) * w
    s.p('cloth_ball', p - np.array([0, 0, .12]), 0, 1.65, R=(0, 220 * t * 4, 0))
@game('mon_son_pha', 'มอญซ่อนผ้า', 'Mon hides the cloth', 'Sing in a circle while the Mon drops a twisted cloth behind somebody; if you find it, chase the Mon round the circle.', 'base_dirt_l', 11.4, 4.2, cat='circle')
def _(s, t):
    ground(s, 'base_grass_l', 22); P = ring(6, .85, .26); N = ('Pia', 'Juk', 'Mali', 'Klae', 'Suda', 'Kaew')
    for i, (p, n) in enumerate(zip(P, N)): s.k(n, 'sit', t * 4 + i * .17, p, head_to(p, (0, 0)), 1., **clapsit(t * 16 + i * .1))
    q, h, tot = track(t * 2, 1.42, 1.32); K = s.k('Thong', 'run', t * 2 * round(tot / .56), q, h, look=(0, 0, .3), lk=.5, hR=(-.10, .09, .40), hsR='c', gR=1); c, F = K.fist('R'); g = np.r_[np.array(P[4]) / .85 * 1.19, .012]; u = (t * 2 - .708) % 2 / 2; w = smooth(0, .035, u) * (1 - smooth(.465, .5, u)); a = h + (((-40 - h + 180) % 360) - 180) * w; s.p('twisted_cloth', lerp(c + np.array([0, 0, -.02]), g, w) + [0, 0, .10 * math.sin(math.pi * w)], a, 1.15, R=(0, 62 * (1 - w), 90 * (1 - w))); s.p('note_music', (0, 0, .42 + .06 * S(t, 6)), 0, .8)
def clapsit(c): o = .5 + .5 * C(c); return dict(hL=(.02 + .05 * o, -.185, .56), hR=(-.02 - .05 * o, -.185, .56), hsL='c', hsR='c', eL=(1, .2, -.6), eR=(-1, .2, -.6), oL=((-.1, -.6, .8), (-1, 0, 0)), oR=((.1, -.6, .8), (1, 0, 0)), gL=.02, gR=.02, face=dict(happy=1, mouth_open=.8))
@game('mai_hueng', 'ไม้หึ่ง', 'Mai hueng (tip-cat)', 'Flip a short stick from a hole and strike it as far as you can.', 'base_dirt_l', 3.6, 4.1, cat='throw', still=0.41, no=('banana_clump', 'bamboo_clump', 'sugar_cane'))
def _(s, t):
    ground(s, 'base_dirt_l', 23); a = t * 2 % 1; s.p('mud_bowl', (-.98, -.12), 0, .36); K = s.k('Ko', 'swing_stick', a, (-.90, .10), 78, hL=None, gR=1); s.hold(K, 'R', 'stick', sc=1.25); s.k('Juk', 'cheer', a * 1 + .3, (1.05, .30), -100, look=(0, 0, .9)); s.k('Suda', 'cheer', a + .55, (.95, -.55), -65, look=(0, 0, .9)); s.k('Kaew', 'clap', t * 6, (.46, .98), 6, look=(0, 0, .9)); u = np.clip((a - .60) / .40, 0, 1); p = arc((-.62, -.06, .32), (.78, -.10, .60), u, 1.05) if a > .60 else lerp((-.78, -.12, .03), (-.64, -.06, .34), smooth(.42, .60, a)); s.p('twig', p, 0, .001 + 2.7 * smooth(0, .05, a) * (1 - smooth(.95, .99, a)), R=(0, 900 * u + 40, 20))
@game('ling_ching_ball', 'ลิงชิงบอล', 'Monkey in the middle', 'A school-yard favourite: two throwers keep the ball away from the "monkey" between them.', 'base_grass_l', 3.2, 4.0, cat='throw', still=0.265)
def _(s, t):
    ground(s, 'base_grass_l', 24); a = t % 1; f = a < .5; b = (a * 2) % 1; X = .98; x = -X + .20 if f else X - .20; u = np.clip((b - .22) / .62, 0, 1); p = arc((x, 0, .62), (-x, 0, .62), u, .92); s.p('toy_ball', p, 0, 1., R=(0, 360 * t * 3, 20))
    def th(ph): e = key(ph, [(0, .15), (.08, -1.), (.15, 1.), (.26, .1), (.42, .6), (.5, .8), (.58, .15), (.9, .15)])[()]; g, w = up(e), up(-e); return dict(hip=(0, 0, -.02), hipr=(4 * g - 4 * w, 0, 0), spine=(4 * g - 6 * w, 0, 0), hL=lerp((.08, -.17, .55), (.09, -.19, .74), g) if e >= 0 else lerp((.08, -.17, .55), (.09, -.06, .80), w), hR=lerp((-.08, -.17, .55), (-.09, -.19, .74), g) if e >= 0 else lerp((-.08, -.17, .55), (-.09, -.06, .80), w), hsL='c', hsR='c', oL=((-.1, -.5, 1), (-.6, -.7, 0)), oR=((.1, -.5, 1), (.6, -.7, 0)), gL=.15, gR=.15, kL=(.03, -.05, 0), kR=(.03, .05, 0), kLr=(0, 0, 10), kRr=(0, 0, 10), face=dict(mouth_open=g))
    s.k('Pia', th(a), 0, (-X, 0), 78, look=p); s.k('Thong', th(a + .5), 0, (X, 0), -78, look=p); s.k('Juk', 'cheer', b + .72, (.14 * S(t), .04), -24 * math.tanh(3 * S(t)) / math.tanh(3), look=p)
@game('horse_ball', 'ขี่ม้าโยนบอล', 'Horseback ball toss', 'Riders on friends\' backs throw a ball around; a drop makes them the horses.', 'base_grass_l', 4., 4.3, cat='throw', at=(0, 0, .55), still=0.167)
def _(s, t):
    ground(s, 'base_grass_l', 25); a = t % 1; P = [(-1.12, -.22), (1.12, -.22), (.05, 1.02)]; H = [68, -62, 38]; N = [('Thong', 'Mali'), ('Ko', 'Klae'), ('Juk', 'Pia')]; k = int(a * 3) % 3; b = a * 3 % 1
    def ht(i): f = fwd(H[i]); return np.array([P[i][0] + .16 * f[0], P[i][1] + .16 * f[1], 1.06])
    q = arc(ht(k), ht((k + 1) % 3), np.clip((b - .15) / .7, 0, 1), .42)
    for i, (c, r) in enumerate(N):
        d = np.linalg.norm(q - ht(i)); g = float(np.clip(1.25 - d / .55, 0, 1)); hd = lambda x: tuple(lerp((x * .070, -.215, .52), (x * .085, -.150, .86), g)); rider(s, c, r, t * 5 + i * .3, P[i], H[i], q, True, hL=hd(1), hR=hd(-1), oL=((-.3, -1, .2 + g), (-.5 * g, -.3 * g, -1 + g * 1.2)), oR=((.3, -1, .2 + g), (.5 * g, -.3 * g, -1 + g * 1.2)))
    s.p('toy_ball', q, 0, .92, R=(0, 720 * t, 20))
def rider(s, carrier, ridr, c, p, h, look=None, stand=False, **ov):
    """Piggyback pair: the carrier leans in with hands under the knees, the rider sits high enough that both faces read."""
    K = s.k(carrier, 'carry_back', c, p, h, 1.04, hL=(.150, .035, .455), hR=(-.150, .035, .455), head=(-22, 0, 0), **(dict(kL=(.03, -.03, 0), kR=(.03, .03, 0), kLr=(0, 0, 10), kRr=(0, 0, 10)) if stand else {})); H = K.w((0, .128, .40 + .007 * C(c, 2, .1))); return K, s.k(ridr, 'ride_back', c, (H[0], H[1], H[2] - .225), h, .92, look=look, **{**dict(hL=(.075, -.215, .440), hR=(-.075, -.215, .440)), **ov})
@game('takraw_wong', 'ตะกร้อวง', 'Circle takraw', 'Keep the rattan ball in the air with feet, knees and head.', 'base_dirt_l', 3.6, 3.9, cat='ball', still=0.125)
def _(s, t):
    ground(s, 'base_dirt_l', 26); P = ring(4, .92, .10, .76); N = ('Juk', 'Thong', 'Ko', 'Klae'); k = int(t * 4) % 4; b = t * 4 % 1; o = [0, 2, 1, 3]; f = lambda i: np.array([*(np.array(P[o[i % 4]]) * .70), .34]); q = arc(f(k), f(k + 1), b, 1.02); s.p('takraw', q - np.array([0, 0, .105]), 0, 1.6, R=(700 * t, 360 * t, 0))
    for j, (p, n) in enumerate(zip(P, N)): c = (t - (o.index(j)) / 4) % 1; ph = .5 + c * 4 if c < .14 else .5 + (c - 1) * 4 if c > .87 else None; s.k(n, 'kick' if ph is not None else 'idle', ph if ph is not None else t * 2 + j * .2, p, head_to(p, (0, 0)) + (18 if ph is not None else 0), look=q, **({} if ph is not None else dict(hL=(.17, -.05, .47), hR=(-.17, -.05, .47), hip=(0, 0, -.02 + .012 * S(t, 6, j * .3)), kL=(.03, 0, 0), kR=(.03, 0, 0))))
@game('takraw_loop', 'ตะกร้อลอดห่วง', 'Hoop takraw', 'Teams kick the ball up through three hanging rings for points.', 'base_dirt_l', 3.4, 4.2, cat='ball', at=(0, 0, .75), still=0.1)
def _(s, t):
    ground(s, 'base_dirt_l', 27); s.p('takraw_ring_high', (-.62, .10)); a = t * 2 % 1; q = arc((.42, -.42, .30), (0, .10, 1.62), min(a / .45, 1), .30) if a < .45 else lerp((0, .10, 1.62), (0, .10, .78), ((a - .45) / .20) ** 1.6) if a < .65 else arc((0, .10, .78), (.42, -.42, .30), (a - .65) / .35, .15); s.p('takraw', q - np.array([0, 0, .065]), 0, 1., R=(720 * t, 0, 0))
    s.k('Thong', 'kick', a + .5, (.62, -.48), head_to((.62, -.48), (0, 0)) + 16, look=q); s.k('Ko', 'cheer', t * 4, (.75, .75), head_to((.75, .75), (0, 0)), look=q); s.k('Pia', 'clap', t * 6, (-1.15, -.55), head_to((-1.15, -.55), (0, 0)), look=q)
@game('sepak_takraw', 'ตะกร้อข้ามตาข่าย', 'Net takraw', 'Two sides volley the rattan ball over a net without using hands.', 'base_dirt_l', 3.2, 4.4, cat='ball', still=0.25)
def _(s, t):
    ground(s, 'base_dirt_l', 28); s.p('takraw_net', (0, 0), 0, .92); f = t < .5; b = t * 2 % 1; x = -1.0 if f else 1.0; q = arc((x, -.28, .30), (-x, -.28 , .30), b, 1.15); s.p('takraw', q - np.array([0, 0, .065]), 0, 1.05, R=(0, 720 * t, 0)); kc = lambda c: (.5 + c * 2.2) if c < .2 else (.5 + (c - 1) * 2.2) if c > .8 else None
    for n, px, c in (('Klae', -1.22, t % 1), ('Juk', 1.22, (t + .5) % 1)): ph = kc(c); s.k(n, 'kick' if ph is not None else 'idle', ph if ph is not None else t * 2, (px, -.30), 90 if px < 0 else -90, look=q, **({} if ph is not None else dict(hL=(.17, -.05, .47), hR=(-.17, -.05, .47))))
    s.k('Ko', 'idle', t * 2, (-.75, .72), 70, look=q, hL=(.17, -.05, .47), hR=(-.17, -.05, .47)); s.k('Suda', 'idle', t * 2 + .3, (.80, .72), -70, look=q, hL=(.17, -.05, .47), hR=(-.17, -.05, .47))
@game('slingshot', 'หนังสติ๊ก', 'Slingshot', 'Shoot clay pellets at a row of targets on a stump.', 'base_dirt_l', 3., 3.9, cat='throw', still=0.27)
def _(s, t):
    ground(s, 'base_dirt_l', 29); s.p('tree_stump', (1.35, .30), 20); a = t % 1; KY = [(0, 0), (.45, 1), (.62, 1), (.645, 0), (.9, 0)]
    for n, p, ph in (('Thong', (-1.15, -.25), 0), ('Klae', (-.85, .75), .5)):
        r = key(a + ph, KY)[()]; h = head_to(p, (1.35, .30)); K = s.k(n, 'idle', t, p, h, hL=(.030, -.240, .640), hR=(.004, -.150 + .125 * r, .735 + .012 * r), hsL='c', hsR='c', eL=(1, .1, -.6), eR=(-1, .5, .3), oL=((-.3, -1, .1), (-1, .3, 0)), oR=((.35, -1, .1), (1, .2, 0)), gL=1, gR=.8, kL=(.02, -.09, 0), kR=(.02, .07, 0), kRr=(0, 0, 35), hipr=(0, 0, -20), chest=(0, 0, 0), look=(1.35, .3, .4), face=dict(squint=.9 * r))
        c = K.fist('L')[0]; z = np.array([0, 0, 1.]); F = c + z * .106; d = K.fist('R')[0] - F; y = nz(d - z * (d @ z)); x = nz(np.cross(y, z)); s.items.append(('p', 'slingshot_held', M4(np.stack([x, y, z], 1), c, [1.15, max(np.linalg.norm(d) / .172, .25), 1.15])))                       # the pouch stretches exactly to the drawing hand
        if ph == 0: u = np.clip((a - .64) / .20, 0, 1); s.p('pebble_one', arc(F, (1.2, .2, .40), u, .05), 0, 1. if 0 < u < 1 else .001)
    s.p('smash_pot_small', (1.27, .22, .30), 0, 1., R=(0, 14 * S(a, 3) * math.exp(-a * 4), 0)); s.p('smash_pot_small', (1.42, .40, .30), 40, .85)
# ---- ground games ---------------------------------------------------------------------------------------------------------------------------------
@game('mak_kep', 'หมากเก็บ', 'Mak kep (jackstones)', 'Toss one stone, sweep up the others and catch it before it lands.', 'base_deck', 3., 2.4, cat='ground', at=(0, 0, .25), still=0.13)
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); a = t * 2 % 1; q = arc((-.14, -.17, .26), (-.14, -.17, .26), min(a / .72, 1), .42); K = s.k('Mali', 'side_sit', t, (-.50, .10), 66, look=q if a < .7 else (-.1, -.1, .1), hR=lerp((-.07, -.27, .28), (-.08, -.285, .150), key(a, [(0, 0), (.25, 1), (.45, 1), (.65, 0)])[()]), oR=((0, -1, -.1), (0, 0, 1 if a > .6 or a < .1 else -1)), gR=.35, spine=(12, 0, 0), chest=(6, 0, 0)); s.p('pebble_one', q, 0, 1.5, R=(400 * a, 0, 0))
    for k, (x, y) in enumerate(((-.14, -.08), (-.06, .06), (.02, -.11), (-.17, .07))): s.p('pebble_one', (x, y, .028), 60 * k, 1.35)
    s.k('Pia', 'sit', t, (.48, .20), -62, look=q); s.k('Suda', 'side_sit', t + .4, (.06, .60), 0, .97, look=q)
@game('mak_kep_mai', 'หมากเก็บไม้ / หมากตะเกียบ', 'Pick-up sticks with a lime', 'Ten sticks and one lime: throw the lime up, grab the right number of sticks, catch it again.', 'base_deck', 3., 2.4, cat='ground', at=(0, 0, .25), still=0.13)
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); a = t * 2 % 1; q = arc((.20, -.16, .26), (.20, -.16, .26), min(a / .7, 1), .42); s.p('pick_sticks', (-.02, -.07, .012), 12, 1.75); s.p('lime_one', q, 0, 1.25); s.k('Kaew', 'side_sit', t, (.52, .04), -76, look=q, hR=lerp((-.07, -.27, .28), (-.05, -.29, .15), key(a, [(0, 0), (.25, 1), (.45, 1), (.65, 0)])[()]), gR=.4, spine=(12, 0, 0), chest=(6, 0, 0)); s.k('Aisha', 'side_sit', t + .5, (-.46, .22), 60, look=q)
@game('i_tak', 'อีตัก', 'I tak (scoop the seeds)', 'Scoop tamarind seeds with a folded leaf without moving the rest.', 'base_deck', 3., 2.3, cat='ground', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); s.p('itak', (0, -.05, .012), 0, 1.3); s.k('Suda', 'sit_play', t * 2, (-.40, .10), 70, look=(0, -.08, .12)); s.k('Klae', 'sit', t, (.46, .12), -64, look=(0, -.08, .12)); s.k('Pia', 'kneel', t + .3, (.02, .58), 0, look=(0, -.05, .15))
@game('kam_thai', 'กำทาย', 'Guess the fist', 'How many seeds are hidden in the closed fist?', 'base_deck', 3.6, 2.3, cat='ground', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); z = .02 * S(t, 6)
    for k, (x, y) in enumerate(((.02, -.13), (.09, -.08), (-.05, -.09), (.05, -.20), (-.02, -.21), (.13, -.16))): s.p('seed_one', (x, y, .014), 67 * k, 2.3)
    s.k('Juk', 'sit', t, (-.44, .10), 72, hR=(-.040, -.250, .40 + z), hL=(.10, -.16, .24), oL=((-.2, -1, 0), (0, 0, -1)), oR=((.2, -1, 0), (0, 0, -1)), gL=.3, gR=1, face=dict(happy=1, mouth_open=.6)); s.k('Mali', 'sit', t + .3, (.46, .14), -66, look=(-.15, .05, .42), hR=(-.03, -.235, .43 + .015 * S(t, 3)), oR=((.1, -1, .1), (1, 0, -.4)), gR=.6, face=dict(mouth_o=.6 * up(S(t, 2)))); s.k('Aisha', 'side_sit', t, (.02, .60), 0, look=(-.1, 0, .35))
@game('pao_kop', 'เป่ากบ', 'Pao kop (blow the bands)', 'Blow a rubber band until it lands on your rival\'s band.', 'base_deck', 3., 2.1, cat='ground', at=(0, 0, .2))
def _(s, t):
    s.p('base_deck'); a = t * 2 % 1; u = smooth(.35, .60, a) * (1 - smooth(.90, 1., a)); s.p('band_one', (.045 - .07 * u, .0 + .02 * u, .004 + .05 * math.sin(math.pi * min(u, 1))), 0, 1.25); s.p('band_one', (-.055, .015, .004), 40, 1.25); s.p('rubber_bands', (.05, -.42, 0), 20); s.p('rubber_bands', (-.30, .42, 0), 110, .9)
    for n, x, h, ph in (('Thong', .36, -90, 0), ('Ko', -.38, 90, .5)): b = key(a + ph, [(0, 0), (.30, 0), (.40, 1), (.55, 1), (.7, 0)])[()]; s.k(n, 'lie_shout', t * 2 + ph, (x, 0), h, look=(0, 0, .02), face=dict(mouth_o=b, squint=.5 * b, happy=.4 * (1 - b)), head=(-10, 0, 0))
@game('band_jump', 'กระโดดหนังยาง', 'Rubber-band jump', 'Clear a band rope held at ankle, waist, shoulder, then overhead.', 'base_dirt_m', 3., 3.4, cat='jump')
def _(s, t):
    ground(s, 'base_dirt_m', 33); z = .335; KL = s.k('Mali', 'idle', t, (-.86, .10), 90, hR=(-.06, -.21, .40), oR=((.4, -1, -.1), (.6, 0, -1)), gR=1, look=(0, 0, .7)); KR = s.k('Kaew', 'idle', t + .4, (.86, .10), -90, hL=(.06, -.21, .40), oL=((-.4, -1, -.1), (-.6, 0, -1)), gL=1, look=(0, 0, .7)); a, b = KL.fist('R')[0], KR.fist('L')[0]; d = np.linalg.norm(b - a); s.p('band_line', (a + b) / 2, 0, 1., R=np.stack([(b - a) / d * d / 1.6, [0, 1, 0], [0, 0, 1]], 1)); c = t * 2 % 1; h = up(S(c)); y = .52 - .84 * smooth(.02, .48, c) if c < .5 else -.32; f = t < .5
    yy = lerp(.55, -.45, smooth(.0, .5, c))[()] if f else lerp(-.45, .55, smooth(.0, .5, c))[()]; s.k('Pia', 'jump', c, (0.02, yy, .20 * h + .05 * up(math.sin(math.pi * np.clip((c - .62) / .33, 0, 1)))), (0 if (f and c < .55) or (not f and c >= .55) else 180) if False else (0 if f else 180) + 180 * smooth(.62, .95, c), kL=(.03, -.10 * h, .10 * h + .15 * h), kR=(.02, .05, .06 * h + .15 * h))
@game('rope_jump', 'กระโดดเชือก', 'Long-rope skipping', 'Two friends turn the rope while others jump in, singing.', 'base_dirt_l', 3.6, 3.9, cat='jump', at=(0, 0, .5))
def _(s, t):
    ground(s, 'base_dirt_l', 34); n = 4; c = t * n; KL = s.k('Thong', 'rope_turn', c, (-1.40, 0), 90, look=(0, 0, .5)); KR = s.k('Suda', 'rope_turn', -c + .5, (1.40, 0), -90, look=(0, 0, .5), hR=(-.105 - .062 * S(c), -.205, .505 + .070 * C(c))); a, b = KL.fist('R')[0], KR.fist('R')[0]; m = (a + b) / 2; d = b - a; L = np.linalg.norm(d); x = d / L; th = 2 * math.pi * c; dn = np.array([0, -math.sin(th), math.cos(th)]) * -1; dn = nz(dn - (dn @ x) * x) * -1; s.p('rope_arc', m, 0, 1., R=np.stack([x * L / 2.2, np.cross(-dn, x), -dn * 1.04 * (.86 if dn[2] < 0 else 1.18)], 1))
    for nm, px, ph in (('Juk', -.32, 0), ('Pia', .32, 0)): s.k(nm, 'jump', c + .78, (px, 0), 0 if px < 0 else 0)
    s.k('Ko', 'clap', t * 6, (.2, 1.15), 0)
@game('chak_ka_yoe', 'ชักเย่อ', 'Tug of war', 'Two teams pull until the centre cloth crosses the line.', 'base_path_l', 3.6, 4.6, cat='team')
def _(s, t):
    ground(s, 'base_path_l', 35); d = .05 * S(t, 1) + .015 * S(t, 6); s.p('line_2m', (0, 0), 90, .45); z = .505; s.p('tug_line', (d, 0, z), 0, 1.18)
    for i, (n, x) in enumerate((('Juk', -.55), ('Thong', -1.08), ('Pia', -1.61))): tugger(s, n, x + d, 1, t * 3 + i * .12, z)
    for i, (n, x) in enumerate((('Klae', .55), ('Ko', 1.08), ('Mali', 1.61))): tugger(s, n, x + d, -1, t * 3 + .5 + i * .12, z)
    s.k('Suda', 'cheer', t * 4, (.0, 1.12), 0, look=(0, 0, .5))
def tugger(s, n, x, sg, c, z, y=0.): p = S(c); s.k(n, 'tug', c, (x - sg * .02, y - sg * .0), 90 * sg, reach={'L': (x + sg * .055, y, z), 'R': (x - sg * .055, y, z)}, oL=((-1, -.15, 0), (0, .3, -1)), oR=((1, -.15, 0), (0, .3, -1)), hip=(0, .115 + .020 * p, -.085 - .008 * p))
@game('wing_priao', 'วิ่งเปี้ยว', 'Wing piao relay chase', 'Two relay teams chase each other round two posts; tag the runner ahead with the cloth.', 'base_dirt_l', 4.6, 4.7, cat='team')
def _(s, t):
    ground(s, 'base_grass_l', 36); PX = .98; RX, RY = 1.42, .66; s.p('relay_post', (-PX, 0)); s.p('relay_post', (PX, 0), 20); _, _, tot = track(0, RX, RY); cy = round(tot / .60)
    for i, (n, cl) in enumerate((('Juk', 'red'), ('Suda', 'blue'))): p, h, _ = track(t + i * .5, RX, RY); K = s.k(n, 'run', t * cy + i * .3, p, h, gR=1); c, F = K.fist('R'); s.p(f'held_cloth_{cl}', c, h, 1.35, R=(50 + 14 * S(t, cy), 0, 0))
    for n, x, y, k in (('Klae', -1.82, .22, 0), ('Mali', -2.18, .40, .3), ('Thong', 1.82, .22, .5), ('Pia', 2.18, .40, .8)): s.k(n, 'cheer', t * 5 + k, (x, y), 62 if x < 0 else -62, look=(0, 0, .6))        # each team queues behind its own post
@game('tang_te', 'ตั้งเต', 'Hopscotch (tang te)', 'Throw a tile, hop through the boxes on one foot and pick it up.', 'base_dirt_m', 10.4, 3.2, cat='jump')
def _(s, t):
    ground(s, 'base_dirt_l', 37); s.p('tangte_chalk', (0, -.10), 90, 1.25); s.p('tile_marker', (-.75, -.10, .004), 20, 1.3); c = t * 16; k = int(c); f = c - k; X = [1.05, .75, .42, .10, -.22, -.55, -.86, -1.12]; e = np.clip(f / .5, 0, 1); q = X + X[::-1]; x = q[k] + (q[(k + 1) % 16] - q[k]) * e; w = smooth(0, .5, f); hd = -90 + (180 * w if k == 7 else 180 if 7 < k < 15 else 180 + 180 * w if k == 15 else 0); s.k('Suda', 'hop', f, (x, -.10), hd)
    s.k('Aisha', 'clap', t * 8, (.75, .95), 10, look=(x, -.1, .5)); s.k('Ko', 'idle', t * 2, (1.62, -.05), -90, look=(x, -.1, .5))
# ---- board games --------------------------------------------------------------------------------------------------------------------------------------
def board(s, id, t, A, B, sc=1.35, z=.012, on='mat', rz=0, C_=None, h=.0):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); s.p(id, (0, -.10, z + h), rz, sc); a = t * 2 % 1; mv = lambda ph: key(a + ph, [(0, 0), (.2, 0), (.4, 1), (.55, 1), (.75, 0)])[()]
    for (n, x, h_), ph in ((A, 0.), (B, .5)): m = mv(ph); q = (x * .92, .20); s.k(n, 'sit', t + ph, q, head_to(q, (0, -.10)), look=(0, -.10, .16), lk=.7, hR=lerp((-.105, -.150, .22), (-.02, -.285, .20 + h), m), oR=((.1, -1, -.35), (0, .3, -1)), gR=.35, spine=(6 + 8 * m, 0, 0), chest=(3 + 5 * m, 0, 0))
    if C_: s.k(C_, 'side_sit', t, (.0, .60), 0, look=(0, -.1, .2), lk=.6)
@game('mak_ruk', 'หมากรุกไทย', 'Makruk (Thai chess)', 'Thai chess with Khun, Met, Khon, Ma, Ruea and cowrie-shell pawns.', 'base_deck', 4., 2.3, cat='board', at=(0, 0, .25))
def _(s, t): board(s, 'makruk_set', t, ('Juk', -.50, 90), ('Thong', .50, -90), rz=90, C_='Pia')
@game('mak_hot', 'หมากฮอส', 'Makhos (Thai checkers)', 'Jump diagonally and capture on the green-and-cream board.', 'base_deck', 4., 2.3, cat='board', at=(0, 0, .25))
def _(s, t): board(s, 'makhos_set', t, ('Klae', -.50, 90), ('Suda', .50, -90), rz=90)
@game('mak_khum', 'หมากขุม', 'Mak khum (mancala)', 'Sow seeds round a boat-shaped board with seven pits a side.', 'base_deck', 4., 2.4, 'ใต้', cat='board', at=(0, 0, .25))
def _(s, t): board(s, 'mak_khum', t, ('Aisha', -.46, 90), ('Kaew', .46, -90), 1.15, rz=90, C_='Ko')
@game('suea_kin_mu', 'เสือกินหมู / เสือตกถัง', 'Tigers and pigs', 'A few tigers hunt a herd of pigs on a drawn board.', 'base_dirt_s', 4., 2.3, cat='board', at=(0, 0, .22))
def _(s, t):
    ground(s, 'base_dirt_s', 38); s.p('tiger_pig_board', (0, -.02, .0), 0, 1.5); a = t * 2 % 1; mv = lambda ph: key(a + ph, [(0, 0), (.2, 0), (.4, 1), (.55, 1), (.75, 0)])[()]
    for n, x, h, ph in (('Ko', -.48, 90, 0), ('Juk', .48, -90, .5)): m = mv(ph); s.k(n, 'squat', t + ph, (x, .14), h * .76, look=(0, -.02, .12), hR=lerp((-.075, -.185, .305), (-.02, -.300, .17), m), spine=(12 + 10 * m, 0, 0), chest=(6 + 8 * m, 0, 0))
    s.k('Mali', 'side_sit', t, (.02, .62), 0, look=(0, 0, .05))
@game('chung_nang', 'จูงนางเข้าห้อง', 'Lead the lady home', 'Throw cowries to move round the spiral and be first to lead the lady to her room.', 'base_deck', 4., 2.3, cat='board', at=(0, 0, .25))
def _(s, t): board(s, 'chung_nang_sheet', t, ('Mali', -.48, 90), ('Pia', .48, -90), 1.45, C_='Klae'); s.p('cowries', (.16, -.40, .012), 20, 1.7)
# ---- contests and sport ------------------------------------------------------------------------------------------------------------------------------
def gloves(s, K, c):
    for q in 'LR': p, F = K.fist(q); f = F[:, 0]; z = F[:, 2]; s.p(f'glove_{c}_{q}', p, 0, 1.28, R=np.stack([f, np.cross(z, f), z], 1))
    for q in 'LR': s.wear(K, f'prajiad_{q}', f'arm.{q}')                          # armbands stay on; the mongkhon comes off before sparring
def longboat_crew(s, c, y0, crew, caller, steer, X=-1.16, gap=.40, wl=-.044, wake=True):
    """A racing long-boat heading -x: caller in the bow facing the crew, paddlers, steersman with the long stern sweep."""
    b = .018 * C(c) * 2; s.p('long_boat', (b, y0, -.078 + .010 * S(c)), -90, 1.0, R=(.45 * S(c), 0, 0))
    for i, n in enumerate(crew):
        x = X + .34 + i * gap + b; q = 1 if i % 2 else -1; m = dict(kL=(-.055, -.19, 0), kR=(-.055, -.19, 0), nL=(.6, -.5, 1), nR=(.6, -.5, 1), kLr=(0, 0, 0), kRr=(0, 0, 0)); cc = C(c); a = S(c)
        if q > 0: arms = dict(hL=(.130, -.165 - .05 * cc, .345 + .035 * a), hR=(-.015, -.150 - .05 * cc, .560 + .03 * a), oL=((-.4, -1, -.2), (-.9, .3, 0)), oR=((1, -.5, .2), (0, .3, -1)), eL=(1, .3, -.3), eR=(-1, .1, .1), hipr=(8 + 8 * cc, 0, 6), spine=(6 + 7 * cc, 0, 4), head=(-10 - 10 * cc, 0, -6))
        else: arms = {}
        K = s.k(n, 'row', c, (x, y0, .062 + .010 * a), -90, .92, **m, **arms); lo, hi = ('L', 'R') if q > 0 else ('R', 'L'); A, B = K.fist(hi)[0], K.fist(lo)[0]; d = nz(B - A); s.p('paddle_held', A + d * .39, 0, 1.06, R=aim(d, (1, 0, 0)))
    s.k(caller, 'clap', c, (X - .20 + b, y0, .065 + .010 * S(c)), 90, .92, hip=(0, 0, .010 * C(c, 2)), spine=(8 * C(c), 0, 0), kL=(.0, -.05, 0), kR=(.0, .05, 0), look=(1, y0, .5), face=dict(mouth_open=1., happy=.6))
    x = X + .34 + len(crew) * gap + .12 + b; K = s.k(steer, 'idle', c * .5, (x, y0, .065 + .010 * S(c)), -90, .94, hL=(.105, .040, .45), hR=(.015, -.140, .61), oL=((.2, -.6, -.6), (-1, 0, 0)), oR=((.9, -.5, 0), (0, .3, -1)), eL=(1, .4, 0), eR=(-1, .2, -.2), hsL='c', hsR='c', gL=1, gR=1, kL=(.0, .06, 0), kR=(.0, -.06, 0), look=(-1.5, y0, .7)); A, B = K.fist('R')[0], K.fist('L')[0]; d = nz(nz(B - A) + np.array([.30, 0, -.30])); s.p('paddle_held', B + d * .24, 0, [1.05, 1.05, 1.60], R=aim(d, (0, 1, 0))); e = B + d * ((B[2] - wl) / -d[2])
    if wake: s.p('foam_ring', (e[0], e[1], wl + .002), 30, .085 + .02 * up(S(c, 1, .1)))
    if wake: s.p('boat_wake', (b * .6, y0, wl), -90, [1 + .05 * S(c, 1, .2), 1 + .008 * S(c), 1])
@game('muay_thai', 'มวยไทย (เด็ก)', 'Kids\' Muay Thai', 'Wai khru in the mongkhon, then take it off for friendly sparring in gloves.', 'base_dirt_m', 3., 3.2, cat='contest')
def _(s, t):
    ground(s, 'base_dirt_m', 40); s.p('ring_l', (0, 0), 0, .98); d = .03 * S(t, 2); A = s.k('Juk', 'box_guard', t * 2, (-.36 + d, -.05), 78); B = s.k('Thong', 'box_guard', t * 2 + .5, (.36 + d, -.05), -78); gloves(s, A, 'red'); gloves(s, B, 'blue'); s.k('Klae', 'cheer', t * 4, (-.55, 1.0), 20, look=(0, 0, .6)); s.k('Suda', 'cheer', t * 4 + .4, (.60, 1.0), -20, look=(0, 0, .6))
@game('muay_tap_chak', 'มวยตับจาก', 'Nipa-leaf boxing', 'Two blindfolded boxers listen for rustling dry leaves to find each other.', 'base_dirt_l', 3.6, 3.9, 'ใต้ กลาง', cat='contest')
def _(s, t):
    ground(s, 'base_dirt_l', 41); s.p('nipa_ring'); A = s.k('Ko', 'blind_walk', t * 3, (-.38, -.12), 60 + 14 * S(t), hR=lerp((-.06, -.13, .62), (-.02, -.27, .66), up(S(t, 2))), oR=((.2, -1, .2), (1, 0, -.4)), oL=((-.2, -1, .2), (-1, 0, -.4)), gL=1, gR=1); B = s.k('Klae', 'blind_walk', t * 3 + .5, (.38, .16), -70 + 14 * S(t, 1, .3), hL=lerp((.06, -.13, .62), (.02, -.27, .66), up(-S(t, 2))), oL=((-.2, -1, .2), (-1, 0, -.4)), oR=((.2, -1, .2), (1, 0, -.4)), gL=1, gR=1)
    for K, c in ((A, 'red'), (B, 'blue')):
        for q in 'LR': p, F = K.fist(q); f, z = F[:, 0], F[:, 2]; s.p(f'glove_{c}_{q}', p, 0, 1.28, R=np.stack([f, np.cross(z, f), z], 1))
        s.wear(K, 'blindfold_worn')
@game('muay_thale', 'มวยทะเล', 'Sea boxing', 'Sit on a pole over the water and box until someone falls in.', 'base_water_m', 3.4, 3.7, 'ชายทะเล', cat='contest', at=(0, 0, .55))
def _(s, t):
    s.p('base_water_m'); s.p('sea_boxing', (0, 0, -.15), 0, 1.); w = 7 * S(t, 2); mk = lambda n, x, h, ph, c: (lambda K: gloves(s, K, c))(s.k(n, 'box_guard', t * 2 + ph, (x, 0, .325), h, .96, hip=(0, 0, .015), hipr=(4, w * (1 if h > 0 else -1), 0), spine=(6, -w * .6 * (1 if h > 0 else -1), 0), kL=(.085, -.075, .16), kR=(.085, -.075, .16), nL=(1, -.8, .3), nR=(1, -.8, .3), kLr=(24, 0, 10), kRr=(24, 0, 10))); mk('Juk', -.385, 84, 0, 'red'); mk('Ko', .385, -84, .5, 'blue')
    for x in (-.92, .92):
        for y in (-.3, .3): s.p('foam_ring', (x, y, -.045), 40 * x, .09 + .025 * AW(t * 2 + x))
@game('pin_sao', 'ปีนเสาน้ำมัน', 'Greasy pole', 'Climb a slippery pole on each other\'s shoulders to reach the prizes.', 'base_dirt_m', 3., 4.6, cat='contest', at=(0, 0, 1.45))
def _(s, t):
    ground(s, 'base_dirt_m', 43); s.p('greasy_pole', (0, 0), 0, .90); a = .04 * S(t, 2); CL = (-.172, -.030); H = 84; s.k('Thong', 'climb', t * 2, (*CL, .02), H, 1.06, kL=(-.0, 0, 0), kR=(-.0, 0, 0), kLr=(0, 0, 30), kRr=(0, 0, 30), nL=(.6, -1, 0), nR=(.6, -1, 0), hip=(0, .01, -.02), hL=(.012, -.170, .66), hR=(-.012, -.170, .58), look=(.6, -1.2, 1.3), lk=.55); s.k('Juk', 'climb', t * 2, (*CL, .68), H, 1.0, look=(.3, -.6, 2.6), lk=.6); s.k('Klae', 'climb', t * 2 + .5, (*CL, 1.33 + a), H, .97, look=(.2, -.3, 3.2), lk=.7); s.k('Mali', 'cheer', t * 4, (.80, -.40), -46, look=(0, 0, 1.8)); s.k('Suda', 'cheer', t * 4 + .3, (.72, .48), -40, look=(0, 0, 1.8))
@game('ti_mo', 'ปิดตาตีหม้อ', 'Blindfold pot smashing', 'Blindfolded and spun around, swing a stick at the hanging clay pot.', 'base_dirt_l', 3.6, 3.9, cat='contest', at=(0, 0, .5))
def _(s, t):
    ground(s, 'base_dirt_l', 44); s.p('pot_line_bare', (0, .05)); a = t * 2 % 1; e = (a - .60) % 1; sw = 20 * math.exp(-2.4 * e) * math.sin(e * 15); s.p('pot_hang', (.36, .05, 1.62), 0, 1.15, R=(0, -sw, 0)); s.p('pot_hang', (-.74, .05, 1.62), 0, 1.15); p = (-.18, -.24); K = s.k('Pia', 'swing_stick', a, p, head_to(p, (.36, .05)) - 14, face=dict(mouth_open=.6), head=(0, 0, 0)); s.wear(K, 'blindfold_worn'); s.hold(K, 'R', 'stick', sc=1.25); s.p('broken_pot', (-.70, -.70), 30, .9); s.k('Ko', 'cheer', t * 4, (1.22, .02), -74, look=(.4, 0, .9)); s.k('Juk', 'point', t * 3, (-1.22, .02), 70, look=(.4, 0, .8)); s.k('Kaew', 'clap', t * 6, (.10, 1.05), 0)
def gripo(d, f): d = nz(np.array(d, float)); f = np.array(f, float); f = nz(f - d * (f @ d)); return (tuple(f), tuple(np.cross(d, f)))          # hand orientation that closes round a shaft along d
@game('krabi_krabong', 'กระบี่กระบอง', 'Krabi krabong', 'Weapon fencing dance with krabi swords, shields and staffs, to pipe and twin drums.', 'base_dirt_m', 4.8, 3.4, cat='contest', still=.24)
def _(s, t):
    ground(s, 'base_dirt_m', 45); s.p('krabi_rack', (-.25, .98), 0, .95); PA, HA, PB, HB = np.array((-.50, -.12)), 74, np.array((.53, -.12)), -78
    wA = lambda l: np.r_[PA + l[0] * left(HA) - l[1] * fwd(HA), l[2]]; wB = lambda l: np.r_[PB + l[0] * left(HB) - l[1] * fwd(HB), l[2]]; lA = lambda w: np.array([w[:2] @ left(HA), -w[:2] @ fwd(HA), w[2]]); lB = lambda w: np.array([w[:2] @ left(HB), -w[:2] @ fwd(HB), w[2]]); tri = lambda e, g, w, h: lerp(g, w if e < 0 else h, abs(e))
    # one exchange: staff strike on the shield, then sword cut on the raised staff
    e = float(key(t, [(.02, 0), (.13, -1), (.215, 1), (.29, 1), (.42, 0)])); g = float(key(t, [(.07, 0), (.18, 1), (.31, 1), (.44, 0)])); a = float(key(t, [(.46, 0), (.60, -1), (.695, 1), (.77, 1), (.92, 0)])); b = float(key(t, [(.52, 0), (.65, 1), (.80, 1), (.94, 0)]))
    k1 = float(key(t, [(.205, 0), (.235, 1), (.32, 0)])); k2 = float(key(t, [(.685, 0), (.715, 1), (.80, 0)])); u = .012 * S(t, 4) * (1 - max(abs(e), g, abs(a), b)); f1, f2 = up(e), up(a); st1 = float(key(t, [(.13, 0), (.175, 1), (.22, 0)])); st2 = float(key(t, [(.60, 0), (.65, 1), (.70, 0)]))
    hit = wA((.050, -.285 + .03 * k1, .665)); pL = wB((-.030, -.262, .570)); dn = nz(hit - pL); pR = pL - dn * .165; cut = wB((.0, -.255 + .02 * k2, .705))
    qL = tri(e, wB((.050, -.235, .58 + u)), wB((.105, -.165, .745)), pL); qR = tri(e, wB((-.050, -.100, .47 - u)), wB((-.060, -.130, .565)), pR); qL = lerp(qL, cut + .125 * np.r_[left(HB), .10], b); qR = lerp(qR, cut - .125 * np.r_[left(HB), .10], b)
    hs = wA((-.045, -.215, .645)); sw = lA(nz(cut + np.array([0, 0, .030]) - hs)); d = nz(tri(a, np.array((-.155, .47, 1.01)) + (0, 4 * u, 0), np.array((-.25, .75, .75)), sw)); hR = tri(a, (-.190, -.140, .660 + u), (-.185, -.030, .800), lA(hs - np.r_[PA, 0])); fR = tri(a, (-.10, -1, .45), (-.1, -.65, .75), (0, -.5, -1.))
    A = s.k('Juk', 'box_guard', 0, PA, HA, hR=hR, hsR='w', hL=lerp(lerp((.085, -.205, .520 + u), (.040, -.225 + .03 * k1, .680), g), (.115, -.135, .500), max(f2, up(-a))), hsL='w', oR=gripo(d, fR), oL=((-.3, -.9, .2), (-.2, 1, 0)), eR=(-1, .5, -.4), hip=(0, .025 * k1 - .020 * f2 + .015 * up(-a), -.045 - .020 * g - .020 * f2), hipr=(5 * f2, 0, -14 + 12 * f2 - 8 * up(-a)), spine=(4 + 6 * f2 - 3 * k1, 0, -4 + 10 * f2 - 8 * up(-a)), head=(-4 * f2, 0, 16 - 16 * f2 + 10 * up(-a)), kL=(.03, -.100 - .040 * up(a) - .02 * st2, .045 * st2), kR=(.03, .09, 0), face=dict(grit=.4 + .5 * max(f2, k1), squint=.3 + .5 * k1))
    s.hold(A, 'R', 'krabi_held', R=(0, 0, 0)); c, F = A.fist('L'); s.p('shield_held', c + np.array([.035, 0, 0]), HA + 6 * (1 - g), .82, R=(90 - 8 * g, 0, 0)); ds = lB(nz(qL - qR))
    B = s.k('Thong', 'box_guard', .2, PB, HB, reach={'L': qL, 'R': qR}, oL=gripo(ds, (-1, -.6, 0)), oR=gripo(ds, (1, -.6, 0)), hip=(0, -.020 * f1 + .025 * k2 + .015 * up(-e), -.045 - .020 * f1 - .020 * b), hipr=(3 * f1, 0, -14 + 8 * f1 - 6 * up(-e) + 12 * b), spine=(4 - 4 * f1 - 6 * b - 3 * k2, 0, -4 + 6 * f1 - 6 * up(-e) + 4 * b), head=(-7 * f1 - 4 * b, 0, 16 - 12 * f1 + 8 * up(-e) - 14 * b), kL=(.03, -.100 - .040 * up(e) - .02 * st1, .045 * st1), kR=(.03, .09, 0), face=dict(grit=.4 + .5 * max(f1, k2), squint=.3 + .5 * k2)); a_, b_ = B.fist('L')[0], B.fist('R')[0]; d = nz(a_ - b_); s.p('stick_long', (a_ + b_) / 2 + d * (.10 * (1 - max(f1, b)) + f1 * (np.linalg.norm(hit - (a_ + b_) / 2) - .530)), 0, 1., R=aim(d)); s.wear(A, 'mongkol_worn'); s.wear(B, 'mongkol_worn')
    s.p('klong_khaek', (.98, .66), -14, 1.05); s.k('Klae', 'sit_play', t * 12, (.92, 1.02), -8, hR=(-.075, -.225, .36 + .06 * up(S(t, 12))), hL=(.095, -.225, .36 + .06 * up(-S(t, 12))), oL=((-.1, -1, -.2), (0, .2, -1)), oR=((.1, -1, -.2), (0, .2, -1)), gL=.1, gR=.1, look=(0, -.1, .6))
@game('rua_yao', 'แข่งเรือยาว', 'Long-boat racing', 'Paddlers pull together to the caller\'s rhythm while the steersman holds the line.', 'base_water_l', 3.6, 4.9, cat='contest')
def _(s, t): s.p('base_water_l'); longboat_crew(s, t * 3, -.10, ('Juk', 'Ko', 'Thong', 'Klae', 'Pia'), 'Mali', 'Suda')
@game('lao_krathop_mai', 'ลาวกระทบไม้', 'Bamboo-pole dance', 'Step in and out of clapping bamboo poles in time with the music.', 'base_dirt_l', 4.4, 4.0, 'อีสาน', cat='dance')
def _(s, t):
    ground(s, 'base_dirt_l', 47); c = t * 4 % 1; o = .050 + .155 * key(c, [(0, 0), (.20, 1), (.76, 1), (.97, 0)])[()]; PY = lambda q: q * (o)
    for y in (-.82, .82): s.p('pole_rest', (y * 1.05, 0, 0), 90)
    for q in (1, -1): s.p('hinge_pole', (0, q * o, .085), 90, 1.05)
    for n, x, h in (('Thong', -1.18, 90), ('Klae', 1.18, -90)): s.k(n, 'kneel', t * 2, (x, 0), h, reach={'L': (x * .80, (o if h > 0 else -o), .11), 'R': (x * .80, (-o if h > 0 else o), .11)}, oL=((-.1, -1, -.3), (0, .2, -1)), oR=((.1, -1, -.3), (0, .2, -1)), gL=.8, gR=.8, spine=(24, 0, 0), chest=(18, 0, 0), hipr=(14, 0, 0), look=(0, 0, .6))
    for n, x, h, ph in (('Kaew', -.33, 0, 0), ('Suda', .33, 180, 0)): st = t * 4; inn = smooth(.12, .36, c) * (1 - smooth(.62, .86, c)); yy = -.32 * (1 - inn) if h == 0 else .32 * (1 - inn); j = .045 * (math.sin(math.pi * np.clip((c - .12) / .24, 0, 1)) + math.sin(math.pi * np.clip((c - .62) / .24, 0, 1))); s.k(n, 'ram_wong', t * 2 + (0 if h == 0 else .5), (x, yy, j), h, kL=(-.02, 0, 0), kR=(-.02, -.0, .05 * inn))
    s.k('Ko', 'drum', t * 4, (.15, 1.32), 0); s.p('klong_yao', (.15, 1.10), 0, .56)
@game('ram_wong', 'รำวง / รำโทน', 'Ram wong circle dance', 'Couples circle slowly, wrists turning, to the thon drum and song.', 'base_dirt_l', 14., 4.2, cat='dance', still=.995)
def _(s, t):
    ground(s, 'base_grass_l', 48); s.k('Klae', 'drum', t * 20, (0, .20), 0, .98, look=(.4, -1, .9), lk=.4); s.p('klong_yao', (0, -.03), 0, .56); N = (('Kaew', 'Juk'), ('Mali', 'Ko'), ('Pia', 'Thong'))
    for i, c in enumerate(N):
        for j, n in enumerate(c): p, h, tot = track(t + i / 3 + j * .064, 1.18, .96); s.k(n, 'ram_walk', t * round(tot / .64) + j * .5, p * (1. if j else 1.12), h)
@game('chon_kwang', 'ชนกว่าง', 'Beetle wrestling', 'Rhinoceros beetles lock horns on a sugar-cane log, urged on by a spinning stick.', 'base_deck', 3., 2.2, 'เหนือ', cat='contest', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); s.p('kwang_beetle', (-.05 + .010 * S(t, 4), -.10, .012), 0, 1.08)
    for n, x, h, ph in (('Ko', -.52, 90, 0), ('Thong', .54, -90, .5)): s.k(n, 'sit_play', t * 4 + ph, (x, .12), h * .78, look=(0, -.04, .20), hR=(-.03 + .012 * C(t, 6), -.265, .235), gR=.8)
    s.k('Kaew', 'kneel', t, (.02, .58), 0, look=(0, 0, .12))
@game('kat_pla', 'กัดปลา', 'Fighting-fish show', 'Set two betta fish side by side behind glass and compare how they flare.', 'base_deck', 3.6, 2.2, cat='contest', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('betta_jars', (0, -.08, .0), 0, 1.5); s.k('Klae', 'squat', t * 2 + .3, (-.50, .06), 78, look=(0, 0, .15), hL=(.075, -.20, .33), hR=(-.075, -.20, .33)); s.k('Juk', 'squat', t * 2, (.54, .20), -62, look=(0, 0, .15), hL=(.075, -.20, .33), hR=(-.05, -.24, .36), gR=.6, oR=((.1, -1, .1), (1, 0, -.4))); s.k('Suda', 'side_sit', t, (.0, .58), 0, look=(0, 0, .12))
@game('kat_chingrit', 'กัดจิ้งหรีด', 'Cricket contest', 'Two crickets chirp and spar in a little wooden box.', 'base_dirt_s', 3., 2.2, cat='contest', at=(0, 0, .22))
def _(s, t):
    ground(s, 'base_dirt_s', 50); s.p('cricket_arena', (0, -.08), 8 * S(t, 4) * .3, 1.6); s.k('Thong', 'squat_play', t * 2, (-.46, .10), 70, look=(0, -.05, .16)); s.k('Ko', 'squat', t * 2, (.46, .10), -68, look=(0, -.05, .16)); s.k('Aisha', 'squat', t * 2 + .3, (.02, .58), 0, look=(0, -.05, .16))
@game('kai_chon_mamuang', 'ไก่ชนเม็ดมะม่วง', 'Mango-stone cockfight', 'Carve cocks from mango stones, tug the strings and watch them peck.', 'base_deck', 2.8, 2.2, 'กลาง', cat='toy', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('mango_cocks', (0, -.12, .003 + .012 * up(S(t, 4))), 0, 2.1, R=(0, 7 * S(t, 4), 0)); s.p('mat', (0, .06), 0, 1.02); s.k('Aisha', 'side_sit', t, (0, .60), 0, look=(0, -.05, .2))
    for n, x, h, ph in (('Mali', -.52, 74, 0), ('Klae', .52, -74, .5)):                    # each child tugs a cord tied to one cock
        q = up(S(t, 4, ph)); K = s.k(n, 'sit_play', t * 4 + ph, (x, .10), h, look=(0, -.10, .18), hR=(-.045, -.215 + .035 * q, .215 + .015 * q), oR=((.2, -1, 0), (0, 0, -1)), gR=1); s.hold(K, 'R', 'pull_grip', sc=1.2); s.seg('string', (.11 * np.sign(x), -.12, .035), K.fist('R')[0], 2.6)