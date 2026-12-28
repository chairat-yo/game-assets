"""Toys, kites, make-believe and singing games. Same conventions as games.py."""
import math, numpy as np
from .games import *
from .games import S, C, G, game, ground, walkers, watcher, clapsit, rider, bounce, AW, fwd, left
from .geo import R, nz, smooth
from .stage import ring, track, arc, head_to, key, lerp, up, blink, aim, blend, clip_, M4, rotm
def side(c, a=.065, H=.045, bend=-.02):                                     # side-step to the kid's left; .26 m of ground per cycle, reversible
    def foot(p):
        p = p % 1
        if p < .5: return a - 4 * a * p, 0.
        u = (p - .5) * 2; return -a + 2 * a * (u * u * (3 - 2 * u)), H * math.sin(math.pi * u)
    (xl, zl), (xr, zr) = foot(c), foot(c + .5); return dict(hip=(.010 * S(c), 0, bend + .008 * C(c, 2)), kL=(xl + .012, 0, zl), kR=(-xr + .012, 0, zr), kLr=(0, 0, 6), kRr=(0, 0, 6), chest=(2, 2 * S(c), 0), head=(-2, 4 * S(c), 0), hL=(.15, -.03, .43), hR=(-.15, -.03, .43), hsL='c', hsR='c', gL=.3, gR=.3, face=dict(happy=.8, mouth_open=.7))
def hand_ring(s, names, r, u, cyc, t, z=.47, lift=0., ry=None, sc=1.):
    """Kids facing the centre, hands joined, side-stepping round the ring by u turns."""
    n = len(names); ry = ry or r; A = [2 * math.pi * (k / n + u) for k in range(n)]; P = [np.array([r * math.cos(a), ry * math.sin(a)]) for a in A]; K = []
    for k, nm in enumerate(names):
        p = P[k]; h = head_to(p, (0, 0)); j = [(P[k] + P[(k + d) % n]) / 2 for d in (1, -1)]; zz = z + lift + .015 * S(t * 4); nl, nr = (j[1], j[0]) if (left(h) @ (j[1] - p)) > 0 else (j[0], j[1])
        K.append(s.k(nm, side(cyc * t), 0, p, h, sc, reach={'L': (*nl, zz), 'R': (*nr, zz)}, oL=(left_(h, 1), (0, 0, -1)), oR=(left_(h, -1), (0, 0, 1)), gL=.55, gR=.55, eL=(.3, .5, -1), eR=(-.3, .5, -1)))
    return K, P
def left_(h, q): return (q, -.30, -.05)
def shuttle(t, stops, run=.62):
    """stops: list of world points; one leg per stop. Returns pos, heading, pose for a kid who runs, brakes, waits, turns and goes on."""
    n = len(stops); a = (t % 1) * n; i = int(a); f = a - i; p, q = np.array(stops[i], float), np.array(stops[(i + 1) % n], float); d = np.linalg.norm(q - p); return p, q, f, d
def runner(s, nm, t, stops, wait='idle', rf=.55, L4=.60, look=None, face_to=(0, 0), wt=None, sc=1.):
    p, q, f, d = shuttle(t, stops); h0 = head_to(p, q); cyc = max(1, round(d / L4)); hf = lambda x: head_to(x, face_to) if face_to is not None else h0; ang = lambda a, b, w: a + ((b - a + 180) % 360 - 180) * w; W = clip_(wait, wt if wt is not None else t * 6)
    u = np.clip((f - .10) / rf, 0, 1); u = .45 * u + .55 * (u * u * (3 - 2 * u)); pos = p + (q - p) * u
    if f < .10: w = f / .10; return s.k(nm, blend(W, clip_('run', 0), w), 0, pos, ang(hf(p), h0, w), sc, look=look)
    if f < .10 + rf: return s.k(nm, 'run', u * cyc, pos, h0, sc)
    w = min((f - .10 - rf) / .12, 1); return s.k(nm, blend(clip_('run', 0), W, w), 0, pos, ang(h0, hf(q), w), sc, look=look if w > .5 else None)
# ---- kites --------------------------------------------------------------------------------------------------------------------------------
def flyer(s, nm, p, kite, kp, t, n=3, rz=0, tilt=16, sc=1., bridle=(0, -.16, .64), roll=6, ph=0.):
    h = head_to(p, kp); K = s.k(nm, 'kite', t * n + ph, p, h, look=np.array(kp) * [1, 1, .8], lk=.8); m = rotm(rz, (tilt, roll * S(t, n, ph + .1), 0)); kp = np.array(kp, float); s.items.append(('p', kite, M4(m, kp - m @ np.array([0, 0, .5]) * sc, sc))); a = K.fist('L')[0]; b = kp + m @ (np.array(bridle) - [0, 0, .5]) * sc; mid = (a + b) / 2 - [0, 0, .10]; pts = [a, a * .56 + b * .44 - [0, 0, .07], a * .25 + b * .75 - [0, 0, .05], b]
    for u, v in zip(pts[:-1], pts[1:]): s.seg('string', u, v, 2.4)
    r, F = K.fist('R'); s.p('kite_reel', r - [0, 0, .08], h, .85); return K
@game('wao_chula_pakpao', 'ว่าวจุฬา – ว่าวปักเป้า', 'Chula versus pakpao kite fight', 'The big star kite hunts the small diamond kite across the sky line.', 'base_grass_l', 5.2, 6.0, 'กลาง', cat='kite', at=(0, 0, 1.35))
def _(s, t):
    ground(s, 'base_grass_l', 61); s.p('line_2m', (0, .1), 90, .9); flyer(s, 'Thong', (-1.35, -.50), 'kite_chula', (-.62 + .10 * S(t), .95, 2.42 + .10 * S(t, 2)), t, 2, -8, 14, 1.25); flyer(s, 'Pia', (1.35, -.45), 'kite_pakpao', (.72 + .14 * S(t, 2, .2), .85, 2.02 + .16 * S(t, 3, .1)), t, 3, 10, 14, 1.15, (0, -.10, .85), 12, .3); s.k('Klae', 'cheer', t * 6, (-.55, -1.05), 150 + 180 + 30, look=(-.5, 1, 1.7), lk=.6); s.k('Kaew', 'point', t * 4, (.65, .85), 0, look=(0, -.4, 1.6), lk=.4)
@game('wao_thai', 'ว่าวไทย: วงเดือน ว่าวงู ดุ๊ยดุ่ย', 'Moon, snake and humming kites', 'Regional kites: the southern moon kite, the snake kite and the humming dui-dui.', 'base_grass_l', 5.2, 6.0, 'ใต้ อีสาน กลาง', cat='kite', at=(0, 0, 1.35))
def _(s, t):
    ground(s, 'base_grass_l', 62); s.p('haystack', (1.75, .75), 0, .6); flyer(s, 'Aisha', (-1.45, -.45), 'kite_wao_bulan', (-1.05 + .08 * S(t), .75, 2.10 + .08 * S(t, 2)), t, 2, -6, 14, 1.3, (0, -.01, .38), 8); flyer(s, 'Ko', (.05, -.75), 'kite_dui_dui', (.10 + .07 * S(t, 2, .3), .95, 2.45 + .08 * S(t, 2, .1)), t, 2, 0, 12, 1.2, (0, -.02, .55), 7, .2); flyer(s, 'Mali', (1.40, -.45), 'kite_snake', (1.20 + .10 * S(t, 2, .6), .75, 2.05 + .10 * S(t, 3)), t, 3, 8, 16, 1.2, (0, -.02, .95), 14, .5)
@game('kanghan', 'กังหันใบมะพร้าว', 'Palm-leaf pinwheels', 'Run into the wind and make the folded coconut-leaf blades whirl.', 'base_grass_l', 4.4, 4.2, cat='toy')
def _(s, t):
    ground(s, 'base_grass_l', 63); s.p('flowers_marigold', (.2, .1), 0, 1.4); s.p('flowers_pink', (-.35, -.1), 0, 1.3); s.p('flowers_white', (.05, -.35), 40, 1.3)
    def h(k, c, i, p, hd): f, F = k.fist('R'); Rz = R('z', hd); s.p('pin_stick', f, hd, 1.35); s.p('pin_rotor', f + Rz @ np.array([0, -.030, .4185]), hd, 1.55, R=R('y', 360 * 9 * t * [1, -1, 1][i]))
    walkers(s, t, 4.4, 1.35, .95, .60, ('Pia', 'Klae', 'Mali'), 'run', .6, hold=h, hR=(-.215, -.215, .560), hsR='w', oR=((.1, -1, .1), (1, 0, 0)), gR=1, eR=(-1, .3, -.5))
@game('kam_mun', 'กำหมุนบิน / คอปเตอร์ไม้ไผ่', 'Bamboo copter', 'Pull the string and the split-bamboo rotor climbs into the air.', 'base_grass_m', 3.6, 3.6, cat='toy', at=(0, 0, .7), still=0.58)
def _(s, t):
    ground(s, 'base_grass_m', 64); a = t % 1; pull = key(a, [(0, 0), (.20, 0), (.30, 1), (.55, 1), (.80, 0)])[()]; lift = np.clip((a - .27) / .62, 0, 1)
    K = s.k('Klae', 'idle', t * 2, (-.50, -.10), 32, hL=(.120, -.220, .470), hR=lerp((.030, -.225, .470), (-.250, -.110, .500), pull), hsL='c', hsR='c', oL=((-.2, -1, 0), (-1, .2, 0)), oR=((.25, -1, 0), (0, 0, -1)), eL=(1, .1, -.6), eR=(-1, .4, -.2), gL=1, gR=1, kL=(.02, -.05, 0), kR=(.02, .04, 0), face=dict(happy=1, mouth_open=.8 * (a > .27)), look=(-.2, -.2, .8 + 1.1 * lift)); c, F = K.fist('L'); s.hold(K, 'L', 'copter_tube', sc=1.6); s.hold(K, 'R', 'pull_grip', sc=1.2); s.seg('string', c + F[:, 2] * .075, K.fist('R')[0], 2.4)
    top = c + F[:, 2] * -.115; p = top + np.array([.80 * lift, .16 * lift, 1.30 * math.sin(math.pi * lift * .60)]); sc = 1.9 * (1 if lift < .93 else max(1 - lift, 0) / .07 + .001) if a > .27 else 1.9 * smooth(0, .06, a) + .001; s.p('copter_fly', p, 0, sc, R=R('y', 6 * S(t, 3) * lift) @ R('z', 360 * 30 * t)); s.k('Juk', 'cheer', t * 4, (.70, .05), -44, look=p); s.k('Aisha', 'clap', t * 6, (.10, .72), 0, look=p)
def gunner(s, nm, p, h, id, t, off, rz, sc=1., rec=0., ov={}, **k):
    K = s.k(nm, 'idle', t, p, h, hR=(-.055, -.165 + rec, .560), hL=(.045, -.250 + rec, .580), hsL='c', hsR='c', eL=(1, .1, -.7), eR=(-1, .3, -.5), oR=((.2, -1, 0), (1, 0, .1)), oL=((-.2, -1, .1), (0, .2, 1)), gL=.8, gR=.95, kL=(.02, -.075, 0), kR=(.03, .06, 0), kRr=(0, 0, 25), hipr=(4, 0, -10), **{**dict(face=dict(squint=.5, happy=.8)), **k}); a, b = K.fist('R')[0], K.fist('L')[0]; d = nz(b - a); x = d; y = nz(np.cross([0, 0, 1], x)); m = np.stack([x, y, np.cross(x, y)], 1) @ R('z', rz); s.items.append(('p', id, M4(m, (a + b) / 2 + m @ np.array(off), sc))); return K, d, b
@game('puen_kan_kluai', 'ปืนก้านกล้วย', 'Banana-stalk clapper gun', 'Sweep a hand along the cut flaps of a banana stalk: rat-tat-tat!', 'base_grass_m', 3., 3.4, cat='toy')
def _(s, t):
    ground(s, 'base_grass_m', 65); s.p('banana_clump', (.05, .75), 0, .72); r = lambda ph: .012 * S(t, 8, ph); K, d, b = gunner(s, 'Ko', (-.78, -.18), 78, 'banana_gun', t * 2, (-.05, 0, -.045), 0, .95, r(0), face=dict(mouth_open=.9, happy=.5)); gunner(s, 'Klae', (.80, -.12), -78, 'banana_gun', t * 2 + .4, (-.05, 0, -.045), 0, .95, r(.4), face=dict(mouth_open=.7, happy=.8))
    for k in range(2): u = (t * 4 + k * .5) % 1; s.p('note_music', (-.12 + .10 * k + .05 * S(u), -.30, .55 + .28 * u), 0, .55 * math.sin(math.pi * u) + .001)
@game('puen_pho', 'ปืนโพละ', 'Bamboo pop gun', 'Push a rod through a bamboo tube to pop out a wet paper or seed pellet.', 'base_dirt_m', 3., 3.4, cat='toy')
def _(s, t):
    ground(s, 'base_dirt_m', 66); a = t * 2 % 1; j = .018 * math.exp(-8 * ((a - .42) % 1)); K, d, b = gunner(s, 'Juk', (-.95, -.12), 45, 'pop_gun', t * 2, (0, 0, -.02), 0, 1.25, j); s.p('tree_stump', (.98, .02), 0, .92); s.p('smash_pot_small', (.98, .0, .275), 0, 1.15, R=(0, 12 * math.exp(-5 * ((a - .62) % 1)) * math.sin(((a - .62) % 1) * 30), 0)); u = np.clip((a - .42) / .20, 0, 1); s.p('pebble_one', arc(b + d * .10, (.90, 0, .37), u, .03), 0, .9 if 0 < u < 1 else .001); s.k('Suda', 'cheer', t * 4, (-.62, .78), 34, look=(.9, 0, .4))
@game('sapok', 'สะโป้ก (ปืนใหญ่ไม้ไผ่)', 'Bamboo cannon', 'A big bamboo tube that booms at festivals. Loud, so everyone covers their ears!', 'base_dirt_l', 3.6, 4.1, 'เหนือ อีสาน', cat='toy')
def _(s, t):
    ground(s, 'base_dirt_l', 67); a = t * 2 % 1; e = math.exp(-7 * ((a - .4) % 1)); s.p('bamboo_cannon', (.05 - .05 * e, 0, 0), 0, 1.35, R=(0, -2.5 * e, 0)); u = (a - .4) % 1; g = math.sin(math.pi * min(u * 1.6, 1)) if u < .62 else 0.; s.p('smoke_puff', (.80 + .55 * u, 0, .52 + .30 * u), 40 * u, .001 + 1.5 * g * (.5 + u)); ears = lambda h=0: dict(hL=(.150, -.015, .735), hR=(-.150, -.015, .735), hsL='h', hsR='h', eL=(1, -.2, -.2), eR=(-1, -.2, -.2), oL=((-.1, .15, 1), (-1, 0, 0)), oR=((.1, .15, 1), (1, 0, 0)), osL='c', osR='c', gL=.05, gR=.05, face=dict(blink=.9, grit=.5, happy=.4))
    s.k('Thong', 'squat', t * 2, (-.92, .22), 92, look=(0, 0, .2), hR=(-.04, -.30, .26), gR=.9, face=dict(squint=.6, happy=.8)); s.k('Mali', 'idle', t * 2, (.0, 1.05), 5, **ears()); s.k('Ko', 'idle', t * 2 + .3, (-.75, -.95), 165 if False else 40, **ears()); s.k('Kaew', 'squat', t * 2, (.85, 1.0), -10, **ears())
@game('pla_taphian', 'ปลาตะเพียนใบลาน', 'Woven palm-leaf carp', 'Fold palm leaf into carp and hang the mobile for luck and full rice barns.', 'base_deck', 4.4, 2.9, 'กลาง', cat='toy', at=(0, 0, .45))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); s.p('swing_frame', (0, .62), 0, .62); s.p('woven_fish_mobile', (0, .62, .50), 14 * S(t), 1.3, R=(0, 2.5 * S(t, 2), 0)); K = s.k('Kaew', 'sit_play', t * 2, (-.40, -.02), 40, hL=(.055, -.225, .265), oL=((-.5, -1, 0), (0, 0, -1)), gL=.6, hR=(-.055 + .02 * S(t, 3), -.230, .275), look=(-.2, -.4, .2)); m = (K.fist('L')[0] + K.fist('R')[0]) / 2; s.p('fish_one', m + [0, 0, .015], 40, .85); K = s.k('Pia', 'sit', t, (.42, .0), -30, hR=(-.06, -.215, .46 + .02 * S(t, 2)), oR=((.2, -.8, .6), (.9, 0, 0)), gR=.9, look=(.3, -.4, .45)); s.p('fish_one', K.fist('R')[0] - [0, 0, .10], 20 * S(t, 2), .95); s.p('basket', (.02, -.42, .01), 20, .62)
@game('ngu_kat_nio', 'งูกินนิ้ว', 'Finger-trap snake', 'The harder you pull, the tighter the woven snake bites.', 'base_deck', 3., 2.0, cat='toy', at=(0, 0, .3))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); d = .018 * S(t, 2); y = -.06; A = s.k('Klae', 'sit', t, (-.40 - d * .3, .02), 90, reach={'R': (-.135 + d, y, .40)}, oR=((.1, -1, 0), (1, 0, 0)), gR=.75, spine=(-4 - 80 * d, 0, 0), look=(0, 0, .4), face=dict(grit=.7)); B = s.k('Suda', 'sit', t + .5, (.42 + d * .3, .02), -90, reach={'L': (.135 + d, y, .40)}, oL=((-.1, -1, 0), (-1, 0, 0)), gL=.75, spine=(-4 + 80 * d, 0, 0), look=(0, 0, .4), face=dict(happy=1, mouth_open=.8)); a, b = A.fist('R')[0], B.fist('L')[0]; m = (a + b) / 2; s.p('finger_snake', m - [0, 0, .02], head_to(a, b) - 90, (np.linalg.norm(b - a) / .235, 1.35, 1.35))
@game('tukta_lom_luk', 'ตุ๊กตาล้มลุก', 'Tumbler dolls', 'Push them over and they always roll back up.', 'base_deck', 3.6, 2.1, cat='toy', at=(0, 0, .22))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); K = s.k('Aisha', 'sit_play', t * 2, (-.42, .06), 72, look=(0, -.05, .22), hR=lerp((-.05, -.20, .22), (-.03, -.265, .20), key(t * 2, [(0, 0), (.12, 1), (.3, 0)])[()])); s.k('Ko', 'side_sit', t, (.46, .14), -66, look=(0, -.05, .22))
    for i, (x, y, r, ph) in enumerate(((-.04, -.10, 34, .12), (.12, .06, 24, .2), (.10, -.24, 20, .3))): a = (t * 2 - ph) % 1; q = r * math.exp(-3.2 * a) * math.cos(a * 22) * (1 - math.exp(-a * 25)) * (1 - smooth(.85, 1, a)); s.p(f'tumbler_{i}', (x + .0012 * q, y, .012), -12 * i, 1., R=R('z', 20 * i) @ R('y', q))
@game('mo_khao_mo_kaeng', 'หม้อข้าวหม้อแกง', 'Playing house (rice pot, curry pot)', 'Cook leaves and sand in tiny clay pots and serve them to friends.', 'base_grass_m', 4.4, 2.9, cat='make', at=(0, 0, .25))
def _(s, t):
    ground(s, 'base_grass_m', 70); s.p('mat', (0, .04, .004), 0, .98); s.p('toy_kitchen', (0, -.10, .012), 0, 1.6); K = s.k('Mali', 'side_sit', t * 2, (-.52, .05), 80, hR=(-.03 + .025 * C(t, 4), -.265 + .02 * S(t, 4), .24), gR=.8, look=(-.05, -.1, .1)); s.k('Aisha', 'sit', t * 2, (.54, .02), -82, look=(0, -.1, .1), hR=(-.045, -.235, .36), hL=(.045, -.235, .36), oL=((-.4, -1, .1), (0, 0, 1)), oR=((.4, -1, .1), (0, 0, 1)), gL=.2, gR=.2); s.k('Klae', 'sit', t, (.02, .62), 0, hR=(-.02, -.19, .52 + .04 * up(S(t, 2))), oR=((.3, -.3, 1), (0, 1, 0)), gR=.7, face=dict(happy=1, mouth_o=.7 * up(S(t, 2)))); s.p('taro', (-1.1, .75), 0, .55); s.p('basket', (.72, -.62), 0, .75)
@game('khai_khong', 'เล่นขายของ', 'Playing shop', 'A banana-leaf stall, pretend sweets and leaf money.', 'base_dirt_l', 4.2, 4.0, cat='make', at=(0, 0, .45))
def _(s, t):
    ground(s, 'base_dirt_l', 71); s.p('leaf_stall', (0, .12), 0, 1.0); s.k('Suda', 'point', t * 3, (.98, .10), -40, 1.0, look=(0, -.7, .6), lk=.5); s.k('Ko', 'idle', t * 2, (-.66, -.56), 132, look=(0, .3, .5), hR=(-.05, -.235, .50 + .02 * S(t, 2)), oR=((.1, -1, .2), (0, .2, 1)), gR=.3, face=dict(happy=1)); s.k('Mali', 'wai', t * 2, (.20, -.74), 128, look=(.9, .1, .7)); s.p('watermelons', (1.30, -.34), 0, 1.1); s.p('basket', (-1.10, .34), 0, 1.0)
@game('rot_krapong', 'รถกระป๋อง', 'Tin-can car', 'A milk tin, bottle-cap wheels and a string make the best car in the village.', 'base_path_l', 5.2, 4.2, cat='toy')
def _(s, t):
    ground(s, 'base_dirt_l', 72); s.p('bush', (0, .05), 0, .55); _, _, tot = track(0, 1.35, .95); cyc = round(tot / .56)
    for i, nm in enumerate(('Klae', 'Juk')):
        u = t + i * .5; p, h, _ = track(u, 1.35, .95); q, hq, _ = track(u - .090, 1.35, .95); K = s.k(nm, 'run', u * cyc, p, h, hR=(-.12, .105, .40), hsR='w', gR=1, oR=((0, .4, -1), (1, 0, 0)), head=(-6, 0, -16)); rz = hq - 90; z = .006 * abs(S(t, 40)); m = s.p('tin_car_only', (*q, z), rz, 1.45); a = (m @ [.078, 0, .050, 1])[:3]; s.seg('string', a, K.fist('R')[0], 1.6)
@game('ruea_kap_kluai', 'เรือกาบกล้วย', 'Banana-sheath boats', 'Float little boats made from banana-stem sheath, with leaf sails down the canal.', 'base_river_l', 4.8, 4.0, cat='toy', at=(0, .1, .2))
def _(s, t):
    s.p('base_river_l'); shore(s)
    for i, (x0, y, v) in enumerate(((-.75, -.12, 0), (.05, -.38, .33), (.70, .02, .66))): s.p('banana_boat', (x0 + .10 * S(t, 1, v), y + .03 * S(t, 2, v), -.052 + .006 * S(t, 3, v)), 160 + 14 * S(t, 1, v + .2), 1.9, R=(4 * S(t, 2, v), 3 * S(t, 3, v), 0)); s.p('foam_ring', (x0 + .10 * S(t, 1, v), y + .03 * S(t, 2, v), -.044), 30 * i, .20 + .05 * AW(t * 2 + v))
    s.k('Pia', 'squat', t * 2, (-.92, .92), 0, hR=(-.05, -.27, .16), gR=.2, look=(-.8, -.1, 0)); s.k('Ko', 'kneel', t * 2, (.0, .98), 5, spine=(20, 0, 0), chest=(12, 0, 0), look=(.2, -.3, 0)); s.k('Aisha', 'cheer', t * 5, (.95, 1.0), 0, look=(.8, 0, 0))
def shore(s, seed=5):
    q = np.random.default_rng(seed)
    for k in range(11): x = (-2.02 + k * .40 + .08 * q.random()) * s.fit[2]; s.p(['grass_tuft_a', 'grass_tuft_b', 'flowers_pink', 'grass_tuft_c'][k % 4], (x, 1.35 + .10 * q.random() - .20 * abs(x / 2.4 / s.fit[2]) ** 3, 0), q.random() * 360, .9)
    s.p('reeds', (-2.12 * s.fit[2], .66, -.06), 0, .55); s.p('reeds', (2.10 * s.fit[2], .72, -.06), 60, .50); s.p('lotus_patch', (1.75 * s.fit[2], -.55, -.042), 20, .55)
@game('wot', 'เป่าโหวด', 'Isaan wot pan pipe', 'Turn the ring of bamboo pipes against the lip, or throw it to sing in flight.', 'base_grass_m', 3.6, 3.0, 'อีสาน', cat='toy')
def _(s, t):
    ground(s, 'base_grass_m', 74); s.p('log_bench', (0, .10), 0, .78); K = s.k('Thong', 'sit_edge', t * 2, (-.24, .10, -.02), 8, hL=(.035, -.150, .690), hR=(-.035, -.150, .690), hsL='c', hsR='c', eL=(1, .1, -.7), eR=(-1, .1, -.7), oL=((-.5, -.8, .3), (-.8, .4, 0)), oR=((.5, -.8, .3), (.8, .4, 0)), gL=.8, gR=.8, face=dict(mouth_o=.6, blink=.3)); m = (K.fist('L')[0] + K.fist('R')[0]) / 2; s.p('wot_up', m + [0, 0, -.10], 8, .72, R=R('x', -8) @ R('z', 26 * S(t, 4))); s.k('Mali', 'clap', t * 6, (.42, -.12), -28, look=(-.2, 0, .6)); s.k('Klae', 'ram_wong', t * 2, (-.82, -.32), 40)
    for k in range(3): u = (t * 2 + k / 3) % 1; s.p('note_music', (-.12 + .25 * u + .04 * S(u * 2), -.12, .95 + .35 * u), 0, .75 * math.sin(math.pi * u) + .001)
@game('klong_din', 'กลองดิน / กลองหลุม', 'Earth drum', 'Dig a hole, stretch a sheath across it, and beat the taut string so the ground booms.', 'base_dirt_m', 2.8, 2.9, cat='toy', at=(0, 0, .25))
def _(s, t):
    ground(s, 'base_dirt_m', 75); s.p('earth_drum', (0, -.12), 0, 1.45); K = s.k('Juk', 'sit_play', t * 4, (-.56, .08), 80, hR=(-.045, -.255, .19 + .10 * up(S(t, 4))), hL=(.075, -.225, .20), oL=((-.2, -1, -.4), (0, .3, -1)), oR=((0, -1, -.1), (1, 0, -.3)), gL=.1, gR=1, look=(0, -.1, .1)); s.hold(K, 'R', 'stick', R=(70, 0, 0), sc=.62); s.k('Kaew', 'kneel', t * 2, (.58, .06), -80, **{k: v for k, v in clapsit(t * 4).items()}); s.k('Ko', 'ram_wong', t * 2, (.05, .85), 0)
    for k in range(2): u = (t * 4 + k * .5) % 1; s.p('note_music', (.08 + .10 * k, -.12, .28 + .30 * u), 0, .6 * math.sin(math.pi * u) + .001)
@game('ching_cha', 'เล่นชิงช้า', 'Rope swing', 'Ride high on a plank swing while friends push and sing.', 'base_grass_l', 3.4, 4.3, cat='make', at=(0, 0, .85))
def _(s, t):
    ground(s, 'base_grass_l', 76); s.p('swing_frame', (0, 0), 0, 1.12); a = 27 * S(t, 1); piv = np.array([0, 0, 1.93 * 1.12 - .06]); Rm = R('x', a); s.items.append(('p', 'swing_seat', M4(Rm, piv, 1.0))); seat = np.array([0, .015, -1.555 - .295]); M = M4(Rm, piv + Rm @ seat, 1.); s.k('Mali', 'swing_ride', t + .25, (0, 0), 0, mat=M, hL=(.176, -.010, .640), hR=(-.176, -.010, .640), head=(-4 - .35 * a, 0, 0)); s.k('Juk', blend(clip_('idle', t), dict(hip=(0, -.04, -.02), hipr=(14, 0, 0), spine=(8, 0, 0), hL=(.09, -.24, .62), hR=(-.09, -.24, .62), hsL='c', hsR='c', oL=((0, -.4, 1), (0, -1, .2)), oR=((0, -.4, 1), (0, -1, .2)), gL=.05, gR=.05, kL=(.02, -.10, 0), kR=(.02, .06, 0), kRr=(12, 0, 0), face=dict(happy=1, mouth_open=.8)), key(t, [(0, .62), (.12, .70), (.27, .75), (.44, 1.), (.62, .62)])[()]), 0, (.13, 1.12), 6, look=(0, .4, .9)); s.k('Pia', 'clap', t * 5, (-1.55, -.35), 55, look=(0, 0, .8)); s.k('Kaew', 'cheer', t * 4, (1.50, -.45), -50, look=(0, 0, .8))
@game('mae_si', 'แม่ศรี', 'Mae Si trance dance', 'Friends sing around a seated girl until the spirit of the dance arrives.', 'base_dirt_l', 5.2, 3.9, 'กลาง', cat='dance')
def _(s, t):
    ground(s, 'base_dirt_l', 77); s.p('mat', (0, 0, .004), 0, .72); K = s.k('Kaew', 'side_sit', t * 2, (0, .05, .010), 0, spine=(3, 9 * S(t, 2), 0), chest=(0, 5 * S(t, 2, .1), 0), head=(4, -8 * S(t, 2, .15), 0), **waiing(), face=dict(blink=1., happy=.5)); s.wear(K, 'crown')
    for i, (p, n) in enumerate(zip([(1.15 * math.cos(a), .92 * math.sin(a)) for a in np.radians([-18, 28, 72, 108, 152, 198])], ('Pia', 'Mali', 'Suda', 'Thong', 'Ko', 'Klae'))): s.k(n, 'clap', t * 8 + .05 * i, p, head_to(p, (0, 0)), look=(0, 0, .5), spine=(0, 5 * S(t, 4), 0))
    s.p('flowers_white', (.30, -.30), 0, .7)
def waiing(): return dict(hL=(.011, -.165, .575), hR=(-.011, -.165, .575), hsL='c', hsR='c', eL=(1, .1, -.7), eR=(-1, .1, -.7), oL=((-.05, -.35, 1), (-1, 0, 0)), oR=((.05, -.35, 1), (1, 0, 0)), gL=0, gR=0, tL=0, tR=0)
@game('phi_kradong', 'ผีนางด้ง / ผีกระด้ง', 'Winnowing-tray spirit', 'The tray shakes in two pairs of hands and points to what is lost.', 'base_dirt_m', 3.8, 3.1, 'เหนือ อีสาน กลาง', cat='dance')
def _(s, t):
    ground(s, 'base_dirt_m', 78); a = 7 * S(t, 4); b = 6 * S(t, 3, .2); c = np.array([.02 * S(t, 3), .0, .52 + .02 * S(t, 4)]); m = R('x', a) @ R('y', b); s.items.append(('p', 'kradong', M4(m, c - m @ np.array([0, 0, .03]) * 1.1, 1.1))); H = lambda x, y: c + m @ np.array([x, y, .02])
    s.k('Suda', 'idle', t * 2, (-.50, 0), 90, reach={'L': H(-.235, .11), 'R': H(-.235, -.11)}, oL=((-.1, -1, .1), (0, 0, 1)), oR=((.1, -1, .1), (0, 0, 1)), gL=.7, gR=.7, face=dict(wide=.6, mouth_o=.7), look=c); s.k('Pia', 'idle', t * 2 + .5, (.50, 0), -90, reach={'L': H(.235, -.11), 'R': H(.235, .11)}, oL=((-.1, -1, .1), (0, 0, 1)), oR=((.1, -1, .1), (0, 0, 1)), gL=.7, gR=.7, face=dict(wide=.6, mouth_open=.6), look=c); s.k('Klae', 'point', t * 2, (.05, .85), 0, look=c); s.k('Kaew', 'clap', t * 6, (-.78, .85), 25, look=c)
# ---- circle and chasing songs ------------------------------------------------------------------------------------------------------------------
@game('ri_ri_khao_san', 'รีรีข้าวสาร', 'Ri ri khao san (rice-bridge)', 'File under the arch singing; the arms drop on whoever is last.', 'base_grass_l', 11., 4.3, cat='sing')
def _(s, t):
    ground(s, 'base_grass_l', 81); rx, ry = 1.05, .90; x0 = -rx; _, _, tot = track(0, rx, ry); z = 1.02 + .012 * S(t, 8)
    for n, sg in (('Thong', -1), ('Kaew', 1)): x = x0 + sg * .43; s.k(n, 'arch', t * 5, (x, .02), 90 * -sg + 10 * sg, 1.20, arm=1.5, hipr=(-7, 0, 0), spine=(-3, 2 * S(t, 5), 0), reach={'L': (x0 + .02 * sg, .02 + .075 * sg, z), 'R': (x0 + .02 * sg, .02 - .075 * sg, z)}, look=(x0, -1.1, 1.0), lk=.5, oL=((-.1, -.6, .8), (-.2, -1, -.3)), oR=((.1, -.6, .8), (.2, -1, -.3)))
    cyc = round(tot / (.28 * .84))
    for i, n in enumerate(('Juk', 'Pia', 'Klae', 'Mali', 'Ko', 'Aisha')): p, h, _ = track(t - i * .315 / tot + .50, rx, ry); w = math.exp(-(p[1] / .30) ** 2) * (p[0] < 0); m = clip_('chain', t * cyc + i * .5); m.update(hip=np.array(m['hip']) + [0, 0, -.030 * w], spine=np.array(m['spine']) + [15 * w, 0, 0], head=np.array(m.get('head') or (0, 0, 0)) + [4 * w, 0, 0]); i or m.update(clip_('walk', t * cyc), kL=m['kL'], kR=m['kR'], hip=m['hip'], spine=m['spine'], head=m['head'], hL=(.13, -.10, .52), hR=(-.13, -.10, .52)); s.k(n, m, 0, p, h, .84)
@game('ngu_kin_hang', 'งูกินหาง', 'Snake eats its tail', 'Mother snake guards her line of children from the father snake.', 'base_dirt_l', 8., 4.3, cat='sing')
def _(s, t):
    ground(s, 'base_grass_l', 82); rx, ry, D = 1.42, 1.0, .42; _, _, tot = track(0, rx, ry); cyc = round(tot / .28); T = track(t - 5 * D / tot, rx, ry)[0]
    for i, n in enumerate(('Suda', 'Klae', 'Pia', 'Ko', 'Kaew', 'Mali')): p, h, _ = track(t - i * D / tot, rx, ry); ov = dict(hL=(.27, -.06, .58), hR=(-.27, -.06, .58), hsL='c', hsR='c', oL=((1, -.2, .1), (0, -1, 0)), oR=((-1, -.2, .1), (0, -1, 0)), gL=.05, gR=.05) if i == 0 else dict(hL=(.085, -.265, .490), hR=(-.085, -.265, .490)); s.k(n, 'chain', t * cyc + i * .5, p, h, .97, look=None if i else (0, 0, .5), **ov)
    a = math.atan2(T[1], T[0]); q = np.array([math.cos(a) * .42, math.sin(a) * .28]); s.k('Juk', side(t * 11, .05), 0, q, head_to(q, T), 1.0, hL=(.10, -.23, .62), hR=(-.10, -.23, .60), oL=((0, -1, .4), (0, -.4, -1)), oR=((0, -1, .4), (0, -.4, -1)), gL=.25, gR=.25, look=(*T, .5), hipr=(10, 0, 0), spine=(8, 0, 0), face=dict(mouth_open=.9))
@game('suea_kham_huai', 'เสือข้ามห้วย', 'Tiger crosses the creek', 'One child is the creek and strikes higher and higher poses; the tigers leap over without touching.', 'base_dirt_l', 17.6, 4.1, cat='jump', still=0.424)
def _(s, t):
    ground(s, 'base_grass_l', 83); g = (t % 1) * 8; i = int(g); f = g - i; w = np.clip((f - .54) / .20, 0, 1); s.k('Thong', blend(creek(i), creek((i + 1) % 8), w), 0, (0, .30), 0); X = 1.30
    for nm, off in (('Klae', 0.), ('Mali', .5)): K = tiger_leap(s, nm, g + off, X, .02); s.wear(K, 'tiger_ears')
    s.k('Aisha', 'clap', t * 28, (1.42, .98), -38, look=(0, 0, .4)); s.k('Suda', 'cheer', t * 22, (.84, 1.24), -20, look=(0, 0, .4))
def creek(i):
    """The creek's eight poses, low to high: one leg, foot on toe, one hand, both hands, crouch, one elbow, both elbows, standing bent."""
    if i < 4:
        d = dict(hip=(0, .02, -.285), hipr=(-2, 0, 0), spine=(8, 0, 0), chest=(4, 0, 0), head=(4, 0, 0), kL=(-.060, -.30, .012), kLr=(-64, 0, 0), nL=(.25, -.25, 1), kR=(-.115, -.150, -.004), kRr=(20, 40, -50), nR=(1.6, -.5, .5), hL=(.150, .02, .175), hR=(-.150, .02, .175), oL=((.2, -.3, -1), (0, 0, -1)), oR=((-.2, -.3, -1), (0, 0, -1)), eL=(1, .5, 0), eR=(-1, .5, 0), gL=.05, gR=.05, face=dict(happy=1, mouth_open=.5))
        if i > 0: d.update(kR=(-.060, -.30, .142), kRr=(-64, 0, 0), nR=(.25, -.25, 1))
        if i > 1: d.update(hL=(.012, -.290, .292), oL=((0, .05, 1), (-.35, -1, 0)), eL=(1, .1, -.5), spine=(22, 0, 0), chest=(14, 0, 0), head=(-14, 0, 0), face=dict(squint=.5, mouth_open=.4))
        if i > 2: d.update(hR=(-.012, -.300, .402), oR=((0, .05, 1), (.35, -1, 0)), eR=(-1, .1, -.5))
        return d
    d = dict(kL=(.030, -.27, 0), kR=(.030, -.27, 0), kLr=(0, 0, 16), kRr=(0, 0, 16))
    if i < 7:
        d.update(hip=(0, -.215, -.225), hipr=(34, 0, 0), spine=(30, 0, 0), chest=(20, 0, 0), head=(16, 0, 0), nL=(.45, -1, .35), nR=(.45, -1, .35), hL=(.085, -.44, .20), hR=(-.085, -.44, .20), oL=((-.6, -.4, -.4), (-.4, 1, 0)), oR=((.6, -.4, -.4), (.4, 1, 0)), eL=(1, .1, -.4), eR=(-1, .1, -.4), gL=.2, gR=.2, face=dict(squint=.9))
        if i > 4: d.update(hL=(.080, -.36, .400), eL=(1, .05, .45), oL=((-.4, .2, 1), (-.8, 0, 0)))
        if i > 5: d.update(hR=(-.080, -.36, .400), eR=(-1, .05, .45), oR=((.4, .2, 1), (.8, 0, 0)))
        return d
    d.update(hip=(0, -.205, -.030), hipr=(72, 0, 0), spine=(34, 0, 0), chest=(20, 0, 0), head=(-6, 0, 0), hL=(.065, -.36, .095), hR=(-.065, -.36, .095), oL=((0, -.3, -1), (0, 1, 0)), oR=((0, -.3, -1), (0, 1, 0)), gL=.1, gR=.1, face=dict(squint=.6, mouth_open=.6)); return d
def tiger_leap(s, nm, L, X, y):
    """Leg i: run up, leap the creek's pose i, run out, turn round and wait."""
    L = L % 8; i = int(L); f = L - i; z = (.24, .34, .46, .56, .66, .72, .74, .80)[i]; q = 1 if i % 2 == 0 else -1; h = 90 * q; W = clip_('cheer', L * 3); run0 = clip_('run', 0); XJ = .46 + .10 * z; x = lambda u: q * (-X + 2 * X * u); a0, a1 = (X - XJ) / (2 * X), (X + XJ) / (2 * X)
    if f < .08: return s.k(nm, blend(W, run0, f / .08), 0, (x(0), y), h)
    if f < .26: u = ((f - .08) / .18) ** 1.35; return s.k(nm, 'run', u * 2, (x(a0 * u), y), h)
    if f < .52:
        u = (f - .26) / .26; k = .5 * z; fl = dict(hip=(0, -.02, .02), hipr=(20, 0, 0), spine=(8, 0, 0), head=(-16, 0, 0), kL=(.02, -.20, .12 + .16 * k), kR=(.02, .20, .16 + .16 * k), kLr=(-14, 0, 0), kRr=(50, 0, 0), hL=(.21, -.10, .74), hR=(-.21, -.10, .74), hsL='c', hsR='c', oL=((.2, -.5, .8), (0, -1, -.3)), oR=((-.2, -.5, .8), (0, -1, -.3)), eL=(.6, .4, -.4), eR=(-.6, .4, -.4), gL=.4, gR=.4, face=dict(mouth_open=1., wide=.3)); w = min(1, u / .22, (1 - u) / .22); return s.k(nm, blend(run0, fl, w), 0, (x(a0 + (a1 - a0) * u), y, z * 4 * u * (1 - u)), h)
    if f < .70: u = 1 - (1 - (f - .52) / .18) ** 1.6; return s.k(nm, 'run', u * 2, (x(a1 + (1 - a1) * u), y), h)
    w = min((f - .70) / .10, 1); return s.k(nm, blend(run0, W, w), 0, (x(1), y), h + 180 * smooth(.76, .98, f))
@game('kratai_kha_diao', 'กระต่ายขาเดียว', 'One-legged rabbit', 'The "rabbit" hops on one leg to tag runners inside the ring.', 'base_dirt_l', 5.0, 4.0, cat='chase', still=.70)
def _(s, t):
    ground(s, 'base_dirt_l', 84); s.p('ring_l', (0, 0), 0, 1.22); r = .92; _, _, tot = track(0, r, r * .84); nh = round(tot / .50); c = t * nh; K = s.k('Suda', 'hop', c, track(hopu(c) / nh, r, r * .84)[0], track(hopu(c) / nh, r, r * .84)[1]); s.wear(K, 'rabbit_ears')
    for i, n in enumerate(('Juk', 'Pia', 'Ko')): u = t + .20 + i * .19; p, h, _ = track(u, r * [1.06, .92, 1.06][i], r * .84 * [1.06, .92, 1.06][i]); s.k(n, 'run', t * round(tot / .58) + i * .3, p, h, look=None, head=(0, 0, 14))
@game('ti_chap', 'ตี่จับ', 'Ti chap (tag on one breath)', 'Cross the line humming "tiiii", tag someone and get home on one breath.', 'base_dirt_l', 4.8, 4.5, cat='chase')
def _(s, t):
    ground(s, 'base_dirt_l', 85); s.p('ti_court', (0, 0), 0, .92); x = .45 + .39 * S(t, 1); c = (x - .45) / .26; K = s.k('Klae', side(-c * 1.0, .065), 0, (x * 1., -.05), 90, look=(1.6, 0, .5)) if False else None; lx = .36 + .34 * S(t); g = clip_('walk', lx / .34); g.update(hipr=(14, 0, 0), spine=(8, 0, 0), hip=(0, 0, -.035), hL=(.15, -.22, .58 + .03 * S(t, 6)), hR=(-.15, -.22, .60 - .03 * S(t, 6)), hsL='c', hsR='c', oL=((0, -1, .3), (-.3, -.3, -1)), oR=((0, -1, .3), (.3, -.3, -1)), gL=.1, gR=.1, face=dict(grit=.8, squint=.3)); s.k('Klae', g, 0, (lx, 0), 90, look=(1.6, .3, .5))
    for i, (n, x0, y, ph) in enumerate((('Pia', 1.22, -.55, 0), ('Thong', 1.42, .10, .1), ('Mali', 1.12, .68, .2))): dx = .18 * S(t, 1, ph * .3); dy = .12 * S(t, 2, ph); s.k(n, side(-dy / .26, .05), 0, (x0 + dx * .4, y + dy), head_to((x0, y), (lx, 0)), look=(lx, 0, .5), hL=(.14, -.19, .52), hR=(-.14, -.19, .52), oL=((.1, -1, .2), (-.4, -.3, -.6)), oR=((-.1, -1, .2), (.4, -.3, -.6)), hip=(0, .03, -.06), hipr=(14, 0, 0), face=dict(wide=.4, mouth_open=.5))
    for n, y, ph in (('Juk', -.52, 0), ('Suda', .55, .4)): s.k(n, 'cheer', t * 6 + ph, (-1.15, y), 85, look=(lx, 0, .6))
@game('toei', 'เตย', 'Toei (line guards)', 'Runners weave through a grid while guards patrol every line.', 'base_dirt_l', 5.0, 4.6, cat='chase')
def _(s, t):
    ground(s, 'base_dirt_l', 86); s.p('toey_court', (0, 0), 0, 1.18)
    for i, (n, x, ph, A) in enumerate((('Thong', -.59, 0, .72), ('Kaew', .59, .35, .72), ('Ko', 1.77, .6, .60))): y = A * S(t, 1, ph); s.k(n, side(-y / .26, .065), 0, (x, y), -90, hL=(.28, -.06, .57), hR=(-.28, -.06, .57), hsL='c', hsR='c', oL=((1, -.2, 0), (0, -1, 0)), oR=((-1, -.2, 0), (0, -1, 0)), gL=.05, gR=.05, hip=(0, 0, -.045), look=(x - 1, -y * .4, .5), face=dict(wide=.3, mouth_open=.4))
    for i, (n, x, ph) in enumerate((('Klae', -1.18, .5), ('Mali', 0., .85), ('Juk', 1.18, .1))): y = .62 * S(t, 1, ph); s.k(n, side(y / .26, .065), 0, (x, y), 90, look=(x + 1, y, .5), hip=(0, 0, -.05), hipr=(12, 0, 0), spine=(6, 0, 0), hL=(.13, -.13, .50), hR=(-.13, -.13, .50), gL=.6, gR=.6, face=dict(happy=.9, mouth_open=.6))
@game('ling_ching_lak', 'ลิงชิงหลัก', 'Monkeys swap posts', 'Everyone changes posts at once; the monkey without one tries to steal it.', 'base_grass_l', 8., 4.4, cat='chase')
def _(s, t):
    ground(s, 'base_grass_l', 87); P = [np.array(p) for p in ((-1.45, -.80), (1.45, -.80), (1.45, .85), (-1.45, .85))]
    for p in P: s.p('post_one', p * 1.08)
    Q = [p * .90 for p in P]
    for i, n in enumerate(('Juk', 'Pia', 'Thong', 'Mali')): runner(s, n, t, [Q[(i + k) % 4] for k in range(4)], 'cheer', .50, .60, face_to=(0, 0), wt=t * 8)
    a = t * 4; x = .16 * S(t, 4); K = s.k('Ko', side(x / .26, .065), 0, (x, .02), 0 + 40 * S(t, 2), hL=(.12, -.05, .82), hR=(-.12, -.18, .55), oL=((-.4, 0, 1), (0, -.6, -.6)), gL=.4, gR=.4, face=dict(mouth_o=.8, wide=.3))
@game('cham_chi', 'จ้ำจี้มะเขือเปราะ', 'Cham chi counting rhyme', 'Poke each hand round the circle to the rhyme; the last one is out.', 'base_deck', 3., 2.5, cat='sing', at=(0, 0, .25))
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); T = []
    for i, (n, x) in enumerate((('Mali', -.47), ('Klae', .47))):                                                      # two players, four hands flat on the mat
        p = (x, .05); h = head_to(p, (0, .05)); a = math.radians(h); s.k(n, 'sit', t * 2 + i * .3, p, h, look=(0, .03, .16), hL=(.075, -.270, .105), hR=(-.075, -.270, .105), oL=((-.05, -1, -.12), (0, 0, -1)), oR=((.05, -1, -.12), (0, 0, -1)), gL=.0, gR=.0, tL=0, tR=0, spine=(16, 0, 0), chest=(10, 0, 0))
        T += sorted([(p[0] + lx * math.cos(a) + .31 * math.sin(a), p[1] + lx * math.sin(a) - .31 * math.cos(a)) for lx in (.075, -.075)], key=lambda q: q[1] * (1 if i == 0 else -1))
    O = [0, 1, 2, 3, 2, 1]; k = t * 6; i = int(k) % 6; f = k % 1; q = np.array([*T[O[i]], 0.]); r = np.array([*T[O[(i + 1) % 6]], 0.]); g = q + (r - q) * smooth(.45, 1, f) + [0, 0, .075 + .08 * math.sin(math.pi * smooth(.45, 1, f))]   # the caller pokes one hand per beat
    s.k('Suda', 'kneel', t * 2, (-.02, .39), 3, reach={'R': g + [0, .035, .03]}, hL=(.10, -.12, .30), oR=((0, -.6, -1), (.2, .6, -.5)), gR=.6, spine=(24, 0, 0), chest=(12, 0, 0), look=(0, -.25, .22), face=dict(happy=1, mouth_open=.6))
@game('ka_fak_khai', 'กาฟักไข่', 'Crow guards the eggs', 'Snatch the eggs from the ring without being tagged by the crow.', 'base_dirt_l', 5.2, 4.0, cat='chase')
def _(s, t):
    ground(s, 'base_dirt_l', 89); s.p('ring_m', (0, 0), 0, 1.0); s.p('eggs_nest', (0, 0), 0, 1.6); a = 2 * math.pi * t; r = .42; p = (r * math.cos(a), r * math.sin(a)); cyc = round(2 * math.pi * r / .26); h = math.degrees(a) + 90; K = s.k('Juk', side(t * cyc, .065), 0, p, h, hL=(.26, -.05, .60 + .04 * S(t, 10)), hR=(-.26, -.05, .60 + .04 * S(t, 10)), hsL='c', hsR='c', oL=((1, -.2, .1), (0, -.3, -1)), oR=((-1, -.2, .1), (0, -.3, -1)), gL=.05, gR=.05, hip=(0, 0, -.05), hipr=(10, 0, 0), face=dict(mouth_open=.9)); s.wear(K, 'crow_wings')
    for i, n in enumerate(('Pia', 'Thong', 'Kaew', 'Klae', 'Mali')):
        b = 2 * math.pi * (i / 5 + .05); d = abs((t - i / 5 - .05 + .5) % 1 - .5); g = key(t - i / 5, [(0, 0), (.30, 0), (.42, 1), (.55, 1), (.66, 0)])[()]; q = (1.20 * math.cos(b), 1.0 * math.sin(b)); s.k(n, blend(clip_('idle', t * 2 + i * .2, hip=(0, 0, -.03), hipr=(8, 0, 0), hL=(.12, -.16, .50), hR=(-.12, -.16, .50), hsL='c', hsR='c'), dict(hip=(0, -.05, -.10), hipr=(26, 0, 0), spine=(16, 0, 0), chest=(8, 0, 0), head=(-22, 0, 0), kL=(.02, -.16, 0), kR=(.02, .08, 0), kRr=(26, 0, 14), hR=(-.03, -.33, .34), hL=(.14, .02, .50), oR=((.1, -1, -.5), (0, .4, -1)), gR=.15, gL=.3, face=dict(squint=.4, happy=.8)), float(g)), 0, q, head_to(q, (0, 0)), look=(*p, .5) if g < .5 else (0, 0, .1))
@game('son_ha', 'ซ่อนหา / โป้งแปะ', 'Hide and seek', 'Count at the home tree, then find friends behind jars, hay and bushes.', 'base_grass_l', 5.2, 4.5, cat='chase', at=(0, 0, .55))
def _(s, t):
    ground(s, 'base_grass_l', 90, skip=((-1.5, .3, .5), (1.3, .9, .5))); s.p('small_tree', (-.95, .42, -.04), 0, 1.0); s.k('Suda', 'cover_eyes', t * 3, (-.95, .10), 180, look=None); s.p('water_jar', (1.32, -.30), 0, .72); s.p('haystack', (.72, .92), 0, .60); s.p('bush', (1.85, .55), 0, .62)
    pk = lambda ph: smooth(.1, .3, (t + ph) % 1) * (1 - smooth(.7, .9, (t + ph) % 1)); s.k('Klae', 'hide', t * 2, (1.34 + .20 * pk(0), .10 - .02 * pk(0)), -50, look=(-.9, 0, .5)); s.k('Mali', 'hide', t * 2 + .4, (1.18 + .06 * pk(.4), .98), -60, look=(-.9, 0, .5)); K = s.k('Ko', 'sneak', t * 5, (.02, -.72), -95 + 180 + 10, look=(-.9, .1, .5), hL=(.02, -.17, .665), oL=((-.3, -.3, 1), (-1, 0, 0)), gL=.6, hsL='c')
@game('phong_phang', 'โพงพาง', 'Phong phang (blind fish trap)', 'A blindfolded catcher in a ring of hands must name the fish it nets.', 'base_dirt_l', 9., 4.2, cat='sing')
def _(s, t):
    ground(s, 'base_grass_l', 91); hand_ring(s, ('Juk', 'Pia', 'Klae', 'Mali', 'Thong', 'Aisha', 'Ko'), .82, -t, round(2 * math.pi * .82 / .26), t); a = 360 * t; q = (.20 * S(t, 1), .16 * C(t, 1)); K = s.k('Suda', 'blind_walk', t * 7, q, 180 - 360 * t + 70); s.wear(K, 'blindfold_worn')
@game('ai_khe', 'อ้ายเข้อ้ายโขง', 'Crocodile, crocodile!', 'Tease the crocodile from the bank and leap ashore before it bites.', 'base_river_l', 4.8, 4.3, cat='chase', at=(0, .1, .3), still=0.0)
def _(s, t):
    s.p('base_river_l'); shore(s, 6); x = .85 * S(t); v = C(t); g = clip_('sneak', x / .28); jaw = .06 * (1 + S(t, 6)); K = s.k('Juk', g, 0, (x, -.12, -.30), 180 - 78 * v, hL=(.0, -.235, .60 + jaw), hR=(-.0, -.235, .56 - jaw), hsL='c', hsR='c', oL=((0, -1, .3), (0, -.2, -1)), oR=((0, -1, -.3), (0, -.2, 1)), eL=(1, .2, .2), eR=(-1, .2, -.4), gL=.1, gR=.1, look=(x * .6, .9, .5), lk=.5, face=dict(mouth_open=1.)); s.wear(K, 'croc_hat'); s.p('foam_ring', (x, -.12, -.043), 0, .24 + .03 * S(t, 4)); s.p('foam_ring', (x - .12 * v, -.12, -.044), 60, .36 + .05 * S(t, 4, .5))
    for i, (n, X) in enumerate((('Pia', -1.25), ('Klae', -.42), ('Suda', .42), ('Ko', 1.25))): d = math.exp(-((X - x) / .42) ** 2); s.k(n, blend(clip_('clap', t * 7 + i * .2), clip_('cheer', t * 7 + i * .3, face=dict(mouth_open=1, wide=.6)), d), 0, (X, 1.02 + .20 * d), 0, look=(x, -.1, .4))
@game('khai_taengmo', 'ขายแตงโม', 'Selling watermelons', 'The buyer taps every "melon" on the head to find a ripe one.', 'base_grass_l', 5.0, 3.9, cat='make')
def _(s, t):
    ground(s, 'base_grass_l', 93); N = ('Klae', 'Mali', 'Ko', 'Aisha'); X = [-.78, -.26, .26, .78]; k = t * 4; i = int(k) % 4; f = k % 1; g = lambda n: math.exp(-((f - .5) / .16) ** 2) if n == i else 0.
    for j, (n, x) in enumerate(zip(N, X)): s.k(n, 'squat', t * 2 + j * .2, (x, .10), 0, hL=(.10, -.150, .30), hR=(-.10, -.150, .30), oL=((-1, -.2, .1), (0, 1, 0)), oR=((1, -.2, .1), (0, 1, 0)), hip=(0, .055, -.232 - .02 * g(j)), head=(8 + 10 * g(j), 0, 0), face=dict(squint=1 * g(j), happy=.9))
    xx = lerp(X[i], X[(i + 1) % 4], 0)[()] if True else 0; bx = 1.0 * S(t, 1) * 0 + (X[i] if f < .72 else X[i] + (X[min(i + 1, 3)] - X[i]) * smooth(.72, 1, f)) if i < 3 else (X[3] if f < .5 else X[3] + (X[0] - X[3]) * smooth(.5, 1, f)); kk = float(abs(S(f * 2)) * (f < .72)); s.k('Suda', side(bx / .26, .05), 0, (bx + .10, .56), 0, 1.06, reach={'R': (bx + .0, .22, .82 - .06 * g(i) + .08 * smooth(.66, .76, f) * (1 - smooth(.94, 1., f)))}, oR=((.1, -1, -.6), (0, .4, -1)), gR=.8, spine=(18, 0, 0), chest=(10, 0, 0), hipr=(10, 0, 0), look=(bx, .1, .6)); s.p('watermelons', (1.42, -.05), 0, 1.35); s.k('Juk', 'point', t * 3, (-1.45, .15), 60, look=(bx, .1, .6))
@game('khi_ma_song_mueang', 'ขี่ม้าส่งเมือง', 'Ride a horse to town', 'Guess wrong and you become the horse that carries the winner to town.', 'base_grass_l', 8., 4.4, cat='race', at=(0, 0, .5))
def _(s, t):
    ground(s, 'base_grass_l', 94); s.p('home_tree_sign', (.0, .0), 0, 1.35); s.p('home_square', (0, 0)); _, _, tot = track(0, 1.60, 1.08); cyc = round(tot / .27)
    for i, (c, r) in enumerate((('Thong', 'Pia'), ('Juk', 'Aisha'), ('Ko', 'Mali'))): p, h, _ = track(t + i / 3, 1.60, 1.08); rider(s, c, r, t * cyc + i * .3, p, h)
@game('suea_kin_wua', 'เสือกินวัว', 'Tiger and cow', 'A ring of friends opens for the cow and closes on the tiger.', 'base_dirt_l', 9., 4.4, cat='chase')
def _(s, t):
    ground(s, 'base_grass_l', 95); hand_ring(s, ('Klae', 'Pia', 'Thong', 'Mali', 'Suda', 'Kaew'), .72, t, -round(2 * math.pi * .72 / .26), t, lift=.0); K = s.k('Ko', 'idle', t * 3, (0, .0), 40 * S(t, 2), hL=(.12, -.17, .50 + .02 * S(t, 6)), hR=(-.12, -.17, .50 + .02 * S(t, 6)), hsL='c', hsR='c', gL=.8, gR=.8, face=dict(wide=.5, mouth_o=.5)); s.wear(K, 'cow_horns'); rx, ry = 1.42, 1.18; _, _, tot = track(0, rx, ry); p, h, _ = track(-t, rx, ry, False); h += 180; K = s.k('Juk', 'sneak', t * round(tot / .28), p, h, look=(0, 0, .5), lk=.8, face=dict(mouth_open=.9, squint=.2)); s.wear(K, 'tiger_ears')
@game('krarok_ching_phrong', 'กระรอกชิงโพรง', 'Squirrels swap hollows', 'Pairs form hollow trees; squirrels dash to a new hollow on the call.', 'base_grass_l', 6.4, 4.5, cat='chase')
def _(s, t):
    ground(s, 'base_grass_l', 96); T = [(-1.35, .12), (1.35, .12)]; N = [('Thong', 'Suda'), ('Klae', 'Kaew')]; a = t * 2 % 1; op = key(a, [(0, 1), (.62, 1), (.78, 0), (.90, 0)])[()]
    for (x, y), (n, m) in zip(T, N):
        z = .52 + .42 * op; w = .17
        for q, nm in ((1, n), (-1, m)): s.k(nm, 'arch' if False else 'idle', t * 4 + q * .2, (x + .0, y + q * .28), 0 if q > 0 else 180, 1.10, reach={'L': (x + q * w, y, z), 'R': (x - q * w, y, z)}, oL=((-.1, -1, .4), (0, 0, -1)), oR=((.1, -1, .4), (0, 0, -1)), gL=.5, gR=.5, clavL=(0, 14 * op, 0), clavR=(0, 14 * op, 0), eL=(1, .2, 0), eR=(-1, .2, 0), face=dict(happy=1, mouth_open=.8 * op))
    for i, n in enumerate(('Pia', 'Ko')): e = [np.array(T[i]) + [0, -.0], np.array(T[1 - i]) + [0, 0]]; lane = (-.42 if i == 0 else .42); squirrel(s, n, t, e, lane)
    s.k('Juk', 'cheer', t * 8, (0, 1.12), 0)
def squirrel(s, nm, t, E_, lane):
    p, q, f, d = shuttle(t, E_); u = np.clip((f - .08) / .50, 0, 1); g = smooth(0, 1, u) * .25 + u * .75; sg = 1 if q[0] > p[0] else -1; y = lane * math.sin(math.pi * u); pos = np.array([p[0] + (q[0] - p[0]) * g, p[1] + y]); h = sg * 90 + sg * math.degrees(math.atan2(lane * math.pi * math.cos(math.pi * u), d)) * (0 < u < 1); n = round(d / .6); I = clip_('idle', t * 4, hL=(.06, -.17, .58), hR=(-.06, -.17, .58), hsL='c', hsR='c', gL=.7, gR=.7); s.k(nm, blend(I, clip_('run', u * n), min(f / .12, 1)) if f < .3 else blend(clip_('run', u * n), I, np.clip((f - .56) / .08, 0, 1)), 0, pos, h + (180 * smooth(.66, .92, f) if f > .58 else 0), .92)
from . import games3  # noqa: E402,F401  registers the games added after the cultural review
