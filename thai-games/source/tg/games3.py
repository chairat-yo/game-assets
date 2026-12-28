"""Games added after the cultural review. Same conventions as games.py; rules for the entries marked [rule] were read on openbase.in.th."""
import math, numpy as np
from .games2 import *
from .games2 import S, C, G, game, ground, walkers, watcher, clapsit, rider, bounce, AW, runner, side, hand_ring, fwd, left, waiing, shuttle
from .geo import R, nz, smooth
from .stage import ring, track, arc, head_to, key, lerp, up, blink, aim, blend, clip_, M4, rotm
@game('nam_khuen_nam_long', 'น้ำขึ้นน้ำลง', 'High tide, low tide', 'The circle is the canal: jump in on "low tide", out on "high tide"; whoever is wrong is out.', 'base_dirt_l', 4.8, 4.0, cat='jump')          # [rule]
def _(s, t):
    ground(s, 'base_dirt_l', 101); s.p('ring_l', (0, 0), 0, .88); a = t % 1; N = ('Klae', 'Mali', 'Ko', 'Pia', 'Thong')
    for i, n in enumerate(N):
        A = math.radians(188 + i * 41 if i < 4 else 90); A = math.radians([196, 248, 292, 344, 128][i]); d = np.array([math.cos(A), math.sin(A) * .92]); dl = .012 * i; e = (a - dl) % 1; hop = lambda x: math.sin(math.pi * np.clip(x, 0, 1)); j1, j2 = (e - .16) / .11, (e - .66) / .11; w = smooth(0, 1, np.clip(j1, 0, 1)) - smooth(0, 1, np.clip(j2, 0, 1)); r = 1.36 - .66 * w; z = .24 * (hop(j1) + hop(j2)); pre = up(1 - abs(e - .13) / .06) + up(1 - abs(e - .63) / .06); land = up(1 - abs(e - .30) / .05) + up(1 - abs(e - .80) / .05); c = .06 * pre + .05 * land; b = up(z * 4); h = head_to(d * 1.36, (0, 0))
        s.k(n, dict(clip_('idle', t * 2 + i * .2), hip=(0, 0, -c), kL=(.02, 0, .35 * z), kR=(.02, 0, .35 * z), kLr=(24 * min(b, 1), 0, 10), kRr=(24 * min(b, 1), 0, 10), hL=(.17 + .10 * min(b, 1), -.04, .45 + .28 * min(b, 1)), hR=(-.17 - .10 * min(b, 1), -.04, .45 + .28 * min(b, 1)), hsL='c', hsR='c', gL=.1, gR=.1, face=dict(mouth_open=min(b, 1), happy=.8)), 0, (*(d * r), z), h, look=(0, .9, .8), lk=.45)
    s.k('Kaew', 'point', t * 4, (0.35, 1.36), 6, look=(0, 0, .5), hR=lerp((-.10, -.22, .50), (-.12, -.16, .80), .5 - .5 * math.tanh(8 * S(a, 1, .08))), hsR='c')
@game('tae_hun', 'แตะหุ่น / แปะแข็ง', 'Freeze tag statues', 'Freeze as a statue when tagged; the tagger pulls faces to make you laugh and move.', 'base_dirt_l', 9., 4.2, cat='chase')                      # [rule]
def _(s, t):
    ground(s, 'base_grass_l', 102); P = [(-1.22, -.30), (-.42, .82), (.62, .74), (1.24, -.26)]; Q = [(-.66, -.36), (-.16, .22), (.36, .20), (.70, -.38)]; F = [clip_('run', .18), clip_('kick', .5), clip_('ram_wong', .2), clip_('cheer', .22)]; N = ('Klae', 'Ko', 'Pia', 'Mali'); a = t * 4; k = int(a) % 4; f = a % 1
    F[0].update(kR=(-.02, .16, .13), kRr=(52, 0, 0), kL=(-.02, 0, 0), kLr=(0, 0, 4), hip=(-.03, 0, -.004)); F[3].update(hip=(-.03, 0, 0), kL=(.03, -.03, .13), kLr=(20, 0, 0), kR=(-.03, 0, 0), kRr=(0, 0, 0))
    for i, (n, p) in enumerate(zip(N, P)): g = smooth(.52, .66, f) * (1 - smooth(.90, 1., f)) if i == k else 0.; d = dict(F[i]); d['face'] = dict(happy=g, mouth_open=.9 * g, wide=.7 * (1 - g)); d['spine'] = np.array(d.get('spine', (0, 0, 0)), float) + [0, 3.2 * g * S(t, 44), 0]; s.k(n, d, 0, p, head_to(p, (0, -.9)) if i in (1, 2) else [38, 0, 0, -38][i])
    runner(s, 'Juk', t - .125, [Q[3], Q[0], Q[1], Q[2]], 'cheer', .40, face_to=None, look=None) if False else face_puller(s, t, P, Q)
def face_puller(s, t, P, Q):
    a = t * 4; k = int(a) % 4; f = a % 1; p, q = np.array(Q[(k - 1) % 4]), np.array(Q[k]); d = np.linalg.norm(q - p); h0 = head_to(p, q); prev, nxt = head_to(Q[(k - 1) % 4], P[(k - 1) % 4]), head_to(Q[k], P[k]); ang = lambda x, y, w: x + ((y - x + 180) % 360 - 180) * w; cyc = max(1, round(d / .58))
    silly = dict(clip_('cheer', .5), hip=(0, 0, -.035 + .012 * S(t, 24)), hipr=(14, 0, 0), spine=(6, 7 * S(t, 12), 0), head=(-8, 10 * S(t, 12, .1), 0), hL=(.155, -.055, .800), hR=(-.155, -.055, .800), oL=((.45, .1, 1), (0, -1, 0)), oR=((-.45, .1, 1), (0, -1, 0)), eL=(1, .4, -.2), eR=(-1, .4, -.2), kL=(.04, 0, 0), kR=(.04, 0, 0), kLr=(0, 0, 20), kRr=(0, 0, 20), face=dict(mouth_open=1., wide=.8))
    if f < .10: return s.k('Juk', blend(silly, clip_('run', 0), f / .10), 0, p, ang(prev, h0, f / .10))
    if f < .42: u = (f - .10) / .32; u = .4 * u + .6 * u * u * (3 - 2 * u); return s.k('Juk', 'run', u * cyc, p + (q - p) * u, h0)
    w = min((f - .42) / .10, 1); return s.k('Juk', blend(clip_('run', 0), silly, w), 0, q, ang(h0, nxt, w))
@game('ti_kai', 'ตีไก่ (หญ้าแพรก)', 'Grass-stalk cockfight', 'Strike each other\'s knotted grass heads in turn; the head that flies off has lost.', 'base_grass_s', 2.6, 2.4, cat='toy', at=(0, 0, .3), still=.23)   # [rule]
def _(s, t):
    ground(s, 'base_grass_s', 103); a = t * 2; w = int(a) % 2; f = a % 1; hit = key(f, [(0, 0), (.30, -1.), (.44, 1.), (.55, .7), (.85, 0)])[()]
    for j, (n, x) in enumerate((('Klae', -.42), ('Juk', .44))):
        e = hit if j == w else 0.; r = math.exp(-7 * max(f - .44, 0)) * (f > .44) * math.sin(40 * (f - .44)) if j != w else 0.; sg = 1 if x < 0 else -1
        K = s.k(n, 'squat', t * 2 + j * .4, (x, .02 + .06 * j), 72 if x < 0 else -58, hL=(.105, -.150, .30), hR=(-.045 + .02 * j, -.225 - .030 * up(e) + .02 * up(-e), .360 + .055 * up(-e) - .012 * up(e)), oR=((.2, -1, .25), (1, .2, 0)), gR=1, look=(0, -.05, .56), face=dict(squint=.5 * up(e), happy=.3, mouth_open=.5))
        A = math.radians(20 + 46 * up(e) - 40 * up(-e) - 14 * r); s.items.append(('p', 'grass_head', M4(aim(np.array([sg * math.sin(A), -.12, math.cos(A)])), K.fist('R')[0], 2.0)))          # the striker's stalk whips down across the one held up
    s.k('Mali', 'squat', t * 2 + .2, (.10, .70), 0, look=(0, 0, .45), hL=(.06, -.17, .54), hR=(-.06, -.17, .54), hsL='c', hsR='c'); s.p('grass_patch', (-.78, .48), 0, 1.0); s.p('grass_patch', (.92, .44), 70, .9)
@game('i_ka_hup_pik', 'อีกาหุบปีก', 'The crow folds its wings', 'Touch the crow\'s open palm with one finger and pull away before the hand snaps shut.', 'base_dirt_m', 4.2, 3.0, cat='sing', at=(0, 0, .5))     # [rule]
def _(s, t):
    ground(s, 'base_dirt_m', 104); a = t % 1; g = smooth(.62, .645, a) * (1 - smooth(.86, .94, a)); away = smooth(.63, .68, a) * (1 - smooth(.90, .99, a)); c = np.array([-.03, -.13, .565 + .008 * S(t, 6)]); s.k('Thong', 'idle', t * 2, (-.36, -.06), 74, reach={'R': c}, oR=((.15, -1, .06), (0, 0, -1)), gR=.02 + .93 * g, tR=.0 + .9 * g, look=(.3, -.2, .75), lk=.5, spine=(6, 0, 0), face=dict(mouth_open=.5 + .5 * g, happy=.8, squint=.4 * g))
    for i, (n, p) in enumerate((('Mali', (.36, -.16)), ('Ko', (.30, .28)), ('Aisha', (-.12, .32)))):
        d = np.array([*p, 0.]) - [c[0], c[1], 0]; d = nz(d); q = c + d * (.055 + .20 * away) - [0, 0, .085 - .05 * away] + [0, 0, .006 * S(t, 4, i / 3)]; h = head_to(p, c[:2]); L = R('z', h).T @ (c - q); s.k(n, 'idle', t * 2 + i * .3, p, h, reach={'R': q}, oR=((float(L[0]), float(L[1]) - .3, .9 - .5 * away), (1, 0, .2)), gR=.62, look=c, hip=(0, .05 * away, -.01), spine=(6 - 14 * away, 0, 0), face=dict(wide=.8 * away, mouth_open=away, happy=.7 * (1 - away)))
@game('i_khit_i_khian', 'อีขีดอีเขียน', 'Flick the tamarind seeds', 'Draw a line between two seeds, then flick one to hit the other; two to four can play.', 'base_dirt_s', 3., 2.3, cat='ground', at=(0, 0, .2))   # [rule]
def _(s, t):
    ground(s, 'base_dirt_s', 105); a = t * 2 % 1; u = np.clip((a - .52) / .18, 0, 1); A, B = np.array([-.17, -.13, .006]), np.array([.10, -.07, .006]); hit = u >= 1; v = np.clip((a - .70) / .16, 0, 1); v = 1 - (1 - v) ** 2; back = smooth(.93, 1., a); p = (A + (B - A) * u * .90) * (1 - back) + A * back; q = (B + np.array([.15, .035, 0]) * v) * (1 - back) + B * back
    s.p('seed_one', p, 30 + 200 * u, 2.6); s.p('seed_one', q, 80 + 160 * v, 2.6)
    for k, (x, y) in enumerate(((-.03, .10), (.15, .09), (-.14, .04), (.05, -.23), (.24, -.17))): s.p('seed_one', (x, y, .004), 71 * k, 2.4)
    s.k('Pia', 'squat_play', a, (-.50, .02), 72, hR=(-.045, -.235, .085), look=(0, -.1, 0)); s.k('Klae', 'squat', t * 2, (.54, .08), -72, look=(0, -.1, .05)); s.k('Juk', 'squat', t * 2 + .4, (.04, .60), 0, look=(0, -.1, .05), hL=(.075, -.20, .33), hR=(-.05, -.24, .36), gR=.6, oR=((.1, -1, .1), (1, 0, -.4)))
@game('dom_dokmai', 'ดมดอกไม้', 'Sniff the flowers', 'Blindfolded, hands behind your back, walk to the hanging garland and touch it with your nose.', 'base_dirt_l', 6.4, 3.9, cat='contest', at=(0, 0, .55))    # [rule]
def _(s, t):
    ground(s, 'base_dirt_l', 106); s.p('pot_line_bare', (.18, .06)); a = t % 1; e = (a - .52) % 1; sw = 9 * math.exp(-2.2 * e) * math.sin(e * 22); sm = smooth(.44, .52, a) * (1 - smooth(.66, .74, a)); s.p('flower_hang', (.40, .06, 1.62), 0, 1.02, R=(0, -sw, 0)); s.p('flower_hang', (-.62, .06, 1.62), 40, .94)
    x = -.42 + .50 * (smooth(.04, .44, a) * (1 - smooth(.72, .98, a))); mv = (a < .46) or (a > .70); c = (x + .42) / .20; g = clip_('blind_walk', c); g.update(hL=(.050, .135, .400), hR=(-.050, .135, .400), hsL='w', hsR='w', eL=(1, .5, 0), eR=(-1, .5, 0), oL=((-1, .2, -.3), (0, 1, 0)), oR=((1, .2, -.3), (0, 1, 0)), gL=.3, gR=.3, head=(-12 * sm + 4 * S(t, 4) * (1 - sm), 0, 0), spine=(5 + 7 * sm, 0, 0), face=dict(happy=sm, mouth_open=.3 * sm)); K = s.k('Kaew', g, 0, (x, -.12), 90 - 12 + 4 * S(t, 2)); s.wear(K, 'blindfold_worn')
    s.k('Ko', 'point', t * 4, (1.18, .16), -72, look=(.35, 0, .8)); s.k('Mali', 'clap', t * 10, (.42, 1.26), 4, look=(.1, 0, .8)); s.k('Thong', 'cheer', t * 8, (-1.20, .20), 66, look=(.2, 0, .8))
@game('kao_i_dontri', 'เก้าอี้ดนตรี', 'Musical chairs', 'Dance round the chairs to the drum; when it stops, one chair is always missing.', 'base_grass_l', 12., 4.2, cat='circle')                         # [rule]
def _(s, t):
    ground(s, 'base_grass_l', 107)
    for k in range(5): a = 2 * math.pi * k / 5 + math.pi / 2; p = (.44 * math.cos(a), .38 * math.sin(a)); s.p('small_chair', p, head_to((0, 0), p), .92)
    rx, ry = 1.12, .94; _, _, tot = track(0, rx, ry)
    for i, n in enumerate(('Mali', 'Juk', 'Pia', 'Thong', 'Suda', 'Klae')): p, h, _ = track(t + i / 6, rx, ry); s.k(n, 'ram_walk' if i % 2 else 'walk', t * round(tot / (.64 if i % 2 else .42)) + i * .3, p, h, .98, look=(0, 0, .5), lk=.35, face=dict(happy=.9, mouth_open=.5))
    s.k('Ko', 'drum', t * 17, (1.72, .74), -52, look=(0, 0, .5)); q = np.array([1.72, .74]) + fwd(-52) * .22; s.p('klong_yao', q, 0, .56)
    for k in range(2): u = (t * 6 + k * .5) % 1; s.p('note_music', (1.52 + .05 * S(u), .62, .86 + .36 * u), 0, .75 * math.sin(math.pi * u) + .001)
@game('pao_ying_chup', 'เป่ายิ้งฉุบ', 'Pao ying chup (rock-paper-scissors)', 'Chant "pao ying chup!" and show hammer, paper or scissors; used to pick sides for every other game.', 'base_dirt_m', 3.6, 3.0, cat='sing', at=(0, 0, .5), still=.55)
def _(s, t):
    ground(s, 'base_dirt_m', 108); a = t % 1; b = up(math.sin(2 * math.pi * a / .15)) * (a < .45); show = smooth(.45, .49, a) * (1 - smooth(.88, .97, a)); win = smooth(.58, .68, a) * (1 - smooth(.86, .98, a))
    for n, x, pap in (('Klae', -.36, 1), ('Mali', .36, 0)):
        W = blend(clip_('idle', t * 2), clip_('cheer', t * 8), win) if pap else blend(clip_('idle', t * 2), dict(clip_('idle', t * 2), spine=(10, 0, 0), head=(16, 0, 0), hL=(.13, -.10, .60), hsL='c', gL=.6, face=dict(mouth_o=.8, wide=.4)), win); d = dict(W); base = dict(hR=(-.030, -.235 - .02 * show, .500 + .135 * b + .02 * show), hsR='w', oR=((.12, -1, .05), (1 - pap * show, 0, -.35 - .65 * pap * show)), eR=(-1, .5, -.3), gR=.98 - .96 * pap * show, tR=.9 - .8 * pap * show); g = 1 if not pap else 1 - win
        if g > .5: d.update(base)
        s.k(n, d, 0, (x * 1.12, -.04 + (.16 if x > 0 else 0)), 60 if x < 0 else -44, look=(0, -.12, .55), lk=.6 * (1 - .5 * win))
    s.k('Ko', 'clap', t * 6, (-.32, .74), -4, look=(0, 0, .5)); s.k('Aisha', 'clap', t * 6 + .3, (.34, .76), 4, look=(0, 0, .5))
@game('police_chap_khamoi', 'โปลิศจับขโมย', 'Cops and robbers', 'The police side chases the robbers and marches everyone they catch into the chalk jail.', 'base_dirt_l', 5.4, 4.4, cat='chase')
def _(s, t):
    ground(s, 'base_dirt_l', 109); s.p('home_square', (0, .04), 0, 1.35); K = s.k('Ko', 'idle', t * 2, (.0, .06), 10 * S(t), hL=(.02, -.19, .47), hR=(-.02, -.19, .47), hsL='c', hsR='c', oL=((-1, -.4, 0), (0, 0, -1)), oR=((1, -.4, 0), (0, 0, -1)), gL=.4, gR=.4, face=dict(mouth_o=.5, wide=.3)); rx, ry = 1.46, 1.02; _, _, tot = track(0, rx, ry); cy = round(tot / .60)
    for i, (n, cop) in enumerate((('Klae', 0), ('Thong', 1), ('Pia', 0), ('Suda', 1))):
        u = t + [.5, .375, 0, -.125][i]; p, h, _ = track(u, rx, ry); ov = dict(hR=(-.09, -.245, .60), hL=(.09, -.235, .54), hsL='c', hsR='c', oR=((0, -1, .2), (.3, 0, -1)), oL=((0, -1, .2), (-.3, 0, -1)), gL=.1, gR=.1, face=dict(squint=.4, mouth_open=.8)) if cop else dict(head=(0, 0, 26), face=dict(wide=.5, mouth_open=1)); K = s.k(n, 'run', t * cy + i * .3, p, h, **ov)
        if cop: s.wear(K, 'police_cap')
def rocker(s, A, B, p, q, t, ph=0.):
    """Two seated kids, soles together and hands joined, rocking back and forth."""
    p, q = np.array(p, float), np.array(q, float); a = S(t, 1, ph); m = np.r_[(p + q) / 2, .262] + np.r_[nz(q - p), 0] * .060 * -a; sd = np.array([-nz(q - p)[1], nz(q - p)[0], 0]) * .052
    for n, x, y, g in ((A, p, q, a), (B, q, p, -a)):
        h = head_to(x, y); l = np.r_[left(h), 0]; k = 1 if l @ sd > 0 else -1; s.k(n, 'sit', t, x, h, reach={'L': m + sd * k, 'R': m - sd * k}, oL=((0, -1, 0), (-.2, 0, -1 if n == A else 1)), oR=((0, -1, 0), (.2, 0, -1 if n == A else 1)), eL=(1, .1, -.4), eR=(-1, .1, -.4), gL=.32, gR=.32, tL=.55, tR=.55, kL=(.055, -.215, .012), kR=(.055, -.215, .012), kLr=(-52, 0, 10), kRr=(-52, 0, 10), nL=(.75, -.4, 1), nR=(.75, -.4, 1), hip=(0, .02, -.285), hipr=(-10 * g - 9, 0, 0), spine=(-7 * g - 2, 0, 0), chest=(-4 * g - 2, 0, 0), head=(8 * g + 8, 6 * S(t, 1, ph + .25), 0), face=dict(happy=1, mouth_open=.5 + .4 * abs(a)))
@game('yok_yek', 'โยกเยก', 'Rocking song', 'Sit sole to sole, hold hands and rock: "yok-yek oei, nam thuam mek..."', 'base_deck', 2.8, 2.6, cat='sing', at=(0, 0, .25), still=.75)
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); rocker(s, 'Juk', 'Klae', (-.355, -.22), (.340, -.12), t); s.k('Pia', 'sit', t * 2, (.02, .60), 4, look=(0, -.8, .75), **clapsit(t * 6))
@game('maeng_mum', 'แมงมุมขยุ้มหลังคา', 'Spider on the roof', 'Pinch the back of the next hand to build a spider, bob it up and down singing, then let it fly apart.', 'base_deck', 4., 2.4, cat='sing', at=(0, 0, .25), still=.20)
def _(s, t):
    s.p('base_deck'); s.p('mat', (0, .06), 0, 1.02); a = t % 1; c = np.array([.0, -.045, .0]); z0 = .150 + .040 * S(t, 4); fly = smooth(.84, .89, a) * (1 - smooth(.93, .995, a)); N = (('Mali', (-.45, -.02)), ('Juk', (.45, .0)), ('Pia', (-.02, .41)))
    for i, (n, p) in enumerate(N):                                                         # right hands stack up, each pinching the back of the one below
        d = nz(np.array([*p, 0.]) - c); q = c + d * (.030 + .20 * fly) + [0, 0, z0 + .052 * i + .22 * fly]; h = head_to(p, c[:2]); s.k(n, 'sit', t * 2 + i * .3, p, h, reach={'R': q}, oR=((.15, -1, -.55), (0, .5, -1)), gR=.45 - .4 * fly, tR=.7 - .6 * fly, hL=(.115, -.150, .215), spine=(8 - 6 * fly, 0, 0), look=(0, -.14 - .5 * (i == 2), .28 + .4 * fly), face=dict(happy=.6 * fly, mouth_open=.4 + .5 * fly))
@game('sak_sao', 'ซักส้าว', 'Sak sao swaying song', 'Hold hands in pairs and swing them side to side to the "sak sao oei" rhyme, turning under the arms.', 'base_grass_m', 3.2, 3.4, cat='sing', at=(0, 0, .45))
def _(s, t):
    ground(s, 'base_grass_m', 113)
    for A, B, (x, y), ph in (('Kaew', 'Thong', (-.52, -.18), 0.), ('Mali', 'Klae', (.58, .34), .5)):
        w = S(t, 2, ph); c = np.array([x, y, 0.]); D = .27
        for n, q in ((A, -1), (B, 1)):
            p = c[:2] + [q * D, 0]; h = -90 * q; o = {}
            for sd in 'LR': k = (1 if sd == 'L' else -1) * (1 if left(h)[1] > 0 else -1); o[sd] = c + [0, k * .125 + .145 * w, .47 + .10 * w * w + .05 * k * w]
            sg = 1 if left(h)[1] > 0 else -1; s.k(n, 'idle', t * 2, p, h, reach=o, oL=((-.2, -1, 0), (0, .2, -1 if q < 0 else 1)), oR=((.2, -1, 0), (0, .2, -1 if q < 0 else 1)), gL=.7, gR=.7, hip=(.030 * w * sg, 0, -.012 * w * w), hipr=(0, -5 * w * sg, 0), spine=(0, 9 * w * sg, 0), head=(-4, 6 * w * sg, 0), kL=(.035, 0, .035 * up(-w * sg)), kR=(.035, 0, .035 * up(w * sg)), face=dict(happy=1, mouth_open=.8))
