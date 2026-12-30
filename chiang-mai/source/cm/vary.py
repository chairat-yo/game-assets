"""twins look different: other number plates, other side numbers and more or less road dust for the vehicles of one street. No picture and no builder is touched, only a finished part:

    from cm import vary
    p = vary.vary(cm.assets.build('CityCar', 'N', 0), i)          # i = 1, 2, 3 ... counts the vehicles of a place, all kinds together; 0 is the model as it is

car plates: 8 numbers, scooters 8, songthaews 5 plates + 5 side numbers, tuk-tuks 4"""
import json, os
import numpy as np
from .geo import Part, MATS, mid, vnoise, sstep, hexc
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); VR = json.load(open(os.path.join(D, 'vehicle2.json'), encoding='utf8')); SR = json.load(open(os.path.join(D, 'street.json'), encoding='utf8'))
POOL = dict(car=['car_a', 'car_1', 'car_b', 'car_2', 'car_c', 'car_3', 'car_4', 'car_5'], bike=['bike_a', 'bike_1', 'bike_b', 'bike_2', 'bike_c', 'bike_3', 'bike_4', 'bike_5'], song=['P:plate_y', 'song_1', 'song_2', 'song_3', 'song_4'], tuk=['P:plate_t', 'tuk_1', 'tuk_2', 'tuk_3'], fleet=['A:fleet', 'fleet_1', 'fleet_2', 'fleet_3', 'fleet_4'], moto=['P:plate_m', 'bike_1', 'bike_3', 'bike_5', 'bike_2', 'bike_4'])
def _where(k): return ('stletter' if k[0] == 'A' else 'stprint', SR[k]) if ':' in k else ('carprint', VR[k])
def renumber(p, i):
    """plate and side number i of the pool, whatever the model carries: different i, different plates, also between a car and a pickup"""
    if not i: return p
    uv, m = p.uv.copy(), np.array(p.m).copy(); tri = p.f[:, 3] < 0; q = uv.copy(); q[tri, 3] = q[tri, 0]; lo, hi = q.min(1), q.max(1)
    for L in POOL.values():
        for j, k in enumerate(L):
            n, R = _where(k)
            if n not in MATS: continue
            a, b = np.array([R[0], 1 - R[1] - R[3]]), np.array([R[0] + R[2], 1 - R[1]]); e = 1e-4; s = (p.m == mid(n)) & (lo >= a - e).all(1) & (hi <= b + e).all(1) & (hi - lo > 1e-6).any(1)
            if not s.any(): continue
            n2, T = _where(L[i % len(L)]); c, d = np.array([T[0], 1 - T[1] - T[3]]), np.array([T[0] + T[2], 1 - T[1]]); uv[s] = c + (p.uv[s] - a) / (b - a) * (d - c); m[s] = mid(n2)
    return p.cp(uv=uv, m=m)
DUST = (0., .50, .15, .62, .30, 0., .55, .22)
def dusty(p, k, seed=1, c=(.40, .30, .20)):
    """laterite dust of the dry season on the lower half and on flat tops; glass, lamps and plates keep a little less"""
    if k <= 0: return p
    v = p.v; h = float(v[:, 2].max()); lowk = 1 - sstep(.25, .62, v[:, 2] / max(h, .1)); n = np.clip(.62 + .55 * vnoise(v * [1.1, 1.1, 2.4], 1., seed, 3) + .25 * vnoise(v * 7., 1., seed + 1, 2), 0, 1); f = np.where(p.f < 0, p.f[:, :1], p.f); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); up = np.zeros(len(v)); np.maximum.at(up, f.ravel(), np.repeat(np.clip(fn[:, 2], 0, 1), 4))
    soft_ = np.zeros(len(v), bool); names = [i for i, q in enumerate(MATS) if q in ('crystal', 'lens', 'ceramic', 'stlamp', 'carprint', 'stprint', 'stletter', 'glass', 'carfilm')]; soft_[np.unique(f[np.isin(p.m, names)])] = True; a = np.clip(k * n * (.70 * lowk ** 1.3 + .42 * sstep(.75, .98, up) + .10), 0, .80) * np.where(soft_, .30, 1); return p.cp(c=p.c * (1 - a[:, None]) + np.array(c) * a[:, None])
def vary(p, i, k='N'):
    """the i-th vehicle of its kind in a place"""
    i = int(i); return p if not i or k == 'S' else dusty(renumber(p, i), DUST[i % len(DUST)] * (1 if k == 'N' else .5), 3 + i)
