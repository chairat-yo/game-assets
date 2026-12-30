"""catalogue: name -> builder. Every module adds its own with @asset"""
from .style import S
REG = {}
def asset(name, group='', thai='', **info):
    def d(f): REG[name] = dict(fn=f, group=group, thai=thai, **info); return f
    return d
NEO = {}
def neo(name, group='', thai='', **info):
    """own design for the stylish set; takes the place of the normal builder when k is S"""
    def d(f): NEO[name] = f; REG.setdefault(name, dict(fn=f, group=group, thai=thai, only='S', **info)); return f
    return d
FEET = dict(s_old=(0, 1), s_chedi=(1, 0, 1), s_wat=(0, 1, 2), s_wat2=(1, 0), s_village=(3, 4, 1, 3), s_nature=(3, 4), s_small=(3, 4, 1), s_city=(4, 2, 0), s_place=(4, 0, 2, 1), s_street=(4, 2, 0, 3), s_fest=(2, 4, 0, 1)); KEEP = {'NimmanMall', 'ThreeKingsMonument', 'Moat_Fountain', 'WatChediLuang_GreatChedi', 'CityWall_Bastion', 'Gate_ChangPhueak', 'WatUmong_Mound'}
import numpy as np
def build(name, k, lod=0):
    if '#' in name: from .vary import vary; n, i = name.split('#'); return vary(build(n, k, lod), int(i), k)          # 'CityCar#3': the same car with other number plates and other dust
    load(); from . import kit, neo as neo_; import zlib; kit.LOD[0] = lod; st = S(k, lod); neo_.FOOT[0] = 0; neo_.SPIRE[0] = not (k == 'S' and name in NEO) or NEO[name].__module__.split('.')[-1] in ('s_old', 's_chedi', 's_wat', 's_wat2', 's_hero', 's_fest') or name in ('CMU_SalaTham', 'AngKaew_Pavilion', 'ThreeKingsHall', 'SpiritHouse', 'MaeKampong_ViharnWood', 'MaeKampong_WaterChapel', 'LannaGate')
    if k == 'S' and name in NEO and name not in KEEP: f = FEET.get(NEO[name].__module__.split('.')[-1], (0,)); neo_.FOOT[0] = f[zlib.crc32(name.encode()) % len(f)]
    p = (NEO[name] if k == 'S' and name in NEO else REG[name]['fn'])(st)
    if len(p.c) != len(p.v) or len(p.uv) != len(p.f): raise ValueError(f'{name}: {len(p.v)} points but {len(p.c)} colours, {len(p.f)} faces but {len(p.uv)} uv')
    if k == 'H' and name not in LIT: p = dark(p, name in OFF)
    if k != 'S' and name in TREES: p = anchored(p)
    if k == 'S': p = neo_.rehang(p, trim=name in TRIM)
    return p if k == 'S' else level(upright(p), k)
TRIM = {'RainTree', 'YangNa_A', 'YangNa_B', 'BanyanTree', 'WarorotMarket', 'SanPaKhoiMarket', 'WatPhraSingh_HoTrai', 'ColonialHouse', 'Gate_ChiangMai', 'NightBazaarArcade', 'WatPhraSingh_ViharnLuang', 'WatSuanDok_Viharn', 'WatLokMoli_Viharn', 'ThreeKingsHall', 'StallLantern', 'BuffaloShed'}
TREES = {'RainTree', 'BodhiTree', 'BanyanTree', 'TeakTree', 'YangNa_A', 'YangNa_B', 'KhasiPine', 'ThongKwao', 'CherryBlossom', 'FlameTree', 'GoldenShower', 'Frangipani', 'BambooClump', 'DeadTree_A', 'DeadTree_B'}
def anchored(p, cell=.27):
    """leaves in the air: cards of a tree that neither touch the wood nor, over their neighbours, hang together with it, are left out"""
    from . import geo as G; import numpy as np
    wood = np.array([n.startswith(('bark', 'bamboo', 'teak', 'wood', 'palm', 'stem', 'trunk', 'cloth')) for n in G.MATS])[p.m]
    if wood.all() or not wood.any(): return p
    f = np.where(p.f < 0, p.f[:, [2]], p.f); Q = p.v[f]; K = [[], []]; n = np.clip(np.ceil(np.maximum(np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1), np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1)) / (cell * .8)).astype(int), 1, 40); idx = []
    for m in np.unique(n):                                                      # every face as a set of points no further apart than a cell
        j = np.flatnonzero(n == m); t = np.linspace(0, 1, m + 1); u, v = [q.ravel() for q in np.meshgrid(t, t, indexing='ij')]; w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1); K[0].append(np.einsum('kc,fcd->fkd', w, Q[j]).reshape(-1, 3)); K[1].append(np.repeat(j, len(w)))
    X, J = np.concatenate(K[0]), np.concatenate(K[1]); c = np.floor((X - X.min(0)) / cell).astype(np.int64) + 1; S = c.max(0) + 2; key = (c[:, 0] * S[1] + c[:, 1]) * S[2] + c[:, 2]; ks, inv = np.unique(key, return_inverse=True); L = np.arange(len(ks)); A_, B_ = [], []
    for dx in (0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0): continue
                k2 = ks + (dx * S[1] + dy) * S[2] + dz; i = np.searchsorted(ks, k2); i[i >= len(ks)] = 0; ok = ks[i] == k2; A_.append(np.flatnonzero(ok)); B_.append(i[ok])
    a, b = np.concatenate(A_), np.concatenate(B_)
    while True:                                                                 # cells side by side get the same number
        m_ = np.minimum(L[a], L[b]); L2 = L.copy(); np.minimum.at(L2, L[a], m_); np.minimum.at(L2, L[b], m_); np.minimum.at(L2, a, m_); np.minimum.at(L2, b, m_); L2 = L2[L2]
        if (L2 == L).all(): break
        L = L2
    has = np.zeros(len(ks), bool); has[np.unique(L[inv[wood[J]]])] = True; good = np.zeros(len(p.f), bool); np.logical_or.at(good, J, has[L[inv]]); return p if good.all() else keepfaces(p, good)
def keepfaces(p, k):
    import numpy as np
    from . import geo as G
    f = p.f[k]; u, i = np.unique(f[f >= 0], return_inverse=True); g = f.copy(); g[f >= 0] = i; return G.Part(p.v[u], g, p.uv[k], p.m[k], p.c[u])
LIT = {'Hospital_Corridor'}                                                     # the one place where emergency lamps still flicker
OFF = {'StreetLampLanna', 'StreetLampPlain', 'TukTuk', 'TrafficSignals', 'OldBus', 'FoodCart'}
def dark(p, all_=False):
    """H: the power is off. Every electric lamp, bulb, tube and shop sign is dead glass; only flames (single parts under 45 cm2) burn on"""
    from . import geo as G; import numpy as np
    cold = [G.mid(n) for n in ('glowcold', 'glowred', 'glowwhite') if n in G.MATS]; warm = G.mid('glow'); j = np.flatnonzero(np.isin(p.m, cold + [warm]))
    if not len(j): return p
    f = p.f[j]; q = np.where(f < 0, f[:, :1], f); L = np.arange(len(p.v))
    while True:                                                                 # one number per lamp
        L2 = L.copy(); np.minimum.at(L2, q.ravel(), np.repeat(L[q].min(1), 4)); L2 = L2[L2]
        if (L2 == L).all(): break
        L = L2
    P = p.v[q]; a = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1) / 2; k = L[q[:, 0]]; big = np.bincount(k, a, len(p.v))[k] > .0045; off = big | (p.m[j] != warm) | all_
    if not off.any(): return p
    m, c = p.m.copy(), p.c.copy(); m[j[off]] = G.mid('plastic'); c[np.unique(q[off]), :3] = (.50, .49, .44); return p.cp(m=m, c=c)
DOWN = {'brick', 'oldbrick', 'kadbrick', 'blackstucco', 'concrete', 'elestucco', 'limeclean', 'limeold', 'limewash', 'whitelime', 'plaster', 'cityrads', 'cityboards', 'fibrecem', 'rainlime', 'rainskin', 'lichenblack', 'lichenlime', 'chedilime', 'cityenamel', 'cityrender', 'citycrete', 'kuwash'}      # rain streaks run down, brick courses lie level
def upright(p):
    """box() lays the texture along the longest side, which is right for timber; on pillars and piers of the materials in DOWN it is turned back by 90 degrees"""
    from . import geo as G; import numpy as np
    j = np.flatnonzero(np.isin(np.array(G.MATS), list(DOWN))[p.m])
    if not len(j): return p
    f, q = p.f[j], p.uv[j]; P = p.v[np.where(f < 0, f[:, [2]], f)]; e1, e2, d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    n = np.cross(e2, P[:, 3] - P[:, 1]); t = f[:, 3] < 0; n[t] = np.cross(e1[t], e2[t]); a = np.linalg.norm(n, axis=1); n = n / np.maximum(a, 1e-12)[:, None]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    b = e2 * d1[:, :1] - e1 * d2[:, :1]; b = b / np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]; z = np.array([0, 0, 1.]) - n * n[:, 2:]; z = z / np.maximum(np.linalg.norm(z, axis=1), 1e-9)[:, None]
    w = j[(np.abs(det) > 1e-12) & (np.abs(n[:, 2]) < .75) & (np.abs((b * z).sum(1)) < .7)]
    uv = p.uv.copy()
    if len(w): uv[w] = np.stack([-p.uv[w][:, :, 1], p.uv[w][:, :, 0]], 2)
    q = uv[j]; d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; b = (e2 * d1[:, :1] - e1 * d2[:, :1]) * np.sign(det)[:, None]; b = b / np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]
    h = j[(np.abs(det) > 1e-12) & (np.abs(n[:, 2]) < .75) & ((b * z).sum(1) < -.7)]; uv[h] = -uv[h]                       # v upwards: stains begin at the top and fade downwards
    return p.cp(uv=uv) if len(w) or len(h) else p
_l = False
def load():
    global _l
    if _l: return
    _l = True; import importlib, glob, os
    here = os.path.dirname(__file__)                                           # a_ first draft, b_ rebuilt from photographs (takes the place of a_ for N and H), s_ stylish designs
    for f in [f for x in 'abs' for f in sorted(glob.glob(os.path.join(here, x + '_*.py')))]:
        try: importlib.import_module('cm.' + os.path.basename(f)[:-3])
        except Exception as e:
            if os.path.basename(f)[0] != 'b': raise
            import traceback; print('MODULE DOES NOT LOAD', os.path.basename(f), traceback.format_exc(limit=-2), flush=True)
def report(p):
    """size and health of a part: bad numbers, zero faces, inside-out tendency"""
    import numpy as np
    from . import geo as G
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; A = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) * .5, axis=1); t = p.f[:, 3] < 0; A[t] = np.linalg.norm(np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]), axis=1) * .5
    return dict(tris=p.tris(), size=np.round(np.ptp(p.v, axis=0), 2).tolist(), low=round(float(p.v[:, 2].min()), 3), nan=int((~np.isfinite(p.v)).sum()), thin=int((A < 1e-9).sum()), mats=[G.MATS[m] for m in np.unique(p.m)])
if __name__ == '__main__':                                                    # python -m cm.assets N|H|S name,name  (or all)
    import sys, time, traceback
    from cm import assets as A
    A.load(); bad = 0
    for n in (A.REG if sys.argv[2] == 'all' else sys.argv[2].split(',')):
        for k in sys.argv[1]:
            t = time.time()
            try: r = report(A.build(n, k)); print(k, n, r['tris'], r['size'], 'low', r['low'], 'nan', r['nan'], 'thin', r['thin'], f'{time.time()-t:.1f}s', flush=True)
            except Exception: bad = 1; print(k, n, 'FAILED', traceback.format_exc(limit=-3), flush=True)
    sys.exit(bad)

_FLAT = {}
def level(p, k):
    """streaked materials on level faces (floors, steps, tops of walls) are swapped for a streak-free one of the same average colour; data/flat.json comes from work/flat.py"""
    from . import geo as G; import numpy as np, json, os
    if not _FLAT:
        try: _FLAT.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'flat.json'))))
        except OSError: _FLAT['N'] = _FLAT['H'] = {}
    for a, (b, c) in _FLAT[k].items():
        if a not in G.MATS: continue
        j = np.flatnonzero(p.m == G.MATS.index(a))
        if not len(j): continue
        f = p.f[j]; P = p.v[np.where(f < 0, f[:, [2]], f)]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) / 2; t = f[:, 3] < 0; n[t] = np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]) / 2; A = np.linalg.norm(n, axis=1); w = j[(A > .003) & (n[:, 2] > .97 * A)]
        if not len(w): continue
        q = p.f[w]; u, i = np.unique(q[q >= 0], return_inverse=True); g = q.copy(); g[q >= 0] = i + len(p.v); F, M = p.f.copy(), np.array(p.m); F[w] = g; M[w] = G.mid(b); p = p.cp(v=np.vstack([p.v, p.v[u]]), c=np.vstack([p.c, p.c[u] * np.array(c)]), f=F, m=M)
    return p
