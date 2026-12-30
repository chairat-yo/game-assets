"""writes ../catalog.json (read by the viewer) and ../MODELS.md from the asset list and the export records. ./py.sh catalog.py"""
import json, os, re
from cm import assets as A
A.load(); STY = dict(N='normal', H='horror', S='stylish'); out = []
FIX = {'CMU': 'CMU', 'TukTuk': 'Tuk-tuk', 'TungPole': 'Tung flag pole', 'IVStand': 'Drip stand', 'OldTV': 'Old television', 'NimmanCafe': 'Nimman café', 'WatUmong_NunHut': 'Wat Umong: meditation hut', 'Gate_SuanDok': 'Suan Dok Gate', 'Gate_ChiangMai': 'Chiang Mai Gate', 'WatChiangMan_HoTrai': 'Wat Chiang Man: scripture hall'}
PLACE = ('WatPhraSingh', 'WatChediLuang', 'WatPhanTao', 'WatChiangMan', 'WatLokMoli', 'WatSuanDok', 'WatChetYot', 'WatSriSuphan', 'WatKuTao', 'WatTonKwen', 'WatUmong', 'DoiSuthep', 'DoiInthanon', 'WiangKumKam', 'MaeKampong', 'MonJam', 'KadSuanKaew', 'SanPaKhoi', 'CMU', 'Hospital', 'SuanDok', 'Warorot', 'AngKaew', 'ThreeKings', 'Shophouse', 'CityWall', 'Moat', 'Gate', 'Road', 'Pavement', 'Ground', 'River', 'Krathong', 'BoSangUmbrella', 'LannaLantern')
def words(s): return re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', ' ', s)
def english(n):
    if n in FIX: return FIX[n]
    p, _, r = n.partition('_'); low = lambda t, first: ' '.join(w if w in KEEP or w.isupper() or (first and i == 0) else w.lower() for i, w in enumerate(t.split()))
    a, b = words(p), words(r.replace('_', ' ')); a = a if p in PLACE else low(a, True)
    if not b: return a
    return f'{a} {b}' if len(b) == 1 else f'{a}: {low(b, False)}'
KEEP = {'Phae', 'Prung', 'Phueak', 'Rung', 'Lai', 'Sang', 'Kaew', 'Suan', 'Dok', 'Chai', 'Mai', 'Lue', 'Kham', 'Na', 'Chang', 'Lom', 'Kum', 'Kam', 'Liam', 'Dhat', 'Lanna', 'Tham', 'Kai', 'Bo', 'A', 'B', 'C', 'D', 'Phra', 'Singh', 'Nawarat', 'Thai', 'Khasi', 'Lamyai', 'Naga', 'Thao', 'Three', 'Kings', 'Pa', 'Khoi', 'Warorot', 'Doi', 'Suthep', 'Kampong', 'Jam', 'Nimman', 'LED', 'Kalae', 'Tung', 'Songthaew', 'Samlor'} - {'Na'} | {'Na'}
SHIP = set(json.load(open(os.environ['CM_SHIP'], encoding='utf8'))['models']) if os.environ.get('CM_SHIP') else None      # upload in parts: only the models that are there already
for n, r in A.REG.items():
    if SHIP is not None and n not in SHIP: continue
    st = {}
    for k in STY:
        f = f'work/info/SM_CM_{n}_{k}.json'
        if not os.path.exists(f): continue
        q = json.load(open(f, encoding='utf8')); st[k] = dict(size=q['size'], lods=q['lods'], boxes=q['boxes'], fbx=q.get('fbx', 0), glb=q.get('glb', 0)); c = f'../fbx/{STY[k]}/SM_CM_{n}_{k}_Clear.fbx'
        if os.path.exists(c): st[k]['clear'] = os.path.getsize(c)
    if st: out.append(dict(id=n, en=english(n), th=r.get('thai') or r.get('th') or n, group=r['group'], styles=st))
json.dump(dict(name='Chiang Mai game kit', unit='metre', styles=STY, assets=out), open('../catalog.json', 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))
G = {}; [G.setdefault(a['group'], []).append(a) for a in out]; k = lambda v: f'{v / 1000:.0f}k' if v >= 9950 else f'{v / 1000:.1f}k' if v >= 1000 else str(v)
L = ['# Every model of the Chiang Mai kit', '', f'{len(out)} models, each in three styles. File names: `SM_CM_<name>_<N|H|S>`. Sizes are width × depth × height in metres of the normal version; the three numbers are triangles of the most detailed level in normal / horror / stylish.', '']
for g, v in G.items():
    L += [f'## {g}', '', '| Model | ชื่อไทย | Name in the files | Size (m) | Triangles N / H / S |', '|---|---|---|---|---|']
    for a in v: s = a['styles']; z = next(iter(s.values()))['size']; L.append(f"| {a['en']} | {a['th']} | `{a['id']}` | {' × '.join(f'{q:.1f}' if q >= 1 else f'{q:.2f}' for q in z)} | {' / '.join(k(s[q]['lods'][0]) if q in s else '–' for q in 'NHS')} |")
    L.append('')
open('../MODELS.md', 'w', encoding='utf8', newline='\n').write('\n'.join(L))
print(len(out), 'models', {q: sum(q in a['styles'] for a in out) for q in STY}, 'triangles', {q: round(sum(a['styles'][q]['lods'][0] for a in out if q in a['styles']) / 1e6, 1) for q in STY}, 'MB', round(sum(s['fbx'] + s['glb'] + s.get('clear', 0) for a in out for s in a['styles'].values()) / 1e6))
if 'names' in os.environ.get('CM', ''): print('\n'.join(f"{a['id']:34s} {a['en']}" for a in out))
