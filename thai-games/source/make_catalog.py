"""run.py make_catalog.py -> catalog.json (names, how to play, sizes, triangle counts) from the source data and build/cat_*.json"""
import json, glob, os
from tg import core, games, games2, stage as st
from tg.clips import CLIPS
A = {}
for f in sorted(glob.glob(os.path.join(core.ROOT, 'build', 'cat_*.json'))): A.update(json.load(open(f, encoding='utf8')))
B = st.bounds(); GA = []
for gid, g in games.G.items():
    I = st.evaluate(g, 0.); GA.append(dict(id=gid, th=g['th'], en=g['en'], how=g['how'], cat=g['cat'], region=g['region'], sec=g['sec'], kids=[i[1] for i in I if i[0] == 'k'], props=sorted({i[1] for i in I if i[0] == 'p' and not i[1].startswith('base_') and A.get(i[1], {}).get('group') == 'props'})))
KD = {'Juk': ('จุก', 'Topknot boy in red wrap'), 'Klae': ('แกละ', 'Two-tuft boy in green wrap'), 'Ko': ('โก๊ะ', 'Single-tuft boy in indigo shirt'), 'Pia': ('เปีย', 'Girl with plaits, purple wrap'), 'Mali': ('มะลิ', 'Topknot girl in pink sash'), 'Kaew': ('แก้ว', 'Northern girl in teenjok skirt'), 'Thong': ('ทอง', 'Short-haired boy in teal shirt'), 'Suda': ('สุดา', 'Bobbed-hair girl in yellow top'), 'Aisha': ('ไอชา', 'Southern girl in batik and hijab')}
for i, a in A.items(): b = B.get(i); a['size'] = [round(b[3] - b[0], 2), round(b[4] - b[1], 2), round(b[5] - b[2], 2)] if b else None
json.dump(dict(games=GA, assets=[dict(id=i, **a) for i, a in sorted(A.items())], kids=[dict(id=k, th=v[0], en=v[1]) for k, v in KD.items()], clips=[dict(id=c, th=d['th'], en=d['en'], sec=d['sec']) for c, d in CLIPS.items()]), open(os.path.join(core.ROOT, 'catalog.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(len(GA), 'games', len(A), 'assets', len(CLIPS), 'clips'); print({g['cat'] for g in GA}, {g['region'] for g in GA}, {a['kind'] for a in A.values()}, [i for i in games.G if not os.path.exists(os.path.join(core.ROOT, 'sets', i + '.bin'))])
