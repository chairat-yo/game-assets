"""python make_games_md.py -> GAMES.md, the full list grouped by kind of play"""
import json, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = json.load(open(R + '/catalog.json', encoding='utf8')); K = {k['id']: k['th'] for k in D['kids']}
C = [('sing', 'ร้องเล่น · Singing games'), ('circle', 'ล้อมวง · Circle games'), ('chase', 'วิ่งไล่ · Chasing games'), ('team', 'แบ่งฝ่าย · Team games'), ('race', 'แข่งกัน · Races'), ('jump', 'กระโดด · Jumping games'), ('throw', 'ทอย ปา ยิง · Aiming games'), ('ground', 'เล่นบนพื้น · Ground games'), ('board', 'หมากและกระดาน · Board and hand games'), ('ball', 'ตะกร้อและลูกบอล · Ball games'), ('kite', 'ว่าว · Kites'), ('toy', 'ของเล่นพื้นบ้าน · Folk toys'), ('make', 'เล่นสมมติ · Make-believe'), ('contest', 'ประลองและงานวัด · Contests and fairs'), ('dance', 'รำ · Dance')]
o = [f"# {len(D['games'])} games\n", 'Every game is a set in `sets/` and in the viewer. Pictures: `renders/thumbs/games/<id>.webp`.\n']; n = 0
for c, t in C:
    L = [g for g in D['games'] if g['cat'] == c]
    if not L: continue
    o += [f'\n## {t}\n', '| | ไทย | English | How to play | Region | `id` |', '|---|---|---|---|---|---|'] + [f"| ![](renders/thumbs/games/{g['id']}.webp) | {g['th']} | {g['en']} | {g['how']} | {g['region']} | `{g['id']}` |" for g in L]; n += len(L)
assert n == len(D['games']), (n, len(D['games'])); open(R + '/GAMES.md', 'w', encoding='utf8').write('\n'.join(o) + '\n'); print(n)
