"""collects every info.json into ../manifest.json (system Python)"""
import json,os
K=['elephant','buffalo','elephant_toon','buffalo_toon']; A=[json.load(open(f'../{k}/info.json',encoding='utf8')) for k in K if os.path.exists(f'../{k}/info.json')]
json.dump(dict(units='metres',up='+Y',forward='+Z',fps=30,animals=A),open('../manifest.json','w',encoding='utf8'),ensure_ascii=False,indent=1); print(len(A),'animals in manifest.json')
