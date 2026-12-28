"""Writes ../manifest.json and the list ../BREEDS.md from the finished GLB files: name, size, triangles and file size of every breed in both styles, and the
clips with their length, loop and speed (in withers heights per second, for one breed of each species).
usage: ./py.sh manifest.py [folder with dogs/ and cats/]"""
import json,os,struct,sys
import build
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'..','models'); O=[]; bones=set(); clips={}; gone=[]
def head(p):
    with open(p,'rb') as f: b=f.read(20); return json.loads(f.read(struct.unpack('<I',b[12:16])[0]))
for key,br in build.breeds().items():
    kind,slug=key.split('/'); e=dict(key=key,title=br['title'])
    for st in ('realistic','cartoon'):
        p=os.path.join(ROOT,kind,st,slug+'.glb')
        if not os.path.exists(p): gone.append(key+' '+st); continue
        j=head(p); t=[sum(j['accessors'][q['indices']]['count'] for q in m['primitives'])//3 for m in j['meshes']]; top=next(n for n in j['nodes'] if 'extras' in n and 'breed' in n['extras'])['extras']; e['height']=round(top['withers_height_m'],3); bones.add(len(j['skins'][0]['joints']))
        e[st]=dict(bytes=os.path.getsize(p),tris=t)
        if kind not in clips: H=top['withers_height_m']; clips[kind]={a['name']:dict(seconds=round(max(j['accessors'][s['input']]['max'][0] for s in a['samplers']),2),loop=a['extras']['loop'],**({'heights_per_second':round(a['extras']['speed']/H,2)} if 'speed' in a['extras'] else {}),**({'degrees_per_second':a['extras']['turn']} if 'turn' in a['extras'] else {})) for a in j['animations']}
    if 'height' in e: O.append(e)
assert len(bones)==1,bones
json.dump(dict(units='metres',forward='+Z',up='+Y',bones=bones.pop(),clips=clips,breeds=O),open(os.path.join(HERE,'..','manifest.json'),'w',encoding='utf8',newline='\n'),ensure_ascii=False,indent=0,separators=(',',':'))
T=['# All breeds','','Height at the withers without the coat, as the models are built. The names link to the realistic and the cartoon file.']
for kind,word in (('dogs','Dogs'),('cats','Cats')):
    L=sorted((e for e in O if e['key'].startswith(kind)),key=lambda e: e['title']); T+=['','## %s (%d)'%(word,len(L)),'','| Breed | Height | Files |','|---|---|---|']
    T+=['| %s | %d cm | %s |'%(e['title'],round(e['height']*100),' · '.join('[%s](models/%s/%s/%s.glb)'%(st,kind,st,e['key'].split('/')[1]) for st in('realistic','cartoon') if st in e)) for e in L]
open(os.path.join(HERE,'..','BREEDS.md'),'w',encoding='utf8',newline='\n').write('\n'.join(T)+'\n')
print(len(O),'breeds,',len(gone),'files missing',gone[:6],'%.0f MB'%(sum(e[s]['bytes'] for e in O for s in('realistic','cartoon') if s in e)/1e6))
