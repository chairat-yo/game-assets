"""fills the tables of the main README from manifest.json"""
import json,os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); M=json.load(open(R+'/manifest.json',encoding='utf8'))['animals']; o=['| | Triangles LOD0 / 1 / 2 | Bones | Height x length | Textures | LOD0 file |','|---|---|---|---|---|---|']
for a in M:
    t=sorted({f.split('_')[-2] for f in os.listdir(f"{R}/{a['key']}/textures")} & {'Head','Body'}); from PIL import Image; px=Image.open(f"{R}/{a['key']}/textures/T_{a['key']}_Body_BC.jpg").size[0]
    o.append(f"| **{a['name']}**, {a['style']} (`{a['key']}`) | {' / '.join(f'{x:,}' for x in a['tris'])} | {a['bones']} | {a['height']:.2f} x {a['length']:.2f} m | {len(t)} x {px//1024}K{' + hair' if a['style']=='realistic' else ''} | {a['files_mb'][a['key']+'_LOD0.glb']:.0f} MB |")
c=['| | '+' | '.join(a['key'] for a in M)+' |','|---|'+'---|'*len(M)]; names=[]
for a in M: names+=[k for k in a['clips'] if k not in names]
order=['Idle','Walk','Run','Eat','Graze','Trumpet','Bellow','Attack','Hit','Death']
for k in sorted(names,key=order.index): c.append(f'| {k} | '+' | '.join((lambda q: '-' if q is None else f"{q['seconds']:.2g} s"+(f" at {q['speed']:.2f} m/s" if 'speed' in q else ''))(a['clips'].get(k)) for a in M)+' |')
t=open(os.path.dirname(os.path.abspath(__file__))+'/readme_template.md',encoding='utf8').read(); open(R+'/README.md','w',encoding='utf8',newline='\n').write(t.replace('@TABLE@','\n'.join(o)+"\n\nThe cartoon counts include the outline, which is about half of them.").replace('@CLIPS@','\n'.join(c))); print('\n'.join(o+c))
