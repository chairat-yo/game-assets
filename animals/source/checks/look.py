"""textured preview: name out views W spp"""
import sys,importlib,time,numpy as np,pickle,os,bpy
from animal import base,preview as pv
a=sys.argv[sys.argv.index('--')+1:]; name,out,views=a[0],a[1],a[2].split(','); W=int(a[3]); spp=int(a[4]) if len(a)>4 else 16; eng=a[5] if len(a)>5 else 'CYCLES'; mod=importlib.import_module('animal.'+name); t=time.time(); pv.reset()
from animal import model,paint
from animal.hair import strands
g=model.load(name); o=pv.mesh(name,g['v'],g['faces'],uv=g['uv']); T=base.W+'/'+name+'_tex/'
for i,k in enumerate(mod.SHEETS): o.data.materials.append(pv.pbr(k,T+k))
o.data.polygons.foreach_set('material_index',g['sheet'].astype(np.int32))
if g['hair'] is not None:
    h=g['hair']; paint.write(T+'Hair.png',strands(1024,g['haircols'])); oh=pv.mesh('hair',h['v'],h['q'],uv=h['uv'][h['q']]); oh.data.materials.append(pv.cutout('Hair',T+'Hair.png')); oh.data.normals_split_custom_set_from_vertices(h['n']); print('verts',len(g['v']),'tris',len(g['faces'].q)*2+len(g['faces'].t)); print('hair quads',len(h['q']))
pv.daylight(sun=(.95,-.55,1.05)); pv.floor(0,(.16,.15,.10)); ims=[]
for k in views: pv.view(mod,k); p=f'{out}_{len(ims)}.png'; pv.render(p,W,W,spp,eng); ims.append(p)
pv.sheet(ims,out+'.png',min(3,len(ims))); [os.remove(p) for p in ims]; print('look %.1f'%(time.time()-t))
