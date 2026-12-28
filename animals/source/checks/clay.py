"""bare LOD0 mesh, no textures: name out views W [flat]"""
import sys,importlib,numpy as np
from animal import model,kern as K,preview as pv
a=sys.argv[sys.argv.index('--')+1:]; mod=importlib.import_module('animal.'+a[0]); g=model.load(a[0]); F=g['faces']; W=int(a[3]); T=F.tris() if hasattr(F,'tris') else None
if T is None:
    from animal.paint import tris_of; T=tris_of(F)
fl=len(a)>4; v=g['v']; n=g['n']; ims=[pv.shoot(v,T,n,k,mod,W,**({'flat':True} if fl else {})) for k in a[2].split(',')]; K.png(np.concatenate(ims,1),a[1]+'.png')
