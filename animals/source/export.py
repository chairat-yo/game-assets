"""export.py name [out] [glb,fbx,blend]: run after textures.py"""
import sys,time
from animal import export as X
a=sys.argv[sys.argv.index('--')+1:]; t=time.time(); out=a[1] if len(a)>1 else '..'; X.write(a[0],out,*X.build(a[0],out),*a[2:3]); print('export %.1f'%(time.time()-t))
