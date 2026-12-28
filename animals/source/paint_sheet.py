"""paint one sheet from the staged relief: name sheet size"""
import sys,time
from animal import base,paint
a=sys.argv[sys.argv.index('--')+1:]; t=time.time(); paint.paint_sheet(a[0],int(a[1]),int(a[2]),base.W+'/'+a[0]+'_dense',base.W+'/'+a[0]+'_tex',int(a[3]) if len(a)>3 else 1); print('paint %.1f'%(time.time()-t))
