"""sculpt the relief and stage it: name level"""
import sys,importlib,time
from animal import uv,base,paint
from animal.sculpt import Dense
a=sys.argv[sys.argv.index('--')+1:]; name=a[0]; lev=int(a[1]); sk=importlib.import_module('animal.'+name+'_skin'); t=time.time()
pr,M,v,U=uv.layout(name,20); D=Dense(name,pr,M,v,lev); C=sk.relief(D); paint.stage(name,D,U,C,base.W+'/'+name+'_dense'); print('sculpt %.1f'%(time.time()-t))
