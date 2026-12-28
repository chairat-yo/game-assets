"""where the head ends up at the end of Death: names"""
import sys,importlib,numpy as np
from animal import base,rig
from animal.multires import Multi
from animal.motion import *
from animal.moves import Mover
for name in sys.argv[sys.argv.index('--')+1:]:
    mod=importlib.import_module('animal.'+name); pr,M,v=base.get(name,20); s=mod.skeleton(); mv=Mover(name,mod,s); C=mv.clips(); sec,_,fn,_=C['Death']; po=Pose(); fn(po,1.,sec)
    print({k:np.round(mv.__dict__.get('D',{}).get(k,0),1) for k in ()}); f=[]
    for g,b in (('head',['Head']),('jaw',['Jaw']),('neck',mv.neck),('ears',['Ear1_L','Ear2_L','Ear3_L']),('body',['Hips','Spine1','Spine2','Chest'])): print(name,g,'lowest %.0f mm'%(mv.low(po,b)*1000),end=' | ')
    print({k:np.round(x,1).tolist() for k,x in po.e.items() if k in('Head',*mv.neck)})
