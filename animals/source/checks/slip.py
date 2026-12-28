"""how far a planted foot drifts: name; drift of the sole over the flat part of each stance, in mm"""
import sys,importlib,numpy as np
from animal import kern as K,base,rig,motion as mo
from animal.multires import Multi
from animal.moves import Mover
for name in sys.argv[sys.argv.index('--')+1:]:
    mod=importlib.import_module('animal.'+name); pr,M,v=base.get(name,20); s=mod.skeleton(); mv=Mover(name,mod,s); X=Multi(M,v,pr,mod,1); vv=X.levels[1][0]; w=rig.top4(X.up(rig.weights(mod,s,M,v).astype(np.float32))); C=mv.clips()
    for c in ('Walk','Run'):
        sec,loop,fn,spd=C[c]; F,_=mo.sample(s,mv.SP,fn,sec,loop); P=[s.fk(*x) for x in F]; out=[]
        for sd in 'LR':
            for ft in ('Front','Hind'):
                i=np.flatnonzero((vv[:,2]<.012*mv.u)&np.isin(w[0][:,0],[s.i[ft+k+'_'+sd] for k in ('Foot','Toe')])); Z=np.array([s.skin(vv[i],(w[0][i],w[1][i]),*x) for x in P[:-1]]); f=np.arange(len(Z)); Z[:,:,1]-=(spd*f/mo.FPS)[:,None]; low=Z[:,:,2]<.006*mv.u; share=low.mean(1); flat=share>.55; d=np.diff(np.r_[Z,Z[:1]+np.array([0,-spd*len(f)/mo.FPS,0])],axis=0); ok=np.flatnonzero(flat&np.roll(flat,-1)); q=np.linalg.norm(d[ok][:,:,:2].mean(1),axis=1)*1e3 if len(ok) else np.zeros(1); out.append(f'{ft}{sd} flat {len(ok)}/{len(f)} drift per frame max {q.max():.2f} total {q.sum():.1f}')
        print(name,c,' | '.join(out))
