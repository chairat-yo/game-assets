"""clip check: name out clip views W frames; prints sliding of planted feet, leg stretch, loop gap and draws evenly spaced frames"""
import sys,importlib,time,numpy as np
from animal import kern as K,preview as pv,base,rig,motion as mo
from animal.multires import Multi
a=sys.argv[sys.argv.index('--')+1:]; name,out,cl,views=a[0],a[1],a[2].split(','),a[3].split(','); W=int(a[4]); N=int(a[5]); cols=int(a[6]) if len(a)>6 else N; R0,R1=(int(x) for x in a[7].split('-')) if len(a)>7 else (0,0); mod=importlib.import_module('animal.'+name); t=time.time(); pr,M,v=base.get(name,20); s=mod.skeleton(); X=Multi(M,v,pr,mod,1); vv,q=X.levels[-1]; w=rig.top4(X.up(rig.weights(mod,s,M,v).astype(np.float32))); T=K.tris(q); ims=[]; from animal.moves import Mover
mv=Mover(name,mod,s); C=mv.clips()
for c in cl:
    sec,loop,fn,spd=C[c]; F,st=mo.sample(s,mv.SP,fn,sec,loop); n=len(F)-1; P_=[s.fk(R,T_) for R,T_ in F]; sole=np.flatnonzero((vv[:,2]<.012*mv.u)&np.isin(w[0][:,0],[s.i[b] for b in s.names if 'Foot' in b or 'Toe' in b])); sw=(w[0][sole],w[1][sole]); Z=np.array([s.skin(vv[sole],sw,*x) for x in P_]); d=np.diff(Z,axis=0)*mo.FPS; low=(Z[:-1,:,2]<.006*mv.u)&(Z[1:,:,2]<.006*mv.u); belt=np.linalg.norm((d+np.array([0,-(spd or 0),0]))[...,:2],axis=2); sl=np.percentile(belt[low],99) if low.any() and c!='Death' else 0
    A=[np.concatenate([H,(W@[0,.1,0])],1) for W,H in P_]; acc=np.abs(np.diff(np.array(A),2,axis=0))[...,:3].max((1,2)); gap=np.abs(A[0]-A[-1]).max(); step=np.abs(np.diff(np.array(A),axis=0)).max(); seam=np.abs((np.array(A[1])-A[0])-(np.array(A[-1])-A[-2])).max() if loop else 0; lo=min(s.skin(vv,w,*x)[:,2].min() for x in P_[::2]); print(f'{c}: {n} frames, speed {spd or 0:.2f} m/s, planted slip {sl*1000:.1f} mm/s, foot misses {st*1000:.1f} mm, loop gap {gap*1000:.2f} mm, seam accel {seam*1000:.1f} / max {acc.max()*1000:.1f} mm, lowest {lo*1000:.0f} mm')
    if N:
        for k in (range(R0,min(R1,n+1),max(1,(R1-R0)//N)) if R1 else np.linspace(0,n,N,endpoint=not loop).round().astype(int)):
            p=s.skin(vv,w,*P_[k]); nn=K.vnormals(p,q); ims+=[pv.shoot(p,T,nn,x,mod,W) for x in views]
if N: ims+=[np.ones_like(ims[0])]*(-len(ims)%cols); K.png(np.concatenate([np.concatenate(ims[i:i+cols],1) for i in range(0,len(ims),cols)],0),out)
print('mouth miss %.3f'%getattr(mv,'miss',0),np.round(getattr(mv,'pm',0),0)); print('total %.1f'%(time.time()-t))
