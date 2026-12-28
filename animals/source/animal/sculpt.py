"""Fine relief on the dense mesh: folds, wrinkles grown along the skin's direction, and the masks the painter needs."""
import numpy as np,time,importlib
from . import kern as K
from .multires import Multi,keep_round
from .shape import P,nrm
S01=lambda x,a,b: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x,np.float32)-a)/(b-a),0,1)).astype(np.float32)
crease=lambda h: np.sqrt(np.clip(.5+.5*h,0,1))      # -1..1 wave -> broad rounded ridges (1) with sharp valleys (0)
class Dense:
    """dense mesh with everything the species file needs: p positions, n normals, masks by part, noise at rest positions"""
    def __init__(s,name,pr,M,v,lev):
        s.mod=importlib.import_module('animal.'+name); s.M=M; s.lev=lev; s.t0=time.time(); s.X=Multi(M,v,pr,s.mod,lev); s.lv={}; s.pr=pr; p,s.q=s.X.levels[-1]; s.nv=len(p); s.A=K.Adj(s.q,s.nv)
        p=s.A.smooth(p,.5*np.minimum(1,s.X.wl+.4),3); s._sp=[(s.X.up(a[2].astype(np.float32),)>.999,s.X.up(a[3].astype(np.float32))>.999) for a in s.X.sp]
        s.rest=keep_round(p,s.X.sp,s._sp); s.n=K.vnormals(s.rest,s.q); s.h=np.zeros(s.nv,np.float32); s.log('dense %d'%s.nv)
    def log(s,m): print('  %5.1fs %s'%(time.time()-s.t0,m),flush=True)
    def cage(s,sel,blur=0):
        """soft mask on the cage of the faces for which sel(key, part, side) holds"""
        M=s.M; f=np.array([float(sel(k,p,c)) for k,p,c in zip(M['keys'],M['part'],M['side'])],np.float32); a=np.zeros(len(M['v']),np.float32); w=np.zeros_like(a)
        for c in range(4): np.add.at(a,M['q'][:,c],f); np.add.at(w,M['q'][:,c],1)
        a/=np.maximum(w,1); return K.Adj(M['q'],len(a)).smooth(a,1.,blur) if blur else a
    def mask(s,sel,blur=0,to=None): return s.X.up(s.cage(sel,blur),0,to)
    def away(s,sel,reach=.04):
        """distance to the border of the faces for which sel holds: positive outside, negative inside, limited to reach. Measured along the skin, so that parts that only touch in the rest pose (trunk and lower lip) do not count as neighbours"""
        from mathutils.kdtree import KDTree
        i=s.mask(sel)>.5; o=np.where(i,-reach,reach).astype(np.float32); lo,hi=s.rest[i].min(0)-reach,s.rest[i].max(0)+reach; near=((s.rest>lo)&(s.rest<hi)).all(1)
        for side,sg in ((i,1),(near&~i,-1)):
            ix=np.flatnonzero(side); k=KDTree(len(ix)); [k.insert(q,j) for j,q in enumerate(s.rest[ix].tolist())]; k.balance(); jx=np.flatnonzero(near&~side); o[jx]=sg*np.minimum([k.find(q)[2] for q in s.rest[jx].tolist()],reach)
        q=s.q[near[s.q].all(1)]; e=np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]); e=e[e[:,0]<e[:,1]]; ids=np.flatnonzero(near); at=np.full(len(o),-1,np.int64); at[ids]=np.arange(len(ids)); a,b=at[e[:,0]],at[e[:,1]]; l=np.linalg.norm(s.rest[e[:,0]]-s.rest[e[:,1]],axis=1).astype(np.float32); cut=i[e[:,0]]!=i[e[:,1]]; g=np.full(len(ids),1.,np.float32); np.minimum.at(g,a[cut],l[cut]*.5); np.minimum.at(g,b[cut],l[cut]*.5)
        for _ in range(400): # steps along edges are at most 1.42 times too long, so a walk that is longer than that is a detour round a fold
            h=g.copy(); np.minimum.at(g,b,h[a]+l); np.minimum.at(g,a,h[b]+l); c=h-g
            if not ((c>0)&(g<reach*1.42)).any(): break
        d=np.minimum(np.maximum(np.abs(o[ids]),g/1.42),reach); o[ids]=np.where(i[ids],-d,d)
        s.log('away'); return o
    def pmask(s,*parts,blur=0): return s.mask(lambda k,p,c: p in parts,blur)
    def grid(s,name,ax):
        """0..1 coordinate along the rows (ax 0) or columns (ax 1) of one cage grid, 0 elsewhere; per corner averaged"""
        M=s.M; m=np.array([k[0]==name for k in M['keys']]); N=max(k[1+ax] for k in np.array(M['keys'],object)[m])+1; a=np.zeros(len(M['v']),np.float32); w=np.zeros_like(a); off=[(0,0),(0,1),(1,1),(1,0)]
        for f in np.flatnonzero(m):
            for c in range(4): i=M['qk'][f,c]; a[i]+=(M['keys'][f][1+ax]+off[c][ax])/N; w[i]+=1
        return s.X.up(a/np.maximum(w,1))
    def flowfield(s,axis,soft=3):
        """tangent field following the cage rings; axis(key) -> 'j' around, 'r' along"""
        M=s.M; v=s.X.levels[0][0]; qk=M['qk']; T=np.zeros((len(v),6),np.float32); ax=np.array([axis(k)=='j' for k in M['keys']]); d1=.5*(v[qk[:,1]]-v[qk[:,0]]+v[qk[:,2]]-v[qk[:,3]]); d2=.5*(v[qk[:,3]]-v[qk[:,0]]+v[qk[:,2]]-v[qk[:,1]]); d=np.where(ax[:,None],d1,d2); d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9); t=np.stack([d[:,0]**2,d[:,1]**2,d[:,2]**2,d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2]],1); w=np.zeros(len(v))
        for c in range(4): np.add.at(T,qk[:,c],t); np.add.at(w,qk[:,c],1)
        s.tensor=K.Adj(M['q'],len(v)).smooth(T/w[:,None].astype(np.float32),.7,soft); s.lv={}
    def at(s,l):
        """geometry of one level: positions, neighbours, normals, flow tensor, mean edge length"""
        if l not in s.lv:
            p,q=s.X.levels[l]; A=K.Adj(q,len(p)); a=p[q]; ar=.5*np.linalg.norm(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]),axis=1); w=np.zeros(len(p),np.float32); c=np.zeros(len(p),np.float32)
            for i in range(4): np.add.at(w,q[:,i],ar); np.add.at(c,q[:,i],1)
            s.lv[l]=(p,A,K.vnormals(p,q),s.X.up(s.tensor,0,l),np.sqrt(w/np.maximum(c,1)))
        return s.lv[l]
    def stripes(s,l,lam,ang=0.,ani=1.,seed=1,it=150,r=.45,g=0.,dt=.055,wob=0.,wf=3.):
        """wrinkles of wavelength lam grown on level l, running along the flow turned by ang (radians) with a slow wobble; returned on the dense mesh, -1..1"""
        p,A,n,T,sp=s.at(l); N=len(p); U=lambda a: s.X.up(a,0,l) if isinstance(a,np.ndarray) and a.ndim and len(a)==len(s.M['v']) else a
        a=np.broadcast_to(np.asarray(U(ang),np.float32),(N,)).copy()
        if wob: a+=wob*K.fbm(p,wf,3,.5,seed+90)
        lam=np.maximum(np.broadcast_to(np.asarray(U(lam),np.float32),(N,)),4.6*sp).astype(np.float32); d=K.tdir(T,n,a); h=np.random.default_rng(seed).normal(0,.35,N).astype(np.float32); h=A.stripes(p,d,lam,np.asarray(U(ani),np.float32),h,r=r,g=g,it=it,dt=dt)
        h=np.clip(h/(1.15*np.sqrt(r)),-1,1); h=s.X.up(h,l,None,True); s.log('stripes L%d'%l); return h
    def streaks(s,l,ang=0.,seed=1,it=12,pw=8.,wob=0.,wf=3.):
        """random field stretched along the flow: its sign changes are long lines at uneven distances that join at shallow angles. unit variance"""
        p,A,n,T,sp=s.at(l); N=len(p); a=np.broadcast_to(np.asarray(s.X.up(ang,0,l) if isinstance(ang,np.ndarray) and ang.ndim else ang,np.float32),(N,)).copy()
        if wob: a+=wob*K.fbm(p,wf,3,.5,seed+90)
        h=A.smear(p,K.tdir(T,n,a),np.random.default_rng(seed).normal(0,1,N).astype(np.float32),pw,it); h=A.smooth(h,.5,1); h=s.X.up(h/max(h.std(),1e-6),l,None,True); s.log('streaks L%d'%l); return np.clip(h,-3,3)
    def lines(s,l,lam,**kw):
        """stripes with the same strength everywhere, so that the lines where they change sign can be nudged by a known amount"""
        h=s.stripes(l,lam,**kw); return np.clip(h/(1.5*s.A.smooth(np.abs(h),1.,16)+.015),-1.4,1.4).astype(np.float32)
    def sound(s,h,it=14):
        """1 where a wrinkle pattern is regular, 0 at its hairpins and dislocations, where lines should die out"""
        return S01(s.A.smooth(np.abs(h),1.,it),.40,.56)
    def shift(s,d): s.rest=keep_round(s.rest+d.astype(np.float32),s.X.sp,s._sp); s.n=K.vnormals(s.rest,s.q)   # move the surface sideways before relief goes on
    def finish(s): s.p=keep_round(s.rest+s.n*s.h[:,None],s.X.sp,s._sp); s.nd=K.vnormals(s.p,s.q); s.log('relief done')
