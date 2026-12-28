"""Everything of one animal at game resolution: LOD meshes, weights and hair cards."""
import importlib,pickle,numpy as np
from . import base,rig,kern as K
from .hair import Cards,strands
from .multires import Multi
def grid_coord(M,name,ax):
    m=[k[0]==name for k in M['keys']]; N=max(k[1+ax] for k,o in zip(M['keys'],m) if o)+1; a=np.zeros(len(M['v']),np.float32); w=np.zeros_like(a); off=[(0,0),(0,1),(1,1),(1,0)]
    for f in np.flatnonzero(m):
        for c in range(4): i=M['qk'][f,c]; a[i]+=(M['keys'][f][1+ax]+off[c][ax])/N; w[i]+=1
    return a/np.maximum(w,1)
def normals(v,F):
    """vertex normals of a mesh of quads and triangles, the way Blender weighs them (corner angles)"""
    from .paint import tris_of
    t=np.concatenate([F.t,F.q[:,[0,1,3]],F.q[:,[1,2,0]],F.q[:,[2,3,1]],F.q[:,[3,0,2]]]); o=np.zeros((len(v),3)); v=np.asarray(v,float); nt=len(F.t)
    def add(i,a,b,w=1.): p,q_=a-v[i],b-v[i]; n=np.cross(p,q_); l=np.linalg.norm(n,axis=1,keepdims=True); an=np.arctan2(l,np.einsum('ij,ij->i',p,q_)[:,None]); n=n/np.maximum(l,1e-20)*an; [np.add.at(o[:,k],i,n[:,k]) for k in range(3)]
    for k in range(3): add(F.t[:,k],v[F.t[:,(k+1)%3]],v[F.t[:,(k+2)%3]])
    for k in range(4): add(F.q[:,k],v[F.q[:,(k+1)%4]],v[F.q[:,(k+3)%4]])
    return (o/np.maximum(np.linalg.norm(o,axis=1,keepdims=True),1e-20)).astype(np.float32)
def close_throat(v,F,uv,sheet):
    """close the open end of the mouth with a strip of triangles across the slit, in the colour that is there. Returns faces, uv, sheet and the face each new triangle belongs to"""
    from .paint import Faces
    a=np.concatenate([F.q.ravel(),F.t.ravel()]); b=np.concatenate([F.q[:,[1,2,3,0]].ravel(),F.t[:,[1,2,0]].ravel()]); f=np.r_[np.repeat(np.arange(len(F.q)),4),len(F.q)+np.repeat(np.arange(len(F.t)),3)]; N=int(max(a.max(),b.max()))+1; k=a.astype(np.int64)*N+b; o=~np.isin(k,b.astype(np.int64)*N+a); a,b,f=a[o],b[o],f[o]; nx=dict(zip(b.tolist(),a.tolist())); assert len(nx)==len(a)>0
    r=[int(a[np.argmax(v[a,0])])]
    while nx[r[-1]]!=r[0]: r.append(nx[r[-1]])
    assert len(r)==len(a),'more than one hole'; n=len(r); T=[]
    for i in range(n//2-1): T+=[(r[i],r[i+1],r[n-1-i]),(r[i+1],r[n-2-i],r[n-1-i])]
    if n%2: T.append((r[n//2-1],r[n//2],r[n//2+1]))
    T=np.array(T,np.int32); h=int(f[0]); c=np.asarray(uv).reshape(-1,2)[F.start[h]:F.start[h]+(4 if h<len(F.q) else 3)]; m=c.mean(0); size=.25*np.ptp(c,0).min(); p=np.asarray(v)[T.ravel()]-np.asarray(v)[r].mean(0); w=np.linalg.svd(np.asarray(v)[r]-np.asarray(v)[r].mean(0),full_matrices=False)[2]; p=p@w[:2].T; p=p/np.abs(p).max()*size
    return Faces(F.q,np.concatenate([F.t,T])),np.concatenate([np.asarray(uv).reshape(-1,2),(m+p).astype(np.float32)]),np.r_[sheet,np.full(len(T),sheet[h])],np.full(len(T),h)
def load(name,lev=1,skin=None):
    """returns dict: v,q,n,uv,sheet,w4 (skin weights), s (skeleton), hair (cards or None), M, mod"""
    mod=importlib.import_module('animal.'+name); sk=importlib.import_module('animal.'+(skin or name+'_skin')); m=pickle.load(open(base.W+'/'+name+'_dense/meta.pkl','rb')); v,q,uv,sh=m['low']; pr,M,vc=base.get(name,20); s=mod.skeleton(); w0=rig.weights(mod,s,M,vc).astype(np.float32); keep=m['keep']; X=Multi(M,vc,pr,mod,lev+1); assert len(X.levels[lev+1][0])>keep.max() and m['cage']==len(vc),'sculpt again: the cage changed'; up=lambda a: X.up(np.asarray(a,np.float32),0,lev+1)[keep]; w4=rig.top4(up(w0)); F,uv,sh,own=close_throat(v,q,uv,sh); q=F.q; n=normals(v,F); cf=m.get('cf'); cf=None if cf is None else np.r_[cf,cf[own]]
    def mask(p): f=np.array([x==p for x in M['part']],np.float32); a=np.zeros(len(vc),np.float32); [np.maximum.at(a,M['q'][:,c],f) for c in range(4)]; return up(a)>.5
    inn=np.zeros(len(vc),np.float32); half=max(k[2] for k in M['keys'] if k[0]=='ear')//2+1
    for i,k in enumerate(M['keys']):
        if k[0]=='ear' and half<=k[2]<2*half-1: inn[M['q'][i]]=1
    g=dict(v=v,q=q,faces=F,n=n,uv=uv,sheet=sh,w4=w4,s=s,mod=mod,M=M,mask=mask,grid=lambda nm,ax: up(grid_coord(M,nm,ax)),inner=up(inn),W0=w0,X=X,up=up,cf=cf); g['hair']=None
    if hasattr(sk,'hair'): c=Cards(4,7); sk.hair(c,g); g['hair']=c.arrays(); g['haircols']=sk.HAIR
    return g
