"""Bakes the dense mesh into texture sheets and mixes the colours there."""
import numpy as np,time,os,pickle
from . import kern as K
from .shape import P,nrm
class Sheet:
    """covered texels of one sheet as flat arrays; ch: dict of per-vertex channels to carry over"""
    def __init__(s,D,U,i,size,low):
        s.size=size; ks=D.ks; m=U['sheet']==i; buv=U['uv'].reshape(len(U['uv']),8); s.t0=time.time()
        im,cv=K.raster(D.q,D.lev,buv,m,np.c_[np.asarray(D.p),np.asarray(D.nd)],size); s.cov=cv; s.im=im; s.idx=np.flatnonzero(cv.ravel()); s.p=im.reshape(-1,6)[s.idx,:3]; s.N=im.reshape(-1,6)[s.idx,3:6]/np.maximum(np.linalg.norm(im.reshape(-1,6)[s.idx,3:6],axis=1,keepdims=True),1e-9); s.c={}
        for j in range(0,len(ks),4): 
            g=ks[j:j+4]; a,_=K.raster(D.q,D.lev,buv,m,np.asarray(D.ch[:,j:j+4]),size)
            for n,k in enumerate(g): s.c[k]=a[...,n].ravel()[s.idx]
            del a
        s.low=low; s.i=i; s.h=np.zeros(len(s.idx),np.float32); s.log('raster %d texels'%len(s.idx))
    def log(s,m): print('  sheet %d %5.1fs %s'%(s.i,time.time()-s.t0,m),flush=True)
    def full(s,a,fill=0.): o=np.full(s.size*s.size,fill,np.float32); o[s.idx]=a; return o.reshape(s.size,s.size)
    def blur(s,a,r): return K.blur(s.full(a),s.cov,max(1,int(r*s.size/4096))).ravel()[s.idx]
    def lines(s,a,w,p=1.5):
        """1 on the lines where a field changes sign, falling to 0 within about w metres"""
        return np.exp(-(K.zdist(s.im,s.full(a),s.cov).ravel()[s.idx]/w)**p).astype(np.float32)
    def strands(s,names,mm,seed=1,turn=0.):
        """hair combed along the direction stored as a tensor in six channels; mm = length. unit variance"""
        t=np.stack([s.c[k] for k in names],1); d=K.tdir(t,s.N.astype(np.float32),np.broadcast_to(np.float32(turn),(len(s.idx),)).copy()); im=np.zeros((s.size*s.size,3),np.float32); im[s.idx]=d; px=s.texel(); nz=np.random.default_rng(seed).normal(0,1,s.size*s.size).astype(np.float32).reshape(s.size,s.size); return K.lic(s.im,im.reshape(s.size,s.size,3),nz,s.cov,max(3,int(mm*.001/px/2))).ravel()[s.idx]
    def texel(s): i=s.idx[(s.idx%s.size)<s.size-1]; i=i[s.cov.ravel()[i+1]>0][::499]; q=s.im.reshape(-1,6); return float(np.median(np.linalg.norm(q[i+1,:3]-q[i,:3],axis=1)))
    def normals(s):
        """bend by the painted micro relief s.h (metres) and express in the tangent frame of the low mesh"""
        K.bend(s.im,s.full(s.h),s.cov); uv,T,N,sg=s.low; f,cv=K.raster_tri(uv,np.concatenate([N,T,sg],-1),s.size); K.dilate(f,cv,4); f=f.reshape(-1,7); im=s.im.reshape(-1,6); dot=lambda a,b: np.einsum('ij,ij->i',a,b)
        def part(k):
            i=s.idx[k]; n=im[i,3:6]; q=f[i]; N,T=q[:,:3],q[:,3:6]; B=np.cross(N,T)*np.sign(q[:,6:7]); Ni=np.cross(T,B); det=dot(N,Ni)[:,None]; det=np.where(np.abs(det)<1e-6,1e-6,det)
            x=np.stack([dot(n,np.cross(B,N)),dot(n,np.cross(N,T)),dot(n,np.cross(T,B))],1)/det; x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9); x[:,2]=np.maximum(x[:,2],.08); return (x/np.linalg.norm(x,axis=1,keepdims=True)).astype(np.float32)
        return chunks(part,len(s.idx),2000000)
    def image(s,a,pad=24):
        a=a.reshape(len(s.idx),-1).astype(np.float32); o=np.zeros((s.size*s.size,a.shape[1]),np.float32); o[s.idx]=a; o=o.reshape(s.size,s.size,-1); o=np.ascontiguousarray(o); K.dilate(o,s.cov.copy(),max(4,int(pad*s.size/4096))); m=o.reshape(-1,a.shape[1])[s.idx[::97]].mean(0); z=~o.any(-1); o[z]=m; return np.ascontiguousarray(o[::-1])
def lin(c): c=np.asarray(c,np.float32)/255; return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4).astype(np.float32)
def srgb(a): a=np.clip(a,0,1); return np.where(a<=.0031308,a*12.92,1.055*a**(1/2.4)-.055)
def mix(a,b,t): t=np.asarray(t,np.float32); t=t[:,None] if t.ndim==1 else t; return a*(1-t)+b*t
class Faces:
    """quads followed by triangles, for meshes that are refined in places"""
    def __init__(s,q,t): s.q=np.asarray(q,np.int32).reshape(-1,4); s.t=np.asarray(t,np.int32).reshape(-1,3); s.loops=np.r_[s.q.ravel(),s.t.ravel()]; s.start=np.r_[np.arange(len(s.q))*4,len(s.q)*4+np.arange(len(s.t))*3].astype(np.int32)
    def __len__(s): return len(s.start)
    def face_of_tri(s): n=np.arange(len(s.q)); return np.r_[n,n,len(s.q)+np.arange(len(s.t))]
def tri_loops(q):
    """loop indices of the triangles, quads cut from corner 0 to corner 2"""
    nq=len(q.q) if isinstance(q,Faces) else len(q); b=np.arange(nq)[:,None]*4; o=np.concatenate([b+[0,1,2],b+[0,2,3]]); return o if not isinstance(q,Faces) else np.concatenate([o,nq*4+np.arange(len(q.t))[:,None]*3+[0,1,2]])
def tris_of(q): return (q.loops if isinstance(q,Faces) else np.asarray(q).ravel())[tri_loops(q)].astype(np.int32)
def refine(q1,q2,uv1,uv2,sel):
    """level 1 mesh whose selected faces are replaced by their level 2 children, joined without gaps. Returns faces over the level 2 vertices, uv per loop and the level 1 face each face comes from"""
    c2=q2.reshape(-1,4,4); u2=uv2.reshape(-1,4,4,2); mid=np.stack([c2[:,k,(k+1)%4] for k in range(4)],1); um=np.stack([u2[:,k,(k+1)%4] for k in range(4)],1); used=np.zeros(q2.max()+1,bool); used[mid[sel].ravel()]=True; split=used[mid]&~sel[:,None]; plain=~sel&~split.any(1); s=np.flatnonzero(sel); p=np.flatnonzero(plain)
    Q=[q1[p],c2[s].reshape(-1,4)]; UQ=[uv1[p],u2[s].reshape(-1,4,2)]; src=[p,np.repeat(s,4)]; T=[]; UT=[]; st=[]
    for i in np.flatnonzero(split.any(1)):
        ring=[]; ur=[]; at=[]
        for k in range(4):
            ring.append(q1[i,k]); ur.append(uv1[i,k])
            if split[i,k]: at.append(len(ring)); ring.append(mid[i,k]); ur.append(um[i,k])
        n=len(ring); a=at[0]
        for j in range(1,n-1): ix=[a,(a+j)%n,(a+j+1)%n]; T.append([ring[x] for x in ix]); UT.append([ur[x] for x in ix]); st.append(i)
    F=Faces(np.concatenate(Q),np.array(T,np.int32).reshape(-1,3)); uv=np.concatenate([np.concatenate(UQ).reshape(-1,2),np.array(UT,np.float32).reshape(-1,2)]); return F,uv.astype(np.float32),np.r_[np.concatenate(src),np.array(st,int)].astype(np.int64)
def low_frame(v,q,uv,sheet,i):
    """triangulated low mesh corners: uv, tangent, normal, sign, taken from Blender so they match what engines compute"""
    import bpy
    from . import preview as pv
    o=pv.mesh('low',v,q,uv=uv); me=o.data; me.calc_tangents(uvmap='UVMap'); n=len(me.loops); T=np.empty(3*n,np.float32); N=np.empty(3*n,np.float32); S=np.empty(n,np.float32); me.loops.foreach_get('tangent',T); me.loops.foreach_get('normal',N); me.loops.foreach_get('bitangent_sign',S); bpy.data.objects.remove(o); bpy.data.meshes.remove(me); k=tri_loops(q); k=k[sheet[k[:,0]//4]==i] if isinstance(q,np.ndarray) else k[sheet[q.face_of_tri()]==i]; t=lambda a,c: a.reshape(-1,c)[k]; return t(np.asarray(uv),2).reshape(-1,6),t(T,3),t(N,3),t(S,1)
def uv_up(buv,lev):
    """corner uvs of the faces after lev subdivisions (bilinear inside each cage face)"""
    u=np.asarray(buv,np.float32).reshape(-1,4,2)
    for _ in range(lev):
        c=u.mean(1); o=np.empty((len(u),4,4,2),np.float32)
        for k in range(4): e0=.5*(u[:,k]+u[:,(k+1)%4]); e1=.5*(u[:,k]+u[:,(k+3)%4]); o[:,k,k]=u[:,k]; o[:,k,(k+1)%4]=e0; o[:,k,(k+2)%4]=c; o[:,k,(k+3)%4]=e1
        u=o.reshape(-1,4,2)
    return u
def write(path,a,comp=1):
    """8 bit PNG written by Blender's own image code; a = h,w,3 floats 0..1, top row first"""
    import OpenImageIO as oiio
    a=(np.clip(a,0,1)*255+.5).astype(np.uint8); s=oiio.ImageSpec(a.shape[1],a.shape[0],a.shape[2],'uint8'); s.attribute('png:compressionLevel',comp); s.attribute('oiio:UnassociatedAlpha',1); o=oiio.ImageOutput.create(path); o.open(path,s); o.write_image(np.ascontiguousarray(a)); o.close()
def chunks(f,n,step=3000000):
    """run f on slices of n points and join the results, to keep memory low on 4K sheets"""
    return np.concatenate([f(slice(i,min(n,i+step))) for i in range(0,n,step)])
def by_slices(fn,S,D,step=3000000):
    """run a paint recipe that looks at one point at a time on slices of the sheet: a 4K sheet has ten million points and would need 25 GB in one go"""
    from types import SimpleNamespace as V
    n=len(S.p); out=None
    for i in range(0,n,step):
        k=slice(i,min(n,i+step)); r=fn(V(p=S.p[k],N=S.N[k],c={a:b[k] for a,b in S.c.items()}),D)
        if out is None: out=[np.empty((n,)+np.shape(a)[1:],np.float32) for a in r]
        for o,a in zip(out,r): o[k]=a
    return out
def stage(name,D,U,C,out,lowlev=1):
    """keep the finished relief on disk, so that the sheets can be painted by separate processes"""
    p3,A,n3,_,_=D.at(3); q3=D.X.levels[3][1]; ao=np.clip(K.occl(p3,K.tris(q3),p3+n3*.002,n3,rays=64,dist=.45,ground=-1.),0,1); C['ao']=D.X.up(ao.astype(np.float32),3,None,True); D.log('occlusion %.2f %.2f'%(ao.min(),ao.mean())); os.makedirs(out,exist_ok=True)
    np.save(out+'/p.npy',D.p); np.save(out+'/nd.npy',D.nd); np.save(out+'/q.npy',D.q); np.save(out+'/rest.npy',D.rest); ks=sorted(C); np.save(out+'/ch.npy',np.stack([C[k] for k in ks],1).astype(np.float32)); q1,q2=D.X.levels[lowlev][1],D.X.levels[lowlev+1][1]; uv1,uv2=uv_up(U['uv'],lowlev),uv_up(U['uv'],lowlev+1); hero=getattr(D.mod,'HERO',('ear','eye','lid','horn','tusk')); sel=np.repeat(np.array([p in hero for p in D.M['part']]),4**lowlev); F,uvf,src=refine(q1,q2,uv1,uv2,sel); keep=np.unique(F.loops); new=np.full(keep.max()+1,-1); new[keep]=np.arange(len(keep)); F=Faces(new[F.q],new[F.t]); v1=D.rest[keep]; q1,uv1,sh1=F,uvf,np.repeat(U['sheet'],4**lowlev)[src]; pickle.dump(dict(ks=ks,lev=D.lev,low=(v1,q1,uv1,sh1),keep=keep,cage=len(D.M['v']),cf=np.repeat(np.arange(len(D.M['q'])),4**lowlev)[src],U=U),open(out+'/meta.pkl','wb')); D.log('staged')
class Staged:
    def __init__(s,name,src): 
        import importlib
        s.mod=importlib.import_module('animal.'+name); m=pickle.load(open(src+'/meta.pkl','rb')); s.__dict__.update(m); s.p,s.nd,s.q,s.rest=(np.load(src+'/'+k+'.npy',mmap_mode='r') for k in ('p','nd','q','rest')); s.ch=np.load(src+'/ch.npy',mmap_mode='r')
def paint_sheet(name,i,size,src,out,comp=1):
    """one sheet: base colour, normal (OpenGL, +Y up), and occlusion/roughness/metal"""
    import importlib
    from concurrent.futures import ThreadPoolExecutor
    sk=importlib.import_module('animal.'+name+'_skin'); D=Staged(name,src); os.makedirs(out,exist_ok=True); v1,q1,uv1,sh1=D.low; sn=D.mod.SHEETS[i]; S=Sheet(D,D.U,i,size,low_frame(v1,q1,uv1,sh1,i)); S.c.update(sk.whole(S,D) if hasattr(sk,'whole') else {}); col,rough,metal,h=by_slices(sk.paint,S,D) if getattr(sk,'POINTS',False) else sk.paint(S,D); S.h=h; S.log('painted'); nm=S.normals(); S.log('normals')
    J={'BaseColor':srgb(col),'Normal':nm*.5+.5,'ORM':np.stack([S.c['ao'],rough,metal],1)}
    with ThreadPoolExecutor(3) as ex: list(ex.map(lambda k: write(f'{out}/{sn}_{k}.png',S.image(J[k]),comp),J))
    S.log('written')
