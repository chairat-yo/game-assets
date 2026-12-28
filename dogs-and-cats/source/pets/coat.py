"""Fur surfaces shared by all breeds with the same kind of coat: strand shading, a normal map, roughness, and the
hairy displacement that breaks up the edge between two colours."""
import numpy as np,os
from . import kern as K,fields as F
from .fields import S01
# strand: length of the drawn hairs in texels, fine/clump: strength of single hairs and of locks, clump size, wave: how far the hairs meander, bump: relief, edge: raggedness of colour edges in texels
C=dict(
 smooth=dict(strand=9,fine=.55,clump=.22,size=5,wave=.10,freq=6,bump=.20,edge=5,rough=.62),
 short=dict(strand=14,fine=.60,clump=.22,size=6,wave=.16,freq=6,bump=.32,edge=9,rough=.72),
 medium=dict(strand=26,fine=.60,clump=.62,size=9,wave=.26,freq=7,bump=.50,edge=18,rough=.78),
 long=dict(strand=48,fine=.60,clump=.80,size=11,wave=.24,freq=5,bump=.60,edge=30,rough=.76),
 wire=dict(strand=13,fine=.95,clump=.95,size=8,wave=.95,freq=16,bump=.70,edge=13,rough=.86),
 curly=dict(strand=10,fine=.45,clump=1.2,size=10,wave=3.4,freq=15,bump=.95,edge=9,rough=.88),
 wavy=dict(strand=30,fine=.55,clump=1.1,size=11,wave=.85,freq=11,bump=.72,edge=20,rough=.78),
 cord=dict(strand=70,fine=.45,clump=1.5,size=13,wave=.30,freq=8,bump=1.0,edge=18,rough=.9),
 bare=dict(strand=3,fine=.06,clump=.0,size=4,wave=.1,freq=6,bump=.30,edge=2,rough=.52))
def flat(size,idx,a,fill=0.): o=np.full((size*size,)+a.shape[1:],fill,np.float32); o[idx]=a; return o.reshape((size,size)+a.shape[1:])
def uvdir(im,cov,D):
    """growth direction in texels: solves D = du*Pu + dv*Pv on the surface"""
    p=im[...,:3]; Pu=np.zeros_like(p); Pv=np.zeros_like(p); c=cov>0; ok=c[:,2:]&c[:,:-2]; Pu[:,1:-1]=(p[:,2:]-p[:,:-2])*.5*ok[...,None]; ok=c[2:]&c[:-2]; Pv[1:-1]=(p[2:]-p[:-2])*.5*ok[...,None]; e=(Pu*Pu).sum(-1); f=(Pu*Pv).sum(-1); g=(Pv*Pv).sum(-1); a=(D*Pu).sum(-1); b=(D*Pv).sum(-1); det=e*g-f*f; w=det>1e-16; u=np.where(w,(g*a-f*b)/np.where(w,det,1),0); v=np.where(w,(e*b-f*a)/np.where(w,det,1),0); l=np.maximum(np.hypot(u,v),1e-9); return (u/l).astype(np.float32),(v/l).astype(np.float32)
def nearest(cp,n,it=4):
    """for texels just outside the islands of a smaller sheet: the closest texel inside"""
    o=np.where(cp,np.arange(n*n),-1).reshape(n,n)
    for _ in range(it):
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)): r=np.roll(o,(dy,dx),(0,1)); o=np.where(o<0,r,o)
    return np.maximum(o.ravel(),0)
def sheet(kind,name,size=2048,pat=1024):
    """cached dict: shade (multiplier per covered texel), src (texel of the smaller pattern sheet each one reads), nmap and orm as finished jpg bytes"""
    m=F.maps(kind,size); mp=F.maps(kind,pat); c=dict(C[name]); tag='_'.join('%g'%x for x in c.values()); out=f"{m['base']}_{name}_{pat}_{tag}_{'v5' if c['edge']>13 else 'v4'}.npz"
    if os.path.exists(out): z=np.load(out); return dict(shade=z['shade'].astype(np.float32),src=z['src'],nmap=z['nmap'].tobytes(),orm=z['orm'].tobytes(),idx=np.array(m['idx']))
    idx=np.array(m['idx']); n=len(idx); c['edge']*=size/2048; c['strand']*=(size/2048)**.7; im=np.load(m['base']+'_im.npy'); cov=np.load(m['base']+'_cov.npy'); D=np.array(m['D'],np.float32); N=np.array(m['n'],np.float32); p=np.array(m['p']); part=np.array(m['m']); rng=np.random.default_rng(5)
    th=K.fbm(p,c['freq'],3,.6,seed=11)*c['wave']; B=np.cross(N,D); D2=(D*np.cos(th)[:,None]+B*np.sin(th)[:,None]).astype(np.float32); Df=flat(size,idx,D2)
    full=lambda a: flat(size,idx,a); fine=K.lic(im,Df,rng.normal(0,1,(size,size)).astype(np.float32),cov,int(c['strand']/2)+1); nz=rng.normal(0,1,(size,size)).astype(np.float32); nz=K.blur(nz,np.ones_like(cov),max(1,c['size']//3)); nz/=nz.std(); cl=K.lic(im,Df,nz,cov,int(c['strand']*.8)+2); fine/=max(fine.ravel()[idx].std(),1e-6); cl/=max(cl.ravel()[idx].std(),1e-6)
    fur=(~np.isin(part>>1,[F.PARTS.index(x) for x in ('eye','claw','teeth','tongue','mouth','soleF','soleH')])).astype(np.float32)
    if name=='bare': w=K.worley(p,60,seed=3); cl=full(np.clip(w[:,1]-w[:,0],0,.5)*2-.4); w2=K.fbm(p*[1,1,1],9,4,.55,seed=8); fine=full(np.abs(w2)*-1.); H=(cl*.5+fine*1.0); sh=1+(.05*cl+.10*(fine+.5)).ravel()[idx]*fur
    else: H=c['fine']*np.tanh(fine*.8)+c['clump']*np.tanh(cl*.9)*1.1; sh=np.exp((.135*c['fine']*np.clip(fine,-2,2)+.135*c['clump']*np.clip(cl,-2,2)).ravel()[idx]*fur)
    k=full(fur); H=H*k*c['bump']; gx=np.zeros_like(H); gy=np.zeros_like(H); ok=cov>0; gx[:,1:-1]=(H[:,2:]-H[:,:-2])*.5*(ok[:,2:]&ok[:,:-2]); gy[1:-1]=(H[2:]-H[:-2])*.5*(ok[2:]&ok[:-2]); T=np.stack([-gx,-gy,np.ones_like(H)],-1); T/=np.linalg.norm(T,axis=-1,keepdims=True)
    half=T.reshape(size//2,2,size//2,2,3).mean((1,3)); half/=np.linalg.norm(half,axis=-1,keepdims=True); nmap=K_enc((half[::-1]*.5+.5)*255,86)
    u,v=uvdir(im,cov,D2 if D2.ndim==3 else flat(size,idx,D2)); r=np.clip(np.abs(cl.ravel()[idx])*0+fine.ravel()[idx]*.5+cl.ravel()[idx]*.7,-1.6,1.6)*c['edge']*fur*(1 if name in('smooth','short','bare','wire','curly') else short_face(kind,p,part)); y,x=np.divmod(idx,size); X=np.clip(x-u.ravel()[idx]*r,0,size-1); Y=np.clip(y-v.ravel()[idx]*r,0,size-1); j=(Y.astype(int)*pat//size)*pat+(X.astype(int)*pat//size); j0=(y*pat//size)*pat+(x*pat//size); cp=np.zeros(pat*pat,bool); cp[np.array(mp['idx'])]=True; pp=np.zeros(pat*pat,np.uint8); pp[np.array(mp['idx'])]=np.array(mp['m']); near=nearest(cp,pat); j0=near[j0]; good=cp[j]&(pp[j]==part); j=np.where(good,j,j0).astype(np.int32)
    ro=rough(kind,m,c['rough'],sh,name); R=np.full((size,size),c['rough'],np.float32); R.ravel()[idx]=ro; R=R.reshape(512,size//512,512,size//512).mean((1,3))[::-1]; o=np.stack([np.ones_like(R),R,np.zeros_like(R)],-1); orm=K_enc(o*255,84)
    F.put(out,lambda f: np.savez(f,shade=sh.astype(np.float16),src=j,nmap=np.frombuffer(nmap,np.uint8),orm=np.frombuffer(orm,np.uint8))); return dict(shade=sh.astype(np.float32),src=j,nmap=nmap,orm=orm,idx=idx)
def short_face(kind,p,part):
    """also a long-haired animal has short hair on the front of its face: there the edge between two colours is much cleaner"""
    from .paint import headxyz,tpl
    x,a,h=headxyz(tpl(kind),p); head=np.isin(part>>1,[F.PARTS.index(k) for k in('head','lid')]); return 1-.72*head*np.clip((a-.45)/.35,0,1)
def K_enc(a,q):
    from .imgs import encode
    return encode(np.clip(a+.5,0,255).astype(np.uint8),'jpg',q,False)
def rough(kind,m,r,sh,name):
    from .paint import regions
    g=regions(kind,m); part=np.array(m['m'])>>1; ro=np.clip(r+(1-sh)*.25,.3,1); f=lambda k: part==F.PARTS.index(k); ro=ro*(1-g['nose'])+.38*g['nose']; ro=ro*(1-g['lip'])+.45*g['lip']; ro=ro*(1-g['rim'])+.35*g['rim']; ro[f('eye')]=.05; ro[f('claw')]=.42; ro[f('teeth')]=.25; ro[f('tongue')|f('mouth')]=.32; ro[f('soleF')|f('soleH')]=.75; return ro.astype(np.float32)
