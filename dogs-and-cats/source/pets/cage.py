"""Hand-laid quad cage. Only the left half is described; it is mirrored and welded, then relaxed onto the sculpt.
Every animal is one closed skin made of tubes (barrel + head, legs, trunk, tail) and patches opened in them."""
import numpy as np
from . import kern as K
from .shape import P,nrm,spline
class Cage:
    def __init__(s): s.v=[]; s.g={}; s.f={}; s.part={}; s.pin={}; s.rel={}; s.uv={}; s.extra=[]; s.hint={}
    def vert(s,p,pin=0.,rel=1.): s.v.append(np.asarray(p,float)); i=len(s.v)-1; s.pin[i]=pin; s.rel[i]=rel; return i
    def grid(s,name,ids,part): 
        s.g[name]=ids
        for r in range(len(ids)-1):
            for j in range(len(ids[0])-1): s.f[name,r,j]=(ids[r][j],ids[r][j+1],ids[r+1][j+1],ids[r+1][j]); s.part[name,r,j]=part
    def tube(s,name,pts,part,first=None,pin=0.,rel=1.,closed=False):
        """pts[ring][k]; first = existing vertex ids used as ring 0; closed repeats the first column"""
        ids=[] if first is None else [list(first)]
        for r,ring in enumerate(pts): ids.append([s.vert(p,pin if np.isscalar(pin) else pin[r],rel if np.isscalar(rel) else rel[r]) for p in ring])
        if closed: ids=[r+[r[0]] if len(r)==len(ids[-1]) and r[0]!=r[-1] else r for r in ids]
        s.grid(name,ids,part); return ids
    def cut(s,name,r0,r1,j0,j1):
        """open a rectangular hole; closed loop r0 edge, j1 edge, r1 edge, j0 edge"""
        g=s.g[name]
        for r in range(r0,r1):
            for j in range(j0,j1): s.f.pop((name,r,j)); s.part.pop((name,r,j))
        return [g[r0][j] for j in range(j0,j1)]+[g[r][j1] for r in range(r0,r1)]+[g[r1][j] for j in range(j1,j0,-1)]+[g[r][j0] for r in range(r1,r0,-1)]
    def cut_mid(s,name,r0,r1,j1):
        """hole that touches the midline column 0: open loop"""
        g=s.g[name]
        for r in range(r0,r1):
            for j in range(0,j1): s.f.pop((name,r,j)); s.part.pop((name,r,j))
        return [g[r0][j] for j in range(0,j1)]+[g[r][j1] for r in range(r0,r1)]+[g[r1][j] for j in range(j1,-1,-1)]
    def cap(s,name,loop,nr,nj,part,pin=0.,rel=1.,push=None,mid=False):
        """close a loop laid out like cut (nr x nj cells) or, with mid, like cut_mid"""
        v=lambda i: s.v[i]; ids=[[None]*(nj+1) for _ in range(nr+1)]
        if mid:
            seq=[(0,j) for j in range(nj)]+[(r,nj) for r in range(nr)]+[(nr,j) for j in range(nj,-1,-1)]
        else: seq=[(0,j) for j in range(nj)]+[(r,nj) for r in range(nr)]+[(nr,j) for j in range(nj,0,-1)]+[(r,0) for r in range(nr,0,-1)]
        for (r,j),i in zip(seq,loop): ids[r][j]=i
        for r in range(1,nr):
            for j in range(0 if mid else 1,nj):
                a,b=r/nr,j/nj; T,B=v(ids[0][j]),v(ids[nr][j]); Rr=v(ids[r][nj])
                if mid: L=(T*(1-a)+B*a) if j==0 else s.v[ids[r][0]]
                else: L=v(ids[r][0])
                p=(T*(1-a)+B*a) if (mid and j==0) else .5*(T*(1-a)+B*a)+.5*(L*(1-b)+Rr*b)
                if push is not None: p=p+np.asarray(push)*(1-(2*a-1)**2)*(1-((2*b-1)**2 if not mid else b*b))
                ids[r][j]=s.vert(p,pin,rel)
        s.grid(name,ids,part); return ids
    def fix(s,ids,pts,pr=None,cast=None,pin=0.):
        """put vertices at given (x,f,z) spots and keep them from sliding. cast: direction (x,f,z) used to drop them onto the sculpt from outside"""
        q=P(np.asarray(pts,float))
        if cast is not None: 
            d=nrm(P(np.asarray(cast,float))); t=np.linspace(-.45,.45,181); o=q[:,None]+d*t[:,None]; e=K.sdf(o.reshape(-1,3),pr).reshape(len(q),-1)
            for i in range(len(q)):
                k=np.flatnonzero((e[i,:-3]>0)&(e[i,1:-2]<=0)&(e[i,2:-1]<=.001)&(e[i,3:]<=.001))      # stays inside: skips single false zeros of the sculpt
                if len(k): j=k[0]; q[i]=q[i]+d*(t[j]+(t[1]-t[0])*e[i,j]/(e[i,j]-e[i,j+1]))
        elif pr is not None: q=K.project(q,pr,it=8,maxstep=.03)
        for i,x in zip(ids,q): s.v[i]=np.array(x,float); s.rel[i]=0.; s.pin[i]=pin
        return P(q)
    def slit(s,path,below):
        """split the vertices of path (last one stays shared); faces for which below(key) holds take the copies"""
        dup={i:s.vert(s.v[i].copy(),s.pin[i],s.rel[i]) for i in path[:-1]}
        for k,q in s.f.items():
            if below(k): s.f[k]=tuple(dup.get(i,i) for i in q)
        return dup
    def build(s,mid_eps=1e-6,lone=()):
        """mirror and weld. Vertices with |x| < eps are the midline. Returns dict of arrays"""
        V=np.array(s.v); keys=list(s.f); Q=np.array([s.f[k] for k in keys]); used=np.zeros(len(V),bool); used[Q.ravel()]=True; new=-np.ones(len(V),int); new[used]=np.arange(used.sum()); V=V[used]; Q=new[Q]
        pin=np.array([s.pin[i] for i in range(len(used))])[used]; rel=np.array([s.rel[i] for i in range(len(used))])[used]; old=np.flatnonzero(used)
        mid=np.abs(V[:,0])<mid_eps; n=len(V)
        E=np.sort(np.concatenate([Q[:,[i,(i+1)%4]] for i in range(4)]),1); u,c=np.unique(E,axis=0,return_counts=True); rim=np.zeros(n,bool); rim[u[c==1].ravel()]=True; body=np.zeros(n,bool); body[Q[np.array([s.part[k]!='mouth' for k in keys])].ravel()]=True
        late=rim&body&~mid&(np.abs(V[:,0])<.03); mid|=late; V[mid,0]=0     # rim of the half that drifted a little off the midline: weld it too
        if late.any(): print('welded to the midline:',np.round(V[late]*[1,-1,1],3).tolist())
        left=rim&body&~mid; assert not left.any(),('open rim away from the midline',np.round(V[left]*[1,-1,1],3)[:6])
        mi=np.arange(n); mi[~mid]=n+np.arange((~mid).sum()); V2=V[~mid]*[-1,1,1]
        s.new=new; s.mir=mi; q2=mi[Q][:,::-1]; M=dict(v=np.r_[V,V2],q=np.r_[Q,q2],pin=np.r_[pin,pin[~mid]],rel=np.r_[rel,rel[~mid]],mid=np.r_[mid,np.zeros((~mid).sum(),bool)],keys=keys+keys,side=np.r_[np.zeros(len(Q)),np.ones(len(Q))].astype(int),src=np.r_[old,old[~mid]],half=n)
        M['qk']=np.r_[Q,mi[Q]] # corners in grid order: (r,j) (r,j+1) (r+1,j+1) (r+1,j)
        M['part']=[s.part[k] for k in M['keys']]; M['q'],M['comp']=orient(M['v'],M['q']); return M
def orient(v,q):
    """consistent winding, outward per connected component"""
    from collections import deque
    q=np.array(q); E={}
    for f,x in enumerate(q.tolist()):
        for c in range(4): a,b=x[c],x[(c+1)%4]; E.setdefault((min(a,b),max(a,b)),[]).append((f,a<b))
    nb=[[] for _ in range(len(q))]
    for l in E.values():
        if len(l)==2: (f,a),(g,b)=l; nb[f].append((g,a==b)); nb[g].append((f,a==b))
        elif len(l)>2: raise ValueError('edge shared by %d faces'%len(l))
    comp=-np.ones(len(q),int); flip=np.zeros(len(q),bool); c=0
    for s0 in range(len(q)):
        if comp[s0]>=0: continue
        comp[s0]=c; d=deque([s0]); L=[s0]
        while d:
            f=d.popleft()
            for g,same in nb[f]:
                w=flip[f]^same
                if comp[g]<0: comp[g]=c; flip[g]=w; d.append(g); L.append(g)
                elif flip[g]!=w: raise ValueError('not orientable')
        L=np.array(L); x=np.where(flip[L][:,None],q[L][:,::-1],q[L]); a,b,cc,dd=(v[x[:,i]] for i in range(4)); o=v[x.ravel()].mean(0); vol=np.einsum('ij,ij->',a-o,np.cross(b-o,cc-o))+np.einsum('ij,ij->',a-o,np.cross(cc-o,dd-o))
        if vol<0: flip[L]^=True
        c+=1
    q[flip]=q[flip][:,::-1]; return q,comp
def cast(pr,p,d,r=.6):
    """drop (x,f,z) points onto the sculpt along direction d, starting r outside"""
    c=Cage(); ids=[c.vert(P(x)) for x in np.atleast_2d(np.asarray(p,float))]; return c.fix(ids,np.atleast_2d(np.asarray(p,float)),pr,d)
def ray_ring(pr,c,dirs,rmax,n=72):
    """first exit of the sculpt along rays from c; falls back to rmax"""
    c=np.asarray(c,float); t=np.linspace(0,1,n); R=np.asarray(rmax,float); pts=c+dirs[:,None]*(R[:,None]*t)[...,None]; d=K.sdf(pts.reshape(-1,3),pr).reshape(len(dirs),n); out=np.empty(len(dirs))
    for i in range(len(dirs)):
        k=np.flatnonzero((d[i,:-1]<=0)&(d[i,1:]>0)); 
        if len(k): j=k[0]; out[i]=(t[j]+(t[1]-t[0])*(-d[i,j])/(d[i,j+1]-d[i,j]))*R[i]
        else: out[i]=R[i] if d[i,-1]<=0 else R[i]*.5
    return c+dirs*out[:,None]
def relax(M,pr,rounds=30,strength=.6,it=2,log=False):
    """slide vertices along the surface until the cage is even; pinned vertices stay"""
    v=M['v'].astype(np.float32).copy(); A=K.Adj(M['q'],len(v)); free=1-M['pin']; w=(M['rel']*free*strength).astype(np.float32); sym=M['mirror']
    for r in range(rounds):
        u=A.smooth(v,w,1); v=K.project(u,pr,w=free,it=it,maxstep=.04); v[:,2]=np.where(free>.5,np.maximum(v[:,2],0),v[:,2]); v[M['mid'],0]=0; v=.5*(v+v[sym]*[-1,1,1]).astype(np.float32) 
    return untangle(v,M['q'],pr,slack(M),sym=sym,mid=M['mid'].astype(bool),log=' cage')
def mirror_index(M):
    """vertex -> its mirror image"""
    n=M['half']; mid=M['mid'][:n]; m=np.arange(len(M['v'])); o=np.flatnonzero(~mid); m[o]=n+np.arange(len(o)); m[n:]=o; return m
def slack(M):
    """1 for vertices the untangling may slide: free ones of the plain skin, not ears, mouth, lids or soles"""
    w=((1-M['pin'])*np.where(np.asarray(M['rel'])>.05,1.,.35)).astype(np.float32); hold=np.array([p in('ear','mouth','lid','tail') or p[:4]=='sole' for p in M['part']]); w[M['q'][hold].ravel()]=0; return w
def corners(v,q):
    """unit normal at every corner of every quad"""
    p=v[q]; a=np.roll(p,-1,1)-p; b=np.roll(p,1,1)-p; n=np.cross(a,b); return n/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-12)
def _areas(v,q,n):
    """signed corner areas of quads seen along the outward normal, and the edge vectors"""
    p=v[q]; a=np.roll(p,-1,1)-p; b=np.roll(p,1,1)-p; return np.einsum('ijk,ik->ij',np.cross(a,b),n),a,b
def _out(v,q,pr):
    _,n=K.project(v,pr,w=np.zeros(len(v),np.float32),it=1,normals=True); return nrm(n[q].sum(1)).astype(np.float32)
def folded(v,q,pr,free,tol=.03):
    """quads with a corner that lies on its back (area below tol of its size)"""
    s,a,b=_areas(v,q,_out(v,q,pr)); return ((s<tol*(np.linalg.norm(a,axis=2).mean(1)**2)[:,None])&(free[q]>.2)).any(1)
def untangle(v,q,pr,free,it=60,sym=None,mid=None,log='',want=.22):
    """open folded quads: each corner whose signed area is too small pushes its three vertices apart, the sculpt pulls them back onto the surface"""
    v=v.astype(np.float32).copy(); first=int(folded(v,q,pr,free).sum()); k=last=0; best=(first,v)
    if not first: return v
    A=K.Adj(q,len(v)); near=np.zeros(len(v),np.float32); near[q[folded(v,q,pr,free,.10)].ravel()]=1
    for _ in range(5): near=np.minimum(1,A.smooth(near,1.,1)*8)
    act=(near>.02)&(free>0); sel=np.flatnonzero(act[q].any(1)); Q=q[sel]
    for k in range(it):
        if k%4==0: n=_out(v,Q,pr)
        s,a,b=_areas(v,Q,n); size=(np.linalg.norm(a,axis=2).mean(1)**2)[:,None]; lack=np.maximum(want*size-s,0)
        g1=np.cross(b,n[:,None]); g2=np.cross(n[:,None],a); g0=-g1-g2; f=free[Q]; f1,f2=np.roll(f,-1,1),np.roll(f,1,1); den=f*(g0**2).sum(2)+f1*(g1**2).sum(2)+f2*(g2**2).sum(2); m=(lack/np.maximum(den,1e-10))[...,None]
        d=np.zeros_like(v); c=np.zeros(len(v),np.float32); on=(lack>0).astype(np.float32)
        for g,ix in ((g0,Q),(g1,np.roll(Q,-1,1)),(g2,np.roll(Q,1,1))): np.add.at(d,ix.ravel(),(m*g).reshape(-1,3)); np.add.at(c,ix.ravel(),on.ravel())
        L=np.linalg.norm(d,axis=1,keepdims=True)/np.maximum(c,1)[:,None]; lim=.25*float(np.sqrt(size.mean())); d=d/np.maximum(c,1)[:,None]*np.minimum(1,lim/np.maximum(L,1e-9)); u=v+d*(free*act)[:,None]; u=A.smooth(u,(.10*free*act).astype(np.float32),1); u=K.project(u,pr,w=(free*act).astype(np.float32),it=2,maxstep=.03)
        if mid is not None: u[mid&act,0]=0
        if sym is not None: u=.5*(u+u[sym]*[-1,1,1]).astype(np.float32)
        v=u.astype(np.float32)
        if k%5==4:
            now=int(folded(v,q,pr,free).sum())
            if now<best[0]: best=(now,v); last=k
            if now==0 or k-last>=20: break      # solved, or stuck for a while
    if log: print(f'untangle{log}: {first} folded quads -> {best[0]} after {k+1} rounds',flush=True)
    return best[1]
