"""Body parts laid onto a Cage. Coordinates in (x, f, z) unless noted; vertices are stored in Blender axes."""
import numpy as np
from .shape import P,nrm,spline
from .cage import ray_ring
from . import kern as K
def rings(c,pr,rows,nh,part_of,name='body'):
    """rows: dict(f,z,tilt,up,side,down,ang=[(j,deg)..]). One half ring of nh+1 vertices per row, from the back line to the belly line"""
    pts=[]
    for r in rows:
        kj,ka=zip(*r.get('ang',[(0,0),(nh,180)])); th=np.radians(np.interp(np.arange(nh+1),kj,ka)); t=np.radians(r.get('tilt',0)); U=np.array([0,np.sin(t),np.cos(t)]); d=np.sin(th)[:,None]*[1,0,0]+np.cos(th)[:,None]*U; cn=np.radians(r.get('cone',0)); D=d*np.cos(cn)+np.array([0,np.cos(t),-np.sin(t)])*np.sin(cn)
        a=np.where(np.cos(th)>0,r['up'],r['down']); R=1/np.sqrt((np.sin(th)/r['side'])**2+(np.cos(th)/a)**2); 
        if 'lip' in r:      # muzzle: even spacing from the bridge to the lip line and from there to the middle of the jaw
            th=np.linspace(0,np.pi,91); d=np.sin(th)[:,None]*[1,0,0]+np.cos(th)[:,None]*U; D=d*np.cos(cn)+np.array([0,np.cos(t),-np.sin(t)])*np.sin(cn); a=np.where(np.cos(th)>0,r['up'],r['down']); q=ray_ring(pr,P([0,r['f'],r['z']]),P(D),1/np.sqrt((np.sin(th)/r['side'])**2+(np.cos(th)/a)**2)); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; i=25+np.argmin(np.linalg.norm(q[25:75,None]-P(r['lip'])[None],axis=2).min(1)); L=r['lipcol']; at=np.r_[np.linspace(0,s[i],L+1),np.linspace(s[i],s[-1],nh-L+1)[1:]]; q=np.array([np.interp(at,s,q[:,k]) for k in range(3)]).T
        else: q=ray_ring(pr,P([0,r['f'],r['z']]),P(D),R*1.0)
        q[[0,-1],0]=0; pts.append(q)
    ids=c.tube(name,pts,'torso')
    for k in list(c.part):
        if k[0]==name: c.part[k]=part_of(k[1],k[2])
    return ids
def leg(c,pr,loop,nr,centre,zs,part,rmax=.36,sole_rel=.15,name=None):
    """centre: rows x f z; loop from Cage.cut (rear edge first, starting at the outer corner)"""
    n=len(loop); ph=-np.radians((nr/2+np.arange(n))*360/n); d=np.c_[np.cos(ph),np.sin(ph),np.zeros(n)]; cc=np.asarray(centre,float); cc=cc[np.argsort(cc[:,2])]; pts=[]
    for z in zs: x=np.interp(z,cc[:,2],cc[:,0]); f=np.interp(z,cc[:,2],cc[:,1]); pts.append(ray_ring(pr,P([x,f,z]),P(d),np.full(n,rmax)))
    rel=[1.]*len(zs); rel[-1]=rel[-2]=sole_rel; return c.tube(name or part,pts,part,first=loop,closed=True,rel=rel)
def eye(c,pr,loop,nr,C,look,R,part='lid',open_=(56,27,-21),tilt=0,socket=(2.3,2.1),rings=None):
    """lids as rings on spheres around the eyeball centre C. look: gaze direction. open_: half width, upper, lower angle in degrees"""
    n=len(loop); nj=n//2-nr; psi=np.radians(180+360/n*(np.arange(n)-nj/2)); f=nrm(np.asarray(look,float)); fw=nrm(np.array([0,1.,0])-f*f[1]); up=np.cross(fw,f) if np.cross(fw,f)[2]>0 else -np.cross(fw,f); t=np.radians(tilt); fw,up=fw*np.cos(t)+up*np.sin(t),up*np.cos(t)-fw*np.sin(t)
    def ring(k,rad,kv=None):
        kv=kv or k; az=np.radians(open_[0])*k*np.cos(psi)*np.abs(np.cos(psi))**-.0; el=np.sin(psi); el=np.radians(np.where(el>0,open_[1],-open_[2]))*kv*el
        return C+rad*R*(np.cos(az)[:,None]*np.cos(el)[:,None]*f+np.sin(az)[:,None]*np.cos(el)[:,None]*fw+np.sin(el)[:,None]*up)
    # the outer loop sits on the face around the eye
    c.fix(loop,C+R*.4*f+R*(socket[0]*np.cos(psi)[:,None]*fw+socket[1]*np.sin(psi)[:,None]*up),pr,-f)
    pts=[P(ring(*a)) for a in (rings or ((1.38,1.30,1.75),(1.10,1.19,1.22),(1.0,1.12),(1.0,1.03),(1.25,.98,1.9)))]
    ids=c.tube(part,pts,part,first=loop,closed=True,pin=[.0,.85,1,1,1],rel=[.4,.1,0,0,0]); c.cap(part+'cap',ids[-1][:-1],nr,nj,part,pin=1,rel=0,push=P(-f*R*.35)); return ids
def lathe(c,name,centre,frame,prof,n,part):
    """closed round piece with poles as quads: prof rows (along, r1, r2). frame rows: axis, a, b"""
    ax,a,b=(np.asarray(v,float) for v in frame); pts=[]; t=2*np.pi*np.arange(n)/n
    for z,r1,r2 in prof: pts.append(P(np.asarray(centre)+ax*z+np.outer(np.cos(t)*r1,a)+np.outer(np.sin(t)*r2,b)))
    ids=c.tube(name,pts,part,closed=True,pin=1,rel=0); return ids
def ball(c,name,C,look,R,part='eye',n=8):
    """eyeball: a tube along the gaze with 2 x 2-cell caps"""
    f=nrm(np.asarray(look,float)); a=nrm(np.cross(f,[0,0,1.])); b=np.cross(a,f); el=np.radians([-62,-36,-12,12,36,62]); ids=lathe(c,name,C,(f,a,b),[(R*np.sin(e),R*np.cos(e),R*np.cos(e)) for e in el],n,part)
    c.cap(name+'0',ids[0][:-1],2,2,part,pin=1,rel=0,push=P(-f*R*.12)); c.cap(name+'1',ids[-1][:-1],2,2,part,pin=1,rel=0,push=P(f*R*.12)); return ids
def sweep(c,name,rows,n,part,lat=(1,0,0),up=(0,0,1),caps=(True,True),nr=None,start=0.,shape=None):
    """solid tube along rows x f z ra rb, resampled to nr rings, both ends closed with a grid cap (n = 4k -> k x k cells)"""
    q=spline(rows,nr or len(rows)); cc=q[:,:3]; T=nrm(np.gradient(cc,axis=0)); a=np.empty_like(T); x=np.asarray(lat,float)
    for i in range(len(T)): x=nrm(x-T[i]*(T[i]@x)); a[i]=x     # carried along the curve, so the section never flips
    b=np.cross(T,a); b*=-1 if b[0]@np.asarray(up,float)<0 else 1; t=2*np.pi*(np.arange(n)+start)/n; pts=[]
    for i in range(len(q)):
        o=np.outer(np.cos(t)*q[i,3],a[i])+np.outer(np.sin(t)*q[i,4],b[i]); 
        if shape is not None: o=shape(i/(len(q)-1),t,o,a[i],b[i],T[i])
        pts.append(P(cc[i]+o))
    ids=c.tube(name,pts,part,closed=True,pin=1,rel=0); k=n//4
    if caps[0]: c.cap(name+'0',ids[0][:-1],k,k,part,pin=1,rel=0)
    if caps[1]: c.cap(name+'1',ids[-1][:-1],k,k,part,pin=1,rel=0,push=P(T[-1]*q[-1,3]*.5))
    return ids
def ear(c,pr,loop,nu,rows,root,rim,depth,thick,part='ear',ease=1.,base=.045):
    """double-sided sheet. loop: back side top->bottom (nu cells), 1 cell, front side bottom->top, 1 cell. root, rim: curves of (x,f,z) from top to bottom. depth(u,v): forward bulge vector"""
    u=np.arange(nu+1)/nu; A=spline(root,200)[(u*199).astype(int)]; bk,fr=A-[0,base/2,0],A+[0,base/2,0]; g=c.fix(loop,np.r_[bk,fr[::-1]],pr,(-1,0,0)); A=.5*(g[:nu+1]+g[nu+1:][::-1]); B=spline(rim,200); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B,axis=0),axis=1))]; B=np.array([np.interp(u*s[-1],s,B[:,k]) for k in range(3)]).T; M=[]
    for r in range(1,rows+1): v=(r/rows)**ease; M.append(A*(1-v)+B*v+np.array([depth(x,v) for x in u]))
    M=np.array(M); full=np.concatenate([A[None],M]); du=np.gradient(full,axis=1); dv=np.gradient(full,axis=0); n=nrm(np.cross(du,dv)); n*=np.where((n[...,1:2]*1+n[...,0:1]*.8)<0,-1,1) # front side normal: forward / outward
    pts=[]
    for r in range(1,rows+1):
        t=thick(np.arange(nu+1)/nu,r/rows); back=full[r]-n[r]*t[:,None]*.5; front=full[r]+n[r]*t[:,None]*.5; pts.append(P(np.r_[back,front[::-1]]))
    ids=c.tube(part,pts,part,first=loop,closed=True,pin=[.35,.9]+[1]*(rows-2),rel=[.6,.25]+[0]*(rows-2)); c.cap(part+'rim',ids[-1][:-1],1,nu,part,pin=1,rel=0); return ids
def mouth(c,U,L,corner,steps,part='mouth'):
    """U, L: upper and lower lip vertex ids from the midline to the corner; steps: list of f(point, upper, t) -> new point (x,f,z), t = 0 midline .. 1 corner"""
    loop=U+[corner]+L[::-1]; n=len(U); up=[1]*n+[0]+[-1]*n; t=[i/n for i in range(n)]+[1]+[i/n for i in range(n)][::-1]; base=np.array([P(c.v[i]) for i in loop]); pts=[P(np.array([f(p,s,x) for p,s,x in zip(base,up,t)])) for f in steps]
    for q in pts: q[[0,-1],0]=0
    return c.tube('mouth',pts,part,first=loop,pin=1,rel=0)
def tail(c,cap,cell,rows,nr,part='tail',root=None,pr=None,start=0.):
    """half tube from a midline hole in a cap: rows x f z r; rings stand square to the tail.
    root = (top point, bottom point, half width) of the ring where tail and rump meet; start: part of the length before the first ring"""
    t=c.cut_mid(cap,*cell); Q=spline(rows,400); D=nrm(np.gradient(Q[:,:3],axis=0)); at=np.linspace(start,1,nr+1)[1 if start==0 else 0:]*399; q=np.array([np.interp(at,np.arange(400),Q[:,k]) for k in range(4)]).T; T=nrm(np.array([np.interp(at,np.arange(400),D[:,k]) for k in range(3)]).T); n=len(t); a=np.radians(np.linspace(0,180,n)); pts=[]
    if root: up,lo,w=(np.asarray(k,float) for k in root); c.fix(t,(up+lo)/2+np.outer(np.cos(a),(up-lo)/2)+np.outer(np.sin(a)*w,[1.,0,0]),pr); c.v[t[0]][0]=c.v[t[-1]][0]=0
    for p,d in zip(q,T): N=np.array([0,d[2],-d[1]]); r=np.outer(np.sin(a)*p[3],[1.,0,0])+np.outer(np.cos(a)*p[3],N)+p[:3]; r[[0,-1],0]=0; pts.append(P(r))
    k=len(pts); I=c.tube('tail',pts,part,first=t,pin=[0.,.6]+[1.]*(k-2),rel=[.4,.2]+[0.]*(k-2)); c.cap('tailend',I[-1],2,1,part,mid=True,push=P(T[-1]*q[-1,3]*.8),pin=1,rel=0); return I
def sweep2(c,name,rows,nr,part,up=(0,0,1),n=4):
    """flat tongue on the midline: half tube of n cells from the top line to the bottom line, closed with midline caps"""
    q=spline(np.asarray(rows,float),nr+1); T=nrm(np.gradient(q[:,:3],axis=0)); a=np.radians(np.linspace(0,180,n+1)); pts=[]
    for k in range(nr+1):
        N=np.array([0,-T[k][2],T[k][1]]); N=N if N@np.asarray(up)>0 else -N; r=q[k,:3]+np.outer(np.sin(a)*q[k,3],[1.,0,0])+np.outer(np.cos(a)*q[k,4],N); r[[0,-1],0]=0; pts.append(P(r))
    I=c.tube(name,pts,part,pin=1,rel=0); c.cap(name+'0',I[0],2,1,part,mid=True,pin=1,rel=0); c.cap(name+'1',I[-1],2,1,part,mid=True,pin=1,rel=0,push=P(T[-1]*q[-1,3]*.5)); return I

def recentre(pr,q,F,r):
    """middle of the limb in the plane of a ring"""
    q=np.array(q,float); X=np.array([1.,0,0])
    d,n=K.project(P(q[None]),pr,w=np.zeros(1,np.float32),it=1,normals=True); e=K.sdf(P(q[None]),pr)[0]
    if e>-.008: g=P(n[0]); q=q-g*(e+.02)
    for _ in range(2):
        for a in (F,X): h=P(ray_ring(pr,P(q),P(np.array([a,-a])),np.full(2,r))); q=.5*(h[0]+h[1])
    return q
def limb(c,pr,loop,nr,cen,tilt,part,rmax,name=None,paw=None):
    """leg rings at right angles to the leg: cen rows x f z, tilt in degrees (0 = level ring, negative = the front edge hangs down).
    paw: (first paw ring, target points in front of the ankle for the columns next to the middle), so that toes and gaps get their own columns"""
    n=len(loop); ph0=-np.radians((nr/2+np.arange(n))*360/n); pts=[]; rel=[1.,.6,.3]+[.12]*(len(cen)-3); X=np.array([1.,0,0]); front=.75*n-nr/2
    for i,(q,t,r) in enumerate(zip(cen,np.radians(tilt),np.broadcast_to(rmax,(len(cen),)))):
        F=np.array([0,np.cos(t),np.sin(t)]); ph=ph0; q=np.array(q,float)
        if paw and i>=paw[0]:
            k=(np.arange(n)-front+n/2)%n-n/2; g=np.abs(k); a=np.array([np.arctan2(x,f) for x,f in paw[1]]); ph=np.pi/2-np.sign(k)*np.interp(g,np.r_[np.arange(len(a))+.5,n/2],np.r_[a,np.pi]); rel[i]=0. if i>paw[0] else .1
        elif i>0: q=recentre(pr,q,F,r)
        d=np.outer(np.cos(ph),X)+np.outer(np.sin(ph),F); x=P(ray_ring(pr,P(q),P(d),np.full(n,r))); x[:,2]=np.maximum(x[:,2],0); pts.append(P(x))
    return c.tube(name or part,pts,part,first=loop,closed=True,rel=rel)
