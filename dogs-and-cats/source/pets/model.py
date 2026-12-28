"""From a breed's numbers to finished meshes: cage, fine skin, volume of the coat, hair cards, joints and skin weights.
Layout, texture corners and weights are worked out once per species and shared."""
import numpy as np,os,hashlib
from . import kern as K,fields as F,body as Bd
from .fields import S01,spread,part_mask,grid
from .shape import P,nrm,spline
# ---------------------------------------------------------------- what all breeds of a species share
_s={}
class Shared:
    def __init__(s,kind):
        s.kind=kind; s.t=t=F.Template(kind); M=s.M=t.M; s.nv=len(t.v); s.T=K.Topo(M['q'],s.nv); s.T.up(t.v); s.q1=np.array(M['q'],np.int32); s.q0=np.array(s.T.nq,np.int32); d=t.d; v=t.v; s.part=np.array(M['part']); p=np.c_[v[:,0],-v[:,1],v[:,2]]; n=np.c_[t.n[:,0],-t.n[:,1],t.n[:,2]]; s.p=p; s.n=n
        q=(p-d.O)/d.SU; s.x=np.abs(q[:,0]); s.a=q@d.ax; s.h=q@d.up/d.hd; w=d.N1-d.N0; s.nk=(p-d.N0)@w/(w@w); s.head,s.leg,s.tail=t.soft[:3]; s.ear=part_mask(M,('ear',)); s.head=np.clip(s.head-s.ear,0,1); s.body=np.clip(1-s.head-s.leg-s.tail-s.ear,0,1); s.fixed=part_mask(M,('eye','lid','claw','toe','teeth','tongue','mouth','soleF','soleH')); s.fix=np.clip(spread(M,s.fixed,2,.5)*2.2,0,1); nz=np.array(d.nz); s.nose=np.exp(-((s.x/.13)**2+((s.a-nz[1]-.03)/.14)**2+((s.h-nz[2]+.02)/.15)**2)); s.corners()
        s.eyep=d.eyep
    def corners(s):
        """one mesh vertex per place and texture corner; the first ones belong to the cage, so both levels of detail use one buffer"""
        kind=s.kind; uv=F.uvmap(kind)['uv'].reshape(-1,4,2).astype(np.float32); u0=uv; c=uv.mean(1); o=np.empty((len(uv),4,4,2),np.float32)
        for a in range(4): e0=.5*(uv[:,a]+uv[:,(a+1)%4]); e1=.5*(uv[:,a]+uv[:,(a+3)%4]); o[:,a,a]=uv[:,a]; o[:,a,(a+1)%4]=e0; o[:,a,(a+2)%4]=c; o[:,a,(a+3)%4]=e1
        uv0=o.reshape(-1,4,2); eye=np.repeat(s.part=='eye',4); s.eyeface1=s.part=='eye'; keep1=np.array([k[0]!='lidcap' for k in s.M['keys']]); E=s.t.d.eye
        # eyes: flat picture seen along the gaze, left eye in the left half
        def euv(q,p):
            P0=p[q].reshape(-1,3).copy(); sg=np.sign(P0[:,0]); P0[:,0]*=sg; d=nrm(P0-E['C']); L=E['look']; sd=nrm(np.cross([0,0,1.],L)); up=np.cross(L,sd); t=np.degrees(np.arccos(np.clip(d@L,-1,1))); a,b=d@sd,d@up; l=np.maximum(np.hypot(a,b),1e-6); r=np.minimum(t/92.,1)*.49; return np.stack([(.5+a/l*r)*.5+.5*(sg<0),.5+b/l*r],1).reshape(-1,4,2)
        v0=s.T.up(s.t.v); p0=np.c_[v0[:,0],-v0[:,1],v0[:,2]]; uv0[eye]=euv(s.q0[eye],p0); uv1=uv.copy(); uv1[s.eyeface1]=euv(s.q1[s.eyeface1],s.p)
        key=lambda q,u,e: np.c_[q.reshape(-1),np.round(u.reshape(-1,2)*32768).astype(np.int64),np.repeat(e,4)].astype(np.int64); A=key(s.q1,uv1,s.eyeface1); B=key(s.q0,uv0,eye); full=np.r_[A,B]; _,first,inv=np.unique(full,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); order=np.argsort(first); rank=np.empty(len(order),np.int64); rank[order]=np.arange(len(order)); ids=rank[inv]; src=full[first[order]]; s.vi=src[:,0]; s.uv=np.concatenate([uv1.reshape(-1,2),uv0.reshape(-1,2)])[first[order]]; s.f1=ids[:len(A)].reshape(-1,4); s.f0=ids[len(A):].reshape(-1,4); s.eye0=eye; hid=np.repeat(~keep1,4); s.show0=~hid; s.show1=keep1; s.part0=np.repeat(s.part,4)
    def close_lips(s,f):
        """upper and lower lip share their line on the fine mesh too (rounding pulls the two apart otherwise)"""
        if not hasattr(s,'lp'):
            e={tuple(sorted(x)):s.nv+i for i,x in enumerate(s.T.ep.reshape(-1,2).tolist())}; k=lambda a,b: e[tuple(sorted((int(a),int(b))))]; s.lp=np.r_[s.M['lips'],np.array([[k(a,b),k(c,d)] for a,b,c,d in s.M['lipe']])]
        a,b=s.lp.T; m=.5*(f[a]+f[b]); f[a]=m; f[b]=m
def shared(kind):
    if kind not in _s: _s[kind]=Shared(kind)
    return _s[kind]
# ---------------------------------------------------------------- the coat as volume
def zones(s):
    """share of every cage vertex in each region of the coat"""
    p,n,x,a,h=s.p,s.n,s.x,s.a,s.h; z=p[:,2]; f=p[:,1]; d=s.t.d; und=S01(-n[:,2],-.1,.75); fr=S01(n[:,1],.1,.8); bk=S01(-n[:,1],.0,.7); e=s.eyep; ey=np.exp(-((x-e[0])**2+(a-e[1])**2+(h-e[2])**2)/.030); clear=(1-s.fix)*(1-np.clip(s.nose*1.6,0,1)); L=d.L; J=len(p); front=f>0; t=s.tail
    Z=dict(body=s.body*(1-.5*und),mane=s.body*S01(s.nk,.12,.45)*S01(n[:,2],-.35,.25)+s.head*S01(-(a-.30),-.15,.25)*S01(h,-.15,.10)*.9,ruff=(s.body*S01(s.nk,-.35,.15)*np.where(z>L,1,.2)+s.head*S01(-(a-.30),-.15,.25)*.9),chest=s.body*fr*S01(f,.25,.42)*S01(.98-z,0,.2),belly=s.body*und*S01(.62-np.abs(f+.05),0,.2),
        breech=np.clip(s.leg*(~front)*bk*S01(z,.24,.36)+s.body*bk*(f<-.30)*S01(.95-z,0,.1),0,1),pom=t*S01(s.t.tail_u,.50,.60),tail=t*S01(s.t.tail_u,-.05,.15)*(1-.65*S01(s.t.tail_u,.82,1.)),legs=s.leg*S01(z,.07,.16),feet=s.leg*S01(.20-z,0,.10),
        cheek=s.head*np.exp(-((a-.50)/.30)**2-((h+.10)/.30)**2)*S01(x,.12,.32),crown=s.head*S01(h,.16,.34)*S01(1.0-a,0,.2),face=s.head*S01(a,.55,.95),fringe=s.head*S01(h-e[2],.08,.20)*S01(a,.52,.72)*S01(1.08-a,0,.12)*S01(x,-.02,.05),beard=s.head*S01(-h,.06,.24)*S01(a,.80,1.02),must=s.head*S01(a,.98,1.15)*S01(x,.03,.12)*S01(.10-h,0,.2),brow=s.head*np.exp(-((x-e[0]*.80)/.12)**2-((a-e[1]-.03)/.12)**2-((h-e[2]-.17)/.07)**2),ears=s.ear*(S01(np.array(s.t.ear_v),.80,.94) if s.kind=='cat' else 1.))
    k={'must':.55,'beard':.8}
    for q in Z: Z[q]=(Z[q]*(clear if q not in('must','beard','brow') else (1-s.fix)*(1-np.clip(s.nose*2.2,0,1)))*(1-(ey*(1 if q!='brow' else .25)))).astype(np.float32)
    return Z
def volume(s,v,n,coat):
    """thickness of the coat added to the bare animal. coat: region -> (thickness, hair length, density)"""
    Z=zones(s); t=np.zeros(s.nv,np.float32)
    for k,c in coat.items(): t=t+Z[k]*c[0]
    A=K.Adj(s.M['q'],s.nv); w=.6*(1-s.fixed); t=A.smooth(t,w,2); nn=nrm(A.smooth(n,.7,4)); g=np.clip(t*5,0,.55)[:,None]*(1-s.tail[:,None])*(1-s.head[:,None]*.5); D=nrm(nn*(1-g)+np.array([0,0,-1.])*g)*t[:,None]; D=A.smooth(D,w,2); D[s.fixed>0]=0
    v=v+D; m=v[:,0]; mid=np.abs(s.t.v[:,0])<1e-6; v[mid,0]=0; sg=np.sign(s.t.v[:,0]); v[:,0]=np.where(mid,0,sg*np.maximum(sg*v[:,0],.0008)); low=s.leg>.5; v[low,2]=np.maximum(v[low,2],np.minimum(.004,s.t.v[low,2])); return v.astype(np.float32)
class Animal: pass
def follow(s,f0,f,most=.008):
    """a new point of the fine mesh may not jump: it moves like the corners around it, give or take a little. Otherwise single points land on the wrong side of a crease and stand out as spikes"""
    e=f-f0; x=np.concatenate([e[:s.nv],e[s.T.ep.reshape(-1,2)].mean(1),e[s.q1].mean(1)]); j=e-x; l=np.linalg.norm(j,axis=1,keepdims=True); return (f0+x+j*np.minimum(1,most/np.maximum(l,1e-9))).astype(np.float32)
# ways to draw the skin beside the eye tight: rounds, reach in eye radii, share by which the outer rows of the eyelid may move along, on the movement from the standard animal or on the places
TIGHT=((0,0.,(),1),(24,2.6,(),1),(100,3.2,(),1),(24,2.6,(1.,.6,.25),1),(60,2.6,(1.,.6,.25),1),(100,3.2,(1.,.6,.25),1),(24,2.6,(1.,.5),1),(60,2.6,(1.,.5),1),(60,2.6,(1.,1.,1.,.5),1),(100,3.2,(1.,1.,1.,.5),1),(8,2.2,(1.,.6,.25),0),(24,2.2,(1.,.6,.25),0),(24,2.2,(),0))
def beside_eyes(s,f,pick=None):
    """a large eye pushes its lid into the bridge of the nose and two layers of skin cross there. Drawing the skin tight cures that, but too much of it folds the skin over the lid:
    several ways are tried and the one with the fewest creases is kept"""
    if not hasattr(s,'eye'):
        q=s.q0; n=len(f); pt=np.repeat(np.array(s.M['part']),len(q)//len(s.M['part'])); at=lambda *k: np.isin(np.arange(n),q[np.isin(pt,k)]); no=at('eye','mouth','ear'); s.eye=np.flatnonzero(at('eye')); s.skin=at('head')&~at('lid')&~no; s.ad0=K.Adj(q,n); s.nose0=np.clip(s.T.up(s.nose.astype(np.float32),False)*2,0,1)
        lid=pt=='lid'; on=at('lid'); row=on&at('head'); done=row.copy(); s.rim=[row&~no]
        for _ in range(3): row=np.zeros(n,bool); row[q[lid&done[q].any(1)].ravel()]=True; row&=on&~done; done|=row; s.rim.append(row&~no)
        k=((s.skin|on)&~no)[q].all(1); e=np.sort(np.stack([q,np.roll(q,-1,1)],2).reshape(-1,2),1); i=np.repeat(np.arange(len(q)),4); o=np.lexsort((e[:,1],e[:,0])); e=e[o]; i=i[o]; two=(e[1:]==e[:-1]).all(1); e,a,b=e[:-1][two],i[:-1][two],i[1:][two]; m=k[a]&k[b]; s.eyedge=(e[m],a[m],b[m])
    L=[drawn_tight(s,f,*k) for k in(TIGHT if pick is None else TIGHT[pick:pick+1])]; c=[creases(s,g) for g in L]; o=np.argsort(c)[:3]
    U=[(L[i],i,0.) for i in o]+[(unfolded(s,L[i],a),i,a) for i in o for a in(1.15,1.7)]; u=[creases(s,g[0],2.9,1.) for g in U]; k=int(np.argmin(u)); s.tight=(int(U[k][1]),U[k][2],[round(x,1) for x in c],[round(x,1) for x in u]); return U[k][0]
def ball(s,f,g): E=f[s.eye[f[s.eye,0]*g>0]]; return .5*(E.min(0)+E.max(0)),.5*float(np.ptp(E,0).max())
def creases(s,f,far=2.4,under=None):
    """how much the skin between the eyes and the nose is folded: length of the edges in eye radii, counted by how far the bend is over 45 degrees"""
    e,a,b=s.eyedge; q=s.q0; m=f[e].mean(1); tot=0.
    for g in(1,-1):
        c,r=ball(s,f,g); side=m[:,0]*g; near=side<c[0]*g+.1*r; near=near if under is None else near|((side<c[0]*g+under*r)&(m[:,2]<c[2]-.9*r)); k=np.flatnonzero((np.linalg.norm(m-c,axis=1)<far*r)&near&(side>-.02*r)); N=[nrm(np.cross(f[q[x[k],2]]-f[q[x[k],0]],f[q[x[k],3]]-f[q[x[k],1]])) for x in(a,b)]
        ang=np.degrees(np.arccos(np.clip((N[0]*N[1]).sum(1),-1,1))); tot+=float((np.linalg.norm(f[e[k,0]]-f[e[k,1]],axis=1)/r*np.maximum(ang-45,0)/45).sum())
    return tot
def drawn_tight(s,f,rounds,out,rim,moved):
    W=s.skin.astype(np.float32); w=np.zeros(len(f),np.float32)
    if not rounds: return f
    for k,m in zip(rim,s.rim): W=np.maximum(W,k*m)
    B=[ball(s,f,g) for g in(1,-1)]
    for g,(c,r) in zip((1,-1),B): w=np.maximum(w,W*(1-S01(np.linalg.norm(f-c,axis=1),(out-.65)*r,out*r))*S01(c[0]*g+.10*r-f[:,0]*g,0,.45*r))
    w=(w*(1-s.nose0))[:,None]; f0=s.T.up(s.t.v.astype(np.float32)) if moved else np.float32(0); u=(f-f0).astype(np.float32)
    for _ in range(rounds): u=u+w*(s.ad0.smooth(u,1.,1)-u)
    o=(u+f0).astype(np.float32)
    # the lid stays outside the eyeball
    for g,(c,r) in zip((1,-1),B): v=o-c; l=np.linalg.norm(v,axis=1); m=(sum(s.rim)>0)&(f[:,0]*g>0)&(l<1.05*r)&(np.linalg.norm(f-c,axis=1)>=1.05*r); o[m]=c+v[m]/l[m][:,None]*1.05*r
    return o
def tucked(s,f,pr):
    """the lining of the mouth lies well inside the head and never level with the skin, where on a short face it would look out of the cheek at the corner of the mouth"""
    f=f.copy(); q=s.q0
    if not hasattr(s,'lining'): pt=np.repeat(np.array(s.M['part']),len(q)//len(s.M['part'])); at=lambda k: np.isin(np.arange(len(f)),q[pt==k]); s.lining=np.flatnonzero(at('mouth')&~at('head'))
    lip=np.unique(s.lp)
    for g in(1,-1):
        c,r=ball(s,f,g); L=lip[f[lip,0]*g>0]; i=L[np.argmin(np.linalg.norm(f[L]-c,axis=1))]; m=s.lining[f[s.lining,0]*g>0]; d=np.linalg.norm(f[m]-f[i],axis=1); m=m[d<2.4*r]; deep=.45*r*(1-S01(d[d<2.4*r],1.4*r,2.4*r)); p=f[m].astype(np.float32); e=.02*r
        for _ in range(4): h=K.sdf(p,pr); k=nrm(np.stack([K.sdf((p+np.eye(3)[a]*e).astype(np.float32),pr)-h for a in range(3)],1)); p=(p-k*np.clip(h+deep,0,.25*r)[:,None]).astype(np.float32)
        f[m]=p
    return f.astype(np.float32)
def unfolded(s,f,off):
    """wherever else the skin of the face is folded over itself, at the corner of the mouth above all, it is drawn tight as well; off: distance from the eye in eye radii where this starts"""
    q=s.q0; hq=np.flatnonzero(s.skin[q].all(1)); free=(s.skin*(1-s.nose0)*(1-np.clip(s.T.up(s.M['lipf'].astype(np.float32),False)*1.5,0,1))).astype(np.float32)
    for g in(1,-1): c,r=ball(s,f,g); free=free*S01(np.linalg.norm(f-c,axis=1),off*r,(off+.5)*r).astype(np.float32)
    for _ in range(4):
        f=f.astype(np.float32); n=K.vnormals(s.ad0.smooth(f,1.,3),q); a=f[q[hq]]; m=np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]); bad=hq[(nrm(m)*nrm(n[q[hq]].sum(1))).sum(1)<.42]
        if not len(bad): break
        w=np.zeros(len(f),np.float32); w[q[bad].ravel()]=1.; w=(np.clip(s.ad0.smooth(w,1.,3)*4.,0,1)*free)[:,None]
        for _ in range(8): f=f+w*(s.ad0.smooth(f.astype(np.float32),1.,1)-f)
    return f.astype(np.float32)
def build(kind,num,coat=None):
    """num: numbers of the breed (see body.py); coat: regions of volume"""
    s=shared(kind); d=Bd.Pet(dict(Bd.DOG if kind=='dog' else Bd.CAT,**num)); M,v=Bd.fitted(d); assert len(v)==s.nv and np.array_equal(M['q'],s.q1),'this breed got another mesh layout'
    w=(1-M['pin']).astype(np.float32); f=s.T.up(v); wf=s.T.up(w,False); f=follow(s,f,K.project(f,d.pr,w=wf,it=3)); f=unfolded(s,beside_eyes(s,f),1.7); s.close_lips(f); f=tucked(s,f,d.pr); v1=f[:s.nv].copy(); n1=K.vnormals(v1,s.q1); add=np.zeros_like(v1)
    if coat: add=volume(s,v1,n1,coat)-v1
    c0=np.array(d.tailcurve()); c1=np.array(d.tailcurve(True))
    if np.abs(c1[:,0]-c0[:,0]).max()>1e-6: u=np.clip(.06+.94*s.t.tail_u,0,1)*(len(c0)-1); on=np.array(part_mask(M,('tail',)))>0; dl=np.stack([np.interp(u,np.arange(len(c0)),c1[:,k]-c0[:,k]) for k in range(3)],1); add[on]+=P(dl)[on]
    f=f+s.T.up(add,True) if coat else f+s.T.up(add,False); A=Animal(); A.kind=kind; A.d=d; A.M=M; A.s=s; A.v=f.astype(np.float32); A.v1=A.v[:s.nv]; A.bare=v1; A.n=K.vnormals(A.v,s.q0); A.n1=K.vnormals(A.v1,s.q1); A.D=F.flow(d,M,A.v1,A.n1); A.thick=np.linalg.norm(add,axis=1); return A
# ---------------------------------------------------------------- hair cards
LOCKS=4600      # the most locks one animal gets
def cards(A,coat,W4,seed=1,scale=1.,ncol=4):
    """locks that lie on the coat and break up its outline. Returns dict(v,n,uv,ix,w,root) with six vertices per card"""
    s=A.s; Z=zones(s); rng=np.random.default_rng(seed); up=lambda a: s.T.up(np.asarray(a,np.float32),False); q=s.q0; v,n=A.v,A.n; D=up(A.D); a=v[q]; ar=.5*np.linalg.norm(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]),axis=1); out=[]; sm=nrm(up(K.Adj(s.M['q'],s.nv).smooth(A.n1,.7,6)))
    many=lambda k,c: int(c[2]*scale*(1.2+1.2*S01(c[1],.12,.30))*(1.45 if k!='body' else 1.0 if c[1]>.10 else .7)); few=min(1.,LOCKS/max(sum(many(k,c) for k,c in coat.items() if len(c)>2 and c[1]>0),1))      # the longest coats would need too many triangles: fewer, wider locks
    for k,c in coat.items():
        if len(c)<3 or c[1]<=0: continue
        L,num=c[1],int(many(k,c)*few); lift=c[3] if len(c)>3 else .38; droop=c[4] if len(c)>4 else .45; col=c[5] if len(c)>5 else 0; z=up(Z[k]); pdf=ar*np.clip(z[q].mean(1),0,1)**1.3; pdf=pdf*(s.show0&~s.eye0)*(up(s.M['lipf'])[q].max(1)<.10)       # none on the dark lips
        if k=='tail': tu=up(s.t.tail_u*s.tail)[q].mean(1); pdf=pdf*(1+7*S01(tu,.80,.95))       # enough locks to hide the very tip
        if k=='ears' and A.d.p['EAR'] in('drop','pend','long','button'): a_=.5*np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]); pdf=pdf*(a_[:,0]*np.sign(a.mean(1)[:,0])>0)       # on a hanging ear the locks grow on the outside only
        if pdf.sum()<=0 or num<1: continue
        f=rng.choice(len(q),num,p=pdf/pdf.sum()); u,w=rng.random(num),rng.random(num); b=np.stack([(1-u)*(1-w),u*(1-w),u*w,(1-u)*w],1)[...,None]; pk=lambda x: (x[q[f]]*b).sum(1); p0=pk(v); N=nrm(pk(n)*.35+pk(sm)*.65); d=nrm(pk(D)+rng.normal(0,.13,(num,3)))
        if k in('tail','pom'): g_=(N*d).sum(1); N=nrm(N-d*(g_*S01(g_,.30,.70))[:,None]+rng.normal(0,.10,(num,3)))       # at the very tip the skin faces along the tail: there the locks go on straight
        if k=='fringe': d=nrm(P(A.d.ax)*.9+np.stack([np.sign(p0[:,0])*np.abs(p0[:,0])*4.,0*u,0*u],1)-[0,0,.25]+rng.normal(0,.12,(num,3)))
        d=nrm(d-N*(d*N).sum(1,keepdims=True)); ll=L*rng.uniform(.70,1.15,num)[:,None]*(.45+.55*np.clip(pk(z[:,None]),0,1)); d1=nrm(d+N*lift*.72*rng.uniform(.4,1.4,(num,1))); g=np.array([0,0,-1.]); d2=nrm(d1*.75+d*.45+g*droop); side=nrm(np.cross(d1,N)); tw=rng.normal(0,.42,(num,1)); side=nrm(side*np.cos(tw)+np.cross(d1,side)*np.sin(tw)); wd=np.minimum(ll*(c[6] if len(c)>6 else .30)*.70,.020+.055*ll)*few**-.5
        r0=p0-N*(.004+.10*ll*lift); r1=r0+d1*ll*.5; r2=r1+d2*ll*.5; j=q[f,np.argmax(b[...,0],1)]; cc=(rng.integers(0,2,num)+2*(col>0)); u0=(cc+.02)/ncol; u1=(cc+.98)/ncol; fl=rng.random(num)<.5; u0,u1=np.where(fl,u1,u0),np.where(fl,u0,u1); V=[]; U=[]; NN=[]
        jit=rng.normal(0,.035,(num,3))
        for t,r,ww in ((0,r0,.80),(.5,r1,1.),(1.,r2,.9)):
            for sg,uu in ((-1,u0),(1,u1)): V.append(r+side*sg*wd*ww*.5); U.append(np.stack([uu,np.full(num,.004+.992*t)],1)); NN.append(nrm(N+side*sg*.05+jit))
        out.append(dict(v=np.stack(V,1),uv=np.stack(U,1),n=np.stack(NN,1),j=j,root=f,b=b[...,0],reg=np.full(num,len(out))))
    if not out: return None
    cat=lambda k: np.concatenate([o[k] for o in out]); V=cat('v'); m=len(V); V[...,2]=np.maximum(V[...,2],.002); o=rng.permutation(m); j=cat('j')[o]; return dict(v=V[o].reshape(-1,3).astype(np.float32),n=cat('n')[o].reshape(-1,3).astype(np.float32),uv=cat('uv')[o].reshape(-1,2).astype(np.float32),ix=np.repeat(W4[0][j],6,0),w=np.repeat(W4[1][j],6,0),root=cat('root')[o],b=cat('b')[o],m=m)
def cords(A,W4,length=.26,num=760,seed=5,rad=.0125):
    """matted cords of the corded breeds: three-sided, hanging from the body and kept outside it"""
    s=A.s; Z=zones(s); rng=np.random.default_rng(seed); up=lambda a: s.T.up(np.asarray(a,np.float32),False); q=s.q0; v,n=A.v,A.n; a=v[q]; ar=.5*np.linalg.norm(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]),axis=1); C=a.mean(1)
    z=np.clip(up(Z['body']+Z['ruff']+Z['chest']+Z['breech']*.8+Z['tail']*1.1+Z['legs']*.55+Z['crown']*1.3+Z['cheek']*.9+Z['ears']*1.1+Z['beard']*.5),0,1)[q].mean(1); inn=(up(s.ear)[q].mean(1)>.5)&(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1])[:,0]*np.sign(C[:,0])<0); pdf=ar*z*(s.show0&~s.eye0)*(C[:,2]>.10)*~inn*(up(s.M['lipf'])[q].max(1)<.12)*(up(s.fixed)[q].max(1)<.2); f=rng.choice(len(q),num*5,p=pdf/pdf.sum()); keep=[]; P0=C[f]; gap=(ar[z>.3].sum()/num)**.5*.72
    grid={}
    for i,p in enumerate(P0):
        c=tuple((p/gap).astype(int))
        if any(np.linalg.norm(p-P0[j])<gap for dx in(-1,0,1) for dy in(-1,0,1) for dz in(-1,0,1) for j in grid.get((c[0]+dx,c[1]+dy,c[2]+dz),())): continue
        grid.setdefault(c,[]).append(i); keep.append(i)
        if len(keep)>=num: break
    f=f[keep]; m=len(f); p=C[f].astype(np.float32); N=nrm(n[q[f]].mean(1)); D=nrm(up(A.D)[q[f]].mean(1)); R=(rad*rng.uniform(.8,1.25,m))[:,None]; L=(length*rng.uniform(.75,1.15,m)*(.45+.55*z[f]))[:,None]; hd=(C[f][:,2]>A.d.O[2]); d=nrm(N*.55+D*.5); V=[]; NN=[]; K0=5; pts=[p-N*.006]; x=p+N*R*.6
    for i in range(1,K0):
        d=nrm(d*.45+np.array([0,0,-1.])*.75+rng.normal(0,.07,(m,3))); x=x+d*L/(K0-1)
        for _ in range(3):
            e=.004; s0=K.sdf(x.astype(np.float32),A.d.pr); g=nrm(np.stack([K.sdf((x+np.eye(3)[k]*e).astype(np.float32),A.d.pr)-s0 for k in range(3)],1)); x=x+g*np.maximum(.030+R[:,0]-s0,0)[:,None]
        x[:,2]=np.maximum(x[:,2],.012+.01*rng.random(m)); pts.append(x.copy())
    t=nrm(np.diff(np.stack(pts,0),axis=0)); t=np.concatenate([t,t[-1:]],0); a0=nrm(np.cross(N,t[1])); b0=nrm(np.cross(t[1],a0)); ph=rng.random(m)*2.1
    for i in range(K0):
        w=R*(.8,1.,1.05,.95,.55)[i]*rng.uniform(.85,1.15,(m,1))
        for k in range(3): th=(ph+k*2.0944)[:,None]; r=a0*np.cos(th)+b0*np.sin(th); V.append(pts[i]+r*w); NN.append(nrm(r*.75+N*.5))
    V.append(pts[-1]+t[-1]*R*1.2); NN.append(t[-1]); nv=len(V); F_=[(i*3+k,i*3+(k+1)%3,i*3+3+k) for i in range(K0-1) for k in range(3)]+[(i*3+(k+1)%3,i*3+3+(k+1)%3,i*3+3+k) for i in range(K0-1) for k in range(3)]+[((K0-1)*3+k,(K0-1)*3+(k+1)%3,nv-1) for k in range(3)]; V=np.stack(V,1); F_=np.array(F_)
    T0=V[:,F_]; vol=np.einsum('mfi,mfi->m',T0[:,:,0]-V.mean(1)[:,None],np.cross(T0[:,:,1]-T0[:,:,0],T0[:,:,2]-T0[:,:,0])); Fi=np.where((vol<0)[:,None,None],F_[None,:,::-1],F_[None]); o=rng.permutation(m); j=q[f,0][o]; V=V[o]; NN=np.stack(NN,1)[o]
    return dict(v=V.reshape(-1,3).astype(np.float32),n=NN.reshape(-1,3).astype(np.float32),uv=np.full((m*nv,2),(.98,.5),np.float32),ix=np.repeat(W4[0][j],nv,0),w=np.repeat(W4[1][j],nv,0),root=f[o],b=np.full((m,4),.25,np.float32),m=m,nv=nv,f=(np.arange(m)[:,None,None]*nv+Fi[o]).reshape(m,-1))
CARDT=np.array([0,1,3,0,3,2,2,3,5,2,5,4])
def card_index(m): return (np.arange(m)[:,None]*6+CARDT).ravel()
