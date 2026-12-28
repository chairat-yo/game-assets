"""Ears as bent sheets. An ear grows from its root along a direction and is folded on the way; the open side faces n.
Directions are (out, forward, up) in the head frame. L and W are in head lengths."""
import numpy as np
from .shape import nrm
# t: growth at the root, w: from the front/inner corner of the root to the back/outer one, at: place on the skull (skull units),
# folds: (where 0..1, how sharp, degrees towards the open side), cup: how far the edges curl forward, wp: width along the ear, tip skew
WP=dict(point=[1.0,.94,.85,.72,.55,.32,.0],round=[1.02,1.05,1.03,.97,.84,.58,.0],leaf=[.62,.80,.96,1.04,1.0,.72,.0],vee=[.80,1.0,1.0,.88,.66,.34,.0],flap=[.62,.80,.98,1.06,1.0,.76,.0],long=[.50,.62,.78,.92,1.0,.80,.0],cat=[1.0,.90,.785,.65,.49,.29,.0],bat=[1.0,1.05,1.07,1.05,.98,.78,.0])
E=dict(
 prick=dict(t=(.27,.12,1.),w=(.76,-.52,-.36),at=(.275,.40,.30),folds=[],cup=1.05,wp='point',skew=.10),
 wide=dict(t=(.62,.10,.86),w=(.66,-.56,-.46),at=(.30,.40,.28),folds=[],cup=.95,wp='round',skew=.06),
 bat=dict(t=(.26,.08,1.),w=(.80,-.48,-.30),at=(.24,.42,.33),folds=[],cup=.90,wp='bat',skew=.05),
 crop=dict(t=(.20,.14,1.),w=(.64,-.68,-.28),at=(.27,.42,.30),folds=[],cup=.85,wp='point',skew=.22),
 semi=dict(t=(.34,.04,1.),w=(.72,-.56,-.32),at=(.27,.38,.30),folds=[(.66,.10,128)],cup=.62,wp='point',skew=.06),
 button=dict(t=(.50,-.02,.90),w=(.52,-.74,-.24),at=(.29,.44,.29),folds=[(.30,.13,142)],cup=.20,wp='vee',skew=.02),
 rose=dict(t=(.62,-.62,.42),w=(.30,-.30,-.85),at=(.32,.34,.24),folds=[(.34,.22,-34),(.62,.2,62)],cup=.45,wp='vee',skew=.0),
 drop=dict(t=(.90,.16,.42),w=(.50,-.80,-.30),at=(.315,.40,.20),folds=[(.14,.21,118)],cup=.16,wp='flap',skew=-.02),
 pend=dict(t=(.92,.06,.10),w=(.44,-.76,-.44),at=(.365,.36,.04),folds=[(.12,.13,96)],cup=.10,wp='leaf',skew=-.02),
 long=dict(t=(.90,.0,-.12),w=(.36,-.80,-.46),at=(.385,.34,-.08),folds=[(.12,.14,84)],cup=.12,wp='long',skew=.02),
 cat=dict(t=(.29,.05,1.),w=(.80,-.42,-.60),at=(.275,.42,.29),folds=[],cup=1.15,wp='cat',skew=.0),
 fold=dict(t=(.40,.02,1.),w=(.86,-.44,-.36),at=(.27,.42,.29),folds=[(.40,.17,134)],cup=.34,wp='round',skew=.0),
 curl=dict(t=(.34,.10,1.),w=(.74,-.44,-.72),at=(.27,.40,.29),folds=[(.55,.38,-105)],cup=.62,wp='round',skew=.0))
SIZE=dict(cat=(1.0,1.14),fold=(.86,1.06),curl=(.88,1.08),prick=(.84,1.16),wide=(.92,1.12),bat=(.92,1.12),crop=(.92,1.12),semi=(.96,1.18))
ROOT=.70      # the root of an upright ear is at most this wide, in skull lengths
STAND=('cat','fold','curl','prick','wide','bat','crop','semi')
def smooth(x,y):
    """curve through evenly spaced values (Catmull-Rom)"""
    y=np.array(y,float); n=len(y)-1; q=np.r_[2*y[0]-y[1],y,2*y[-1]-y[-2]]; i=np.minimum((x*n).astype(int),n-1); t=x*n-i; a,b,c,d=(q[i+k] for k in range(4)); return .5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3)
def rotate(v,k,a): c,s=np.cos(a),np.sin(a); return v*c+np.cross(k,v)*s+k*(k@v)*(1-c)
def sheet(s,nu=6,nv=8,sub=24):
    """points[nv+1][nu+1] in (x,f,z), open-side normals, root point"""
    p=s.p; e=E[p['EAR']]; U=s.SU; HL=p['HL']; F=np.array([[1.,0,0],s.ax,s.up]); t=nrm(np.array(e['t'],float)); an=p['EA']; w=np.array(e['w'],float)
    if an: t=nrm(rotate(t,np.array([0,1.,0]),np.radians(an)))      # EA > 0 lets the ears lean outwards
    w=nrm(w-t*(w@t)); n=np.cross(t,w); n=n if n@np.array([.2,1.,-.4])>0 else -n; t,w,n=(F.T@k for k in (t,w,n)); kl,kw=SIZE.get(p['EAR'],(1.,1.)); L=p['EL']*HL*kl; W=p['EW']*HL*kw
    at=np.array(e['at']); at=at*[p['SW']**.8,1,1]+[max(0,p['EW']-.40)*.5 if s.cat else 0,p.get('ESET',0.),p.get('ELOW',0.)*-1+.05*p['DOME']]; o=np.array(s.h(*at)); c=o.copy(); m=nv*sub; C=[c.copy()]; TT=[t]; NN_=[n]
    for i in range(m):
        v=(i+.5)/m; a=sum(np.radians(g)*np.exp(-((v-q)/(k*.7))**2)/(k*.7*np.sqrt(np.pi)) for q,k,g in e['folds'])/m
        if a: t=rotate(t,nrm(np.cross(t,n)),a); n=nrm(n-t*(n@t))
        c=c+t*L/m; C.append(c.copy()); TT.append(t); NN_.append(n)
    wp=smooth(np.linspace(0,1,nv+1)**.96,WP[e['wp']]); wp[-1]=dict(flap=.34,leaf=.40,long=.46,round=.34,bat=.48,vee=.14,cat=.10,point=.12).get(e['wp'],.07); pts=[]; nn=[]; u=np.linspace(-1,1,nu+1); rip=p.get('RIP',0.); up_=p['EAR'] in STAND; rw=min(W,ROOT*U)
    for j in range(nv+1):
        v=j/nv; C_,n_=C[j*sub],NN_[j*sub]; cup=e['cup']*(1-v*.75)*np.sin(np.pi*min(1,.25+v*.9))**.6*(v>0); r=rip*np.sin(u*np.pi*1.5+v*4)*v*.12
        arc=u*u*W*wp[j]*(.75*v**6 if e['wp'] in('point','cat','vee') else .55*v**5+.10*v)      # rounded tip
        wj=W*wp[j]; q=(u*.5+e['skew']*v*.5)*wj
        if up_: k=min(1.,v/.40); k=k*k*(3-2*k); wj=(rw*(1-k)+W*k)*wp[j]; q=(u*.57+.09*(1-v)**1.3)*wj+e['skew']*v*.5*W*(1-v*.4)
        pts.append(C_+np.outer(q,w)+np.outer((cup*(u*u-.35)*.5+r)*wj,n_)-np.outer(arc,TT[j*sub])); nn.append(n_)
    return np.array(pts),np.array(nn),o,w,NN_[0],W
def clear(pts,pr,W):
    """pushes the flap of a hanging ear out of the cheek and the neck: whole rows move sideways, evenly along the ear"""
    from . import kern as K; from .shape import P
    n=len(pts); off=np.zeros(n); lim=np.interp(np.linspace(0,1,n),[0,.12,.3,1],[-9,.0,.07,.09])*W
    for _ in range(14):
        q=pts+off[:,None,None]*np.array([1.,0,0]); d=K.sdf(P(q.reshape(-1,3)),pr).reshape(n,-1).min(1); off+=np.maximum(0,lim-d)*.8
    if off.max()<1e-4: return pts
    for _ in range(3): off[1:-1]=np.maximum(off[1:-1],(off[:-2]+off[1:-1]+off[2:])/3); off[-1]=max(off[-1],off[-2]*.9)
    return pts+off[:,None,None]*np.array([1.,0,0])
def lay(c,pr,s,loop,nu=6,nv=8):
    """ear as a thick double sheet on a hole of nu x 1 cells"""
    from .shape import P
    pts,nn,o,w,n0,W=sheet(s,nu,nv); HL=s.p['HL']; th=.030*HL; b=.10*HL*(1.0 if s.cat else .9); up_=s.p['EAR'] in STAND; a=np.linspace(-.5,.5,nu+1); root=o+np.outer(np.linspace(-.48,.66,nu+1)*min(W,ROOT*s.SU) if up_ else a*.92*W,w); d=-n0; out=nrm(o-np.array(s.h(0,.4,0.)))
    if not up_ or s.p['EAR']=='semi': pts=clear(pts,pr,W)
    g=c.fix(loop,np.r_[root-n0*b*.5,(root+n0*b*.5)[::-1]],pr,-out)
    if up_: d0=.5*(g[:nu+1]+g[nu+1:][::-1])-pts[0]; k=(1-np.linspace(0,1,nv+1))**1.8; pts=pts+k[:,None,None]*d0[None]; nn=nn+0.
    du=np.gradient(pts,axis=1); dv=np.gradient(pts,axis=0); n=nrm(np.cross(du,dv)); n*=np.sign((n*nn[:,None]).sum(-1,keepdims=True)+1e-9); R=[]
    for j in range(1,nv+1):
        t=np.interp(j/nv,[0,.15,.5,1],[1.8,1.1,.75,.5])*th*(1-.35*np.linspace(-1,1,nu+1)**2); R.append(P(np.r_[pts[j]-n[j]*t[:,None]*.5,(pts[j]+n[j]*t[:,None]*.5)[::-1]]))
    ids=c.tube('ear',R,'ear',first=loop,closed=True,pin=[.6]+[1]*(nv-1),rel=[.25]+[0]*(nv-1)); c.cap('earrim',ids[-1][:-1],1,nu,'ear',pin=1,rel=0); return ids
