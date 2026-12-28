"""Shared pieces of the painted cartoon look: crisp shapes, flat colours, soft tinted shade."""
import numpy as np
from . import kern as K
from .sculpt import S01
from .paint import lin,mix
L=lambda *q: lin(q)[None]
edge=lambda d,w=.004: S01(d,-w,w)     # crisp but smooth edge of a painted shape; d in metres, positive inside
def shade(base,c,N,z,tint=(108,92,150),ao=.55,low=.18,top=2.):
    """tinted occlusion and a gentle darkening towards the ground"""
    a=np.clip((1-c['ao'])*1.5,0,1); base=mix(base,base*L(*tint)*2.2,ao*a); return mix(base,base*L(150,140,190)*1.6,low*np.clip(1-z/top,0,1)**1.5)
def eye(base,rough,S,D,iris=((74,42,24),(168,104,52)),rim=(20,14,22),size=(52,46),white=(250,248,244),look=(9.,-3.),lash=(38,28,40)):
    """big friendly eye painted on the ball: dark rim, graded iris, pupil, two lights"""
    m=np.clip(S.c['m_eye'],0,1); p=S.p; E=np.array(D.mod.EYE['C']); q=np.c_[np.abs(p[:,0]),-p[:,1],p[:,2]]-E; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9); Lk=np.array(D.mod.EYE['look'],float); Lk/=np.linalg.norm(Lk); sd=np.cross([0,0,1.],Lk); sd/=np.linalg.norm(sd); up=np.cross(Lk,sd); t0,t1=np.radians(look); Lk=Lk*np.cos(t0)*np.cos(t1)+sd*np.sin(t0)*np.cos(t1)+up*np.sin(t1); sd=np.cross([0,0,1.],Lk); sd/=np.linalg.norm(sd); up=np.cross(Lk,sd); u_,v_=q@sd,q@up; k_=np.degrees(np.arccos(np.clip(q@Lk,-1,1)))/np.maximum(np.hypot(u_,v_),1e-6); a,b=u_*k_,v_*k_ # angle from the line of sight, so circles stay round; a sideways, b upwards
    r=np.sqrt((a/size[0])**2+(b/size[1]*.92)**2); e=lambda x,w=.03: S01(x,-w,w); ec=np.repeat(L(*white),len(p),0); ec=mix(ec,L(206,204,222),.55*S01(b,14,34)); g=np.clip(.5-b/size[1]*.62,0,1); ir=mix(L(*iris[0]),L(*iris[1]),g**1.2); ec=mix(ec,L(*rim),e(1-r)); ec=mix(ec,ir,e(.86-r)); ec=mix(ec,L(16,10,16),e(.50-np.sqrt((a/size[0])**2+(b/size[1]*.92)**2)))
    side=np.sign(p[:,0]); ax=a*side # lights sit on the same side of both eyes, as if lit by one sky
    h1=np.sqrt(((ax-13)/14)**2+((b-15)/12)**2); h2=np.sqrt(((ax+13)/7)**2+((b+15)/6)**2); ec=mix(ec,L(255,255,255),e(1-h1,.06)); ec=mix(ec,L(255,240,222),.85*e(1-h2,.08)); base=mix(base,ec,m); return base,rough*(1-m)+m*.18
def lidline(base,S,D,col=(38,28,40),w=.0105):
    """dark line along the opening, heavier on the upper lid"""
    p=S.p; E=np.array(D.mod.EYE['C']); q=np.c_[np.abs(p[:,0]),-p[:,1],p[:,2]]-E; t=np.clip(S.c['lid_r'],0,1); up=S01(q[:,2],-.02,.03); out=S01(q@np.cross([0,0,1.],np.array(D.mod.EYE['look'],float))*1.,.0,.06)*up; return mix(base,L(*col),S01(t,.70-.30*up-.10*out,.74-.29*up-.10*out)*np.clip(S.c['m_lid'],0,1))

def stroke(a,b,pts,w,sides=None):
    """painted line with tapered ends through 2D control points (metres); a, b: the coordinates of every pixel in the same plane. 0..1 coverage"""
    from .shape import spline
    q=spline(np.c_[np.asarray(pts,float),np.zeros(len(pts))],48)[:,:2]; d=np.full(len(a),9.,np.float32); u=np.zeros(len(a),np.float32); lo,hi=q.min(0)-.04,q.max(0)+.04; ix=np.flatnonzero((a>lo[0])&(a<hi[0])&(b>lo[1])&(b<hi[1])); A,B=a[ix],b[ix]; dd=np.full(len(ix),9.,np.float32); uu=np.zeros(len(ix),np.float32)
    for i in range(len(q)-1):
        e=q[i+1]-q[i]; t=np.clip(((A-q[i,0])*e[0]+(B-q[i,1])*e[1])/max(e@e,1e-12),0,1); k=np.hypot(A-q[i,0]-t*e[0],B-q[i,1]-t*e[1]); c=k<dd; dd[c]=k[c]; uu[c]=((i+t)/(len(q)-1))[c]
    d[ix]=dd; u[ix]=uu; return edge(w*np.sin(np.pi*np.clip(u,.02,.98))**.6-d,.0012)
def blob(r,q):
    """distance of every vertex to the skin point nearest to q (x,f,z), the same on both sides"""
    a=np.c_[np.abs(r[:,0]),-r[:,1],r[:,2]]; c=a[np.argmin(np.linalg.norm(a-np.asarray(q,float),axis=1))]; return np.linalg.norm(a-c,axis=1).astype(np.float32)
