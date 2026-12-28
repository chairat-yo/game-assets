"""Sculpting with a signed distance field. Inputs use (x, f, z): x = left, f = forward, z = up, metres.
Stored in Blender axes: the animal faces -Y, so y = -f."""
import numpy as np
from math import radians
from . import kern
def P(p): p=np.asarray(p,float); q=p.copy(); q[...,1]=-p[...,1]; return q
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def spline(rows,n):
    """monotone-ish cubic (Catmull-Rom with chord spacing) through control rows; first three columns are the position"""
    r=np.asarray(rows,float); 
    if len(r)==2: t=np.linspace(0,1,n)[:,None]; return r[0]*(1-t)+r[1]*t
    d=np.linalg.norm(np.diff(r[:,:3],axis=0),axis=1); s=np.r_[0,np.cumsum(np.maximum(d,1e-4))]; m=np.empty_like(r)
    h=np.diff(s)[:,None]; dl=np.diff(r,axis=0)/h; m[0],m[-1]=dl[0],dl[-1]; m[1:-1]=(dl[:-1]*h[1:]+dl[1:]*h[:-1])/(h[1:]+h[:-1])
    m[1:-1,3:]=np.where(dl[:-1,3:]*dl[1:,3:]<=0,0,m[1:-1,3:])
    x=np.linspace(0,s[-1],n); i=np.clip(np.searchsorted(s,x,'right')-1,0,len(s)-2); hh=(s[i+1]-s[i])[:,None]; t=((x-s[i])[:,None])/hh
    return (2*t**3-3*t**2+1)*r[i]+(t**3-2*t**2+t)*hh*m[i]+(-2*t**3+3*t**2)*r[i+1]+(t**3-t**2)*hh*m[i+1]
def rot(pitch=0,yaw=0,roll=0):
    """rows = local axes (left, forward, up) in (x,f,z). pitch>0 lifts the front, yaw>0 turns the front to the left, roll>0 tips the top to the left"""
    p,y,r=map(radians,(pitch,yaw,roll)); c,s=np.cos,np.sin
    X=np.array([1.,0,0]); Fv=np.array([0,1.,0]); U=np.array([0,0,1.])
    def ax(v,k,a): return v*c(a)+np.cross(k,v)*s(a)+k*np.dot(k,v)*(1-c(a))
    vs=[X,Fv,U]; vs=[ax(v,Fv,r) for v in vs]; vs=[ax(v,X,p) for v in vs]; vs=[ax(v,U,-y) for v in vs]; return np.array(vs)
class Shape:
    def __init__(s): s.p=[]
    def _add(s,ty,op,k,mir,ns,data): s.p.append(np.r_[[ty,op,k,float(mir),ns],np.asarray(data,float).ravel()])
    def ell(s,c,r,k=.1,R=(0,0,0),mir=True,cut=False): s._add(0,int(cut),k,mir and abs(c[0])>1e-6,0,np.r_[P(c),P(rot(*R)).ravel(),r]); return s
    def tube(s,rows,k=.1,mir=False,n=24,up=(0,0,1),lat=(1,0,0),cap=(None,None),cut=False):
        """rows: x f z | half width | up radius | down radius | up exponent | down exponent (missing ones are filled in)"""
        rows=[list(r)+[r[3]]*(5-len(r)) if len(r)<5 else list(r) for r in rows]; rows=[r+[r[4]] if len(r)<6 else r for r in rows]; rows=[r+[2.,2.] if len(r)<7 else (r+[r[6]] if len(r)<8 else r) for r in rows]
        q=spline(rows,n); c=P(q[:,:3]); T=nrm(np.gradient(c,axis=0)); a=P(np.array(lat,float)); a=nrm(a-T*(T@a)[:,None]); b=np.cross(T,a); u=P(np.array(up,float)); b*=np.where(b@u<0,-1,1)[:,None]
        d=np.zeros((n,16)); d[:,0:3]=c; d[:,3:6]=a; d[:,6:9]=b; d[:,9:14]=np.maximum(q[:,3:8],1e-3); e=[cap[i] if cap[i] else min(q[-i,3],q[-i,4]) for i in (0,1)]
        s._add(1,int(cut),k,mir,n,np.r_[e,d.ravel()]); return s
    def loft(s,rows,k=0,n=64,cap=(.1,.1)):
        """barrel: f | top | bottom | half width | height of the widest point | up exponent | down exponent"""
        r=np.array(rows,float); q=spline(np.c_[r[:,0],np.zeros((len(r),2)),r[:,1:]],400); f=np.linspace(r[0,0],r[-1,0],n); v=np.array([np.interp(f,q[:,0],q[:,3+i]) for i in range(6)]).T
        t,b,w,m,nu,nd=v.T; s._add(4,0,k,False,n,np.r_[-f[0],-f[-1],cap[0],cap[1],np.c_[m,w,np.maximum(t-m,.01),np.maximum(m-b,.01),nu,nd].ravel()]); return s
    def bump(s,c,r,amp,R=(0,0,0),mir=True): r=(r,)*3 if np.isscalar(r) else r; s._add(2,0,0,mir and abs(c[0])>1e-6,0,np.r_[P(c),P(rot(*R)).ravel(),r,amp]); return s
    def crease(s,pts,width,depth,mir=True,n=14): q=spline(np.asarray(pts,float),n); s._add(3,0,0,mir,n,np.r_[width,depth,P(q).ravel()]); return s
    def pack(s): o=np.cumsum([0]+[len(a) for a in s.p]).astype(np.int32); return np.concatenate(s.p).astype(np.float32),o
    def voxels(s,lo,hi,h):
        """polygonise for a quick look. lo/hi in (x,f,z)"""
        import openvdb as vdb
        lo,hi=np.array(lo,float),np.array(hi,float); lo,hi=np.array([lo[0],-hi[1],lo[2]]),np.array([hi[0],-lo[1],hi[2]]); n=np.ceil((hi-lo)/h).astype(int)+1
        g=np.stack(np.meshgrid(*[lo[i]+h*np.arange(n[i]) for i in range(3)],indexing='ij'),-1).reshape(-1,3); d=kern.sdf(g,s.pack()).reshape(n); G=vdb.FloatGrid(background=1.); G.copyFromArray(d); v,t,q=G.convertToPolygons(0.,0.); return v*h+lo,t,q
