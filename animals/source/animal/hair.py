"""Hair cards: tail tufts, ear fringes, lashes and bristles, with a painted strand sheet of four columns."""
import numpy as np
from . import kern as K
from .shape import P,nrm
def strands(size,cols,seed=4):
    """RGBA picture, row 0 = tips at the top. cols: per column dict(n strands, root/tip colours sRGB 0-255, spread, curl, thick px, short)"""
    rng=np.random.default_rng(seed); H=size; Wc=size//len(cols); o=np.zeros((H,size,4),np.float32); y=np.arange(H); t=1-y/(H-1.) # t 0 root (bottom) .. 1 tip
    for c,k in enumerate(cols):
        x0=c*Wc; m=6; col=np.zeros((H,Wc,3),np.float32); al=np.zeros((H,Wc),np.float32); X=np.arange(Wc)[None,:]; r=np.array(k['root'],float)/255; tp=np.array(k['tip'],float)/255
        if 'solid' in k:  # an opaque strip, for hairs that are real slivers of geometry: root to tip colour, one shade per slot
            sh=np.linspace(.78,1.22,k['solid'])[np.arange(Wc)*k['solid']//Wc]; o[:,x0:x0+Wc,:3]=(r*(1-t[:,None,None])+tp*t[:,None,None])*sh[None,:,None]; o[:,x0:x0+Wc,3]=1; continue
        for j in range(k['n']):
            a=rng.uniform(-1,1); L=rng.uniform(k.get('short',.55),1.); b=Wc*(.5+.40*a*k.get('foot',.7)); sp=Wc*k['spread']*(a+rng.normal(0,.35)); cu=Wc*k['curl']*rng.normal(0,1); hw=Wc/2-m; px=Wc/2+hw*np.tanh((b-Wc/2+sp*t**1.5+cu*np.sin(np.pi*t*rng.uniform(.6,1.4))*t)/hw*1.05); w=k['thick']*size/1024*rng.uniform(.7,1.3)*np.clip((L-t)/L,0,1)**.55*(1-.25*(t<.03)); d=np.abs(X-px[:,None]); cv=np.clip(w[:,None]/2+.5-d,0,1)*(t<L)[:,None]; sh=rng.uniform(.72,1.28); cc=(r*(1-t[:,None])+tp*t[:,None])*sh; lit=(1-.35*np.clip((X-px[:,None])/np.maximum(w[:,None],1),-1,1))[...,None]; col=col*(1-cv[...,None])+cc[:,None,:]*lit*cv[...,None]; al=np.maximum(al,cv)
        # bleed the colour under the transparent area
        mean=np.array((r+tp)/2); w=al[...,None]; bl=col/np.maximum(w,1e-3)*(w>.02)+mean*(w<=.02); o[:,x0:x0+Wc,:3]=np.where(w>.02,bl,mean); o[:,x0:x0+Wc,3]=al
    return np.clip(o,0,1)
class Cards:
    def __init__(s,ncol=4,seed=1): s.v=[]; s.q=[]; s.uv=[]; s.n=[]; s.ix=[]; s.w=[]; s.key=[]; s.nc=ncol; s.rng=np.random.default_rng(seed)
    def add(s,p,n,d,L,W,col,ix,w,seg=3,bend=(0,0,0),turn=None,face=0.,key='',taper=.0,slot=None):
        """p root, n skin normal, d growth direction (Blender axes); bend: added offset at the tip in metres; turn: twist about d (radians); face 1: lit like the skin below (locks that lie on it), 0: lit like a round lock of its own; slot (i, n): use only the middle of the i-th of n strips of the column"""
        d=nrm(np.asarray(d,float)); a=np.cross(d,n); a=nrm(a) if np.linalg.norm(a)>1e-3 else nrm(np.cross(d,[0,0,1.])); turn=s.rng.uniform(-.9,.9) if turn is None else turn; b=np.cross(a,d); a=a*np.cos(turn)+b*np.sin(turn); g=nrm(np.cross(a,d)); i=len(s.v); u0,u1=((col+.02)/s.nc,(col+.98)/s.nc) if slot is None else ((col+(slot[0]+.35)/slot[1])/s.nc,(col+(slot[0]+.65)/slot[1])/s.nc)
        if s.rng.random()<.5: u0,u1=u1,u0
        for k in range(seg+1):
            t=k/seg; c=np.asarray(p)+d*L*t+np.asarray(bend,float)*t*t; h=W*.5*(1-taper*t)
            for sg,u in ((-1,u0),(1,u1)): s.v.append(c+a*h*sg); s.uv.append((u,.003+.994*t)); s.n.append(nrm(np.asarray(n)*face+(g+a*sg*.55)*(1-face)+d*.25*t)); s.ix.append(ix); s.w.append(w)
        for k in range(seg): s.q.append((i+2*k,i+2*k+1,i+2*k+3,i+2*k+2)); s.key.append(key)
    def arrays(s): return dict(v=np.array(s.v,np.float32),q=np.array(s.q,np.int32),uv=np.array(s.uv,np.float32),n=np.array(s.n,np.float32),ix=np.array(s.ix,np.int32),w=np.array(s.w,np.float32),key=np.array(s.key))
def scatter(rng,v,q,pdf,n):
    """n random spots on the quads, density by vertex pdf; returns face index and 4 corner weights"""
    a=v[q]; ar=.5*np.linalg.norm(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]),axis=1)*pdf[q].mean(1); f=rng.choice(len(q),n,p=ar/ar.sum()); u,w=rng.random(n),rng.random(n); return f,np.stack([(1-u)*(1-w),u*(1-w),u*w,(1-u)*w],1).astype(np.float32)
