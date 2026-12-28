"""The strand picture shared by all hair cards (grey, tinted by the colour of the lock) and the whiskers."""
import numpy as np
from .shape import nrm
from .imgs import encode
NC=4; STRIP=.94        # the last part of the width is solid, for whiskers
def atlas(size=512,seed=4):
    """four strips of hair: in each one the strands gather into a few tufts that end in fine points, as damp or groomed hair does"""
    rng=np.random.default_rng(seed); H=size; o=np.zeros((H,size,4),np.float32); o[...,:3]=.8; Wc=int(size*STRIP/NC); t=1-np.arange(H)/(H-1.); X=np.arange(Wc)[None]; hw=Wc/2-4
    for c,k in enumerate([dict(m=5,n=44,fan=.10,curl=.05,foot=.84,thick=2.5,short=.62),dict(m=4,n=52,fan=-.03,curl=.10,foot=.80,thick=2.5,short=.58),dict(m=7,n=9,fan=.24,curl=.08,foot=.55,thick=2.2,short=.45),dict(m=5,n=36,fan=-.06,curl=.26,foot=.84,thick=2.9,short=.60)]):
        col=np.zeros((H,Wc),np.float32); al=np.zeros((H,Wc),np.float32); L=[]
        for i in range(k['m']):
            a=(i+.5)/k['m']*2-1; a+=rng.normal(0,.35/k['m']); L.append((a,rng.uniform(k['short'],1.)*(1-.22*a*a),k['fan']*a*2+rng.normal(0,.05),k['curl']*rng.normal(0,1),rng.uniform(1.2,2.2)))
        L[int(rng.integers(1,k['m']-1))]=(0.,1.,0.,k['curl']*.5,1.8)
        for j in range(k['m']*k['n']):
            a,Lc,fan,curl,po=L[j%k['m']]; e=rng.uniform(-1,1); half=k['foot']/k['m']*1.55; u=np.clip(t/Lc,0,1); fly=rng.random()<.10; mid=a*k['foot']+fan*t**1.4+curl*np.sin(np.pi*t*.9)*t; q=mid+e*half*((1-u**po)**.8 if not fly else 1-.35*t)+rng.normal(0,.012)*np.sin(t*rng.uniform(4,9)); px=Wc/2+hw*np.tanh(q)/np.tanh(1.15)*.93; end=Lc*(rng.uniform(.80,1.) if not fly else rng.uniform(.5,.95)); w=k['thick']*size/512*(.62 if not fly else .42)*rng.uniform(.75,1.3)*np.clip((end-t)/end,0,1)**.42
            d=np.abs(X-px[:,None]); cv=np.clip(w[:,None]/2+.5-d,0,1)*(t<end)[:,None]*(t>rng.uniform(0,.16)*(1+abs(a)))[:,None]; sh=rng.uniform(.84,1.)*(1-.10*np.clip(d/np.maximum(w[:,None]*.5,.4),0,1)**2)*(.93-.10*abs(e))*(.92+.08*np.clip(t[:,None]*1.6,0,1)); col=col*(1-cv)+sh*cv; al=al+(1-al)*cv
        x0=c*Wc; w=al; o[:,x0:x0+Wc,:3]=np.where(w>.02,col/np.maximum(w,1e-3)*(w>.02),.86)[...,None]; o[:,x0:x0+Wc,3]=al
    x=int(size*(STRIP+.012)); o[:,x:,:3]=.9; o[:,x:,3]=1; return encode((np.clip(o,0,1)*255+.5).astype(np.uint8),'png')
def whiskers(A,W4,colour=(.85,.84,.80),n=9,length=.95,seed=2):
    """long tapering hairs on the lips of a cat (short ones on a dog)"""
    d=A.d; rng=np.random.default_rng(seed); U=d.SU; hd=A.sk.i['Head']; V=[];N=[];UV=[]; ln=max(d.m,.08); mw=d.p['MW']; cat=d.cat; from . import kern as K; from .shape import P
    for sg in (1,-1):
        for i in range(n):
            r,c=divmod(i,3 if cat else 4); c0=(.13+.012*c)*mw if cat else .15*mw; a=1+ln*(.62 if cat else .72)-(c*.050 if cat else c*.10); h=(-.055-.036*r+d.p['LIFT']*.45) if cat else -.14-.045*r; p=np.array(d.h(sg*c0,a,h)); out=np.array([sg*1.,(.16-.30*c),(.26-.24*r)+rng.normal(0,.05)]) if cat else np.array([sg*1.,(.10-.15*c),-.12-.1*r]); D=nrm(np.array([out[0],0,0])+d.ax*out[1]+d.up*out[2]); q=K.project(P(p)[None].astype(np.float32),d.pr,it=8,maxstep=.03)[0]; q=np.array([q[0],-q[1],q[2]])-D*.01*U; L=length*U*rng.uniform(.78,1.08)*(1-.16*c); w=(.0062 if cat else .0055)*U; side=nrm(np.cross(D,[0,1.,.2])); g=np.array([0,-.10,-.16 if cat else -.06])*L; pts=[q+D*L*u+g*u*u for u in (0,.25,.5,.75,1.)]; k=len(V)
            ws=(1.,.92,.78,.55,.15)
            for t in (0,1,2,2,3,4):      # two cards of three rows
                x,ww=pts[t],ws[t]
                for s2 in (-1,1): V.append(P(x+side*w*ww*.5*s2)); N.append(P(nrm(np.array([sg*.35,.4,.85])))); UV.append((.975+.01*s2,.5))
    m=len(V)//6; return dict(v=np.array(V,np.float32),n=np.array(N,np.float32),uv=np.array(UV,np.float32),ix=np.tile(np.array([[hd,0,0,0]]),(len(V),1)),w=np.tile(np.array([[1.,0,0,0]],np.float32),(len(V),1)),m=m,col=np.tile(np.array(colour,np.float32),(len(V),1)))
