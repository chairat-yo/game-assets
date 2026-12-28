"""Clips as functions of time. A clip returns a Pose; feet are targets on the ground and the legs are solved to reach them, so planted feet do not slide."""
import numpy as np
from .shape import P,nrm
from . import rig
from .rig import euler,pitch,yaw,roll
TAU=2*np.pi; sin=lambda x: np.sin(TAU*x); cos=lambda x: np.cos(TAU*x); FPS=30
S01=lambda x: (lambda t: t*t*(3-2*t))(np.clip(x,0,1))
def keys(k,loop=None):
    """smooth curve through (time, value) keys: cubic with flat extrema, optional loop length"""
    t=np.array([a for a,_ in k],float); v=np.array([np.atleast_1d(b) for _,b in k],float)
    if loop: t=np.r_[t[-1]-loop if t[-1]<loop else t[-2]-loop,t,t[0]+loop if t[-1]<loop else t[1]+loop]; v=np.r_[v[-1:] if len(t)-2 and k[-1][0]<loop else v[-2:-1],v,v[:1] if k[-1][0]<loop else v[1:2]]
    h=np.diff(t)[:,None]; d=np.diff(v,axis=0)/h; m=np.zeros_like(v)
    if len(t)>2: a,b=d[:-1],d[1:]; w1,w2=2*h[1:]+h[:-1],h[1:]+2*h[:-1]; ok=a*b>0; m[1:-1]=np.where(ok,(w1+w2)/(w1/np.where(ok,a,1)+w2/np.where(ok,b,1)),0)
    one=np.isscalar(k[0][1])
    def f(x):
        if loop: x=x%loop
        x=np.clip(x,t[0],t[-1]); i=min(max(int(np.searchsorted(t,x,'right'))-1,0),len(t)-2); H=h[i,0]; u=(x-t[i])/H; r=(2*u**3-3*u*u+1)*v[i]+(u**3-2*u*u+u)*H*m[i]+(3*u*u-2*u**3)*v[i+1]+(u**3-u*u)*H*m[i+1]; return float(r[0]) if one else r
    return f
class Pose:
    def __init__(s): s.e={}; s.T={}; s.feet={}; s.free=set(); s.R={}; s.fall={}; s.side=1.
    def add(s,b,p=0,y=0,r=0): a=s.e.get(b,(0,0,0)); s.e[b]=(a[0]+p,a[1]+y,a[2]+r); return s
    def move(s,b,x=0,f=0,z=0): s.T[b]=s.T.get(b,np.zeros(3))+P(np.array([x,f,z],float)); return s
    def foot(s,leg,x=0,f=0,z=0,pit=0,yw=0,flex=0,pivot='toe',toe=None):
        """planted or lifted foot: offset of the pivot from its rest place, pitch about the pivot (negative = heel up)"""
        s.feet[leg]=dict(d=np.array([x,f,z],float),pit=pit,yaw=yw,flex=flex,pivot=pivot,toe=toe,ankle=None); return s
LEGS=('F_L','F_R','H_L','H_R')
def bones(leg):
    sd=leg[1:]; return [b+sd for b in (('UpperArm','Forearm','Hand','FrontFoot','FrontToe') if leg[0]=='F' else ('Thigh','Shin','Hock','HindFoot','HindToe'))]
def ankle(s,sp,leg,d,pit,yw=0,pivot='toe'):
    """where the ankle ends up (Blender axes) when the foot turns about its toe joint or its heel"""
    up,lo,ha,fo,to=bones(leg); ft=s.head[s.i[fo]]; piv=s.head[s.i[to]] if pivot=='toe' else np.array([ft[0],-sp['heel'][leg[0]],0.]); return piv+P(np.asarray(d,float))+yaw(yw)@pitch(pit)@(ft-piv)
REST=dict(d=np.zeros(3),pit=0,yaw=0,flex=0,pivot='toe',toe=None,ankle=None)
def solve(s,sp,po):
    """Pose -> rotations and translations of every bone; also returns how far each foot misses its target (m)"""
    R={k:euler(*v) for k,v in po.e.items()}; R.update(po.R)
    for leg in LEGS:
        if leg in po.free: continue
        t=po.feet.get(leg,REST); sd=leg[1:]
        if leg[0]=='F': R['Scapula'+sd]=pitch(sp['scap']*(t['f'] if 'f' in t else t['d'][1])/sp['reach'])@R.get('Scapula'+sd,np.eye(3))
    W,H=s.fk(R,po.T); over={}
    for leg in LEGS:
        if leg in po.free: continue
        t=po.feet.get(leg,REST); up,lo,ha,fo,to=bones(leg); Rf=yaw(t['yaw'])@pitch(t['pit']); tgt=t['ankle'] if t['ankle'] is not None else ankle(s,sp,leg,t['d'],t['pit'],t['yaw'],t['pivot'])
        if t.get('loc'): # part of the way towards a place that travels with the body
            k,off,rf=t['loc']; b=s.i['Chest' if leg[0]=='F' else 'Hips']; a=H[b]+W[b]@(s.head[s.i[fo]]+P(np.array(off,float))-s.head[b]); q=rig.slerp(rig.to_quat(Rf),rig.to_quat(W[b]@pitch(rf)),k); tgt=tgt*(1-k)+a*k; Rf=rig.from_quat(q); dip=min((Rf@(np.array([s.head[s.i[fo]][0]+dx,y,0.])-s.head[s.i[fo]]))[2] for y in (-sp['tip'][leg[0]],-sp['heel'][leg[0]]) for dx in (-sp['rad'],sp['rad'])); tgt[2]=max(tgt[2],.01-dip)
        if t.get('raise'): tgt=tgt+np.array([0,0,t['raise']])
        over[leg]=rig.leg_ik(s,W,H,R,up,lo,ha,fo,tgt,t['flex']+sp['flex0'][leg[0]],Rf,P(W[s.i['Chest' if leg[0]=='F' else 'Hips']]@P(np.array([0,-1.,0] if leg[0]=='F' else [0,1.,0])))); tp=t['toe']; tp=(max(0,-t['pit']) if t['pivot']=='toe' and t['d'][2]<.01 else 0) if tp is None else tp; R[to]=pitch(tp)
    return R,po.T,over
def gait(s,sp,po,t,G,scale=1.):
    """feet of a cyclic gait at phase t. G: duty, step (metres covered by the body during one stance), lift, off (phase per leg), toe (heel lift, deg), land, flex"""
    for leg in LEGS:
        fr=leg[0]=='F'; k='F' if fr else 'H'; g=lambda n,d=0.: G.get(n+k,G.get(n,d)); du=g('duty'); ph=(t-G['off'][leg])%1.; st=G['step']*scale*du/G['duty' if 'duty' in G else 'dutyF']; toe,land,ro=g('toe'),g('land',6),g('roll',.66); mid=g('mid'); wide=-g('narrow')*(1 if leg[-1]=='L' else -1)
        def stance(u): 
            if u<.12: return (wide,mid+st*(.5-u),0),land*(1-S01(u/.12)),'heel'
            return (wide,mid+st*(.5-u),0),-toe*S01((u-ro)/(1-ro)) if u>ro else 0.,'toe'
        A=lambda u: ankle(s,sp,leg,*(lambda a: (a[0],a[1],0,a[2]))(stance(u)))
        if ph<du: d,pit,pv=stance(ph/du); po.feet[leg]=dict(d=np.array(d),pit=pit,yaw=0,flex=0,pivot=pv,toe=max(0,-pit),ankle=None,f=d[1])
        else:
            u=(ph-du)/(1-du); v=(1-du)/du; a0,a1=A(1.),A(0.); dv=P(np.array([0,-st*v,0.])); h=(2*u**3-3*u*u+1)*a0+(u**3-2*u*u+u)*dv+(3*u*u-2*u**3)*a1+(u**3-u*u)*dv; pk=g('peak',.42); w=u/pk*.5 if u<pk else .5+(u-pk)/(1-pk)*.5
            pit=-toe*(1-S01(u/.75))+land*S01((u-.6)/.4)-g('drag',10)*np.sin(np.pi*np.clip(u/.8,0,1))**2; h=h+np.array([0,0,g('lift')*np.sin(np.pi*w)**1.5]); fl=g('flex')*np.sin(np.pi*u**g('fpow',.8))**1.6; tb=max(0,-pit)*(1-S01(u/.3)); Rf=pitch(pit); bn=[s.i[b] for b in bones(leg)]; ft=s.head[bn[3]]; tj=s.head[bn[4]]; low=min((Rf@(np.array([ft[0],-sp['heel'][k],0.])-ft))[2],(Rf@(tj-ft)+pitch(pit+tb)@(np.array([tj[0],-sp['tip'][k],0.])-tj))[2])+h[2]; h=h+np.array([0,0,max(0,-low)])
            po.feet[leg]=dict(d=np.zeros(3),pit=pit,yaw=0,flex=fl,pivot='toe',toe=tb,ankle=h,f=P(h)[1]-P(s.head[s.i[bones(leg)[3]]])[1])
    return po
def speed(G,sec): return G['step']/(G['duty']*sec)
def wave(po,names,amp,t,lag,axis='y',grow=0.,h=1,ph=0.):
    """travelling wave down a chain, later bones follow with a delay"""
    n=len(names)
    for i,b in enumerate(names): a=amp*(1+grow*i/max(1,n-1))*sin(h*t-ph-lag*i); po.add(b,**{axis:a})
    return po
def turn(a,b):
    """smallest rotation taking unit vector a to unit vector b"""
    c=float(a@b); v=np.cross(a,b); K_=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K_+K_@K_/max(1e-6,1+c)
def ground(s,R,T,names,rad,end,fall=0.,side=1.,most=32.):
    """keep a hanging chain above the ground; fall 0..1 lets it sink on to the ground by its own weight"""
    W,H=s.fk(R,T); b0=s.i[names[0]]; p=s.par[b0]; Wp,Hp,hp=W[p],H[p],s.head[p]
    for b,r in zip(names,rad):
        i=s.i[b]; h=Hp+Wp@(s.head[i]-hp); L=np.linalg.norm(s.tail[i]-s.head[i]); w=Wp@R.get(b,np.eye(3)); d=w@((s.tail[i]-s.head[i])/L); L=end if b==names[-1] else L; need=np.clip((r-h[2])/L,-1.,.98); z=d[2]
        if z<need: z=need
        elif fall>0: a0=np.arcsin(np.clip(d[2],-1,1)); a1=max(np.arcsin(need),a0-np.radians(most)); z=np.sin(a0+(a1-a0)*fall)
        if abs(z-d[2])>1e-6: g=d[:2]+np.array([0,-1.])*side*.5*min(1,abs(z-d[2])*3); g=g/max(1e-6,np.linalg.norm(g)); n=np.r_[g*np.sqrt(max(0,1-z*z)),z]; w=turn(d,n)@w; R[b]=Wp.T@w
        c=s.__dict__.get('skinpts',{}).get(b)
        if c is not None: # the flared tip: its own skin points decide, not the mean radius
            for _ in range(80):
                if h[2]+(c@w[2]).min()>-.003: break
                d=w@((s.tail[i]-s.head[i])/np.linalg.norm(s.tail[i]-s.head[i])); g=d[:2]+np.array([0,-1.])*side*.05; g=g/max(1e-6,np.linalg.norm(g)); z=min(.98,d[2]+.012)
                if z<=d[2]: break
                w=turn(d,np.r_[g*np.sqrt(max(0,1-z*z)),z])@w; R[b]=Wp.T@w
        Wp,Hp,hp=w,h,s.head[i]
    return R
def finish(s,sp,po):
    R,T,ov=solve(s,sp,po)
    for c,(names,rad,end) in sp.get('chains',{}).items(): ground(s,R,T,names,rad,end,po.fall.get(c,0.),po.side)
    return R,T,ov
def sample(s,sp,fn,sec,loop=True,fps=FPS):
    """evaluate a clip; loops get one extra frame equal to the first"""
    n=int(round(sec*fps)); F=[]; st=0
    for k in range(n+1):
        t=k/n; po=Pose(); fn(po,t%1. if loop else t,t*sec); R,T,ov=finish(s,sp,po); st=max([st]+list(ov.values())); F.append((R,T))
    # soft parts lag and smooth out: a short blur in time over trunk and tail
    for c,(names,_,_) in sp.get('chains',{}).items():
        for b in names:
            q=np.array([rig.to_quat(f[0].get(b,np.eye(3))) for f in F])
            for i in range(1,len(q)): q[i]*=1 if q[i]@q[i-1]>=0 else -1
            m=q[:-1] if loop else q; g=[1,2,1] if loop else [1,3,6,7,6,3,1]; r=len(g)//2; e=np.pad(m,((r,r),(0,0)),'wrap' if loop else 'edge'); a=sum(w*e[i:i+len(m)] for i,w in enumerate(g)); a/=np.linalg.norm(a,axis=1,keepdims=True); a=np.r_[a,a[:1]] if loop else a
            for f,x in zip(F,a): f[0][b]=rig.from_quat(x)
    if not loop:                      # the blur may have pushed a hanging tip into the ground again
        for c,(names,rad,end) in sp.get('chains',{}).items():
            for R,T in F: ground(s,R,T,names,rad,end)
    return F,st
