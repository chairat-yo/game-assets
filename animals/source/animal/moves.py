"""The clips of both species. Every number that depends on size is written for the realistic animal and scaled by u (leg length) for the cartoon one."""
import numpy as np
from .motion import *
from .rig import axrot
from . import rig,base
from .shape import nrm
CURL=np.array([-5,-5,-3,1,5,9,12,14,14,13,11,8.])   # trunk carried in a soft J, tip forward and clear of the front feet
OFF=dict(H_L=0.,F_L=.24,H_R=.5,F_R=.74)
class Mover:
    def __init__(s,name,mod,sk):
        s.sk=sk; s.el='elephant' in name; s.toon='toon' in name; s.mod=mod; s.name=name; h=lambda b: P(sk.head[sk.i[b]]); s.leg=h('UpperArm_L')[2]; s.u=s.leg/(1.62 if s.el else .97); s.a=1.25 if s.toon else 1.
        fa,ha=h('FrontFoot_L')[1],h('HindFoot_L')[1]; b=.10 if s.el else -.022; s.SP=dict(heel=dict(F=fa-b*s.u,H=ha-b*s.u),flex0=dict(F=0,H=0),scap=9. if s.el else 11.,reach=.55*s.u,rad=(.17 if s.el else .055)*s.u)
        s.neck=['Neck'] if s.el else ['Neck1','Neck2']; s.TR=[f'Trunk{i}' for i in range(1,13)] if s.el else []; s.TL=[f'Tail{i}' for i in range(1,7)]; L=nrm(np.array(mod.EYE['look'],float)); s.lidax=-rig.eyeaxes(mod.EYE)[0]; s.gaze=L; s.eyeR=mod.EYE['R']; s.op=mod.EYE['open']
        # the cage with its weights tells how low every part really is
        pr,M,v=base.get(name,20); s.v=v; s.w=rig.top4(rig.weights(mod,sk,M,v).astype(np.float32)); s.lead=s.w[0][:,0]; dom=lambda b: v[(s.lead==sk.i[b])]
        for k,b in (('F',('FrontFoot_L','FrontToe_L')),('H',('HindFoot_L','HindToe_L'))): q=np.concatenate([dom(x) for x in b]); q=q[q[:,2]<.02*s.u]; s.SP['heel'][k]=float(-q[:,1].max()); s.SP.setdefault('tip',{})[k]=float(-q[:,1].min())
        # stand with slightly bent legs: how far the hips sink so that no leg is stretched beyond 95 %
        s.drop=0.
        for up,lo,fo in (('UpperArm_L','Forearm_L','FrontFoot_L'),('Thigh_L','Shin_L','HindFoot_L')):
            a,b,c=(sk.head[sk.i[x]] for x in (up,lo,fo)); l=.952*(np.linalg.norm(b-a)+np.linalg.norm(c-b)); d=a-c; s.drop=max(s.drop,d[2]-np.sqrt(max(0,l*l-d[0]**2-d[1]**2)))
        def radius(b):
            q=dom(b); i=sk.i[b]; a=nrm(sk.tail[i]-sk.head[i]); return float((np.median if b[:4]!='Tail' else lambda x: np.percentile(x,96))(np.linalg.norm((q-sk.head[i])-((q-sk.head[i])@a)[:,None]*a,axis=1))) if len(q) else .03*s.u
        reach=lambda b: (lambda i: float(((dom(b)-sk.head[i])@nrm(sk.tail[i]-sk.head[i])).max()) if len(dom(b)) else float(np.linalg.norm(sk.tail[i]-sk.head[i])))(sk.i[b]); s.SP['chains']={k:(n,[radius(b)*1.04 for b in n],reach(n[-1])) for k,n in (('trunk',s.TR),('tail',s.TL)) if n}; sk.skinpts={b:dom(b)-sk.head[sk.i[b]] for b in s.TR[-4:]}
    def low(s,po,bones):
        """height of the lowest skin of some bones in a pose"""
        R,T,_=finish(s.sk,s.SP,po); W,H=s.sk.fk(R,T); ix=np.isin(s.lead,[s.sk.i[b] for b in bones]); return float(s.sk.skin(s.v[ix].astype(np.float32),(s.w[0][ix],s.w[1][ix]),W,H)[:,2].min())
    def sink(s,fn): return lambda po,t,sec: (po.move('Hips',z=-s.drop),fn(po,t,sec))[1]
    def fit(s,G,make,tol=.004):
        """shorten the stride until every foot reaches the ground"""
        for k in range(14):
            H=dict(G,step=G['step']*.965**k); g=make(H); fn=s.sink(lambda po,t,sec,g=g,k=k: (po.move('Hips',z=-.0035*k*s.u),g(po,t,sec))[1]); m=0
            for t in np.arange(0,1,1/24): po=Pose(); fn(po,t,0.); m=max(m,max(solve(s.sk,s.SP,po)[2].values()))
            if m<tol*s.u: break
        return H,fn
    # ---- small pieces
    def nk(s,po,p=0,y=0,r=0):
        for b in s.neck: po.add(b,p/len(s.neck),y/len(s.neck),r/len(s.neck))
    def ears(s,po,a,b=0.,lift=0.):
        """positive spreads the ears towards the front; b = extra curl at the rim"""
        if s.toon and not s.el: a=a if a>0 else a*.42; lift=lift*.6; b=b if b>0 else b*.6 # the big head of the cartoon buffalo leaves no room behind its ears
        for sd,g in (('_L',1),('_R',-1)): po.add('Ear1'+sd,y=-g*a*.9,r=-g*lift).add('Ear2'+sd,y=-g*(a*.25+b),r=-g*lift*.3).add('Ear3'+sd,y=-g*(a*.15+b*1.2))
    def trunk(s,po,arr):
        for b,p in zip(s.TR,arr): po.add(b,p=p)
    def blink(s,po,k):
        if k<=0: return
        for sd,g in (('_L',1),('_R',-1)):
            ax=s.lidax*[g,1,1]; ax=ax if g>0 else -ax; up=k*(s.op[1]-.42*s.op[2]+2.5); lo=k*.58*s.op[2];   # the upper lid comes down most of the way, the lower one rises to meet it
            po.R['LidUp'+sd]=axrot(ax,up); po.R['LidLow'+sd]=axrot(ax,lo); po.move('Eye'+sd,*(-s.gaze*[g,1,1]*s.eyeR*.20*min(k,1.)))   # the ball gives way under the lid, as skin between two bones cuts a little inside the circle
    def blinks(s,po,sec,times,w=.11):
        s.blink(po,max([0.]+[np.clip(1.35-abs(sec-t)/w,0,1) for t in times]))
    def breathe(s,po,ph,a=1.): b=a*np.sin(ph); po.move('Chest',z=.004*b*s.u); po.add('Spine2',p=.25*b); s.nk(po,p=-.5*b)
    def swish(s,po,t,amp,h=1,ph=0.,lag=.07,p=1.): wave(po,s.TL,amp,t,lag,'y',.8,h,ph); wave(po,s.TL,1.5*p,t,lag,'p',.8,2*h,ph+.1)
    # ---- gaits
    def locomote(s,G,k,dz,pit=0.,up=.016,spread=0.,trk=1.,J=0.,tail=0.):
        a=s.a; u=s.u
        def fn(po,t,_):
            gait(s.sk,s.SP,po,t,G); po.move('Hips',x=.028*k*u*a*sin(t+.02),z=(dz-up*k*a*(1.7 if s.toon else 1.)*cos(2*(t-.10)))*u); po.add('Hips',p=.7*k*sin(2*t+.1)+pit,y=1.8*k*sin(t+.27),r=2.0*k*a*sin(t+.05)); po.add('Spine1',y=-1.3*k*sin(t+.25),r=-1.1*k*sin(t+.05)).add('Spine2',y=-1.1*k*sin(t+.25),r=-.8*k*sin(t+.03)).add('Chest',y=-.6*k*sin(t+.2),r=1.6*k*a*sin(t-.22),p=-.4*k*sin(2*t+.2))
            s.nk(po,p=-2-pit*.5+1.6*k*sin(2*t-.12),y=1.2*k*sin(t+.1),r=-1.2*k*a*sin(t-.22)); po.add('Head',p=1-pit*.5+2.6*k*a*sin(2*t-.22),y=1.2*k*sin(t+.05),r=-1.0*k*sin(t-.2)).add('Jaw',p=.5*sin(2*t-.3)-.5)
            if s.el: wave(po,s.TR,(2.2-.7*J)*k*trk*a,t,.055,'y',1.4); wave(po,s.TR,1.3*k*trk,t,.05,'p',1.2,2,.1); s.trunk(po,CURL*(.38+.62*J)*(1.12 if s.toon else 1.))
            s.ears(po,(5 if s.el else 3)*a*sin(t-.1)+(3+(3 if s.toon else 0))*k*a*sin(2*t-.25)-3+spread,(3+(4 if s.toon else 0))*a*sin(2*t-.42),(0 if s.el else 4*sin(2*t-.3))); s.swish(po,t,4.5*k,1,.1); [po.add(b,p=-tail*(1.1-i*.22)) for i,b in enumerate(s.TL)]
        return fn
    def gallop(s,G):
        u,a=s.u,(.80 if s.toon else 1.)
        def fn(po,t,_):
            gait(s.sk,s.SP,po,t,G); p=5.2*a*cos(t-.20); po.move('Hips',z=(-.055+.052*a*cos(t-.93))*u,f=.02*u*sin(t)); po.add('Hips',p=p*.8-5.0*a*cos(t-.02),r=1.2*sin(t),y=1.0*sin(t+.2)).add('Spine1',p=3.0*cos(t-.05)).add('Spine2',p=2.8*cos(t-.08)).add('Chest',p=1.9*cos(t-.1),r=-1.0*sin(t))
            s.nk(po,p=-7-8.0*a*cos(t-.27)); po.add('Head',p=4-5.0*a*cos(t-.36)).add('Jaw',p=-1.5+1.2*sin(t)); s.ears(po,-14+6*sin(t-.2),4*sin(t-.35),8*sin(t-.3)); s.swish(po,t,5,1,.2); [po.add(b,p=-(9-i)*1.0+2.5*sin(t-.1*i)) for i,b in enumerate(s.TL)]
        return fn
    # ---- standing clips; all keys are (seconds, value)
    def idle(s,T=8.):
        sway=keys([(0,0),(1.6,1),(3.6,1),(5.2,-1),(6.9,-1)],T); look=keys([(0,0),(1.1,1.),(2.6,.85),(3.8,-.3),(5.3,-1.),(6.8,-.6)],T); nod=keys([(0,0),(1.4,-1.),(2.9,.5),(4.4,-.6),(6.1,.8)],T); fl=keys([(0,0),(.9,0),(1.15,1),(1.5,-.15),(1.8,.8),(2.2,0),(4.7,0),(4.95,1),(5.35,0),(6.4,0),(6.65,.7),(7.,0)],T)
        cu=keys([(0,0),(2.0,.2),(3.0,1.),(4.1,.9),(5.2,.1),(6.6,.35)],T); u,a=s.u,s.a
        def fn(po,t,sec):
            w=sway(sec); s.breathe(po,TAU*t*2,1.3*a); po.move('Hips',x=.042*w*u*a,z=-.012*u*(1+.4*w*w)); po.add('Hips',r=1.9*w*a,y=.8*w).add('Spine2',r=-.6*w).add('Chest',r=-.9*w,y=-.5*w); s.nk(po,p=1.5*nod(sec),y=(4.5 if s.el else 7)*look(sec)*a); po.add('Head',p=(1.5 if s.el else 3)*nod(sec-.12)*a,y=(3.5 if s.el else 7)*look(sec-.1)*a,r=-1.6*look(sec-.25)*a)
            f=fl(sec); g=fl(sec-.09)
            if s.el: s.ears(po,17*f*a-2,9*g*a); [po.add(b,y=2.6*a*sin(t*2-.045*i)*(.4+i/9)+1.2*look(sec-.05*i),p=-(1.2+.95*i)*cu(sec-.03*i)*(1 if i>3 else -.7)+1.0*sin(t*3-.06*i)) for i,b in enumerate(s.TR)]; po.add('Jaw',p=-.3+.6*sin(t*4))
            else: s.ears(po,10*f*a-2,6*g*a,16*g*a); po.add('Jaw',p=-.7+1.0*sin(t*9),y=1.8*sin(t*9+.25))
            s.swish(po,t,7*a,3,0.); s.swish(po,t,4*a,2,.3); s.blinks(po,sec,(1.95,4.62,4.92,7.3)); 
        return fn
    def to_mouth(s,p0):
        m=s.mod.MOUTH; ax=nrm(np.array(m['ax'],float)); return s.tip_to(np.array(m['path'][0],float)-ax*.030*s.u+[0,.012*s.u,0],ax,p0)
    def tip_to(s,goal,dr,p0):
        """pitches of the trunk that bring its tip to a place and direction, close to a first guess"""
        sk=s.sk; goal=P(np.array(goal,float)); dr=P(nrm(np.array(dr,float))); n=len(s.TR); e=sk.i[s.TR[-1]]
        def res(p):
            W,H=sk.fk({b:pitch(x) for b,x in zip(s.TR,p)}); return np.r_[(H[e]+W[e]@(sk.tail[e]-sk.head[e])-goal)/(.012*s.u),(W[e]@nrm(sk.tail[e]-sk.head[e])-dr)*2.,(p-p0)/22,np.diff(p-p0)/14]
        p=p0.copy()
        for _ in range(25):
            f=res(p); Jm=np.array([(res(p+np.eye(n)[k]*.5)-f)/.5 for k in range(n)]).T; p=p+np.clip(-np.linalg.lstsq(np.r_[Jm,np.eye(n)*.05],np.r_[f,np.zeros(n)],rcond=None)[0],-12,12)
        W,H=sk.fk({b:pitch(x) for b,x in zip(s.TR,p)}); s.pm=p; s.miss=getattr(s,'miss',0)+float(np.linalg.norm(H[e]+W[e]@(sk.tail[e]-sk.head[e])-goal)); return p
    def eat(s,T=6.): # elephant: gather with the trunk, bring it to the mouth, chew
        u0=s.u
        A=np.array([4,4,3,2,0,-2,-6,-12,-17,-20,-20,-16.]); base_f=s.sk.head[s.sk.i['Trunk1']][1]*-1; G=s.tip_to((0,base_f+.10*u0,max(.075*u0,1.25*s.SP['chains']['trunk'][1][-1])),(0,-1.,.10),np.array([12,10,6,0,-5,-9,-13,-17,-20,-22,-22,-20.])); M=s.to_mouth(np.array([10,9,7,0,-14,-34,-48,-46,-30,-14,-5,0.])); C=M+np.array([-6,-4,-2,0,2,4,6,6,4,2,0,0.]); Zr=np.zeros(12); d=keys([(0,Zr+A*.6),(.7,A),(1.25,G),(1.75,G*1.02),(2.35,.5*(G+M)),(2.80,M),(3.25,M),(3.65,C*.86),(4.5,A*.35)],T); hd=keys([(0,-1),(.8,-5),(1.6,-6),(2.7,5),(3.3,5),(4.4,0)],T); jw=keys([(0,0),(2.2,0),(2.65,1),(3.1,1),(3.45,.0)],T); ch=keys([(0,1.),(1.5,.6),(2.2,0),(3.4,0),(3.7,1)],T); u,a=s.u,s.a
        def fn(po,t,sec):
            po.side=-1.; s.breathe(po,TAU*t*2,1.2); po.move('Hips',z=-.012*u,x=.018*u*sin(t)); po.add('Hips',r=1.*sin(t)); s.trunk(po,d(sec)); fr=1-jw(sec); [po.add(b,y=1.8*fr*sin(t*2-.05*i)) for i,b in enumerate(s.TR)]; s.nk(po,p=hd(sec)*.7,y=1.5*sin(t)); po.add('Head',p=hd(sec-.1)*.8).add('Jaw',p=-15*jw(sec)-ch(sec)*(1.8+1.8*np.sin(TAU*sec/.75)),y=ch(sec)*2.2*np.cos(TAU*sec/.75)); s.ears(po,7*a*sin(2*t)-2,4*a*sin(2*t-.12)); s.swish(po,t,7*a,2); s.blinks(po,sec,(.9,3.0,5.1))
        return fn
    def graze_pose(s,po):
        u=s.u; po.move('Hips',f=-.02*u,z=(-.085 if s.toon else -.040)*u); po.add('Hips',p=-3.5 if s.toon else -2.2).add('Chest',p=-9 if s.toon else -8); po.foot('F_L',f=.17*u); po.foot('F_R',f=-.13*u)
        if s.toon: po.move('Neck1',f=.06*u)
    def graze(s,T=6.): # buffalo: head down, tearing grass
        mv=keys([(0,0),(1.2,1.),(2.4,.3),(3.7,-1.),(5.,-.5)],T); u,a=s.u,s.a; i=s.sk.i['Head']; d=P(s.sk.tail[i]-s.sk.head[i]); a0=np.degrees(np.arctan2(d[2],d[1])); base_=(-3.5-9) if s.toon else (-2.2-8); face=-54 if s.toon else -62
        lo,hi=-95.,10.
        for _ in range(12):
            N=(lo+hi)/2; q=Pose(); q.move('Hips',z=-s.drop); s.graze_pose(q); q.add('Neck1',p=N*.56).add('Neck2',p=N*.44).add('Head',p=face-a0-base_-N); lo,hi=(lo,N) if s.low(q,['Head','Jaw'])>.006*u else (N,hi)
        D=(N*.56,N*.44,face-a0-base_-N); s.gz=(N,D[2])
        def fn(po,t,sec):
            pl=max(0,np.sin(TAU*sec/1.0))**2; s.breathe(po,TAU*t*2,.6); s.graze_pose(po); po.add('Neck1',p=D[0]+1.2*pl,y=5*mv(sec)).add('Neck2',p=D[1]+1.8*pl,y=6*mv(sec-.05)).add('Head',p=D[2]+3.0*pl,y=3*mv(sec-.1),r=-2.5*mv(sec-.12)).add('Jaw',p=-2.6+2.6*np.sin(TAU*sec/.5),y=2.0*np.cos(TAU*sec/.5)); f=max(0,sin(sec/3.))**6; s.ears(po,12*f*sin(sec*4)-4,5*f*sin(sec*4-.1),10*f*sin(sec*4-.05)); s.swish(po,t,8*a,3); s.swish(po,t,4,2,.2); s.blinks(po,sec,(1.6,4.4))
        return fn
    def call(s): # trumpet / bellow
        T=3.; e=keys([(0,0),(.35,-.22),(.95,1),(1.95,1),(2.45,.05),(2.6,0),(3.,0)]); m=keys([(0,0),(.55,0),(.95,1),(1.95,.85),(2.35,0),(3.,0)]); u,a=s.u,s.a; UP=np.array([27,30,30,26,20,14,9,6,6,9,12,12.])
        def fn(po,t,sec):
            k=e(sec); v=m(sec); tr=v*sin(sec*9)*.5; pu=v*sin(sec*4.5); po.move('Hips',f=-.075*k*u,z=(-.02-.03*k)*u); po.add('Hips',p=3.6*k+.35*pu).add('Spine2',p=1.2*k).add('Chest',p=3.6*k-1.1*pu); s.nk(po,p=(9 if s.el else 24)*k); po.add('Head',p=(11 if s.el else 17)*k+tr,y=2.5*v*sin(sec*1.1)).add('Jaw',p=-(17 if s.el else 13)*v)
            if s.el: [po.add(b,p=UP[i]*e(sec-.035*i if sec>.0 else 0)+1.2*v*sin(sec*4-.1*i),y=1.5*v*sin(sec*2-.08*i)) for i,b in enumerate(s.TR)]; s.ears(po,34*e(sec-.05)+4*v*sin(sec*3),6*e(sec-.12))
            else: s.ears(po,-16*k,0,10*k)
            s.swish(po,t,6*np.sin(np.pi*t)*a,2); [po.add(b,p=-5*k) for b in s.TL[:3]]; s.blink(po,.45*v)
        return fn,T
    def attack(s):
        """wind up, lunge with a planted step, overshoot, recover. Elephant: tusks up from below, trunk rolled away under the chin. Buffalo: horns level, then a hooking twist"""
        T=1.7 if s.el else 1.35; q=T/1.7; bk=keys([(0,0),(.42*q,-.62),(.58*q,-.62),(.84*q,1.62),(.98*q,1.42),(1.14*q,1.5),(T,0)]); dn=keys([(0,0),(.42*q,.6),(.72*q,1.),(.90*q,.35),(1.1*q,.5),(T,0)]); st=keys([(0,0),(.52*q,0),(.84*q,1),(1.18*q,1),(1.52*q,0),(T,0)]); lf=keys([(0,0),(.48*q,0),(.68*q,1),(.84*q,0),(1.18*q,0),(1.36*q,.6),(1.52*q,0),(T,0)]); tw=keys([(0,0),(.62*q,-.35),(.95*q,1.05),(1.04*q,.85),(1.2*q,.7),(T,0)]); u,a=s.u,s.a
        hd=keys([(0,0),(.42*q,-.8),(.66*q,-.92),(.90*q,1.3),(1.0*q,1.),(1.14*q,1.1),(T,0)]) if s.el else keys([(0,0),(.42*q,-.85),(.74*q,-1.1),(.96*q,.42),(1.08*q,.25),(1.2*q,.32),(T,0)]); rl=keys([(0,0),(.40*q,1),(1.12*q,1),(1.52*q,.12),(T,0)]); er=keys([(0,0),(.4*q,1),(1.1*q,1),(T,0)]); R=np.array([27,23,18,8,-10,-25,-32,-34,-32,-30,-28,-20.])*(1. if not s.toon else .97)
        def fn(po,t,sec):
            po.side=-1.; b=bk(sec); h=hd(sec); d=dn(sec); po.move('Hips',f=(.150 if s.el else .20)*b*u,z=(-.060*d-.012)*u); po.add('Hips',p=-3.2*d+1.2*max(0,b)*(1-d),r=1.5*tw(sec)).add('Spine2',p=1.2*h).add('Chest',p=(3 if s.el else 2)*h-3.5*d,r=(0 if s.el else -2)*tw(sec)); s.nk(po,p=(9 if s.el else 34)*h,y=5*tw(sec)); po.add('Head',p=(13 if s.el else 26)*h,r=-(9 if s.el else 20)*tw(sec),y=0 if s.el else 9*tw(sec)).add('Jaw',p=-4*max(0,h) if s.el else 0)
            if s.el: [po.add(b_,p=R[i]*rl(sec-.018*i)) for i,b_ in enumerate(s.TR)]; s.ears(po,28*er(sec),5*b)
            else: s.ears(po,-20*np.clip(er(sec),0,1),0,6*h)
            po.foot('F_L',f=(.42 if s.el else .40)*u*st(sec),z=.12*u*lf(sec),pit=-18*lf(sec),flex=-32*lf(sec),toe=0 if lf(sec)>.02 else None); s.swish(po,t,9*np.sin(np.pi*t),2); [po.add(b_,p=-5*er(sec)*(1-i*.2)) for i,b_ in enumerate(s.TL)]; s.blink(po,.35*np.clip(-h,0,1))
        return fn,T
    def hit(s):
        """short double recoil with a small catching step"""
        T=.95 if s.el else .75; q=T/.95; k=keys([(0,0),(.10*q,1),(.24*q,.52),(.36*q,.66),(.60*q,-.10),(.78*q,.02),(T,0)]); lf=keys([(0,0),(.08*q,0),(.20*q,1),(.32*q,0),(.58*q,0),(.70*q,.6),(.82*q,0),(T,0)]); st=keys([(0,0),(.08*q,0),(.32*q,1),(.58*q,1),(.82*q,0),(T,0)]); u,a=s.u,s.a
        def fn(po,t,sec):
            e=k(sec); g=k(sec-.035); po.move('Hips',f=-.10*e*u*a,x=.06*e*u,z=-.05*abs(e)*u); po.add('Hips',r=-3.5*e*a,p=-1.5*e,y=-2*e).add('Chest',r=-2.5*g,y=-3*g); s.nk(po,p=7*g,y=-13*e*a); po.add('Head',p=5*k(sec-.05)*a,y=-9*g*a,r=7*g).add('Jaw',p=-8*max(0,g)); s.ears(po,-14*e,-8*g,8*g if not s.el else 0); [po.add(b,y=5*k(sec-.015*i)*a,p=4*k(sec-.022*i)) for i,b in enumerate(s.TR)]; [po.add(b,y=6*k(sec-.02*i)) for i,b in enumerate(s.TL)]; s.blink(po,max(0,e)*1.1)
            po.foot('F_L',x=.13*u*st(sec),f=-.06*u*st(sec),z=.05*u*lf(sec),pit=-8*lf(sec),flex=-18*lf(sec),toe=0 if lf(sec)>.02 else None)
        return fn,T
    def death(s):
        """the forelegs buckle, the body tips on to its left side, bounces a little; head and upper legs follow and settle"""
        T=3.6; D=dict(s.DIE); u=s.u; drop=keys([(0,0),(.16,-.07),(.52,.45),(.92,1),(1.12,.95),(1.55,.35),(T,.35)]); ro=keys([(0,0),(.45,0),(.82,.07),(1.12,.26),(1.40,.68),(1.62,1.),(1.75,.962),(1.90,1.),(T,1)]); lg=lambda x: S01((x-1.02)/.72); hd=keys([(0,0),(.35,.7),(1.0,.35),(1.86,1),(1.99,.93),(2.14,1),(T,1)]); lim=keys([(0,0),(1.3,.25),(2.3,1),(T,1)]); fly=keys([(0,0),(1.30,0),(1.70,1.),(2.12,-.10),(2.42,.04),(2.62,0),(T,0)]); buk=keys([(0,0),(.22,0),(.95,1.),(T,1.)])
        def fn(po,t,sec):
            d,r,h,q,bu=drop(sec),ro(sec),hd(sec),lim(sec),buk(sec); rh=np.radians(D['roll']*r); po.move('Hips',x=D['x']*u*np.sin(rh),z=-D['drop']*d*u+D['h']*u*(np.cos(rh)-1),f=-.06*u*d); po.add('Hips',r=D['roll']*r,p=-D['bow']*d*(1-r)).add('Chest',p=-4*d*(1-r),y=D['bend']*r*.4).add('Spine2',y=D['bend']*r*.3); s.nk(po,p=5*h*(1-r)+D['neck'][1]*r,y=D['neck'][0]*h*r,r=D['neck'][2]*r); po.add('Head',p=3*h*(1-r)+D['head'][1]*r,y=D['head'][0]*h*r,r=D['head'][2]*r).add('Jaw',p=-5*q)
            kk={'L':lg(sec),'R':lg(sec+.16)}
            for leg in LEGS: k=kk[leg[-1]]; o=D[leg]; F=leg[0]=='F'; w=fly(sec)*(1 if leg[-1]=='R' else 0); po.foot(leg,f=-D['kneel'][2]*u*S01((bu-.15)/.85)*(1-k) if F else 0,pit=(-D['kneel'][0]*bu if F else -14*d)*(1-k),flex=(-D['kneel'][1]*bu if F else 0)*(1-k)); po.feet[leg]['loc']=(k,tuple((np.array(o[:3])+[-.26*w,.05*w,0])*u),o[3]-10*w); po.feet[leg]['flex']+=o[4]*k; po.feet[leg]['toe']=(-po.feet[leg]['pit'] if k<.02 else 0)
            for i,b in enumerate(s.TR): po.add(b,p=D['tr'][0]*r*(.3+i/12)+2*d*(1-r)+(7*r*np.sin(i*.75+.4) if i>2 else 0),y=D['tr'][1]*r*(1 if i>1 else .4)); po.add(b,p=(0,0,2,4,6,8,8,8,6,4,2,0)[i]*S01(sec/.8)*(1-.6*r))
            for i,b in enumerate(s.TL): po.add(b,y=D['tail']*r+6*fly(sec-.03*i),p=2*r)
            s.ears(po,D['ear'][0]*r-6*d*(1-r)+16*fly(sec-.05),D['ear'][1]*r)
            if not s.el: po.add('Ear1_L',r=20*r)
            s.blink(po,max(q,.35*d)*1.08)
        BODY=['Hips','Spine1','Spine2','Chest','Scapula_L','Scapula_R']; HEAD=['Head','Jaw','Eye_L','Eye_R','LidUp_L','LidLow_L']+s.neck
        fn0=s.sink(fn); lift={}; turnup={}; feet={}; up=lambda q,m,r: (s.nk(q,p=.6*m*cos(D['roll']*r/360),y=-.6*m*sin(D['roll']*r/360)),q.add('Head',p=.4*m*cos(D['roll']*r/360),y=-.4*m*sin(D['roll']*r/360)))
        def fn(po,t,sec):
            fn0(po,t,sec); po.fall={'trunk':lg(sec-.25),'tail':lg(sec-.25)}; k=round(sec*FPS)
            if k not in lift: g=-.030*u*S01((ro(sec)-.4)/.6)-s.low(po,BODY) if ro(sec)>.02 else 0.; lift[k]=max(0.,g)+min(0.,g)*S01((ro(sec)-.45)/.4)
            po.move('Hips',z=lift[k])
            # the head must not dive through the ground on the way down: lift it with the neck, against the direction the body leans
            if k not in turnup:
                a,b=0.,0.
                if ro(sec)>.02 and s.low(po,HEAD)<-.017*u:
                    b=70.
                    for _ in range(8):
                        m=(a+b)/2; q=Pose(); q.e=dict(po.e); q.T=dict(po.T); q.feet=po.feet; q.R=po.R; up(q,m,ro(sec)); a,b=(a,m) if s.low(q,HEAD)>-.015*u else (m,b)
                turnup[k]=(a+b)/2
            up(po,turnup[k],ro(sec))
            # nor the feet: hold each one just above the ground
            if k not in feet:
                feet[k]={}
                for leg in LEGS:
                    bn=[x+leg[1:] for x in (('FrontFoot','FrontToe') if leg[0]=='F' else ('HindFoot','HindToe'))]; r=0.
                    if ro(sec)>.02 and leg in po.feet:
                        for _ in range(3):
                            po.feet[leg]['raise']=r; e=-.003*u-s.low(po,bn)
                            if e<=0: break
                            r+=e*1.05
                    feet[k][leg]=r
            for leg,r in feet[k].items():
                if leg in po.feet: po.feet[leg]['raise']=r
        # settle: lower the body on to the ground, then the head, the ear and the lower legs until each one just touches
        def at(): po=Pose(); lift.clear(); turnup.clear(); feet.clear(); feet[round(T*FPS)]={}; turnup[round(T*FPS)]=0.; fn(po,1.,T); return po
        def root(set_,bones,a,b,goal,n=9):
            for _ in range(n): m=(a+b)/2; set_(m); a,b=(m,b) if s.low(at(),bones)>goal else (a,m)
            set_((a+b)/2)
        at()
        for _ in range(2):
            root(lambda y: D.__setitem__('neck',(y,)+tuple(D['neck'][1:])),HEAD,-40.,46.,-.012*u)
            if not s.el: root(lambda y: D.__setitem__('head',(y,)+tuple(D['head'][1:])),['Jaw'],-30.,34.,-.006*u); root(lambda y: D.__setitem__('neck',(y,)+tuple(D['neck'][1:])),HEAD,-40.,46.,-.012*u)
            for leg,bn in (('F_L',['Forearm_L','Hand_L','FrontFoot_L','FrontToe_L']),('H_L',['Shin_L','Hock_L','HindFoot_L','HindToe_L'])): root(lambda y,leg=leg: D.__setitem__(leg,(-y,)+tuple(D[leg][1:])),bn,.5,-.1,-.004*u)
        if s.toon and not s.el: root(lambda y: D.__setitem__('head',(y,)+tuple(D['head'][1:])),['Head','Jaw'],-30.,75.,-.006*u)   # the thick neck lies first, the head nods down after it
        best=max(np.arange(-60,61,6.),key=lambda y: (D.__setitem__('ear',(y,D['ear'][1])),min(0,s.low(at(),['Ear2_L','Ear3_L'])+.004)-abs(y)*2e-5)[1]); D['ear']=(best,D['ear'][1]); lift.clear(); turnup.clear(); feet.clear(); N=round(T*FPS)
        for k in range(N+1): fn(Pose(),k/N,k/FPS)
        for leg in LEGS:     # ease the lifting of the feet in and out
            r=np.array([feet[k][leg] for k in range(N+1)]); r=np.max([np.pad(r,4,'edge')[i:i+N+1] for i in range(9)],0)
            for _ in range(3): r=np.mean([np.pad(r,2,'edge')[i:i+N+1] for i in range(5)],0)
            for k in range(N+1): feet[k][leg]=float(r[k])
        return fn,T
    def clips(s):
        C={}; put=lambda n,sec,loop,fn,sp=0.: C.__setitem__(n,(sec,loop,fn,sp))
        if s.el:
            u=s.u; W=dict(duty=.68,step=(1.02 if s.toon else 1.20)*u,off=OFF,liftF=.17*u,liftH=.10*u,toeF=32,toeH=28,landF=5,landH=4,flexF=-52,flexH=-14,narrowF=.05*u,narrowH=.03*u,midF=.02*u,midH=.0,drag=12); Rn=dict(duty=.40 if s.toon else .47,step=(1.02 if s.toon else 1.32)*u,off=dict(H_L=0.,F_L=.22,H_R=.5,F_R=.72),liftF=.26*u,liftH=.17*u,toeF=42,toeH=38,landF=7,landH=5,flexF=-70,flexH=-20,narrowF=.08*u,narrowH=.05*u,midF=.05*u,midH=.03*u,drag=14)
            wt,rt=(1.7,.93) if not s.toon else (1.1,.67); put('Idle',8.,True,s.sink(s.idle())); W,fw=s.fit(W,lambda G: s.locomote(G,1.,-.080)); Rn,fr=s.fit(Rn,lambda G: s.locomote(G,1.5,-.135,spread=22,J=1.,tail=9)); put('Walk',wt,True,fw,speed(W,wt)); put('Run',rt,True,fr,speed(Rn,rt)); put('Eat',6.,True,s.sink(s.eat()))
        else:
            u=s.u; W=dict(duty=.64,step=.80*u,off=OFF,liftF=.12*u,liftH=.09*u,toeF=30,toeH=30,landF=3,landH=3,flexF=-58,flexH=30,narrowF=.03*u,narrowH=.03*u,midF=.02*u,midH=.03*u,drag=26); Gp=dict(duty=.31,step=.86*u,off=dict(H_L=0.,H_R=.11,F_L=.43,F_R=.55),liftF=.22*u,liftH=.19*u,toeF=38,toeH=38,landF=4,landH=4,flexF=-88,flexH=40,narrowF=.03*u,narrowH=.03*u,midF=.06*u,midH=.08*u,drag=36,peak=.45)
            wt,rt=(1.27,.57) if not s.toon else (.93,.50); put('Idle',8.,True,s.sink(s.idle())); W,fw=s.fit(W,lambda G: s.locomote(G,1.15,-.030,up=.012)); Gp,fr=s.fit(Gp,s.gallop); put('Walk',wt,True,fw,speed(W,wt)); put('Run',rt,True,fr,speed(Gp,rt)); put('Graze',6.,True,s.sink(s.graze()))
        fn,T=s.call(); put('Trumpet' if s.el else 'Bellow',T,False,s.sink(fn)); fn,T=s.attack(); put('Attack',T,False,s.sink(fn)); fn,T=s.hit(); put('Hit',T,False,s.sink(fn)); fn,T=s.death(); put('Death',T,False,fn); return C
    @property
    def DIE(s):
        """how the body lies: feet = offsets from their places under the body (left/forward/up in units of leg length), pitch of the foot, bend of the wrist or hock"""
        if s.el: return dict(x=.62,h=1.0,drop=.15,bow=13.5,kneel=(78,72,.30),roll=86,bend=3,neck=(10,2,0),head=(7,4,0),tr=(-2.5,2.5),tail=3,ear=(-4,-3),F_L=(-.04,.34,.12,-8,-16),F_R=(.26,.02,.16,-14,-40),H_L=(-.04,-.26,.12,10,-8),H_R=(.22,.10,.16,4,-18))
        return dict(x=.36,h=1.0,drop=.17,bow=13,kneel=(80,92,.30),roll=86,bend=3,neck=(15,2,-26),head=(9,4,-24),tr=(0,0),tail=4,ear=(-6,-4),F_L=(-.04,.26,.14,-18,-26),F_R=(.22,.00,.18,-28,-62),H_L=(-.04,-.24,.10,4,14),H_R=(.20,.06,.16,-4,34))
