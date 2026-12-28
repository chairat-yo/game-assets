"""Clips of the dogs and cats. Every clip is a function of time that sets bone angles and places for the feet; the legs are then
solved for the proportions of the breed, so planted feet stay where they are on a dachshund as well as on a wolfhound.
Units: withers heights and degrees."""
import numpy as np,math
from .shape import P,nrm
from . import rig
from .rig import euler,pitch,yaw,roll,leg_ik,to_quat,rotvec,SPINE,FL,HL,eyeaxes,axrot,tongue
TAU=2*np.pi; sin=lambda x: np.sin(TAU*x); cos=lambda x: np.cos(TAU*x); FPS=30
S01=lambda x,a=0.,b=1.: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
LEGS=('F_L','F_R','H_L','H_R')
def matvec(R):
    """rotation matrix -> rotation vector in radians, the inverse of rotvec"""
    q=to_quat(R); q=q if q[0]>=0 else -q; n=math.sqrt(q[1:]@q[1:]); return np.zeros(3) if n<1e-9 else q[1:]/n*2*np.arctan2(n,q[0])
def bump(t,a,b,c,d): return S01(t,a,b)*(1-S01(t,c,d))          # up between a and b, down between c and d
class Pose:
    def __init__(s): s.e={}; s.T={}; s.feet={k:dict(d=(0,0,0),pit=0.,flex=0.,yaw=0.) for k in LEGS}; s.lay=0.
    def add(s,b,p=0,y=0,r=0): a=s.e.get(b,(0,0,0)); s.e[b]=(a[0]+p,a[1]+y,a[2]+r); return s
    def move(s,b,x=0,f=0,z=0): s.T[b]=s.T.get(b,np.zeros(3))+P(np.array([x,f,z],float)); return s
    def foot(s,k,x=0,f=0,z=0,pit=0,flex=0,yaw=0,d=None,**kw):
        """place of a foot as an offset from where it stands. at, aw: bone it rides on and how much; ad: offset, or ap: place, both in the standing animal"""
        s.feet[k]=dict(kw,d=(x,f,z) if d is None else d,pit=pit,flex=flex,yaw=yaw); return s
    def mix(s,a,b,u):
        """this pose becomes a at u=0 and b at u=1"""
        l=lambda x,y: tuple((1-u)*np.asarray(x,float)+u*np.asarray(y,float)); O=(0,0,0)
        for k in set(a.e)|set(b.e): s.e[k]=l(a.e.get(k,O),b.e.get(k,O))
        for k in set(a.T)|set(b.T): s.T[k]=np.array(l(a.T.get(k,O),b.T.get(k,O)))
        for g in LEGS:
            x,y=a.feet[g],b.feet[g]; n=dict(d=l(x['d'],y['d']),**{q:(1-u)*x[q]+u*y[q] for q in('pit','flex','yaw')}); w=[z.get('aw',0.) for z in (x,y)]
            if max(w)>0: r=y if w[1]>=w[0] else x; n.update(at=r['at'],aw=(1-u)*w[0]+u*w[1],ad=l(x['ad'],y['ad']) if min(w)>0 else r['ad'])
            s.feet[g]=n
        return s
    def spread(s,bones,p=0,y=0,r=0,w=None):
        w=w or [1/len(bones)]*len(bones)
        for b,k in zip(bones,w): s.add(b,p*k,y*k,r*k)
        return s
class Mover:
    """a breed ready to move"""
    def __init__(s,sk,d,skin=None):
        """skin: (vertices, bones, weights) of the cage; with it the body can feel the floor"""
        s.sk=sk; s.d=d; s.cat=d.cat; s.toon=False; i=sk.i; s.L=d.L; s.k=d.p['PAW']; s.leg=d.L/.5; H=lambda b: sk.head[i[b]]; s.tl=np.linalg.norm(sk.tail[i['Paw_L']]-H('Paw_L')); s.zj=H('Paw_L')[2]; s.sh=H('UpperArm_L')[2]; s.hip=H('Hips')[2]; s.hf=-H('Hips')[1]; s.cf=-H('Chest')[1]; s.tails=[f'Tail{j}' for j in range(1,6)]; s.up=d.p['TAIL'] in('up','sickle','curl','dcurl','roll','plume','catup','ring','dock','flag'); s.short=float(np.clip((.42-d.L)/.10,0,1)); s.prick=d.p['EAR'] in('prick','wide','bat','crop','cat','curl','semi')
        s.skin=None; s.lt=0.; s.er=.05; s.tr=np.interp(np.linspace(0,1,6),np.linspace(0,1,len(d.tailcurve(True))),np.array(d.tailcurve(True))[:,3])*1.04+.004
        if skin is not None:
            v,ix,w,th=skin; on=lambda names: (w*np.isin(ix,[i[b] for b in names])).sum(1); T_=on(s.tails); G_=on([b+g for g in('_L','_R') for b in FL+HL]); P_=on([b+g for g in('_L','_R') for b in('Paw','HindPaw','Hand')]); E_=on(['Head','Jaw']); X_=on(['Ear1_L','Ear1_R','Ear2_L','Ear2_R']); N_=E_+X_+on(['Neck1','Neck2'])
            s.tr=s.tr+(float(np.median(th[T_>.6])) if (T_>.6).any() else 0.); s.lt=float(np.median(th[(G_>.6)&(P_<.3)&(v[:,2]<.30)])); e_=(on(['UpperArm_L'])>.2)&(on(['Forearm_L'])>.2); s.er=float(np.percentile(np.linalg.norm(v[e_]-H('Forearm_L'),axis=1),60)) if e_.any() else .05      # how thick the elbow is
            s.skin=[(v[q].astype(float),ix[q],w[q].astype(float)) for q in (np.nonzero((T_<.5)&(G_<.35))[0][::2],np.nonzero((G_>=.35)&(P_<.3))[0][::2],np.nonzero((T_<.5)&(G_<.35)&(N_<.3))[0][::2],np.nonzero(E_>.5)[0][::2],np.nonzero(X_>.3)[0][::2])]
        a,b,L=eyeaxes(d.eye); o1,o2=float(d.eye['open'][1]),float(d.eye['open'][2]); flat=(not d.cat)*S01(.30-d.p['MZ'],0.,.08); s.lidr=(o1,o2,1.02+.16*flat,1.+.10*flat); s.lidax={}      # the angles that shut this eye, and the axis through its corners
        for g,x in (('_L',1.),('_R',-1.)): q=lambda v: np.array([v[0]*x,v[1],v[2]]); s.lidax[g]=q(a)*np.sign((axrot(q(a),10)@P(q(L)))@P(q(b)))
        s.sit=None; s.sit=s.solve_sit(); s.lie=s.solve_lie()
    def lowest(s,R,T,legs=False):
        """height of the lowest point of 0 the trunk and head, 1 the legs above the paws, 2 the trunk alone, 3 the head alone, 4 the ears"""
        W,H=s.sk.fk(R,T); a=W[:,2,:]; t=H[:,2]-(a*s.sk.head).sum(1); v,ix,w=s.skin[int(legs)]; return float(((np.einsum('nkj,nj->nk',a[ix],v)+t[ix])*w).sum(1).min())
    def tail_floor(s,R,W,H):
        """a hanging tail bends along the ground instead of going through it"""
        i=s.sk.i; bk=-(W[i['Hips']]@P(np.array([0,1.,0]))); Wp=W[i['Hips']]; h=H[i['Tail1']].copy(); hit=False
        for j,b in enumerate(s.tails):
            r=R.get(b); Wb=Wp if r is None else Wp@r; q=s.sk.tail[i[b]]-s.sk.head[i[b]]; L=np.linalg.norm(q); u=Wb@q/L; need=(s.tr[j+1]-h[2])/L
            if u[2]<need and h[2]<.6:
                z=min(need,.96); o=np.array([u[0]+.12*bk[0],u[1]+.12*bk[1]]); o=o/max(np.hypot(*o),1e-9)*np.sqrt(1-z*z); n=np.array([o[0],o[1],z]); ax=np.cross(u,n); c=float(u@n); K_=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); Wb=(np.eye(3)+K_+K_@K_/(1+max(c,-.95)))@Wb; R[b]=Wp.T@Wb; hit=True
            h=h+Wb@q; Wp=Wb
        return hit
    def solve(s,po):
        """pose -> rotation per bone, translations and by how much each foot misses"""
        sk=s.sk; R={k:(euler(*v) if k[:3]!='Lid' else axrot(s.lidax[k[-2:]],v[0])) for k,v in po.e.items()}; miss={}
        for k in LEGS[:2]:
            sd=k[1:]; R['Scapula'+sd]=pitch(float(np.clip(po.feet[k]['d'][1]*42/max(s.leg,.4),-20,20)))@R.get('Scapula'+sd,np.eye(3))
        W,H=sk.fk(R,po.T); s.tail_floor(R,W,H)
        for k in LEGS:
            f=po.feet[k]; sd=k[1:]; up,lo,ha,fo=[b+sd for b in (FL if k[0]=='F' else HL)]; j=sk.head[sk.i[fo]]; Rf=yaw(f['yaw'])@pitch(f['pit']); d=np.array(f['d'],float); tip=j+np.array([0,-s.tl,-s.zj+.006])
            tgt=tip+Rf@(j-tip)+P(d) if f['pit']<0 else j+P(d)
            if f.get('aw',0)>0:
                bi=sk.i[f['at']]; j2=P(np.array(f['ap'],float)) if 'ap' in f else j+P(np.array(f['ad'],float)); w_=f['aw']; tgt=tgt*(1-w_)+(H[bi]+W[bi]@(j2-sk.head[bi]))*w_; Rf=rotvec(w_*matvec(W[bi]@Rf@Rf.T))@Rf
            low=min((Rf@(tip-j))[2],-s.zj*.8 if abs(f['pit'])<60 and not f.get('aw') else -.030*s.k); tgt=tgt.copy(); tgt[2]=max(tgt[2],-low+.004)
            b=sk.i['Chest' if k[0]=='F' else 'Hips']; p0=np.array([0,1. if k[0]=='F' else -1.,0]); miss[k]=leg_ik(sk,W,H,R,up,lo,ha,fo,tgt,f['flex'],Rf,W[b],p0,f.get('bend'),f.get('aw',0),(max(.056+s.lt*.6,min(s.er,.11)+.004)-3.*max(0.,abs(W[b][2,0])-.2)-9.*max(0.,.2-W[b][2,2]) if k[0]=='F' else 0.))
        return R,po.T,miss
    def settle(s,po,tries=3):
        """solve, and lift the body where it would sink into the floor"""
        for n in range(tries):
            R,T,m=s.solve(po)
            if s.skin is None: break
            a,b=s.lowest(R,T),s.lowest(R,T,True); s.deep=(a,b); z=min(a+.003,b+.012)      # the trunk stays on the ground, an elbow or a hock may press into it a little
            if z>-.0015 or n==tries-1: break
            po.move('Hips',z=-z)
        return R,T,m
    def joints(s,po): R,T,m=s.solve(po); W,H=s.sk.fk(R,T); return {b:H[i] for b,i in s.sk.i.items()},m
    # ------------------------------------------------------------ resting postures, solved for the proportions
    def solve_sit(s,hz=None,again=2):
        """tilt and place of the pelvis with the rump on the ground, the front feet where they were and the front legs nearly straight"""
        d=s.d; H=s.sk.head; i=s.sk.i; hz=.205*d.t+.012 if hz is None else hz; sh=H[i['UpperArm_L']]; A=-sh[1]-s.hf; B=sh[2]-s.hip; want=sh[2]*.985; rb=34. if s.cat else 0.; th=min(np.linspace(0,62,125),key=lambda a: abs(hz+A*np.sin(np.radians(a))+B*np.cos(np.radians(a))-want)); r=np.radians(th); df=-sh[1]-.012-(s.hf+A*np.cos(r)-B*np.sin(r)); q=dict(dz=hz-s.hip,df=df,th=th,ff=0.,hx=60.,rb=rb); bh=None; h0=-H[i['HindPaw_L']][1]
        if rb:      # a cat sits up with a round back: find the tilt again with the bent spine
            best=(9,)
            for a in np.linspace(10,84,75):
                s.sit=dict(q,th=a,df=0.); po=s.sitpose(Pose()); W_,H_=s.sk.fk({k:euler(*v) for k,v in po.e.items()},po.T); u=H_[i['UpperArm_L']]; best=min(best,(abs(u[2]-want),a,-sh[1]+u[1]-.012))
            q.update(th=best[1],df=best[2])
        for f in np.linspace(.30,.56,10)*s.d.t:
            for fl in np.linspace(40,125,14):
                po=Pose(); s.sit=dict(q,ff=f,hx=fl); s.sitpose(po); J,m=s.joints(po); h=J['Hock_L'][2]; kn=J['Shin_L']; h-=s.lt*.8; c=abs(h-.050)*2+max(0,.02-h)*3+m['H_L']*2+abs(-kn[1]-.05*s.d.t+J['HindPaw_L'][1])*.12+max(0,.13*s.d.t-kn[2])*2; bh=min(bh or (9,0,0),(c,f,fl))
        s.sit=dict(q,ff=bh[1],hx=bh[2])
        if s.skin is not None and again: R,T_,_=s.solve(s.sitpose(Pose())); return s.solve_sit(hz-s.lowest(R,T_)-.004,again-1)      # rump exactly on the ground
        return s.sit
    def sitpose(s,po,k=1.):
        q=s.sit; th=q['th']*k; po.move('Hips',f=q['df']*k,z=q['dz']*k); rb=q.get('rb',0.)*k; po.add('Hips',p=th+rb*.45); po.spread(('Spine1','Spine2'),p=th*.10-rb*.70); po.add('Chest',p=-th*.10-rb*.30); po.spread(('Neck1','Neck2','Head'),p=-th*.92+rb*.55,w=(.16,.28,.56)); po.add('Tail1',p=-th*(1.05 if not s.up else .25))
        for g in LEGS[2:]: x=.040*(1 if g[-1]=='L' else -1); po.foot(g,x=x*k,f=q['ff']*k,flex=q['hx']*k)
        return po
    def solve_lie(s):
        """how far the trunk sinks, and where the feet go, until the brisket lies on the ground"""
        d=s.d; dz=-(d.L-.022-.030); best=None
        if s.skin is not None:
            for _ in range(2): po=Pose(); po.move('Hips',z=dz); R,T_,_m=s.solve(po); dz-=min(s.lowest(R,T_)+.004,s.lowest(R,T_,True)+.022)
        for f in np.linspace(.05,.55,21)*s.leg:
            po=Pose(); po.move('Hips',z=dz); po.foot('F_L',f=f,flex=0); H,_=s.joints(po); e=H['Forearm_L'][2]-s.lt*.8; c=abs(e-.062)+max(0,.045-e)*3; best=min(best or (9,0),(c,f))
        bh=None
        for f in np.linspace(.0,.36,10)*s.d.t:
            for fl in np.linspace(20,110,16):
                po=Pose(); po.move('Hips',z=dz); po.foot('H_L',x=.05,f=f,flex=fl); H,m=s.joints(po); h=H['Hock_L'][2]-s.lt*.8; c=abs(h-.045)+max(0,.02-h)*3+m['H_L']*2+abs(f-.16*s.d.t)*.05; bh=min(bh or (9,0,0),(c,f,fl))
        return dict(dz=dz,ff=best[1],hf=bh[1],hx=bh[2])
    def liepose(s,po,k=1.):
        q=s.lie; po.move('Hips',z=q['dz']*k)
        for g in LEGS: x=1 if g[-1]=='L' else -1; po.foot(g,x=.012*x*k,f=q['ff']*k) if g[0]=='F' else po.foot(g,x=.055*x*k,f=q['hf']*k,flex=q['hx']*k)
        po.add('Tail1',p=(-20 if not s.up else 0)*k); return po
    # ------------------------------------------------------------ small life
    def breathe(s,po,t,n=1.,k=1.): b=sin(n*t); po.move('Hips',z=.0022*b*k); po.add('Chest',p=.5*b*k); po.spread(('Neck1','Neck2'),p=-.5*b*k); return po
    def blink(s,po,t,at):
        return s.lids(po,max(bump(t,a,a+.012,a+.020,a+.040) for a in at))
    def smile(s,po,c): [ (po.add('LidUp'+g,p=-abs(c)**1.5*s.lidh[0]),po.add('LidLow'+g,p=min(1.,c*1.1)*s.lidh[1])) for g in ('_L','_R') ]; return po      # eyes closed with pleasure: the lower lid comes up, so the line arches
    lidk=property(lambda s: s.shut(.27)); lidh=property(lambda s: s.shut(.74))      # shut low, as in a blink, or high, as in a smile
    def shut(s,at):
        """how far the upper and the lower lid turn to meet at this height of the opening (0 below, 1 above)"""
        o1,o2,k1,k2=s.lidr; m_=o2+at*(o1-o2); k=.08 if s.toon and not s.cat else 0.; return (o1-m_)*(k1+k),(m_-o2)*(k2+k)
    def asleep(s,po,c):
        """shut for longer: the lids meet high enough to stay out of the shade of the brow"""
        a,b=s.shut(.74 if s.cat else .55); [(po.add('LidUp'+g,p=-abs(c)**1.5*a),po.add('LidLow'+g,p=min(1.,c*1.2)*b)) for g in ('_L','_R')]; return po
    def lids(s,po,c): [ (po.add('LidUp'+g,p=-abs(c)**1.5*np.sign(c)*s.lidk[0]),po.add('LidLow'+g,p=min(1.,c*1.45)*s.lidk[1])) for g in ('_L','_R') ]; return po      # half shut: the lower lid does more, which looks content; the upper one alone would look cross
    def ear(s,po,g,a,b=0.): k=1. if s.prick else .45; po.add('Ear1'+g,p=a*k,r=b*k*(1 if g=='_L' else -1)); po.add('Ear2'+g,p=a*k*.4); return po
    def wag(s,po,t,amp,n=1.,lag=.10,p=0.):
        """p>0 lifts the tail"""
        for i,b in enumerate(s.tails): po.add(b,y=amp*(.55+.25*i)*sin(n*t-lag*i),p=-p*(1 if i==0 else .3))
        return po
    def look(s,po,y=0,p=0,r=0): return po.spread(('Neck1','Neck2','Head'),p=p,y=y,r=r,w=(.25,.30,.45))
    def jaw(s,po,a): return po.add('Jaw',p=-a)
    def tongue(s,po,o,droop=62.,y=0.):
        """o=1: the tongue comes out over the lower lip and hangs down by droop degrees (below 0: its tip curls up)"""
        d=s.d; a0,a1,a2,f=tongue(d); v=(d.ax*(f-a1)+d.up*.0)*d.SU*o; u=d.up*.075*d.p['MD']*d.hd*d.SU*o; k=.35; po.move('Tongue1',*(v*k+u)); po.move('Tongue2',*(v*(1-k))); po.add('Tongue1',p=6*o); return po.add('Tongue2',p=-droop*o,y=y*o)
    # ------------------------------------------------------------ gaits
    def gait(s,po,t,G):
        for g in LEGS:
            F=g[0]=='F'; du=G['duty']; ph=(t-G['off'][g])%1.; st=G['step']*s.leg; mid=G.get('midF' if F else 'midH',0.)*s.leg; x=-G.get('narrow',.02)*(1 if g[-1]=='L' else -1); toe=G['toe']; lift=G['liftF' if F else 'liftH']*s.leg
            if ph<du: u=ph/du; pit=-toe*S01(u,.70,1.)+6*(1-S01(u,0,.12))*G.get('land',1.); po.foot(g,x=x,f=mid+st*(.5-u),pit=pit,flex=(8 if F else -4)*sin(u*.5)*G.get('give',1.))
            else:
                u=(ph-du)/(1-du); v=(1-du)/du; f0,f1=mid-st*.5,mid+st*.5; m=-st*v; f=(2*u**3-3*u*u+1)*f0+(u**3-2*u*u+u)*m+(3*u*u-2*u**3)*f1+(u**3-u*u)*m; z=lift*np.sin(np.pi*u**.85)**1.3; pit=-toe*(1-S01(u,0,.55))-G.get('drag',38.)*np.sin(np.pi*np.clip(u/.82,0,1))**1.4+6*S01(u,.8,1.)*G.get('land',1.); fl=(-G['flexF'] if F else G['flexH'])*np.sin(np.pi*u**.75)**1.5; po.foot(g,x=x*(1+.4*sin(u*.5)),f=f,z=z,pit=pit,flex=fl)
        return po
def clips(m):
    """name -> (seconds, loops, function(pose, t 0..1, seconds), speed in withers heights per second)"""
    c=m.cat; k=float(np.clip(m.leg,.55,1.1)); q=k**.5; tail0=14 if c else 0
    def idle(po,t,s):
        m.breathe(po,t,2); l=S01(t,.18,.26)-S01(t,.46,.54); r=S01(t,.62,.70)-S01(t,.88,.96); m.look(po,y=22*l-17*r,p=3*l-2*r,r=3*r); po.move('Hips',x=.006*sin(t)); po.add('Hips',r=.8*sin(t)); m.wag(po,t,(7 if c else 5),1 if c else 2,.12,p=2*sin(t)); m.blink(po,t,(.10,.44,.79)); e=bump(t,.30,.315,.33,.36)+bump(t,.36,.375,.39,.42); m.ear(po,'_L',-14*e,10*e); m.ear(po,'_R',-8*r,6*r)
        if c:
            for i,b in enumerate(m.tails[2:]): po.add(b,p=10*sin(2*t-.15*i),y=8*sin(t-.1*i))
    W=dict(duty=.62,step=.62,off=dict(H_L=0.,F_L=.25,H_R=.5,F_R=.75),toe=30,liftF=.085,liftH=.066,flexF=62,flexH=17,midF=-.02,midH=.035,narrow=.030 if c else .018,drag=34)
    def walk(po,t,s):
        m.gait(po,t,W); po.move('Hips',z=.008*k*cos(2*t+.1)-.024*k,x=.008*sin(t+.05)); po.add('Hips',y=3.4*cos(t),r=2.6*sin(t),p=1.0*sin(2*t)); po.spread(('Spine1','Spine2'),y=-5.4*cos(t),r=-1.9*sin(t),p=-1.0*sin(2*t)); po.add('Chest',r=-1.7*sin(t+.25),y=1.1*cos(t+.25)); po.spread(('Neck1','Neck2'),p=(2.6 if c else 4.2)*sin(2*t+.32),y=.9*cos(t)); po.add('Head',p=-(2.2 if c else 2.6)*sin(2*t+.30)); m.look(po,p=-(5 if c else 2),y=.6*sin(t)); m.wag(po,t,6 if c else 8,1,.12,p=(8 if c else 2)); [m.ear(po,g,3.5*sin(2*t+.2)) for g in ('_L','_R')]
    T=dict(duty=.39,step=.60,off=dict(H_L=0.,F_R=.02,H_R=.5,F_L=.52),toe=38,liftF=.13,liftH=.11,flexF=80,flexH=26,midF=.0,midH=.01,narrow=.030,drag=40,give=1.6)
    def trot(po,t,s):
        m.gait(po,t,T); po.move('Hips',z=.027*k*cos(2*t-.44)-.026*k); po.add('Hips',y=2.4*cos(t),r=1.9*sin(t),p=1.1*sin(2*t)); po.spread(('Spine1','Spine2'),y=-3.6*cos(t),r=-1.6*sin(t),p=1.6*sin(2*t+.25)); po.spread(('Neck1','Neck2'),p=2.6*sin(2*t+.2)); po.add('Head',p=-1.8*sin(2*t+.2)); m.look(po,p=(-3 if c else 3)); m.wag(po,t,6,1,.1,p=(12 if c else 5)+2*sin(2*t)); [m.ear(po,g,6*sin(2*t+.1)) for g in ('_L','_R')]; m.jaw(po,0 if c else 9+1.5*sin(2*t)); c or m.tongue(po,.62,48+5*sin(2*t+.2))
    R=dict(duty=.22,step=.76,off=dict(H_L=.0,H_R=.10,F_R=.40,F_L=.53),toe=46,liftF=.20,liftH=.19,flexF=88,flexH=34,midF=.0,midH=.125,narrow=.045,drag=46,give=1.8,land=.5)
    def run(po,t,s):
        m.gait(po,t,R); a=cos(t-.02); po.move('Hips',z=.034*k*sin(2*t+.55)-.026*k,f=.0); fx=21. if c else 15.; po.add('Hips',p=-fx*.55*a+3*sin(t)); po.add('Spine1',p=fx*.62*a); po.add('Spine2',p=fx*.62*a); po.add('Chest',p=-fx*.10*a); m.look(po,p=-fx*.52*a-3*sin(t)+(-4 if c else 0)); m.wag(po,t,3,1,.1,p=(20 if c else 14)+9*sin(t+.1)); [m.ear(po,g,12+9*sin(t+.2),0) for g in ('_L','_R')]; m.jaw(po,0 if c else 13+3*sin(t)); c or m.tongue(po,.80,34+8*sin(t+.2),8)
    def sitdown(po,t,s):
        u=S01(t,.04,.86); m.sitpose(po,u); po.move('Hips',f=-.03*bump(t,.0,.3,.4,.8)); m.look(po,p=-8*bump(t,.05,.35,.5,.9)); m.wag(po,t,6*(1-u),1,.1); m.breathe(po,t,1,u)
        for g,(a,b) in dict(H_L=(.18,.42),H_R=(.40,.64)).items(): f=po.feet[g]; z=.035*m.leg*bump(t,a,(a+b)/2,(a+b)/2,b); v=S01(t,a,b); f['d']=(f['d'][0]/max(u,1e-6)*v,f['d'][1]/max(u,1e-6)*v,z); f['pit']=-30*bump(t,a,(a+b)/2,(a+b)/2,b)
    def sit(po,t,s): m.sitpose(po); m.breathe(po,t,2,1.2); l=S01(t,.20,.27)-S01(t,.55,.63); m.look(po,y=20*l,r=(9 if not c else 3)*l,p=2*l); m.wag(po,t,9 if not c else 6,3 if not c else 1,.10); m.blink(po,t,(.12,.50,.82)); e=bump(t,.70,.715,.73,.76); m.ear(po,'_R',-14*e,8*e)
    def liedown(po,t,s):
        u=S01(t,.22,.95); w=S01(t,.0,.55); m.liepose(po,u); po.add('Hips',p=0); fr=bump(t,.05,.40,.45,.95); po.add('Hips',p=-9*fr); po.spread(('Neck1','Neck2'),p=6*fr); m.look(po,p=-6*bump(t,.1,.4,.6,.95))
        for g,(a,b) in dict(F_L=(.12,.40),F_R=(.28,.54),H_L=(.42,.68),H_R=(.54,.80)).items(): f=po.feet[g]; v=S01(t,a,b); z=.05*m.leg*bump(t,a,(a+b)/2,(a+b)/2,b); q_=max(u,1e-6); f['d']=(f['d'][0]/q_*v,f['d'][1]/q_*v,z); f['pit']=-30*bump(t,a,(a+b)/2,(a+b)/2,b)
        m.breathe(po,t,1,.5)
    def lie(po,t,s): m.liepose(po); m.breathe(po,t,2,1.); l=S01(t,.25,.33)-S01(t,.60,.70); m.look(po,y=-24*l,p=4*l); m.wag(po,t,4,1,.12); m.blink(po,t,(.14,.52,.86)); e=bump(t,.42,.435,.45,.48); m.ear(po,'_L',-12*e,8*e)
    def bark(po,t,s):
        b=[bump(t,a,a+.05,a+.08,a+.17) for a in (.10,.38,.66)]; x=sum(b); pre=sum(bump(t,a-.09,a-.03,a-.01,a+.04) for a in (.10,.38,.66)); m.jaw(po,27*x); m.look(po,p=9*x-5*pre); po.move('Hips',f=.012*x-.010*pre,z=.008*x-.010*pre); po.add('Chest',p=2.5*x-1.5*pre); po.add('Hips',p=1.2*x); m.wag(po,t,12,3,.08,p=8); [m.ear(po,g,-8*x) for g in ('_L','_R')]; m.lids(po,.12*x)
    def meow(po,t,s): x=bump(t,.18,.34,.58,.78); m.jaw(po,24*x); m.look(po,p=12*x,y=0); m.lids(po,.42*x); m.breathe(po,t,1,2); m.wag(po,t,7,1,.12,p=6*x); [m.ear(po,g,8*x,6*x) for g in ('_L','_R')]; m.blink(po,t,(.90,))
    # head to the ground: solved so that the mouth reaches a bowl
    def reach():
        best=(99,40,0); hd=m.sk.i['Head']; L=np.linalg.norm(m.sk.tail[hd]-m.sk.head[hd])
        for a in np.linspace(30,150,25):
            for lo in np.linspace(0,.40,11)*m.leg: po=Pose(); eat0(po,a,lo); R,T_,mi=m.solve(po); Wm,H=m.sk.fk(R,T_); z=(H[hd]+Wm[hd]@(m.sk.tail[hd]-m.sk.head[hd]))[2]; co=abs(z-(.13 if not c else .11))+lo*lo*(2.6 if not c else 1.3)/m.leg+max(0,a-(86 if not c else 100))*.002+max(0,.14*m.leg-m.sk.head[m.sk.i['Paw_L']][1]+(H[hd]+Wm[hd]@(m.sk.tail[hd]-m.sk.head[hd]))[1])*1.5+max(mi['F_L'],0)*2+max(0,.05-z)*4+max(0,-np.degrees(np.arcsin(np.clip(nrm(Wm[hd]@(m.sk.tail[hd]-m.sk.head[hd]))[2],-1,1)))-(74 if not c else 56))*.006; best=min(best,(co,a,lo))
        return best[1:]
    def eat0(po,a,lo): po.spread(('Neck1','Neck2','Head'),p=-a,w=(.60,.48,-.46 if not c else -.70)); po.add('Chest',p=-min(a,90)*.10); h_=.70 if c else .30; po.move('Hips',z=-h_*lo,f=.30*lo+.02*m.leg*min(1,lo/(.08*m.leg))); po.add('Hips',p=-np.degrees(np.arcsin(np.clip((1-h_)*lo/(m.cf-m.hf),0,.7)))); [po.move('Scapula'+g,z=min(.80*lo,.055+.2*lo)) for g in ('_L','_R')]; u=min(1,lo/(.08*m.leg)); po.foot('F_L',f=.05*m.leg*u); po.foot('F_R',f=-.03*m.leg*u)      # the neck does most of it; a cat crouches; the chest sinks between the shoulder blades
    A=reach()
    def eat(po,t,s): eat0(po,*A); n=5; x=(.5-.5*cos(n*t)); m.jaw(po,15*x); m.look(po,p=3*x,y=3*sin(t)); m.breathe(po,t,1,1.5); m.wag(po,t,7,2 if not c else 1,.1); m.blink(po,t,(.33,.77)); [m.ear(po,g,2*sin(n*t)) for g in ('_L','_R')]
    BOW=[.70 if not c else .80]
    def stretch(po,t,s):
        """play bow of a dog, stretch of a cat: chest down, rump up"""
        u=bump(t,.05,.32,.70,.96); D=m.cf-m.hf; dr=(m.sh-.36*(1-m.L)-.055)*u*BOW[0]; a=np.degrees(np.arcsin(np.clip(dr/D,0,.8))); po.add('Hips',p=-a); po.spread(('Spine1','Spine2'),p=(4 if c else 2)*u); m.look(po,p=a*(1.05 if not c else .85),y=0); f=(.26 if not c else .32)*m.leg*u
        for g in LEGS[:2]: po.foot(g,x=.02*u*(1 if g=='F_L' else -1),f=f,z=0,pit=0,flex=0)
        m.wag(po,t,(16 if not c else 5),6 if not c else 1,.08,p=(16 if not c else 24)*u); m.smile(po,0 if not c else u); m.jaw(po,(14*u) if not c else 26*bump(t,.40,.50,.60,.68)); m.tongue(po,.95*S01(u,.45,1.),62+4*sin(6*t)) if not c else m.tongue(po,.35*bump(t,.42,.50,.60,.67),-35); m.blink(po,t,(.03,))
    if m.skin is not None:           # as low as the chest and the legs of the breed allow
        for x in np.linspace(.86,.30,15):
            BOW[0]=x; po=Pose(); stretch(po,.5,1.5); R_,T_,ms=m.solve(po)
            if min(m.lowest(R_,T_),m.lowest(R_,T_,True)+.010)>-.004 and max(ms.values())<.012: break
    def happy(po,t,s): m.breathe(po,t,2,2); m.wag(po,t,26 if not c else 9,4 if not c else 1,.07,p=(12 if not c else 66)); po.add('Hips',y=3*sin(4*t),r=1.5*sin(4*t)) if not c else po.add('Hips',r=1.5*sin(t)); po.spread(('Spine1','Spine2'),y=-3*sin(4*t) if not c else 0); (m.jaw(po,15+2*sin(4*t)),m.tongue(po,.92+.08*sin(4*t+.1),60+5*sin(4*t+.15),6*sin(4*t-.1))) if not c else 0; m.look(po,p=5,r=4*sin(t)); [m.ear(po,g,6,3) for g in ('_L','_R')]; (m.blink(po,t,(.4,)),m.lids(po,.10)) if not c else m.smile(po,bump(t,.42,.50,.82,.90))
    sp=lambda G,sec: G['step']*m.leg/(G['duty']*sec); w,tr,ru=.80*q,.45*q,.42*q
    from . import acts; more=acts.lib(m,dict(W=W,walk=walk,sitdown=sitdown,liedown=liedown,A=A,eat0=eat0,w=w,sp=sp))
    return dict(Idle=(6.,True,idle,0),Walk=(w,True,walk,sp(W,w)),Trot=(tr,True,trot,sp(T,tr)),Run=(ru,True,run,sp(R,ru)),SitDown=(1.1,False,sitdown,0),Sit=(4.,True,sit,0),LieDown=(1.7,False,liedown,0),Lie=(5.,True,lie,0),**({'Meow':(1.3,False,meow,0)} if c else {'Bark':(1.5,False,bark,0)}),Eat=(2.4,True,eat,0),**({'Stretch':(3.0,False,stretch,0),'TailUp':(2.4,True,happy,0)} if c else {'PlayBow':(2.6,False,stretch,0),'Happy':(1.6,True,happy,0)}),**more)
def sample(m,clip,fps=FPS):
    """all frames of a clip: list of (rotations, translations); loops end with their first frame. Also the largest miss of a foot that stands on the ground"""
    sec,loop,fn=clip[:3]; floor=m.skin is not None and not clip[3]; n=max(2,int(round(sec*fps))); o=[]; worst=0.; deep=(9.,9.)
    for i in range(n+1): t=i/n; po=Pose(); fn(po,t%1. if loop else t,t*sec); m.deep=(9.,9.); R,T,ms=m.settle(po) if floor else m.solve(po); deep=[min(a,b) for a,b in zip(deep,m.deep)]; worst=max([worst]+[v for g,v in ms.items() if po.feet[g]['d'][2]<.004 and not po.feet[g].get('aw')]); o.append((R,T))
    m.deepest=deep; return o,worst
