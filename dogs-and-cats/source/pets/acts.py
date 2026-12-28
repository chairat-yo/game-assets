"""More clips: resting, play, care and defence of dogs and cats. They use the same tools as moves.py. New here is a foot that rides on
another bone (foot(..., at=bone, aw=weight, ad=offset or ap=point)): that is how a paw reaches the mouth or a hind foot the ear, and how
the legs stay with the body when the animal lies on its side, swims or jumps."""
import numpy as np
from .shape import P
from .rig import SPINE,euler,yaw,pitch,roll
TAU=2*np.pi; sin=lambda x: np.sin(TAU*x); cos=lambda x: np.cos(TAU*x)
def lib(m,base):
    """name -> clip, for the breed of mover m. base: helpers and clips of moves.py"""
    from .moves import Pose,S01,bump,LEGS
    c=m.cat; d=m.d; p=d.p; T=d.T; t_=d.t; leg=m.leg; D=m.cf-m.hf; U=d.SU; k=float(np.clip(leg,.55,1.1)); q=k**.5; h=d.h; both=('_L','_R'); W=base['W']; sg=lambda g: 1 if g[-1]=='L' else -1
    FC=lambda g: 'Chest' if g[0]=='F' else 'Hips'
    LV=float(np.clip(.52/D,.55,1.))                                 # long backs tilt less: the shoulders would drop too far
    def low(po,z,f=0.): po.move('Hips',f=f,z=-z); return po
    def ears(po,a,b=0.):
        for g in both: m.ear(po,g,a,b)
        return po
    def local(po,g,x=0,f=0,z=0,w=1.,flex=0,pit=0): po.foot(g,flex=flex*w,pit=pit*w,at=FC(g),aw=w,ad=(x,f,z)); return po
    def tail(po,p1=0,y=0,rest=None):
        for i,b in enumerate(m.tails): po.add(b,p=-(p1 if i==0 else (p1*.3 if rest is None else rest)),y=y)       # p1>0 lifts the tail
        return po
    def crouch(po,u,z=.17,head=0.): low(po,z*leg*u); m.look(po,p=head*u); return po
    # ------------------------------------------------------------ on the side, on the back, curled up
    CW,HW=p['CW'],p['HW']; neck=float(np.linalg.norm(m.sk.head[m.sk.i['Head']]-m.sk.tail[m.sk.i['Chest']])); na=np.degrees(np.arcsin(np.clip((CW-.36*U)/neck,-.2,.75)))
    curly=p['TAIL'] in('curl','dcurl','roll')      # these stay rolled up in every posture
    EP={1:[0.,0.],2:[0.,0.]}      # how the ears bend where they meet the floor: on the back, asleep
    def eared(po,k_):
        for g in both: po.add('Ear1'+g,p=EP[k_][0],r=EP[k_][1]*sg(g))
        return po
    def bendears(f,k_):
        if m.skin is None or not len(m.skin[4][0]): return
        best=(9e9,)
        for a in np.linspace(-90,90,13):
            for b in np.linspace(-90,90,13): EP[k_][:]=(a,b); R_,T_,_m=m.solve(f(Pose())); best=min(best,(max(0,.004-m.lowest(R_,T_,4))*8+.0011*(abs(a)+abs(b)),a,b))
        EP[k_][:]=best[1:]
    def side(po,g=1,kick=0.,t=0.):
        """flat on the right side (g=1) or on the left (g=-1)"""
        po.move('Hips',z=HW*.92+.012-m.hip+OFF[0]); po.add('Hips',p=float(np.degrees(np.arcsin(np.clip((CW-HW)*.9/D,-.3,.3)))),r=88*g); po.add('Neck1',p=-10,y=-na*g*.9); po.add('Neck2',p=-8,y=-na*g*.3); po.add('Head',p=-2,y=na*g*1.05)
        for e in LEGS:
            up=(sg(e)==g); f=e[0]=='F'; s_=sg(e); local(po,e,x=-s_*((CW if f else HW)*.95 if up else .02),f=((.10 if up else .20) if f else (.10 if up else .02))*leg+kick*(.03*sin(t+.25*(e[0]=='H')+.5*up)),z=(.13 if up else .08)*leg,flex=(-34 if f else 22),pit=-28)
        for i,b in enumerate(m.tails): po.add(b,p=((24 if m.up else -14) if i<3 else 0),y=-3*g)
        ears(po,4); return po
    rl=0. if m.toon else 1.; bz=.27*T+.018; NA=p['NA']; OFF=[0.,0.,0.]      # corrections that put the three postures exactly on the floor
    def back(po,w=0.,g=1):
        """on the back with folded legs"""
        po.move('Hips',z=bz-m.hip+OFF[1]); po.add('Hips',r=180*g-26,y=8+4*w); po.spread(('Spine1','Spine2','Chest'),y=-24-10*w,r=22,p=-10); po.add('Neck1',p=-BK[0]*.60,y=5*w-8); po.add('Neck2',p=-BK[0]*.40,y=-8); po.add('Head',p=24,y=8*w-10,r=-14)
        for e in LEGS: f=e[0]=='F'; local(po,e,x=sg(e)*(.010 if f else .15),f=(.09 if f else .12)*leg+.02*w*sg(e),z=((.40+.03*sg(e)) if f else (.33+.05*sg(e)))*leg,flex=(-122 if f else 70),pit=-52)
        tail(po,-52 if curly else 42 if not m.up else -60,8*w,rest=(0 if curly else 3 if not m.up else -12)); c or (m.jaw(po,7),m.tongue(po,.60,-20,34)); return eared(po,1)
    def ends(po): R,T0,_=m.solve(po); Wm,H=m.sk.fk(R,T0); i=m.sk.i['Head']; return H[i][2],(H[i]+Wm[i]@(m.sk.tail[i]-m.sk.head[i]))[2],Wm[i][2,2]      # heights of the back of the head and of the nose, and how upright the head is
    BK=[NA]; best=(9,)
    for a in np.linspace(NA*.6,NA*1.7,20): BK[0]=a; z0,z1,_=ends(back(Pose())); best=min(best,(abs(z0-.44*U)+max(0,.05-z1)*4,a))
    BK=[best[1]]
    # asleep: the body lies in a bow to the left, the chin on the feet, the face to the outside, the tail around it all
    RP=[0.]; H0={e:(m.lie['ff'],0.) if e[0]=='F' else (m.lie['hf']+.05*leg,m.lie['hx']) for e in LEGS}; HQ=dict(H0); HY=112.; HB=-30.; SB=(26.,26.,20.); J=lambda b: m.sk.head[m.sk.i[b]]; LQ=m.lie; CO=[0.,0.]; TC=[0.,0.,24.]; CU=(40.,40.)
    def turned(a,x,f): a=np.radians(a); return x*np.cos(a)+f*np.sin(a),f*np.cos(a)-x*np.sin(a)
    def curl(po,c_=None):
        a,b=c_ or CU; po.move('Hips',z=LQ['dz']+OFF[2],x=CO[0],f=CO[1]); po.add('Hips',y=HB,r=-7,p=RP[0])
        for n,y,r,g_ in zip(('Spine1','Spine2','Chest'),SB,(3,3,2),(-4,-5,-11)): po.add(n,y=y,r=r,p=g_)
        po.move('Neck1',z=-.030-.05*U); po.add('Neck1',p=-a*.60,y=b*.55); po.add('Neck2',p=-a*.40,y=b*.45); Wn,H=m.sk.fk({n:euler(*v) for n,v in po.e.items() if n[:3]!='Lid'},po.T); i=m.sk.i
        R=Wn[i['Neck2']].T@yaw(HY)@pitch(p['HP']*.55-(2 if c else 5))@roll(-9.); po.add('Head',p=np.degrees(np.arcsin(np.clip(-R[2,1],-1,1))),y=np.degrees(np.arctan2(-R[0,1],R[1,1])),r=np.degrees(np.arctan2(-R[2,0],R[2,2])))
        for e in LEGS:
            f=e[0]=='F'; g=sg(e); j=J(('Paw' if f else 'HindPaw')+e[1:]); o=J('Chest' if f else 'Hips'); ang=HB+sum(SB) if f else HB; at=H[i['Chest' if f else 'Hips']]
            if f: ln=np.linalg.norm(j-J('Forearm'+e[1:])); t=np.radians(58. if g>0 else 50.); x,y=turned(ang,j[0]+ln*np.sin(t)*.9,-(j[1]-o[1])+HQ[e][0]-ln+ln*np.cos(t)+(.05*leg if g<0 else 0.))      # the forearms lie on the floor and point under the chin
            else: x,y=turned(ang,j[0]+(.13 if g>0 else .10)*leg,-(j[1]-o[1])+HQ[e][0])
            po.foot(e,x=at[0]+x-j[0],f=-at[1]+y+j[1],yaw=ang+(52 if f else 24),flex=HQ[e][1])
        if curly: po.add('Tail1',p=10)
        else: [po.add(b_,p=TC[0] if k_==0 else TC[1],y=-TC[2]) for k_,b_ in enumerate(m.tails)]
        ears(po,6); return eared(po,2)
    def where(po): R_,T_,_m=m.solve(po); return m.sk.fk(R_,T_)
    def nose(Wm,H): i=m.sk.i['Head']; return H[i]+Wm[i]@(m.sk.tail[i]-m.sk.head[i])
    low_=lambda R_,T_,k_: m.lowest(R_,T_,k_) if m.skin is not None else .004
    if m.skin is not None:      # rump and brisket both lie on the floor, then the neck brings the chin down to it
        v_,i_,w_=m.skin[2]; fr=-v_[:,1]>.5*(m.hf+m.cf)
        def two(): R_,T_,_m=m.solve(curl(Pose())); Wm,H=m.sk.fk(R_,T_); a=Wm[:,2,:]; t0=H[:,2]-(a*m.sk.head).sum(1); z=((np.einsum('nkj,nj->nk',a[i_],v_)+t0[i_])*w_).sum(1); return z[fr].min(),z[~fr].min()
        def folded():      # each leg is folded so that neither elbow nor knee nor hock goes into the floor
            v2,i2,w2=m.skin[1]; own=i2[np.arange(len(i2)),w2.argmax(1)]; part={e:np.isin(own,[m.sk.i[b+e[1:]] for b in(('UpperArm','Forearm') if e[0]=='F' else ('Thigh','Shin','Hock'))]) for e in LEGS}; got={e:(9e9,HQ[e]) for e in HQ}
            for f_ in np.linspace(-.17,.19,7)*leg:
                for u_ in np.linspace(0,1,12):
                    for e in HQ: HQ[e]=(H0[e][0]+f_,-70+105*u_ if e[0]=='F' else 35+105*u_)
                    R_,T_,mi=m.solve(curl(Pose())); Wm,H=m.sk.fk(R_,T_); a=Wm[:,2,:]; t0=H[:,2]-(a*m.sk.head).sum(1); z=((np.einsum('nkj,nj->nk',a[i2],v2)+t0[i2])*w2).sum(1)
                    for e,s_ in part.items(): zl=float(z[s_].min()) if s_.any() else .005; co=max(0,.002-zl)*4+max(0,zl-.01)+mi[e]*3+abs(f_)*.05+abs(HQ[e][1]-H0[e][1])*.00005; got[e]=min(got[e],(co,HQ[e]))
            HQ.update({e:got[e][1] for e in got})
        for _ in range(5): z0,z1=two(); RP[0]=float(np.clip(RP[0]-np.degrees(np.arctan2(z0-z1,D))*.9,-25,25)); OFF[2]-=.5*(z0+z1)-.002
        folded()
    best=(9e9,)
    for b in np.linspace(10,75,8):
        for a in np.linspace(20,165,20):
            R_,T_,_m=m.solve(curl(Pose(),(a,b))); Wm,H=m.sk.fk(R_,T_); n_=nose(Wm,H); hp=H[m.sk.i['HindPaw_L']]; ch=low_(R_,T_,3); best=min(best,(abs(ch-.030)*6+max(0,.010-ch)*8+max(0,a-140)*.002+.5*abs(np.hypot(*(n_-hp)[:2])-.55*U)+.0006*abs(b-40),a,b))
    CU=best[1:]
    bendears(curl,2)
    def tailcost():
        Wm,H=where(curl(Pose())); i=m.sk.i['Tail5']; P5=H[i]+Wm[i]@(m.sk.tail[i]-m.sk.head[i]); z=np.array([H[m.sk.i['Tail%d'%k_]][2] for k_ in (2,3,4,5)]+[P5[2]]); n_=nose(Wm,H); ob=np.array([H[m.sk.i[k_]][:2] for k_ in('HindPaw_L','HindPaw_R','Hock_L','Paw_L')]); tj=np.array([H[m.sk.i['Tail4']][:2],H[m.sk.i['Tail5']][:2],P5[:2]]); dd=np.linalg.norm(tj[:,None]-ob[None],axis=2)
        return float(np.abs(z-m.tr[1:]-.004).sum()+.45*np.hypot(*(P5-n_)[:2])+2.*np.maximum(0,.10-dd).sum())
    for grid in () if curly else ((0,np.linspace(-60,150,15)),(1,np.linspace(-14,46,11)),(2,np.linspace(6,44,8)),(0,np.linspace(-60,150,15)),(1,np.linspace(-14,46,11))):
        k_,G_=grid; w_=[]
        for v in G_: TC[k_]=float(v); w_.append((tailcost(),float(v)))
        TC[k_]=min(w_)[1]
    H=where(curl(Pose()))[1]; q_=H[[m.sk.i[b] for b in ('Hips','Spine1','Spine2','Chest','Neck1','Head','HindPaw_L')]].mean(0); CO=[-q_[0],q_[1]]      # the ring lies over the middle of the animal
    if m.skin is not None:
        for i,f in enumerate((side,back)):
            for _ in range(2): R_,T_,_m=m.solve(f(Pose())); OFF[i]-=m.lowest(R_,T_,2*i)+.004
        best=(9e9,)      # on the back: the trunk on the floor, then the back of the head, then the ears
        for a in np.linspace(NA*.2,NA*1.9,30): BK[0]=a; R_,T_,_m=m.solve(back(Pose())); z=m.lowest(R_,T_,3); best=min(best,(abs(z-.006)+max(0,.004-z)*4+max(0,.05-ends(back(Pose()))[1])*4,a))
        BK[0]=best[1]; bendears(back,1)
    def lids(po,x): return m.lids(po,x)
    rest=curl; SL=5.
    def sleep(po,t,s): rest(po); m.asleep(po,1.); m.breathe(po,t,2,1.7); po.add('Head',p=.8*sin(2*t-.1)); e=bump(t,.61,.625,.64,.67)+bump(t,.68,.695,.71,.74); m.ear(po,'_L',-10*e,6*e); m.wag(po,t,2.5,1,.15)
    def asleep(po,t,s):
        a=m.liepose(Pose()); b=rest(Pose()); u=S01(t,.18,.86); po.mix(a,b,u); hd=bump(t,.05,.25,.4,.8); m.look(po,p=-8*hd); m.asleep(po,.35*S01(t,.0,.3)+.65*S01(t,.7,1.)); m.breathe(po,t,1,1)
        x=bump(t,.2,.45,.5,.8)
        po.add('Neck1',p=16*x); po.add('Neck2',p=10*x); po.move('Hips',z=.02*x)
    def awake(po,t,s): asleep(po,1-t,s); m.look(po,p=6*bump(t,.0,.12,.2,.45))
    def die(po,t,s):
        a=Pose(); u=S01(t,.12,.62)**1.25; b=side(Pose()); po.mix(a,b,u); kn=bump(t,.0,.20,.26,.55); low(po,.16*leg*kn); m.look(po,p=-10*kn+4*bump(t,.62,.68,.70,.80),r=8*kn); po.move('Hips',z=.018*bump(t,.62,.67,.68,.75)); lids(po,.30*kn+S01(t,.55,.85)); m.jaw(po,8*kn)
    def rollover(po,t,s):
        L=m.liepose(Pose()); B=back(Pose(),0.); S1=side(Pose()); key=[(0,L),(.20,S1),(.38,B),(.62,B),(.80,S1),(1.,L)]
        for (a,A),(b,Z) in zip(key[:-1],key[1:]):
            if t<=b: po.mix(A,Z,S01(t,a,b) if A is L or Z is L else (S01(t,a,b))); break
        w=bump(t,.34,.42,.58,.66)*sin(5*t); po.spread(('Spine1','Spine2','Chest'),y=16*w); po.add('Hips',y=-8*w); po.spread(('Neck1','Neck2'),y=10*w); lids(po,.5*bump(t,.3,.42,.6,.75)); m.wag(po,t,12*bump(t,.2,.4,.6,.8),6,.08)
    def belly(po,t,s): back(po,.55*sin(t)); m.breathe(po,t,2,1.4); m.smile(po,1-bump(t,.60,.64,.80,.84)); m.wag(po,t,16 if not c else 6,3 if not c else 1,.08); [po.foot(g,**dict(po.feet[g],ad=tuple(np.array(po.feet[g]['ad'])+[0,.02*leg*sin(2*t+.25*i),0]))) for i,g in enumerate(LEGS)]
    # ------------------------------------------------------------ getting around
    def back_walk(po,t,s): base['walk'](po,(1-t)%1.,s)
    TA=34.
    def turn(g):
        def f(po,t,s):
            for e in LEGS:
                o=dict(H_L=0.,F_L=.25,H_R=.5,F_R=.75)[e] if g>0 else dict(H_R=0.,F_R=.25,H_L=.5,F_L=.75)[e]; ph=(t-o)%1.; du=.66; j=m.sk.head[m.sk.i[('Paw' if e[0]=='F' else 'HindPaw')+e[1:]]]; j=np.array([j[0],-j[1]]); ce=.5*(m.cf+m.hf)-.02
                a,z,pit,fl=(TA*(.5-ph/du),0.,-22*S01(ph/du,.75,1.),0.) if ph<du else ((TA*(-.5+S01((ph-du)/(1-du)))),.07*leg*np.sin(np.pi*(ph-du)/(1-du)),-24*np.sin(np.pi*(ph-du)/(1-du)),(-46 if e[0]=='F' else 14)*np.sin(np.pi*(ph-du)/(1-du)))
                r=np.radians(a*g); v=np.array([j[0],j[1]-ce]); w=np.array([v[0]*np.cos(r)+v[1]*np.sin(r),v[1]*np.cos(r)-v[0]*np.sin(r)]); po.foot(e,x=w[0]-v[0],f=w[1]-v[1],z=z,pit=pit,flex=fl,yaw=a*g)
            po.move('Hips',z=-.012*k+.004*k*cos(2*t)); po.add('Hips',y=-3*g,r=1.4*sin(t)); po.spread(('Spine1','Spine2','Chest'),y=9*g); m.look(po,y=24*g,p=-2); m.wag(po,t,6,1,.1,p=4); tail(po,0,-3*g)
        return f
    def jump(po,t,s):
        """straight up on the spot; the game moves the animal forward if needed"""
        a=bump(t,.02,.20,.24,.36); b=bump(t,.70,.78,.80,.98); x=np.clip((t-.32)/(.72-.32),0,1); air=4*x*(1-x); H_=.62*q; up=S01(t,.24,.34)*(1-S01(t,.68,.76)); low(po,(.19*LV*a+.18*LV*b)*leg); po.move('Hips',z=H_*air); po.add('Hips',p=-5*LV*a+17*bump(t,.24,.34,.40,.56)-13*bump(t,.52,.62,.70,.80)); po.add('Spine2',p=(-5*a-5*b)*LV+6*up); m.look(po,p=6*a+4*up-6*b)
        for e in LEGS: f=e[0]=='F'; tk=bump(x,.10,.36,.62,.95); up=S01(t,.20,.29)*(1-S01(t,.69,.76)) if f else S01(t,.27,.35)*(1-S01(t,.67,.75)); po.foot(e,pit=(-40 if not f else -10)*bump(t,.24,.31,.34,.42),flex=(-55 if f else 22)*tk*up,at=FC(e),aw=up,ad=(0,(.10 if f else -.10)*leg*(1-tk)+(.05 if f else .08)*leg*tk,.20*leg*tk))
        ears(po,10*up-8*b); m.wag(po,t,4,1,.1,p=16*up-10*a); m.lids(po,.25*b)
    def swim(po,t,s):
        po.add('Hips',p=9+1.5*sin(2*t),r=3*sin(t),y=2*cos(t)); po.move('Hips',z=.010*sin(2*t)); po.spread(('Spine1','Spine2'),y=-4*cos(t)); m.look(po,p=8,y=1.5*cos(t))
        for e in LEGS: f=e[0]=='F'; ph=t+(.5 if e[-1]=='R' else 0)+(0 if f else .25); A=(.20 if f else .15)*leg; local(po,e,x=sg(e)*.015,f=(.05 if f else -.02)*leg+A*cos(ph),z=(.17 if f else .13)*leg+A*.75*sin(ph),flex=(-38-30*sin(ph) if f else 14+14*sin(ph)),pit=-34)
        tail(po,10 if not m.up else -14,0); m.wag(po,t,12,1,.14); ears(po,6); c or (m.jaw(po,9),m.tongue(po,.45,30))
    # ------------------------------------------------------------ nose to the ground
    A=base['A']; eat0=base['eat0']
    def drink(po,t,s): eat0(po,*A); n=8; x=.5-.5*cos(n*t); m.jaw(po,(9 if c else 11)+5*x); m.tongue(po,.35+.65*x,(20 if c else 34)-70*(1-x)*x*4*.5); m.look(po,p=2.2*x); m.breathe(po,t,1,1); m.wag(po,t,5,1,.1); m.blink(po,t,(.20,.70)); ears(po,1.5*sin(n*t))
    def sniff(po,t,s):
        eat0(po,A[0]*.96,A[1]); m.look(po,y=26*sin(t)+5*sin(3*t),p=3*sin(2*t)); po.add('Chest',y=5*sin(t)); n=16; x=.5-.5*cos(n*t); po.add('Head',p=1.1*x); m.wag(po,t,12 if not c else 5,3 if not c else 1,.09,p=6); m.blink(po,t,(.27,.80)); ears(po,3*sin(2*t))
        if not c: po.move('Hips',f=.012*sin(t))
    def pick(po,t,s): u=bump(t,.02,.36,.52,.92); eat0(po,A[0]*u,A[1]*u); m.jaw(po,26*bump(t,.10,.32,.40,.50)+7*S01(t,.44,.52)); m.look(po,p=8*S01(t,.6,.95)); m.wag(po,t,14,4,.08,p=6); m.blink(po,t,(.44,))
    # ------------------------------------------------------------ care of the coat
    PM=(.10,1+.66*d.m,-.52 if c else -.66)
    def scratch(po,t,s):
        u=bump(t,.0,.14,.86,1.) if not base.get('hold') else 1.; m.sitpose(po); n=round(s and 15); o=sin(15*t); g=-1; po.add('Hips',p=8*u,r=9*u,y=9*u); po.spread(('Spine1','Spine2'),p=-26*u,y=24*g*u); po.add('Chest',p=-10*u,y=12*g*u); po.add('Neck1',p=10*u,y=10*g*u); po.add('Neck2',p=8*u,y=8*g*u,r=12*u); po.add('Head',r=26*u+1.6*o*u,y=-10*g*u,p=4*u)
        z=po.feet['H_R']; a=np.array(h(-.62,.10,-.55)); po.foot('H_R',x=z['d'][0],f=z['d'][1],flex=z['flex']*(1-u)+(14+10*o)*u,pit=-50*u,at='Head',aw=u,ap=tuple(a+np.array([0,.030*o,.045*o])*leg),bend=(-1.,.25,.55)); m.smile(po,.95*u); m.jaw(po,(0 if c else 6)*u); m.ear(po,'_R',5*o*u,5*o*u); m.wag(po,t,3,1,.1)
    def shake(po,t,s):
        u=bump(t,.08,.24,.62,.92); n=8.; po.move('Hips',z=-.02*u*leg)
        for i,(b,a) in enumerate((('Head',20),('Neck2',7),('Neck1',5),('Chest',7),('Spine2',2),('Hips',9))): v=bump(t,.05+.035*i,.18+.035*i,.55+.045*i,.84+.03*i); po.add(b,r=a*v*sin(n*t-.10*i))
        lids(po,.9*u); m.look(po,p=-8*u); [m.ear(po,g,34*u*sin(n*t-.16)*(1 if g=='_L' else -1),30*u*sin(n*t-.20)*(1 if g=='_L' else -1)) for g in both]; m.wag(po,t,20*bump(t,.3,.5,.7,.95),n,.12)
        for e in LEGS: po.foot(e,x=sg(e)*.022*u)
    def yawn(po,t,s): x=bump(t,.12,.42,.60,.84); m.jaw(po,(34 if c else 32)*x); m.tongue(po,.45*x,-46); m.look(po,p=17*x-4*bump(t,.0,.1,.15,.3)); m.smile(po,bump(t,.10,.34,.70,.90)); ears(po,16*x,8*x); m.breathe(po,t,1,2.4); m.wag(po,t,4,1,.1)
    def groom(po,t,s):
        m.sitpose(po); wp=bump(t,.50,.56,.86,.94); li=1-wp; n=10; o=sin(n*t); y=.5-.5*cos(3*(t-.55)/.33) if .55<t<.88 else 0.; po.spread(('Spine1','Spine2','Chest'),p=-10); m.look(po,p=-24*li-16*wp+3.5*o*li,y=24*li+22*wp,r=-6*li+14*wp*(.4+.6*y)); m.jaw(po,(6+2.5*o)*li); m.tongue(po,(.72+.28*o)*li,8-34*o)
        a=np.array(PM)*(1-wp)+np.array([.30,.98-.30*y,-.18+.52*y])*wp; b=np.array(h(*a)); po.foot('F_L',bend=(.95,.55,-.75),flex=-52*li-66*wp,pit=-46*li-18*wp,at='Head',aw=1.,ap=tuple(b)); m.smile(po,.97*li+wp); m.ear(po,'_L',14*wp*y,10*wp*y); m.breathe(po,t,1,1); m.wag(po,t,6,1,.12)
    # ------------------------------------------------------------ digging, play and tricks
    def dig(po,t,s):
        a=np.degrees(np.arcsin(np.clip(.12*leg/D,0,.5))); po.add('Hips',p=-a+1.4*sin(2*t)); po.spread(('Neck1','Neck2','Head'),p=-A[0]*.80,w=(.60,.48,-.46)); m.look(po,p=a*.7+2*sin(2*t)); po.move('Hips',f=-.02,x=.006*sin(t))
        for i,e in enumerate(('F_L','F_R')): ph=(t+.5*i)%1.; u=ph/.45 if ph<.45 else (ph-.45)/.55; f,z=((.17-.27*u,.0) if ph<.45 else (-.10+.27*S01(u),.13*np.sin(np.pi*u))); po.foot(e,x=-sg(e)*.03,f=f*leg,z=z*leg,pit=-10-34*(np.sin(np.pi*u) if ph>.45 else u*.6),flex=-50*(np.sin(np.pi*u) if ph>.45 else 0))
        for e in LEGS[2:]: po.foot(e,x=sg(e)*.03,f=.02)
        m.wag(po,t,8,1,.1,p=14); ears(po,4*sin(2*t)); lids(po,.25)
    def paw(po,t,s): m.sitpose(po); u=bump(t,.08,.26,.72,.92); r=np.radians(m.sit['th']*.9); po.foot('F_R',flex=-30*u,pit=-14*u,at='Chest',aw=u,ad=(.02,(.14+.02*sin(2*t))*leg,.30*leg)); m.look(po,p=5*u,r=-6*u,y=-5*u); po.add('Hips',r=2.5*u); m.wag(po,t,20,4,.08); m.jaw(po,8*u if not c else 0); m.blink(po,t,(.5,)); ears(po,-3*u)
    def beg(po,t,s):
        m.sitpose(po); a=max(0.,74-m.sit['th']*1.0); po.add('Hips',p=a*.55); po.spread(('Spine1','Spine2','Chest'),p=a*.45); m.look(po,p=-a*.86+2*sin(t)); b=sin(2*t)
        for e in LEGS[:2]: local(po,e,f=.05*leg+.01*b,z=(.25+.02*b)*leg,flex=-62,pit=-20)
        tail(po,a*.55,0,rest=0); m.wag(po,t,16,3,.09); m.breathe(po,t,2,1); m.blink(po,t,(.35,.75)); ears(po,-4)
    def rear(po,u,g=58.,z=.0):
        po.add('Hips',p=g*u); po.move('Hips',f=-(.09 if not c else .12)*u*t_,z=(.02+z)*leg*u); po.spread(('Spine1','Spine2'),p=6*u); m.look(po,p=-g*.62*u)
        for e in LEGS[2:]: po.foot(e,x=sg(e)*.02*u,f=.10*u*t_,pit=0,flex=(16)*u)
        return po
    def greet(po,t,s):
        u=bump(t,.06,.26,.70,.90); a=bump(t,.0,.10,.12,.22); rear(po,u,50.,-.09); po.spread(('Spine1','Spine2','Chest'),p=-16*u); m.look(po,p=10*u); low(po,.10*leg*a)
        for i,e in enumerate(LEGS[:2]): b=sin(4*t+.5*i); po.foot(e,flex=-92*u-12*b*u,pit=-40*u,at='Chest',aw=S01(u,.02,.5),ad=(0,(.20+.04*b)*leg*u,(.40+.05*b)*leg*u))
        tail(po,38*u if not m.up else 0,0,rest=4*u); m.wag(po,t,28,6,.07); m.jaw(po,15*u+3*sin(5*t)*u); c or m.tongue(po,.9*u,60+6*sin(5*t)); ears(po,8*u); m.blink(po,t,(.45,))
    def post(po,t,s):
        rear(po,1.,64.,.04); po.move('Hips',z=.006*sin(2*t)-.030*leg)
        for i,e in enumerate(LEGS[:2]): b=cos(t+.5*i); po.foot(e,flex=-10+8*b,pit=-6,at='Chest',aw=1.,ad=(0,(.38+.15*b)*leg,(.10-.02*b)*leg))
        po.add('Chest',r=4*cos(t),y=3*cos(t)); m.smile(po,.35); ears(po,8+4*sin(2*t)); tail(po,58,0,rest=6); m.wag(po,t,8,1,.12)
    def point(po,t,s): low(po,.03*leg,.02); po.foot('F_R',flex=-74,pit=-20,at='Chest',aw=1.,ad=(.01,.05*leg,.25*leg)); m.look(po,p=-14+.4*sin(t)); po.spread(('Neck1','Neck2'),p=-9); po.add('Head',p=9); m.breathe(po,t,3,.8); tail(po,(26 if not m.up else 4),0,rest=2); ears(po,-10); m.blink(po,t,(.6,))
    # ------------------------------------------------------------ voice, threat, fear
    def howl(po,t,s): u=bump(t,.05,.24,.80,.96); m.look(po,p=52*u+1.8*sin(5*t)*u); po.add('Chest',p=5*u); m.jaw(po,17*u+1.5*sin(5*t)*u); lids(po,.8*u); ears(po,20*u); m.wag(po,t,3,1,.1,p=-4*u); m.breathe(po,t,1,2)
    def growl(po,t,s): v=.5*sin(24*t); low(po,.07*leg,.02); po.add('Hips',p=-3); po.spread(('Neck1','Neck2'),p=-26); po.add('Head',p=20+.35*v,y=.4*v); m.jaw(po,9+.9*v); lids(po,.22); ears(po,20,6); tail(po,14 if not m.up else 0,0,rest=1); m.breathe(po,t,2,1.6); [po.foot(e,x=sg(e)*.03,f=.02) for e in LEGS[:2]]
    def hiss(po,t,s):
        u=bump(t,.04,.20,.82,.97); v=.5*sin(26*t); a=30*u; po.move('Hips',z=.02*leg*u,f=.06*u); po.add('Hips',p=a*1.0,y=-8*u); po.add('Spine1',p=-a*.45,y=6*u); po.add('Spine2',p=-a*1.15,y=6*u); po.add('Chest',p=-a*.55); po.spread(('Neck1','Neck2'),p=a*.35); po.add('Head',p=a*.55); m.jaw(po,27*bump(t,.14,.24,.66,.80)+v*u); lids(po,.10*u); ears(po,46*u,24*u); [po.foot(e,x=sg(e)*.02*u,f=(-.13 if e[0]=='F' else .13)*u*t_) for e in LEGS]; tail(po,84*u,2*v*u,rest=6*u)
    def cower(po,t,s): v=.5*sin(22*t); u=1.; low(po,.24*leg,-.04); po.add('Hips',p=4); po.spread(('Spine1','Spine2'),p=-5); po.spread(('Neck1','Neck2'),p=-24); po.add('Head',p=16+.5*v,y=.6*v+5*sin(t)); po.move('Hips',x=.0012*v); ears(po,38,16); lids(po,.05); tail(po,-52 if not m.up else -100,0,rest=(-10 if not m.up else -22)); m.breathe(po,t,4,1.4); m.blink(po,t,(.3,.62)); [po.foot(e,f=(-.05 if e[0]=='F' else .04)) for e in LEGS]
    def hurt(po,t,s): u=bump(t,.0,.16,.28,.90); low(po,.09*leg*u,-.05*u); po.add('Hips',r=5*u,y=-5*u); po.spread(('Spine1','Spine2'),y=9*u); m.look(po,p=-14*u,y=20*u,r=9*u); lids(po,.9*u); m.jaw(po,18*bump(t,.02,.16,.3,.6)); ears(po,30*u,12*u); tail(po,-16*u)
    # ------------------------------------------------------------ hunting cat
    def stalk(po,t,s): base['walk'](po,t,s); low(po,.17*leg); po.spread(('Neck1','Neck2'),p=-24); po.add('Head',p=20); [po.add('Scapula'+g,p=4*sin(t+(0 if g=='_L' else .5))) for g in both]; ears(po,-6); tail(po,-10,0,rest=2); m.wag(po,t,4,2,.12)
    def pounce(po,t,s):
        w=bump(t,.05,.14,.34,.42); a=bump(t,.0,.12,.38,.47); x=np.clip((t-.44)/(.72-.44),0,1); air=4*x*(1-x); up=S01(t,.37,.43)*(1-S01(t,.70,.75)); b=bump(t,.68,.74,.80,.98); low(po,(.17*a+.13*b)*LV*leg); po.move('Hips',z=.42*q*air); po.add('Hips',y=6*w*sin(16*t),p=-4*a+20*bump(t,.42,.50,.53,.62)-22*LV*bump(t,.54,.61,.64,.74)); po.add('Spine2',p=(-6*a-5*b)*LV); m.look(po,p=-6*a-8*up+10*b)
        for e in LEGS: f=e[0]=='F'; tk=bump(x,.05,.35,.6,.95); po.foot(e,pit=(-40 if not f else 0)*bump(t,.40,.46,.48,.54),flex=(-40 if f else 22)*tk*up,at=FC(e),aw=up,ad=(0,(.20*leg*(.4+.6*x) if f else -.12*leg*(1-tk)),(.16 if f else .14)*leg*tk))
        ears(po,-6*a+6*up); m.wag(po,t,12*w,6,.12,p=10*up-10*a); lids(po,.1*b)
    def swipe(po,t,s):
        for a in (.10,.48): r=bump(t,a,a+.13,a+.15,a+.22); z=bump(t,a+.13,a+.21,a+.22,a+.36); u=max(r,z); v=S01(t,a+.13,a+.24); (po.foot('F_R',flex=-58*r-10*z,pit=-8*u,at='Chest',aw=S01(u,.0,.6),ad=((-.05+.13*v)*leg,(.14+.26*v)*leg,(.36-.10*v)*leg)) if a<=t<a+.37 else None); po.add('Chest',y=(-4*r+7*z),r=-3*u); m.look(po,p=3*u,y=-3*u)
        low(po,.03*leg*bump(t,0,.1,.85,1),-.02*bump(t,0,.1,.85,1)); ears(po,18*bump(t,0,.1,.85,1),6*bump(t,0,.1,.85,1)); m.wag(po,t,12,2,.12)
    def knead(po,t,s):
        low(po,.05*leg); po.add('Hips',p=-3); m.look(po,p=-12+1.5*sin(2*t))
        for i,e in enumerate(LEGS[:2]): b=.5-.5*cos(t+.5*i); po.foot(e,x=-sg(e)*.015,f=.07*leg-.02*b,z=.055*leg*b,pit=-16*b,flex=-24*b); po.add('Scapula'+e[1:],p=3*b)
        po.add('Chest',r=2.6*sin(t)); m.smile(po,1.); m.breathe(po,t,1,1.6); ears(po,3*sin(t)); m.wag(po,t,5,1,.12,p=6)
    w=base['w']; o=dict(WalkBack=(w*1.35,True,back_walk,-base['sp'](W,w*1.35)),TurnLeft=(1.0*q,True,turn(1),0,dict(turn=round(TA/(.66*q),1))),TurnRight=(1.0*q,True,turn(-1),0,dict(turn=-round(TA/(.66*q),1))),Jump=(1.25,False,jump,0),Swim=(.85*q,True,swim,0),
        StandUp=(1.0,False,lambda po,t,s: base['sitdown'](po,1-t,s),0),GetUp=(1.4,False,lambda po,t,s: base['liedown'](po,1-t,s),0),FallAsleep=(2.4,False,asleep,0),Sleep=(SL,True,sleep,0),WakeUp=(1.9,False,awake,0),Drink=(2.4,True,drink,0),Sniff=(3.6,True,sniff,0),
        Scratch=(3.0,False,scratch,0),Shake=(1.7,False,shake,0),Yawn=(2.2,False,yawn,0),RollOver=(3.6,False,rollover,0),BellyUp=(3.0,True,belly,0),Dig=(.52,True,dig,0),Cower=(2.4,True,cower,0),Hurt=(.7,False,hurt,0),Die=(1.7,False,die,0))
    if c: o.update(Hiss=(2.0,False,hiss,0),Groom=(4.0,True,groom,0),Knead=(1.5,True,knead,0),Stalk=(w*1.7,True,stalk,base['sp'](W,w*1.7)),Pounce=(1.8,False,pounce,0),Swipe=(1.25,False,swipe,0),ScratchPost=(.9,True,post,0))
    else: o.update(Growl=(2.4,True,growl,0),Howl=(3.4,False,howl,0),GivePaw=(2.4,False,paw,0),Beg=(2.4,True,beg,0),Point=(4.0,True,point,0),PickUp=(1.7,False,pick,0),Greet=(2.4,False,greet,0))
    return o
FASTEST=('Run','Jump','Swipe','Pounce','Trot')
FAST=('Run','Trot','Bark','Meow','Jump','Swim','Scratch','Shake','Dig','Hurt','Die','Pounce','Swipe','Hiss','Growl','Cower','Greet','Groom','ScratchPost','Drink','Happy')
