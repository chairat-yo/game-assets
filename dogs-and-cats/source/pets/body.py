"""One adjustable four-legged pet. A breed is a set of numbers; this file turns them into landmarks, a sculpt
(signed distance field) and a quad cage. Every dog and cat shares the same cage layout, so they share one UV map,
one skeleton and one set of coat painters.
Units: the height at the withers is 1. Axes in this file: x = left, f = forward, z = up."""
import numpy as np
from .shape import Shape,P,spline,nrm
from . import kern as K
DOG=dict(FSET=.140,HD=1.22,kind='dog',
    # body
    BL=1.05,LEG=.52,CW=.180,WW=.135,HW=.135,TUCK=.09,DIP=.003,ARCH=.0,CROUP=.05,SLOPE=.0,BONE=1.15,PAW=1.08,ANG=.5,MUS=.5,FW=.105,RW=.105,BOW=0.,CHEST=.0,
    # neck
    NL=.20,NA=55.,NT=1.12,DEW=0.,
    # head: HL length of the head, MZ part of it that is muzzle, HP pitch
    HL=.41,MZ=.410,HP=10.,SW=1.04,DOME=.25,STOP=.6,MW=1.08,TIP=1.05,MD=1.10,FLEW=.3,BR=0.,LAY=0.,UB=0.,VEE=0.,CHK=.3,OCC=.3,NOSE=.84,LIFT=0.,
    EX=.238,ES=.885,EH=.128,ER=.092,ELOOK=(.44,.89,.04),EOPEN=(66,34,-28),ETILT=-8.,HAW=0.,
    # ears: L length and W width in head lengths; see ears.py
    EAR='drop',EL=.60,EW=.35,EA=0.,
    # tail
    TAIL='sabre',TL=.55,TT=.034,
    WR=0.)          # wrinkles on the face
CAT=dict(DOG,kind='cat',FSET=.128,HD=1.08,CHEST=.0,BL=1.17,LEG=.450,CW=.158,WW=.150,HW=.152,TUCK=.026,DIP=.006,ARCH=.012,CROUP=.0,BONE=.96,PAW=1.02,ANG=.65,FW=.092,RW=.090,NL=.115,NA=62.,NT=1.0,HL=.39,MZ=.195,HP=8.,EAR='cat',EL=.37,EW=.34,TAIL='cat',TL=.95,TT=.040,EX=.205,ES=.925,EH=.105,ER=.128,ELOOK=(.27,.95,.05),EOPEN=(57,35,-29),ETILT=-17.,EDEEP=.80,FLEW=0.,NOSE=.70,MD=1.,CHK=.3)
TOES=((-.70,.040,.92),(-.245,.064,1.),(.245,.064,1.),(.70,.040,.92))   # sideways, forward, size
NH=18; NB=14; NN=5; NHD=14; NR=NB+NN+NHD; H0=NB+NN          # columns of a half ring; body, neck and head rows
HIND=(1,5,9,14); FORE=(9,12,9,14); EARH=(H0+2,H0+3,2,8); EYEH=(H0+5,H0+8,4,7); LIPQ=6
class Pet:
    """landmarks of one breed"""
    def __init__(s,p):
        s.p=p; g=lambda k: p[k]; s.cat=p['kind']=='cat'; L=s.L=g('LEG'); T=s.T=1-L; s.fr,s.fs=-g('BL')/2,g('BL')/2; t=s.t=min(T/.48,g('BL')/.92)
        s.SU=g('HL')*(1-g('MZ')); s.hd=g('HD'); s.m=g('MZ')/(1-g('MZ')); s.CW=g('CW'); s.flat=float(np.clip((.80-s.m)/.4 if s.cat else (.50-s.m)/.3,0,1))
        # front leg: shoulder, elbow, wrist, foot
        ef=s.fs-g('FSET')*t; x=g('FW'); b=g('BOW'); s.F=dict(top=(.055,s.fs-.235*t,L+.90*T),sh=(x*.98,s.fs-.045*t,L+.36*T),el=(x*1.04,ef,L+.03),wr=(x*(1-.10*b),ef+.012,L*.36+.012),pa=(x*(1+.12*b),ef+.030,.060),to=(x*(1+.16*b),ef+.075*g('PAW'),.022))
        # hind leg: hip, knee, hock, foot
        a=g('ANG'); y=g('RW'); r=s.fr; hb=.015 if s.cat else .045; s.H=dict(hip=(y*.85,r+.140*t,L+.58*T),kn=(y*1.10,r+(.170-hb*.45+.05*a)*t,L*.93),ho=(y*.94,r+(.000-hb-.085*a)*t,L*.44+.01),pa=(y*.92,r+(.010-hb-.03*a)*t,.060),to=(y*.92,r+(.050-hb-.03*a)*t+.02*g('PAW'),.022))
        # neck and head
        na=np.radians(g('NA')); d=np.array([0,np.cos(na),np.sin(na)]); s.N0=np.array([0,s.fs-.17*t,L+.70*T]); s.N1=np.array([0,s.fs-.13*t,L+.80*T])+d*(g('NL')*1.12+.075); s.nd=d
        hp=np.radians(g('HP')); s.ax=np.array([0,np.cos(hp),-np.sin(hp)]); s.up=np.array([0,np.sin(hp),np.cos(hp)]); s.O=s.N1-(s.ax*.26-s.up*.02)*s.SU
        s.HR=(-g('HP'),0,0); s.nose=1+s.m
    def h(s,x,a,h):
        """head frame in skull units: x left, a along the head from the back of the skull (0) over the stop (1) to the nose (1+m), h up"""
        return tuple(s.O+(s.ax*a+s.up*h*s.hd+np.array([x,0,0]))*s.SU)
    # ---------------------------------------------------------------- topline and tail
    def top(s,f):
        p=s.p; t=s.t; cr=.030 if s.cat else .004; q=[(s.fr+.0,.888-cr*1.6-p['CROUP']-p['SLOPE']),(s.fr+.05*t,.928-cr-p['CROUP']*.8-p['SLOPE']),(s.fr+.15*t,.968-p['CROUP']*.30-p['SLOPE']+p['ARCH']*.4),(s.fr+.28*t,.974-p['SLOPE']*.75+p['ARCH']),(s.fr+.42*t,.970-p['SLOPE']*.5+p['ARCH']*.8-p['DIP']*.5),(s.fs-.42*t,.973-p['SLOPE']*.2-p['DIP']),(s.fs-.24*t,.990),(s.fs-.13*t,.965),(s.fs-.05*t,.87),(s.fs,.76)]
        a,b=zip(*q); return np.interp(f,a,b)
    def torso(s,S):
        p=s.p; L,T,t=s.L,s.T,s.t; r,e=s.fr,s.fs; W,WW,HW=p['CW'],p['WW'],p['HW']; tu=p['TUCK']; ch=p['CHEST']
        rows=[(r+.004*t,s.top(r+.004*t),L+.38*T,HW*.42),(r+.05*t,s.top(r+.05*t),L+.26*T,HW*.82),(r+.15*t,s.top(r+.15*t),L+.16*T+tu*.5,HW*1.0),(r+.28*t,s.top(r+.28*t),L+.10*T+tu*.85,HW*.93),(r+.40*t,s.top(r+.40*t),L+.03*T+tu*.72,WW*1.02),(e-.44*t,s.top(e-.44*t),L+.01*T+tu*.24,W*.93),(e-.33*t,s.top(e-.33*t),L-.005,W),(e-.23*t,s.top(e-.23*t),L-.020,W*.97),(e-.14*t,s.top(e-.14*t),L+.040*T,W*.86),(e-.06*t,s.top(e-.06*t),L+.20*T-ch*.3,W*.68),(e-.01*t+ch*.5,s.top(e)-.02,L+.38*T-ch*.6,W*.44)]
        if rows[5][0]-rows[4][0]>.12: f=.5*(rows[4][0]+rows[5][0]); rows.insert(5,(f,s.top(f),.45*rows[4][2]+.55*rows[5][2],.45*rows[4][3]+.55*rows[5][3]))
        if rows[5][0]<=rows[4][0]+.02: f=.5*(rows[4][0]+rows[5][0]); rows[4]=(f-.012,)+rows[4][1:]; rows[5]=(f+.012,)+rows[5][1:]
        if s.cat: rows=rows[:-4]+[(f,a,b+db*T,w*kw) for (f,a,b,w),db,kw in zip(rows[-4:],(.02,.05,.07,.06),(.93,.84,.80,.80))]
        S.loft([[f,a,b,w,b+(a-b)*(.46 if i>4 else .55),1.9,2.1] for i,(f,a,b,w) in enumerate(rows)],cap=(.034,.05)); s.rows=rows
        # brisket between the front legs, shoulder blade and upper arm, haunch
        mu=p['MUS']; F=s.F; H=s.H; x=F['sh'][0]
        S.ell((x*.95,s.fs-.13*t,L+.55*T),(.052+.025*mu,.10*t,.27*T),.08,R=(24,0,-4)); S.ell((x*(.94 if s.cat else 1.0),s.fs-.105*t,L+.22*T),(.046+.024*mu,(.115 if s.cat else .130)*t,.085*T),.14,R=(54,0,0))
        S.ell((0,s.fs-(.150 if s.cat else .120)*t+ch*.4,L+(.50 if s.cat else .46)*T),(W*(.62 if s.cat else .66),(.080 if s.cat else .095)*t,(.23 if s.cat else .22)*T),.14 if s.cat else .12)
        S.ell((H['hip'][0]*1.02,s.fr+.135*t,L+.44*T),(.060+.022*mu,.150*t,.27*T),.06,R=(6,0,0)); S.ell((H['hip'][0]*.86,s.fr+.050*t,L+.42*T),(.050+.014*mu,.074*t,.20*T),.09,R=(-16,0,0))
        S.ell((H['hip'][0]*1.0,s.fr+.088*t,L+.17*T),(.044+.014*mu,.080*t,.24*T),.08,R=(-8,0,0))      # haunch, buttock, back of the thigh
    def legs(s,S):
        p=s.p; b=p['BONE']*1.14; k=p['PAW']*1.06; mu=p['MUS']; F=s.F; H=s.H; L=s.L; mid=lambda a,c,u,df=0.: [a[i]*(1-u)+c[i]*u+(df if i==1 else 0) for i in range(3)]
        th=min(1.,.55+.45*L/.5)       # short legs are relatively thick
        e,w,q=F['el'],F['wr'],F['pa']
        S.tube([[*mid(F['sh'],e,.55),.062,.092,.090],[*e,.052*b+.008*mu,.064*b+.008,.074*b+.008],[*mid(e,w,.28),.047*b+.006*mu,.055*b,.062*b],[*mid(e,w,.62),.037*b,.040*b,.045*b],[*mid(e,w,.88),.032*b,.033*b,.035*b],[*w,.039*b,.038*b,.041*b],[*mid(w,q,.45),.031*b,.029*b,.034*b],[*mid(w,q,.85),.036*b,.034*b,.036*b],[q[0],q[1]+.012,.040,.042*b,.040*b,.036*b]],k=.035,mir=True,n=34,up=(0,1,0),cap=(.05,.02))
        S.ell((w[0]*1.0,w[1]-.034*b,w[2]+.012),(.014*b,.014*b,.018*b),.018)      # pisiform pad behind the wrist
        if not s.cat:
            S.ell((e[0]*1.03,e[1]-.062*b,e[2]+.012),(.013*b,.018*b,.028*b),.020)      # point of the elbow
            cw=p['CW']; S.crease([(cw*.80,s.fs-.335*s.t,L+.62*s.T),(cw*.94,s.fs-.315*s.t,L+.36*s.T),(cw*.90,s.fs-.275*s.t,L+.12*s.T)],.045,.006+.010*mu)      # edge of the muscles of shoulder and upper arm
        h,n,o,q=H['hip'],H['kn'],H['ho'],H['pa']; t=s.t
        S.tube([[h[0]*1.02,h[1]-.005,h[2],.070+.01*mu,.120*t,.125*t],[*mid(h,n,.52,-.022*t),.062+.014*mu,.100*t,.122*t],[n[0],n[1]-.032*t,n[2]+.012,.051*b+.012*mu,.070*t,.108*t],[*mid(n,o,.32,-.004),.043*b+.006*mu,.054*b,.072*b+.004],[*mid(n,o,.62),.032*b,.039*b,.050*b],[*mid(n,o,.86),.026*b,.030*b,.036*b],[*o,.029*b,.033*b,.038*b],[*mid(o,q,.40),.027*b,.027*b,.031*b],[*mid(o,q,.80),.031*b,.030*b,.032*b],[q[0],q[1]+.014,.040,.037*b,.038*b,.034*b]],k=.04,mir=True,n=40,up=(0,1,0),cap=(.05,.02))
        S.ell((o[0],o[1]-.022*b,o[2]+.026),(.012*b,.012*b,.030*b),.026)          # point of the hock
        for (x,f,_),z in ((F['pa'],1.),(H['pa'],.93)):
            c=.052*k*z; S.ell((x,f+.006*k,.033*k),(c*.88,.050*k*z,.034*k),.020)
    def neckhead(s,S):
        p=s.p; h=s.h; U=s.SU; nt=p['NT']; w=p['CW']/.18; t=s.t; T=s.T; n0=np.array([0,s.fs-.165*t,s.L+.58*T]); n1=np.array(h(0,.34,-.14) if s.cat else h(0,.22,-.07)); d=s.nd; ln=np.linalg.norm(n1-n0); r1=np.array([.43*p['SW']*.84,.415,.45])*U; r0=np.array([.108*w,.165*T/.48,(.165 if s.cat else .185)*T/.48]); r1=r1*([.76,.68,.78] if s.cat else float(np.clip(.64/(1-p['MZ']),.74,1.))); g=lambda u: (r1+(r0-r1)*(1-u)**2.3)*(nt if u<.8 else 1+(nt-1)*.6)
        a=n0; b=n1; m1=a+d*ln*.36+np.array([0,.01,0]); m2=b-d*ln*.30-s.ax*.05*U
        S.tube([[*a,*g(0)],[*m1,*(g(.34)*[1,.95,1.])],[*m2,*(g(.70)*[1,.95,.97])],[*b,*g(1.)]],k=.10,n=30,cap=(.10,.06))
        S.ell((0,s.fs-.235*t,s.top(s.fs-.235*t)-(.092 if s.cat else .075)*T/.48),(.055*w+.02,.17*t,.075*T/.48),.12,R=(8,0,0))
        if p['DEW']>0: q=.5*(m2+b); S.ell((0,m2[1]+.10*U,m2[2]-.42*U),(.10*U,.30*U,(.22+.34*p['DEW'])*U),.09*U*4,R=(p['NA']-90,0,0))
        (s.cathead if s.cat else s.doghead)(S)
    def doghead(s,S):
        p=s.p; h=s.h; U=s.SU; m=s.m; R=s.HR; e=lambda c,r,k,rot=(0,0,0),**kw: S.ell(h(*c),tuple(np.array(r)*[1,1,s.hd]*U),k*U,R=(R[0]+rot[0],rot[1],rot[2]),**kw); B=lambda c,r,a,**kw: S.bump(h(*c),tuple(np.array(r)*U),a*U,R,**kw); C=lambda pts,w,d,**kw: S.crease([h(*q) for q in pts],w*U,d*U,**kw)
        sw,dm,st,mw=p['SW'],p['DOME'],p['STOP'],p['MW']; tip=p['TIP']; md=p['MD']; fl=p['FLEW']; la=p['LAY']; br=p['BR']; ub=p['UB']
        # brain case, forehead, occiput, cheeks
        e((0,.42,.03),(.42*sw,.48,.325+.105*dm),.10); e((0,.62,.08+.06*dm),(.35*sw,.37,.255+.115*dm),.14)
        e((0,.07,.15),(.11,.15,.14+.07*p['OCC']),.18); e((.16*sw,.85,.17+.02*st),(.12*sw,.15,.080+.055*st),.12)
        ck=p['CHK']; e((.31*sw,.58,-.06),(.13+.05*ck,.30,.20+.03*ck),.14,rot=(8,0,6)); e((.22*sw,.47,-.21*md-.01),(.17+.05*ck,.30,.25*md+.03*ck),.14,rot=(-10,0,0))
        if ck>.6: e((.34*sw,.52,-.16),(.15+.13*(ck-.6),.24,.25),.12)
        # muzzle: bridge and upper lips, then the lower jaw
        zt=.205-.075*st; ln=max(m,.08); hh=lambda u: .0+la*max(u,0)*.9; lipz=lambda u: -.225*md-.055*fl*np.sin(np.pi*np.clip(u*.8+.1,0,1))+hh(u)
        rows=[]
        for u in (-.42,-.12,.12,.38,.62,.80):
            k=np.interp(u,[-.42,0,1],[1.22,1.05,.76*tip+.02]); top=np.interp(u,[-.42,-.12,.12,.4,.9],[zt+.02,zt,zt-.020-.02*st,zt-.038-.02*st,zt-.055-.018*st])+br*.10*np.sin(np.pi*np.clip((u+.35)/1.3,0,1))+.03; lo=np.interp(u,[-.42,.12,.6,.9],[.31,.305,.290*tip**.6,.245*tip])*md
            rows.append([*h(0,1+u*ln+(.03 if u>.5 else 0),hh(u)-.03),.268*mw*k*U,top*U*s.hd,lo*U*s.hd,1.95,2.35])
        S.tube(rows,k=.11*U,n=40,cap=(.10*U,.060*U))
        e((.122*mw*tip**.5,1+.66*ln,-.160-.06*fl+hh(.7)),(.112*mw,.22*ln+.060,.135+.080*fl),.085)                            # cushion of the upper lip
        if fl>.35: e((.185*mw,1+.36*ln,-.235-.12*fl+hh(.3)),(.060*mw,.27*ln+.10,.11+.12*fl),.07)                 # hanging flews
        j=[]
        for u in (-1.,-.45,-.05,.35,.74): x=np.interp(u,[-1,-.45,0,1],[.27*sw,.23*mw,.178*mw,.118*mw*tip+.012]); j.append([*h(0,1+u*ln*(1+ub) if u>0 else 1+u*max(ln,.55),np.interp(u,[-1,-.45,0,1],[-.29,-.355,-.375,-.320])*md+hh(max(u,0))),x*U,.10*U*s.hd,np.interp(u,[-1,-.45,0,1],[.18,.19,.155,.110])*U*md*s.hd])
        j.append([*h(0,1+.86*ln*(1+ub),-.315*md+hh(1.)),.080*mw*tip*U,.075*U*s.hd,.080*U*md*s.hd]); S.tube(j,k=.09*U,n=40,cap=(.08*U,.05*U))
        # nose
        e((0,1+.70*ln-p.get('NBACK',0.)*.4,-.085+hh(.8)+p['LIFT']*.45),(.125*mw*tip**.5,.20*ln+.062,.150*md),.07)                             # between the two cushions, under the nose
        n=p['NOSE']; s.nz=(0,1+ln-.055-p.get('NBACK',0.),zt-.112-.018*st+hh(1.)+br*.02+p['LIFT']); a=s.nz; W=s.nw=.150*n; Hn=s.nh=.116*n; e((0,a[1]-.01,a[2]+.004),(W*.97,.108*n,Hn*.98),.022); e((W*.50,a[1]+.026*n,a[2]-.014*n),(W*.52,.084*n,Hn*.80),.030); C([(0,a[1]+.125*n,a[2]+.02*n),(0,a[1]+.090*n,a[2]-Hn*.95),(0,1+ln-.05,a[2]-.200*md)],.020,.020)
        B((0,.72,.36),(.05,.25,.08),-.030*(1-dm)); B((.27*sw,.985,.02),(.07,.10,.06),-.040); B((0,1.02,zt+.02),(.10,.10,.07),-.035*st)
        fr_=1+ln-.012; l0=min(a[2]-.205*md,-.262*md-.065*fl+hh(.9)+.036-.010*s.flat+.02*fl); sm=p.get('SMILE',0.); l1=l0-hh(.9); s.lip=[(0,fr_-.014,l0-.004*sm),(.055*mw,fr_-.022,l0-.012*md-.016*fl-.010*sm),(.120*mw*tip**.5,1+ln*.82,l1-.020*md-.036*fl+hh(.8)+.030*sm),(.180*mw,1+ln*.52,l1-.032*md-.062*fl+hh(.5)+.085*sm),(.225*mw,1+ln*.22,l1-.034*md-.050*fl+hh(.2)+.125*sm),(.250*mw,1-.02,l1-.018*md-.018*fl+.160*sm),(.262*mw,.93,l1+.006*md+.200*sm)]; s.lip=[(a_,b_,c_+p['VEE']*k_) for (a_,b_,c_),k_ in zip(s.lip,(.110,.085,.020,-.040,-.060,-.050,-.030))]      # VEE: heavy upper lips, the mouth is high under the nose and falls to both sides
        s.eyep=(p['EX']*min(1.12,sw**.6),p['ES'],p['EH']+.015*(1-st)); s.earp=(.285*sw,.36,.235+.05*dm)
        w=p['WR']
        if w>0:
            for f0,z0,a_ in ((.93,.30,1.),(.80,.37,.8),(.66,.42,.55)): C([(0,f0,z0+.02),(.12,f0-.01,z0+.04),(.24*sw,f0-.05,z0-.05)],.040,.022*w*a_)
            C([(.05,1.03,.20),(.16,1.0,.10),(.24*mw,.98,-.06),(.25*mw,.95,-.20)],.040,.024*w); C([(0,1+.12*ln,zt+.03),(.10,1+.10*ln,zt-.02),(.20*mw,1+.02,0)],.036,.022*w)
    def cathead(s,S):
        p=s.p; h=s.h; U=s.SU; m=s.m; R=s.HR; e=lambda c,r,k,rot=(0,0,0),**kw: S.ell(h(*c),tuple(np.array(r)*[1,1,s.hd]*U),k*U,R=(R[0]+rot[0],rot[1],rot[2]),**kw); B=lambda c,r,a,**kw: S.bump(h(*c),tuple(np.array(r)*U),a*U,R,**kw)
        sw,dm,st,mw=p['SW'],p['DOME'],p['STOP'],p['MW']; ln=max(m,.08); md=p['MD']; n=p['NOSE']; ck=p['CHK']; br=p['BR']; lf=p['LIFT']; nb=p.get('NBACK',0.)
        e((0,.50,.07),(.44*sw,.44,.37+.06*dm),.10); e((0,.68,.12+.05*dm),(.36*sw,.31,.25+.09*dm),.14); e((0,.20,-.02),(.26*sw,.18,.26),.2)
        e((.26*sw,.60,-.06),(.21+.07*ck,.33,.23+.06*ck),.14,rot=(4,0,5)); e((.15*sw,.76,-.20),(.17+.05*ck,.30,.15+.04*ck),.12)                     # cheek bones, jaw
        nh=.075+lf; na=1+ln-.045-nb
        S.tube([[*h(0,.72,.19),.19*U,.13*U,.16*U,2.2,2],[*h(0,.90,.150-.03*st+br*.05),.155*mw**.5*U,.085*U,.15*U,2.3,2],[*h(0,1+.30*ln,.085-.035*st+br*.06+lf*.6),.128*mw**.5*U,.060*U,.14*U,2.4,2],[*h(0,na-.03,nh-.022),.092*mw**.5*U,.044*U,.10*U,2.3,2]],k=.10*U,n=30,cap=(.05*U,.030*U))
        e((.095*mw,1+.56*ln,-.085+lf*.45),(.128*mw,.084+.245*ln,.092*md**.5),.085,rot=(-6,0,20)); e((0,1+.52*ln,-.235*md+lf*.35),(.130*mw,.07+.27*ln,.092),.085); e((0,.86,-.215*md),(.21*mw**.5,.26,.115),.11) # whisker pads, chin, floor of the mouth
        s.nz=(0,na,nh-.030); e(s.nz,(.054*n,.052,.040*n),.020); B((0,1+.1*ln,.15),(.09,.10,.07),-.030*st); B((.17,.98,.0),(.05,.08,.06),-.020)
        fr=1+.60*ln+(.070+.27*ln)*.90; q=-.135+lf*.45
        s.lip=[(0,fr-.006,q),(.055*mw,fr-.004,q-.030*md),(.120*mw,fr-.045,q-.050*md),(.172*mw,1+.40*ln,q-.062*md),(.205*mw,1.01,q-.060*md),(.220*mw,.965,q-.050*md),(.230*mw,.93,q-.036*md)]; sm=p.get('SMILE',0.); s.lip=[(a_,b_,c_+sm*k_) for (a_,b_,c_),k_ in zip(s.lip,(.0,-.006,.012,.030,.046,.060,.074))]
        s.eyep=(p['EX']*min(1.1,sw**.5),p['ES'],p['EH']); s.earp=(.27*sw,.38,.27)
    def shape(s):
        S=Shape(); s.torso(S); s.legs(S); s.neckhead(S); s.tailroot(S); p=s.p; d=np.array(p['ELOOK'],float); look=nrm(np.array([d[0],0,0])+s.ax*d[1]+s.up*d[2]); R=p['ER']*s.SU; e0=np.array(s.h(*s.eyep)); q=P(K.project(P(e0+look*.05*s.SU)[None],S.pack(),it=10,maxstep=.03)[0]); C=q-look*R*p.get('EDEEP',.80); s.eye=dict(C=C,look=look,R=R,open=p['EOPEN'],tilt=p['ETILT'])
        S.ell(C-look*R*.10,(R*1.20,)*3,R*1.1); S.ell(C+s.up*R*(.80 if s.cat else .66)-look*R*(.22 if s.cat else .12)+[.10*R,0,0],(R*1.05,R*.95,R*.62),R*1.0,R=(s.HR[0],0,0)); return S
    def tailroot(s,S):
        c=s.tailcurve(); k=s.p['TT']; S.tube([[0,c[0][1]+.11,c[0][2]-.004,k*1.9,k*1.5,k*1.6],[0,c[0][1]+.05,c[0][2]+.002,k*1.6,k*1.35,k*1.5],[*c[0][:3],k*1.18,k*1.1,k*1.2],[*c[2][:3],k*.98,k*.98,k*.98]],k=.07,n=12,up=(0,.4,1),cap=(.03,.02))
    def tailcurve(s,lean=False):
        """centre line and radius of the tail"""
        p=s.p; from .tails import curve; b=np.array([0,s.fr-.006,s.top(s.fr+.05*s.t)-p['TT']*.80-.012]); return curve(p,b,lean=lean)
# ---------------------------------------------------------------- cage
AL=[(0,0),(8,88),(9,106),(14,160),(NH,180)]; AF=[(0,0),(4,33),(7,66),(11,107),(14,144),(NH,180)]
HS=[.05,.17,.31,.50,.61,.71,.81,.91,1.02]      # head rows behind the muzzle
def rows(s):
    """centre, tilt and reach of every ring from the rump to the muzzle"""
    p=s.p; t,T,L=s.t,s.T,s.L; r,e=s.fr,s.fs; fb=[r+x*t for x in (.018,.055,.105,.160,.215,.275)]; fe=[e-x*t for x in (.250,.185,.128,.086,.056)]; mid=np.linspace(fb[-1],fe[0],NB-len(fb)-len(fe)+2)[1:-1]; f=np.r_[fb,mid,fe]; lo=np.interp(f,[q[0] for q in s.rows],[q[2] for q in s.rows]); hi=np.array([s.top(x) for x in f]); zc=lo+(hi-lo)*.52; tl=np.interp(np.arange(NB),[0,1,NB-4,NB-3,NB-2,NB-1],[-10,0,0,-10,-24,-38]); zc[-2:]+=[.02*T,.05*T]
    R=[dict(f=a,z=b,tilt=c,up=.55,side=.42,down=.60) for a,b,c in zip(f,zc,tl)]
    a=np.array([f[-1],zc[-1]]); b=np.array(s.h(0,.03,-.10))[1:]; d=s.nd[1:]; ln=np.linalg.norm(b-a); q=spline(np.array([[0,*a],[0,*(a+d*ln*.36)],[0,*(b-d*ln*.30)],[0,*b]]),60)[:,1:]; NA=p['NA']
    for u,k in zip((.22,.43,.63,.82,1.),(.92,1.,.88,.55,.18)): i=int(u*59); R.append(dict(f=q[i,0],z=q[i,1],tilt=-NA*k,up=.34,side=.30,down=.40))
    ln=max(s.m,.08); hs=HS+[1+ln*x for x in (.17,.34,.51,.68,.84)]; Lp=spline([s.h(*q) for q in s.lip],160); hh=lambda u: p['LAY']*max(u-1,0)/ln*.9; fl=s.flat; k0=len(R)
    fs=[.05,.17,.31,.48,.57,.60,.64,.70,.80,.88,.96,1+.14*ln,1+.38*ln,1+.62*ln]; fc=[0,0,0,0,6,22,36,48,56,54,46,36,25,14]; hs=[a*(1-fl)+b*fl for a,b in zip(hs,fs)]
    for a_ in hs: k=np.interp(a_,[.16,.6,1.,1.4],[.4,1,1,1]); q=s.h(0,a_,np.interp(a_,[.1,.6,1.,1.6],[-.10,-.08,-.12,-.15])+hh(a_)); R.append(dict(f=q[1],z=q[2],tilt=p['HP']*k-NA*.05*(1-k),up=.9*s.SU,side=.8*s.SU,down=1.0*s.SU))
    for i,(q,c_) in enumerate(zip(R[k0:],fc)): q['cone']=c_*fl; q.update(dict(lip=Lp,lipcol=5+LIPQ) if i>8 else {})
    mix=lambda a,b,t: [(j,(1-t)*np.interp(j,*zip(*a))+t*np.interp(j,*zip(*b))) for j in range(NH+1)]
    for i,q in enumerate(R): q['ang']=AL if i<NB-2 else mix(AL,AF,min(1,(i-NB+3)/3))
    return R
def cage(s):
    """half quad cage laid on the sculpt, mirrored. Returns the mesh dict"""
    from .cage import Cage,mirror_index,cast
    from . import parts as X,ears
    p=s.p; S=s.shape(); pr=s.pr=S.pack(); c=Cage(); H=s.h; U=s.SU; _ax,_up=s.ax,s.up; ln=max(s.m,.08); lay=p['LAY']; L=s.L
    B=X.rings(c,pr,rows(s),NH,lambda r,j:'torso' if r<H0 else 'head'); n=NR
    c.cap('rump',B[0],8,5,'torso',mid=True,push=P([0,-.045,0])); tc=np.array(s.tailcurve()); b=tc[0]; tt=p['TT']
    X.tail(c,'rump',(1,3,1),tc.tolist(),10,root=((0,b[1]+.010,b[2]+tt*1.5),(0,b[1]-.004,b[2]-tt*1.6),tt*1.45),start=.06,pr=pr)
    if s.flat>.02:      # short faces: the last rings close in on the nose and the mouth instead of standing square to the head
        nz=s.nz; mw=p['MW']; no=p['NOSE']; W,Hn=(.050*no,.038*no) if s.cat else (s.nw,s.nh); Lq=spline([H(*a) for a in s.lip],200); ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Lq,axis=0),axis=1))]; i=np.searchsorted(ar,ar[-1]*(.40 if s.cat else .42)); q=(Lq[i]-s.O)/U; lx,lh=q[0],q@_up; md=p['MD']; cz=(-.40 if s.cat else -.47)*md+(p['LIFT']*.3 if s.cat else lay*.9)
        up_=spline(np.array([[0,nz[2]+Hn+.050,0],[W*.75+.02,nz[2]+Hn*.95+.040,0],[W*1.25+.045,nz[2]+Hn*.35,0],[.5*(W*1.3+.05+lx)+.02,.5*(nz[2]+lh)+.01,0],[lx,lh,0]]),12); dn=spline(np.array([[lx,lh,0],[lx*.86,lh+(cz-lh)*.50,0],[lx*.50,lh+(cz-lh)*.90,0],[0,cz,0]]),NH-5-LIPQ+1)[1:]; g=np.r_[up_,dn]
        e=cast(pr,[H(a,1+ln+.05,b) for a,b,_ in g],-_ax); e[5+LIPQ]=Lq[i]; E_=np.array([P(x) for x in e]); w0=float(np.clip(s.flat*2.5,0,1)); r0=np.array([c.v[i] for i in B[H0+8]])
        for r in range(H0+9,n): 
            u=(r-H0-8)/(n-1-H0-8); q=r0*(1-u)+E_*u; q=q if r==n-1 else K.project(q,pr,it=12,maxstep=.03); q[[0,-1],0]=0
            for i,x in zip(B[r],q): c.v[i]=c.v[i]*(1-w0)+x*w0; c.rel[i]=.5 if r<n-1 else .15
    # front of the muzzle
    F=c.cap('face',B[-1],8,5,'head',mid=True); nz=s.nz; no=p['NOSE']; hh=lay*.9; md=p['MD']; lp=s.lip
    if s.cat: lf=p['LIFT']; W=.050*no; Hn=.038*no; back=p.get('NBACK',0.); pro=[(nz[1]-.018,nz[2]+.046*no),(nz[1]+.022,nz[2]+.034*no),(nz[1]+.044,nz[2]+.002),(nz[1]+.042,nz[2]-.022*no),(max(nz[1]+.030,lp[0][1]-.014),nz[2]-.044*no),None,(1+ln*.80,-.275*md+lf*.4)]; wd=[W*.95,W*1.10,W*1.02,W*.80,W*.40,0,.105*p['MW']]; drop=[.012,.014,.010,.0,-.004,0,0]
    else: W,Hn=s.nw,s.nh; pro=[(nz[1]-.070*no,nz[2]+Hn*.94),(nz[1]+.050*no,nz[2]+Hn*.86),(nz[1]+.108*no,nz[2]),(nz[1]+.100*no,nz[2]-Hn*.55),(nz[1]+.062*no,nz[2]-Hn*.98),None,(1+ln*.80*(1+p['UB']),-.400*md+hh)]; wd=[W*.90,W*1.02,W*1.10,W*1.04,W*.72,0,.105*p['MW']]; drop=[Hn*.55,Hn*.45,0,-Hn*.10,-Hn*.20,0,0]
    # lip line: the front part runs from the midline to the last ring, then one point per ring back to the corner
    q=LIPQ; Lp=spline([H(*a) for a in lp],400); ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Lp,axis=0),axis=1))]; near=lambda i: ar[np.argmin(np.linalg.norm(Lp-P(c.v[i]),axis=1))]; t=np.array([near(B[n-1-k][5+q]) for k in range(NMO+1)]); t[0]=np.clip(t[0],.10*ar[-1],.45*ar[-1]); t=.65*np.maximum.accumulate(t)+.35*np.linspace(t[0],ar[-1],NMO+1); t[-1]=ar[-1]; t=np.r_[np.linspace(0,t[0],6)[:-1],t]; mp=np.array([np.interp(t,ar,Lp[:,k]) for k in range(3)]).T
    for r in range(1,8):
        if r==q: continue
        a,h=pro[r-1]; E=P(c.v[F[r][5]]); M4=np.array(H(wd[r-1],a-(.075*no if not s.cat else .040) if r<6 else a-.05,h-drop[r-1])); M0=np.array(H(0,a,h)); mid_=np.array(H(wd[r-1]*.62,a-(.020*no if not s.cat else .010) if r<6 else a-.015,h-drop[r-1]*.35)); g=spline([M0,mid_,M4],41)
        c.fix(F[r][:5],g[:50:10],pr,-_ax if r>1 else -_up)
        for i in F[r][:5]: c.rel[i]=.02 if r<6 else .10
        if r==7: 
            for k in range(1,5): c.v[F[r][k]]=P(M0*(1-k/5)+E*k/5+np.array([0,0,-.02*U*np.sin(np.pi*k/5)])); c.rel[F[r][k]]=.3
    # nostrils
    hole=c.cut('face',2,4,1,3); hc=cast(pr,H((.064 if s.cat else .076)*no,nz[1]+.090*no,nz[2]-(.009 if s.cat else .012)),-_ax)[0]; nn=nrm(np.array([.95 if s.cat else .62,0,0])+_ax*.80+_up*(.0 if s.cat else .10)); hx=nrm(np.cross(_up,nn)); hx=hx if hx[0]>0 else -hx; hu=nrm(np.cross(hx,nn)); hu=hu if hu@_up>0 else -hu; th=np.radians([135,90,45,0,-45,-90,-135,180]); q=U*(no*.60 if s.cat else no*.88)
    ring=(lambda a,b,d,dx=0.: hc+(np.outer(np.cos(th)*a*.92+dx,hx)+np.outer(np.sin(th)*b*.58+np.cos(th)*a*.45,hu)-nn*d)*q) if s.cat else (lambda a,b,d,dx=0.: hc+(np.outer(np.cos(th)*a+dx,hx)+np.outer(np.sin(th)*b*(1+.35*np.cos(th)),hu)-nn*d)*q)
    c.fix(hole,ring(.044,.036,0),pr); I=c.tube('nostril',[P(ring(.034,.028,.012)),P(ring(.026,.022,.045,.010)),P(ring(.014,.012,.085,.016))],'head',first=hole,closed=True,pin=1,rel=0); c.cap('nosein',I[-1][:-1],2,2,'head',pin=1,rel=0)
    # mouth: closed lips and a pocket behind them
    q=LIPQ; path=[F[q][k] for k in range(5)]+[B[n-1-k][5+q] for k in range(NMO+1)]; c.fix(path,mp,pr); c.fix(path[:4],mp[:4],pr,-_ax); c.v[path[0]][0]=0
    dup=c.slit(path,lambda k:(k[0]=='face' and k[1]>=q) or (k[0]=='body' and k[1]>=n-1-NMO and k[2]>=5+q)); up=path[:-1]; lo=[dup[i] for i in up]; c.lips=[(path[k],path[k+1] if k+1<len(up) else -1,dup[path[k]],dup[path[k+1]] if k+1<len(up) else -1) for k in range(len(up))]+[(path[-1],path[-2],path[-1],dup[path[-2]])]; cen=np.array(H(0,1+ln*.35,(-.20*md+p['LIFT']*.4) if s.cat else -.24*md+hh*.35))
    def step(k,op,dp): return lambda a,sg,t: cen*[1,0,0]+np.array([a[0]*k,0,0])+(np.array([0,1,1])*(a*(1-dp)+cen*dp))+_up*(op*U*sg*(1-t*.8) if sg else 0)
    X.mouth(c,up,lo,path[-1],[step(.90,.004,.07),step(.79,.012,.18),step(.70,.050,.42),step(.50,.070,.85),step(.0,.040,1.2)] if s.cat else [step(.95,.004,.05),step(.86,.012,.16),step(.76,.055,.42),step(.55,.075,.85),step(.0,.040,1.2)])
    # eyes
    C,look,R_=s.eye['C'],s.eye['look'],s.eye['R']
    loop=c.cut('body',*EYEH); X.eye(c,pr,loop,EYEH[1]-EYEH[0],C,look,R_,open_=p['EOPEN'],tilt=p['ETILT'],socket=(1.42,1.36) if s.cat else (1.70,1.50),rings=((1.30,1.24,1.50),(1.08,1.15,1.16),(1.0,1.085),(1.0,1.015),(1.25,.97,1.9)))
    X.ball(c,'eyeball',C,look,R_)
    # ears
    loop=c.cut('body',*EARH); ears.lay(c,pr,s,loop,EARH[3]-EARH[2],8)
    # legs
    k=p['PAW']
    for nm,(a,e,j0,j1),lm,nu in (('F',FORE,('el','wr','pa'),9),('H',HIND,('hip','kn','ho','pa'),11)):
        A=s.F if nm=='F' else s.H; q=[np.array(A[x],float) for x in lm]; end=np.array([q[-1][0],q[-1][1]+.004,.092*k])
        if nm=='F': C=np.array([q[0]+[0,0,-.015],.5*(q[0]+q[1]),q[1],.45*q[1]+.55*end,end]); at=np.linspace(0,1,nu)
        else: C=np.array([.42*q[0]+.58*q[1]+[0,-.030*s.t,0],q[1]+[0,-.034*s.t,-.01],.5*(q[1]+q[2])+[0,-.006,0],q[2]+[0,.004,0],.5*(q[2]+end),end]); at=np.linspace(0,1,nu)
        C=spline(C,200); sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; i=np.searchsorted(sl/sl[-1],at).clip(0,199); T=nrm(np.gradient(C,axis=0))[i]; tl=np.degrees(np.arctan2(T[:,1],-T[:,2]))*np.interp(at,[0,.12,.8,1],[.3,.85,.8,0]); C=C[i]
        z_=1. if nm=='F' else .93; cc=.052*k*1.06*z_; cen=list(C)+[(A['pa'][0],A['pa'][1]+y*k,z*k) for y,z in ((.010,.070),(.012,.046),(.012,.024),(.012,.004))]; loop=c.cut('body',a,e,j0,j1); I=X.limb(c,pr,loop,e-a,cen,list(tl)+[0]*4,'leg'+nm,(.15 if nm=='F' else .19),paw=(len(C)+1,[(.245*cc,.095*k*z_),(.47*cc,.064*k*z_),(.76*cc,.062*k*z_),(1.0*cc,.012*k)])); c.cap('sole'+nm,I[-1][:-1],e-a,j1-j0,'sole'+nm,rel=.3)
        x,f=A['pa'][:2]; z=1. if nm=='F' else .93; cw=.052*k*1.06*z
        for i,(tx,tf,r) in enumerate(TOES):
            u,e_=lambda a: x+tx*cw*a,r*k*z; X.sweep(c,f'toe{nm}{i}',[[u(.74),f+(tf-.066)*k*z,.041*k*r,.0100*e_,.0135*e_],[u(.92),f+(tf-.030)*k*z,.0400*k*r,.0156*e_,.0200*e_],[u(1.02),f+(tf+.004)*k*z,.0290*k*r,.0164*e_,.0220*e_],[u(1.07),f+(tf+.028)*k*z,.0205*k*r,.0136*e_,.0160*e_]],8,'toe',nr=5,start=.5)      # each toe is a small arched shape set into the paw
            q=np.array([x+tx*cw*1.10,f+(tf+(.024 if s.cat else .031)*r)*k*z,(.026 if s.cat else .022)*k]); w=(.0030 if s.cat else .0062)*k; X.sweep(c,f'claw{nm}{i}',[[*(q+[0,-.012*k,.004*k]),w,w],[*(q+[tx*.003,.002*k,-.002*k]),w*.85,w],[*(q+[tx*.004,.006*k,-.011*k]),w*.35,w*.4]],4,'claw',nr=3)
    # teeth and tongue
    k=.62 if s.cat else 1.; kt=k*p.get('TEETH',1.); zl=(lp[0][2]+.02) if s.cat else None
    t0=np.array([H(.0,1+ln*.80,zl),H(.050*p['MW'],1+ln*.74,zl),H(.085*p['MW'],1+ln*.40,zl),H(.115*p['MW'],.98,zl)]) if s.cat else np.array([H(.0,1+ln*.86,-.245*md+hh*.86),H(.085*p['MW'],1+ln*.80,-.245*md+hh*.8),H(.130*p['MW'],1+ln*.45,-.245*md+hh*.45),H(.165*p['MW'],1.02,-.235*md)])
    for nm,dz,sg in (('U',.030*k,-1),('D',-.052*k,1)):
        q=t0+_up*dz*U*md; r=spline(q,7)*1.; r=r-_ax*(.05*U if sg>0 else .0)-[.012*U*(sg>0),0,0]; r[:,0]=np.maximum(r[:,0],.012*U); X.sweep(c,'teeth'+nm,[[*a,.014*U*kt,.034*U*md*kt] for a in r],4,'teeth',lat=tuple(_ax),up=tuple(_up),nr=6)
        a=.62*q[1]+.38*q[2]; a=a-_ax*(.03*U if sg<0 else -.055*U); d=_up*sg*U*md*(.8 if s.cat else 1)*p.get('TEETH',1.)**1.4; X.sweep(c,'fang'+nm,[[*(a-d*.02),.024*U*kt,.026*U*kt],[*(a+d*.06),.018*U*kt,.020*U*kt],[*(a+d*.125-_ax*.02*U),.005*U,.006*U]],4,'teeth',lat=(1,0,0),up=tuple(_ax),nr=3)
    r=[H(0,.92,lp[0][2]-.05),H(0,1+ln*.25,lp[0][2]-.035),H(0,1+ln*.50,lp[0][2]-.030),H(0,1+ln*.70,lp[0][2]-.025)] if s.cat else [H(0,.92,-.34*md),H(0,1+ln*.25,-.300*md+hh*.25),H(0,1+ln*.55,-.292*md+hh*.55),H(0,1+ln*.76,-.300*md+hh*.76)]; X.sweep2(c,'tongue',[[*a,w*p['MW']*U*k,.030*U*k] for a,w in zip(r,(.070,.084,.082,.060) if s.cat else (.10,.125,.136,.112))],5,'tongue',up=tuple(_up))
    M=c.build(); M['mirror']=mirror_index(M)
    # the two lips lie on each other: pairs of cage vertices, and of the edges between them
    g=lambda i,m: c.mir[c.new[i]] if m else c.new[i]; M['lips']=np.array([[g(a,m),g(b,m)] for a,_,b,_ in c.lips if a!=b for m in (0,1)]); M['lipe']=np.array([[g(a,m),g(a1,m),g(b,m),g(b1,m)] for a,a1,b,b1 in c.lips if a1>=0 for m in (0,1)])
    # leather of the nose: 1 inside, .5 on its border
    f=np.zeros(len(M['v']),np.float32)
    for r in range(1,6):
        for k in range(5):
            for m in (0,1): f[g(F[r][k],m)]=1. if 1<r<5 and k<4 else (.5 if k<4 or 1<r<5 else .30)
    for x in I[1:]:
        for i in x:
            for m in (0,1): f[g(i,m)]=1.
    M['nose']=f; f=np.zeros(len(M['v']),np.float32); f[M['lips'].ravel()]=1; M['lipf']=f; return M
NMO=6      # cells of the lip line from the front of the muzzle to its corner, which lies on row H0+7
def fitted(s,rounds=26):
    """cage relaxed on the sculpt, with the tail leaning to the side where it curls over the back"""
    from .cage import relax
    p=s.p; q=longer(p)
    if q is None: M=cage(s); v=relax(M,s.pr,rounds,.6); return M,v
    # short faces: fit the cage on the same animal with a longer muzzle, then push the muzzle in step by step
    from .cage import untangle,slack
    a=Pet(q); M=cage(a); v=relax(M,a.pr,rounds,.6); p=dict(dict(NBACK=0.),**p); keys=[k for k in q if q[k]!=p[k]]; A=K.Adj(M['q'],len(v)); free=(1-M['pin']).astype(np.float32); w=(M['rel']*free*.6).astype(np.float32); sym=M['mirror']; n=6; L0=marks(a)
    for i in range(1,n+1):
        b=s if i==n else Pet(dict(p,**{k:q[k]+(p[k]-q[k])*i/n for k in keys})); pr=b.pr=b.shape().pack(); L1=marks(b); v=warp(v,L0,L1,b); L0=L1
        for _ in range(8): v=K.project(A.smooth(v,w,1),pr,w=free,it=2,maxstep=.03); v[M['mid'],0]=0; v=.5*(v+v[sym]*[-1,1,1]).astype(np.float32)
        if i in(3,n): v=untangle(v,M['q'],pr,slack(M),sym=sym,mid=M['mid'].astype(bool),log=' face')
    M['v']=v.copy(); return M,v
def longer(p):
    """the numbers of the same animal with a normal muzzle, or None when it has one"""
    if p['kind']=='cat': return None if p['MZ']>=.185 and p['LIFT']<.02 else dict(p,MZ=.195,HL=p['HL']*(1-p['MZ'])/(1-.195),LIFT=0.,NBACK=0.)
    return None if p['MZ']>.34 else dict(p,MZ=.37,HL=p['HL']*(1-p['MZ'])/(1-.37),LIFT=0.,NBACK=0.,LAY=0.,UB=0.)
def marks(s):
    """points of the face that belong together on every head: (world points, mirrored)"""
    p=s.p; ln=max(s.m,.08); mw=p['MW']; md=p['MD']; hh=lambda u: p['LAY']*max(u,0)*.9; z=s.nz; lf=p['LIFT']; n=p['NOSE']; W,Hn=(.050*n,.038*n) if s.cat else (.150*n,.116*n); q=[(0,z[1]+.05*n,z[2]),(0,z[1],z[2]+Hn),(W,z[1],z[2]),(0,z[1],z[2]-Hn),*s.lip]
    if s.cat: q+=[(0,1+.72*ln,-.34*md+lf*.35),(.14*mw,1+.72*ln,-.02+lf*.45),(.10*mw,1+.35*ln,.09+lf*.5)]
    else: q+=[(0,1+.92*ln*(1+p['UB']),-.42*md+hh(1.)),(.09*mw,1+.70*ln*(1+p['UB']),-.46*md+hh(.8)),(.24*mw,1+.75*ln,-.06+hh(.75)),(.26*mw,1+.35*ln,-.05+hh(.35)),(0,1+.45*ln,.16+hh(.45))]
    f=[(0,.42,.42),(.30,.55,.30),(.42,.55,-.05),(.34,.75,-.18),(0,.98,.24),(.15,.95,.20),(p['EX'],p['ES'],p['EH']),(p['EX']+.10,p['ES']-.08,p['EH']),(p['EX']-.08,p['ES']+.04,p['EH']-.08),(.24,.82,-.32),(0,.80,-.44),(0,.40,-.42)]
    q=np.array(q+f,float); return (q*[1,1,1]+0.),s
def warp(v,L0,L1,b):
    """moves the front of the head so that the marks of the last step land on those of the next (thin-plate spline in the head frame)"""
    (q0,a),(q1,_)=L0,L1; m=lambda q: np.r_[q,q[q[:,0]>1e-6]*[-1,1,1]]; X0,X1=m(q0),m(q1); F=np.array([[1.,0,0],a.ax,a.up/a.hd]); G=np.array([[1.,0,0],b.ax,b.up*b.hd]); u=np.c_[v[:,0],-v[:,1],v[:,2]].astype(float); g=(u-a.O)/a.SU@F.T; sel=np.flatnonzero((g[:,1]>.45)&(g[:,1]<3)&(np.abs(g[:,0])<.7)&(g[:,2]>-.8)&(g[:,2]<.7)); r=lambda x,y: np.linalg.norm(x[:,None]-y[None],axis=2)
    N=len(X0); K_=np.zeros((N+4,N+4)); K_[:N,:N]=r(X0,X0); P_=np.c_[np.ones(N),X0]; K_[:N,N:]=P_; K_[N:,:N]=P_.T; R=np.r_[X1-X0,np.zeros((4,3))]; c=np.linalg.lstsq(K_,R,rcond=1e-10)[0]; x=g[sel]; d=r(x,X0)@c[:N]+np.c_[np.ones(len(x)),x]@c[N:]; k=np.clip((x[:,1]-.45)/.35,0,1); k=(k*k*(3-2*k))[:,None]
    o=v.astype(float).copy(); d=d*k; w=u[sel]+(a.O*0+(d*b.SU)@G); o[sel]=np.c_[w[:,0],-w[:,1],w[:,2]]; return o.astype(np.float32)
