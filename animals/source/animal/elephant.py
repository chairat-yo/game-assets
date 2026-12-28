"""Asian elephant bull, 2.75 m at the shoulder. Anatomy as a signed distance field."""
import numpy as np
from .shape import Shape,P,spline,nrm
# trunk centre line (x f z), lateral radius, front radius, back radius, exponents
TRUNK=[[0,1.65,2.10,.265,.20,.16,2.2,2.4],[0,1.74,1.86,.245,.19,.16,2.2,2.6],[0,1.80,1.58,.208,.175,.150,2.2,2.8],[0,1.825,1.30,.170,.152,.130,2.1,3.],[0,1.825,1.02,.142,.130,.112,2.1,3.],[0,1.81,.76,.120,.111,.097,2.1,3.],[0,1.795,.52,.101,.095,.083,2.1,2.8],[0,1.81,.33,.087,.082,.073,2.1,2.6],[0,1.85,.19,.078,.072,.066,2.,2.4],[0,1.89,.12,.075,.066,.062,2.,2.2]]
JAW=[[0,1.25,1.74,.215,.17,.19],[0,1.385,1.625,.190,.160,.175],[0,1.49,1.52,.150,.128,.138],[0,1.565,1.415,.100,.080,.092],[0,1.605,1.315,.060,.046,.054],[0,1.620,1.235,.030,.024,.030]]
FL=dict(x=.40,hip=(.40,.80,1.85),el=(.43,.66,1.24),wr=(.40,.76,.56),an=(.39,.78,.24),ft=(.39,.80,.0))
HL=dict(x=.36,hip=(.36,-.80,1.72),kn=(.40,-.58,1.02),an=(.35,-.80,.36),ft=(.35,-.77,.0))
BOX=((-1.0,-1.55,-.03),(1.0,2.15,2.95)); HEAD=(0,1.6,1.95,1.75)
def shape():
    s=Shape()
    # ---- barrel: x f z | half width | up | down | upper exp | lower exp
    T=[[-1.180,1.97,1.66,.14,1.82,2.,2.],[-1.155,2.07,1.55,.24,1.82,2.,2.],[-1.095,2.21,1.43,.36,1.81,1.95,2.],[-.970,2.38,1.32,.48,1.79,1.85,2.1],[-.805,2.535,1.22,.58,1.77,1.75,2.2],[-.58,2.65,1.12,.665,1.74,1.7,2.3],[-.30,2.77,1.07,.725,1.70,1.7,2.3],[0,2.82,1.05,.755,1.69,1.75,2.3],[.30,2.81,1.09,.745,1.70,1.8,2.3],[.58,2.77,1.18,.69,1.76,1.85,2.2],[.84,2.73,1.31,.60,1.86,1.9,2.2],[1.04,2.68,1.46,.47,1.97,1.9,2.1],[1.20,2.63,1.60,.35,2.04,1.95,2.1],[1.42,2.55,1.74,.27,2.10,2.,2.]]
    s.loft(T,cap=(.10,.25))
    # ---- shoulder and haunch masses
    s.ell((.40,.83,1.86),(.21,.31,.62),.22,R=(-6,0,-7))       # shoulder blade and its muscles
    s.ell((.40,.70,1.42),(.20,.30,.34),.20,R=(10,0,0))        # upper arm / triceps
    s.ell((.36,-.80,1.66),(.27,.43,.60),.25,R=(-4,0,-5))      # haunch
    s.ell((.40,-.66,1.24),(.20,.34,.36),.18,R=(8,0,0))       # thigh down to the knee
    s.ell((0,.98,1.62),(.26,.24,.26),.25)                     # brisket
    # ---- front leg: half width | front | back
    s.tube([[.41,.74,1.62,.20,.27,.27],[.425,.71,1.30,.185,.215,.265],[.42,.73,1.05,.180,.198,.232],[.41,.755,.80,.166,.185,.200],[.40,.765,.58,.160,.182,.176],[.395,.765,.40,.142,.152,.155],[.39,.775,.25,.149,.158,.158],[.39,.785,.12,.188,.202,.188],[.39,.79,.03,.206,.220,.204],[.39,.79,-.05,.206,.220,.204]],k=.10,mir=True,n=30,up=(0,1,0),cap=(.15,.02))
    # ---- hind leg
    s.tube([[.38,-.77,1.60,.21,.38,.36],[.40,-.755,1.30,.200,.35,.375],[.40,-.755,1.05,.188,.31,.350],[.390,-.795,.82,.168,.240,.285],[.375,-.845,.60,.148,.182,.215],[.365,-.872,.42,.133,.152,.162],[.36,-.868,.25,.143,.158,.163],[.36,-.853,.12,.174,.192,.180],[.36,-.848,.03,.190,.208,.194],[.36,-.848,-.05,.190,.208,.194]],k=.10,mir=True,n=30,up=(0,1,0),cap=(.15,.02))
    # ---- skull
    s.ell((.125,1.45,2.375),(.205,.28,.30),.20,R=(-12,0,10))    # the two domes of the crown
    s.ell((0,1.47,2.16),(.375,.33,.40),.10)                    # skull
    s.ell((0,1.66,2.18),(.27,.25,.26),.14)                    # nasal bulge
    s.ell((.225,1.37,1.87),(.155,.27,.30),.20,R=(10,0,0))     # jaw muscle
    s.ell((.29,1.55,1.98),(.095,.16,.12),.10,R=(-12,-8,0))    # brow and cheek bone
    s.tube([[.165,1.62,2.05,.13,.13,.13],[.185,1.72,1.80,.118,.12,.12],[.205,1.80,1.58,.100,.100,.10],[.214,1.840,1.475,.078,.078,.076],[.223,1.880,1.370,.065,.065,.065],[.230,1.912,1.295,.0595,.0595,.0595]],k=.10,mir=True,n=16,up=(0,1,0),cap=(.10,.028)) # tusk sheaths
    # ---- trunk
    s.tube([[0,-1.07,1.95,.092,.10,.10]]+[r+[r[3]]*2 for r in TAIL[:2]],k=.070,n=14,up=(0,1,0),cap=(.05,.04)); s.tube([r+[r[3]*.98]*2 for r in TAIL],k=.012,n=46,up=(0,1,0),cap=(.05,.02))   # tail
    s.tube(TRUNK,k=.12,n=60,up=(0,1,0),cap=(.15,.012))
    s.tube([[0,1.915,.22,.020,.024],[0,1.955,.140,.024,.020],[0,1.982,.080,.012,.009]],k=.05,n=12,up=(0,1,0)); s.bump((0,1.885,.105),(.05,.045,.05),-.012)   # finger and the dish of the tip
    s.ell((.288,1.668,1.957),(.052,.062,.056),.05)            # bulge of the eye under the lids
    # ---- throat and lower jaw with the drooping lip
    s.ell((0,1.26,1.72),(.24,.22,.17),.16)
    s.tube(JAW,k=.045,n=30,cap=(.12,.022)); s.ell((.165,1.37,1.70),(.13,.20,.18),.14)   # the lip and the heavy cheek
    # ---- modelling by hand: + raises, - sinks (centre, radii, amount)
    B=s.bump
    B((.335,1.54,2.27),(.13,.145,.13),-.075)                    # temple pit above the eye
    B((.40,1.36,2.02),(.10,.07,.16),-.030)                    # hollow in front of the ear
    B((0,1.54,2.68),(.06,.20,.16),-.022)                      # groove between the domes
    B((0,1.76,2.33),(.20,.08,.07),-.022)                      # dip under the domes
    B((.335,1.675,2.005),(.06,.075,.030),.020,R=(-20,0,0))     # brow ridge
    B((.26,1.60,1.74),(.11,.16,.16),-.010)                    # hollow behind the tusk sheath
    C=s.crease # width, depth: + groove, - ridge. A ridge ends by running in under the skin, a groove by running out above it, so that neither stops with a step
    C([(.0,-.40,2.52),(.18,-.45,2.68),(.36,-.50,2.58),(.52,-.60,2.36),(.60,-.68,2.08),(.59,-.70,1.80),(.40,-.72,1.56)],.120,-.050)   # pelvis: from the back down to the thigh
    C([(.52,-.88,2.78),(.44,-.89,2.50),(.50,-.94,2.25),(.53,-.98,1.95),(.70,-1.08,1.70)],.11,.034)
    B((.56,-.28,2.24),(.19,.18,.25),-.066); B((.66,-.30,1.86),(.16,.18,.28),-.046); B((.50,-.60,2.40),(.12,.12,.12),.022)     # sunken flank
    C([(.06,.62,2.60),(.24,.72,2.72),(.42,.82,2.58),(.55,.92,2.32),(.62,.98,2.02),(.60,.98,1.76),(.44,.95,1.52)],.070,-.052)         # spine of the shoulder blade
    C([(.46,.46,2.90),(.43,.50,2.60),(.60,.56,2.30),(.68,.58,1.95),(.68,.55,1.64),(.88,.52,1.36)],.10,.044)                          # behind the shoulder
    C([(.24,1.10,2.58),(.38,1.14,2.35),(.42,1.15,2.10)],.07,.022)                                      # neck hollow in front of it
    C([(0,-1.02,2.16),(0,-1.0,2.38),(0,-.7,2.62),(0,-.2,2.80),(0,.3,2.84),(0,.62,2.70)],.055,-.026,False)                         # backbone
    C([(.345,1.70,1.985),(.375,1.58,2.045),(.39,1.45,2.06),(.39,1.36,2.05)],.042,-.028)                # cheek bone from the eye to the ear
    C([(.27,1.66,1.80),(.285,1.60,1.66),(.25,1.53,1.58)],.045,.012)                                    # fold from the eye to the mouth
    C([(.33,1.20,1.62),(.36,1.16,1.85),(.36,1.14,2.05)],.05,.026)                                      # fold behind the jaw
    B((.60,.42,1.40),(.12,.14,.24),-.024)                     # behind the elbow
    B((0,.10,1.02),(.16,.70,.10),.020)                        # belly line
    B((.40,.50,1.22),(.12,.07,.10),.030)                      # elbow point
    B((.40,-.42,1.06),(.13,.06,.11),.030)                     # knee cap
    B((.34,-1.02,.42),(.07,.05,.09),.018)                      # heel
    B((.40,.93,.56),(.11,.05,.10),.014)                       # wrist
    return s

NH=24; H0=23
# numbers of the cage; the cartoon elephant brings its own set and uses the same code
BAR=dict(f=(-1.07,1.14),z=([-1.07,-.8,1.14],[1.82,1.9,2.05]),tilt=([-1.07,-.87,.9,1.14],[-14,0,0,6]),up=1.1,side=.78,down=([-1.1,-.6,0,.6,1.1],[.55,.8,.92,.80,.62]))
HRING=[dict(f=f,z=2.05-.006*i,tilt=8+i*.8,up=.9,side=.5,down=np.interp(i,[0,3,9],[.62,.56,.70])) for i,f in enumerate([1.22,1.29,1.36,1.43,1.50,1.56,1.615,1.665,1.71,1.75])]
TAIL=[[0,-1.215,1.865,.078],[0,-1.285,1.77,.064],[0,-1.312,1.62,.054],[0,-1.308,1.32,.044],[0,-1.285,.90,.034],[0,-1.262,.47,.022]]
TAILC=(4,6,1); TAILR=dict(root=((0,-1.215,2.025),(0,-1.213,1.690),.115),start=.05)
FACE=dict(c={1:[0,1.875,2.31],7:[0,1.675,1.53],10:[0,1.60,1.60],11:[0,1.69,1.40]},s={1:[.20,1.83,2.27],7:[.13,1.68,1.55],10:[.11,1.58,1.61],11:[.07,1.66,1.42]},x=.25,f=(1.83,1.74))
TRZ=dict(front=(2.27,.105),back=(1.52,.10),r=.34)
MOUTH=dict(path=[[0,1.605,1.57],[.09,1.60,1.575],[.165,1.572,1.605],[.215,1.53,1.65],[.245,1.475,1.70]],lip=62.,us=(.40,.93),ax=[0,1.40-1.625,1.63-1.33],k=1.,throat=(1.33,1.80))
EYEP=dict(r=(H0+5,H0+8),j=(9,11),nr=3,socket=(2.3,2.1),rings=None); EARP=dict(r=(H0+1,H0+2),j=(4,12),t=([0,.3,.85,1],[.05,.026,.014,.007]))
LEGP=dict(F=(16,21,1.12),H=(1,7,1.10),r=(.34,.42))
def cage(pr,S=None):
    from .cage import Cage,mirror_index,ray_ring
    from . import parts as X
    import sys
    S=S or sys.modules[__name__]; c=Cage(); AL=[(0,0),(12,93),(13,107),(20,161),(24,180)]; AH=[(0,0),(4,38),(11,101),(16,146),(24,180)]; b=S.BAR
    mix=lambda a,b,t: [(j,(1-t)*np.interp(j,*zip(*a))+t*np.interp(j,*zip(*b))) for j in range(NH+1)]
    R=[dict(f=f,z=np.interp(f,*b['z']),tilt=np.interp(f,*b['tilt']),up=b['up'],side=b['side'],down=np.interp(f,*b['down']),ang=AL if i<22 else mix(AL,AH,.5)) for i,f in enumerate(np.linspace(*b['f'],23))]+[dict(r,ang=AH) for r in S.HRING]; n=len(R)
    B=X.rings(c,pr,R,NH,lambda r,j: 'torso' if r<H0 else 'head')
    c.cap('rump',B[0],12,6,'torso',mid=True,push=P([0,-.12*b['f'][1]/1.14,0])); X.tail(c,'rump',S.TAILC,S.TAIL,16,**S.TAILR,pr=pr)
    # face plate
    F=c.cap('face',B[-1],12,6,'head',mid=True); A=S.FACE; ctr=np.zeros((13,3)); sd=np.zeros((13,3)); ctr[0]=P(c.v[F[0][0]]); ctr[12]=P(c.v[F[12][0]])
    for k in (1,7,10,11): ctr[k]=A['c'][k]; sd[k]=A['s'][k]
    for a,e in ((1,7),(7,10)):
        for r in range(a,e+1): u=(r-a)/(e-a); ctr[r]=ctr[a]*(1-u)+ctr[e]*u; sd[r]=sd[a]*(1-u)+sd[e]*u
    sd[2:7,0]=A['x']; sd[2:7,1]=np.linspace(*A['f'],5)
    if 'e' in A:    # big eyes: the last ring of the head runs between trunk and socket
        c.fix([F[r][6] for r in range(1,len(A['e'])+1)],[(x,1.05,z) for x,z in A['e']],pr,(-.35,-1,0))
        for r,(x,z) in enumerate(A['e'],1):
            if r<7: e=P(c.v[F[r][6]]); sd[r]=[x-A['gap'][r-1],e[1]+.35*A['gap'][r-1],z]
    for r in range(1,12):
        E=P(c.v[F[r][6]])
        for k in range(6): c.v[F[r][k]]=P(ctr[r]*(1-k/3)+sd[r]*k/3 if k<=3 else sd[r]*(1-(k-3)/3)+E*(k-3)/3)
    for r in range(1,7): c.rel[F[r][3]]=A['hold'][r-1] if 'hold' in A else 1.     # keeps the trunk's edge from sliding over the eye socket
    # trunk: rings start slanted along the forehead and level out
    tl=c.cut_mid('face',1,7,3); nt=36; ph=np.radians(np.linspace(0,180,13)); cen=spline(np.array(S.TRUNK)[:,:3],80); o=np.argsort(cen[:,2]); pts=[]
    for r in range(1,nt+1):
        u=r/nt; zf=np.interp(u,[0,1],S.TRZ['front']); zb=np.interp(u,[0,1],S.TRZ['back']); z=zf+(zb-zf)*(1-np.cos(ph))/2; f=np.interp(z,cen[o,2],cen[o,1]); q=np.array([ray_ring(pr,P([0,ff,zz]),P(np.array([[np.sin(a),np.cos(a),0]])),np.array([S.TRZ['r']]))[0] for ff,zz,a in zip(f,z,ph)]); q[[0,-1],0]=0; pts.append(q)
    if 'ease' in S.TRZ:
        a=np.array([c.v[i] for i in tl[:13]],float); m=S.TRZ['ease']; b=pts[m-1]
        for r in range(1,m): s=r/m; pts[r-1]=a*(1-s)+b*s
    TR=c.tube('trunk',pts,'trunk',first=tl); S.tip(c,TR[-1])
    # mouth: the lower lip follows the axis of the jaw
    nm=4; m=S.MOUTH; ks=m['k']; jq=spline(S.JAW,101); jt=nrm(np.gradient(jq[:,:3],axis=0)); lip=m['lip']
    def jaw(u,ang,out=0.):
        u=np.clip(u,0,1)*100; i=int(min(u,99)); w=u-i; r=jq[i]*(1-w)+jq[i+1]*w; ax=jt[i]*(1-w)+jt[i+1]*w; up=np.array([0,-ax[2],ax[1]]); up*=np.sign(up[1]) if abs(up[1])>1e-6 else 1; a=np.radians(ang); return r[:3]+np.array([1.,0,0])*r[3]*np.sin(a)+up*(r[4] if np.cos(a)>0 else r[5])*np.cos(a)+ax*out
    path=[F[10][k] for k in range(6)]+[B[n-1-k][16] for k in range(nm+1)]; us=np.linspace(*m['us'],nm+1)
    for k in range(nm+1):
        u=us[nm-k]
        for j in range(17,25): i=B[n-1-k][j]; c.fix([i],[jaw(u,lip+(180-lip)*(j-16)/8)],pr); c.rel[i]=.35 if k<nm else .8
    for k in range(6): i=F[11][k]; e=np.array(jaw(.97,76))*(k/6)+np.array(jaw(1.,0,.045*ks)-np.array([0,.02,.02])*ks)*(1-k/6); c.fix([i],[e],pr)
    for i in [B[n-1][24],F[12][0]]: c.v[i][0]=0
    c.fix(path,spline(m['path'],len(path)),pr)
    dup=c.slit(path,lambda k:(k[0]=='face' and k[1]>=10) or (k[0]=='body' and k[1]>=n-1-nm and k[2]>=16)); U=path[:-1]; L=[dup[i] for i in U]
    low=[jaw(.985,lip*k/6) for k in range(6)]+[jaw(us[nm-k],lip) for k in range(nm)]; c.fix(L,low,pr); ax=nrm(np.array(m['ax'],float))*ks; nn=np.array([0,-ax[2],ax[1]])*-1; th=m['throat']
    def step(xs,du,dl,hu,hl): return lambda p,s,t: np.array([p[0]*xs,p[1],p[2]])+(ax*((du if s>0 else dl)*(1-.75*t))+nn*((hu if s>0 else -hl)*(1-t)) if s else ax*0-np.array([0,.012*(1-xs)*5,0])*ks)
    X.mouth(c,U,L,path[-1],[step(.96,.008,.010,.004,-.004),step(.86,.04,.05,.012,.002),step(.72,.10,.12,.025,.012),step(.50,.17,.20,.03,.022),lambda p,s,t: np.array([p[0]*.12,th[0]+.02*t*ks,th[1]+.008*s*ks])])
    # eye, ear, legs
    e=S.EYE; g=S.EYEP; loop=c.cut('body',*g['r'],*g['j']); X.eye(c,pr,loop,g['nr'],np.array(e['C']),e['look'],e['R'],open_=e['open'],tilt=e['tilt'],socket=g['socket'],rings=g['rings'])
    g=S.EARP; loop=c.cut('body',*g['r'],*g['j']); X.ear(c,pr,loop,g['j'][1]-g['j'][0],9,S.EAR['root'],S.EAR['rim'],S.ear_depth,lambda u,v: np.interp(v,*g['t'])*np.ones_like(u))
    g=S.LEGP; a,e,z=g['F']; loop=c.cut('body',a,e,13,20); L1=X.leg(c,pr,loop,e-a,S.FLEG,list(np.linspace(z,.067*z,17))+[.027*z,.0],'legF',g['r'][0]); c.cap('soleF',L1[-1][:-1],e-a,7,'soleF',rel=.3)
    a,e,z=g['H']; loop=c.cut('body',a,e,13,20); L2=X.leg(c,pr,loop,e-a,S.HLEG,list(np.linspace(z,.067*z,17))+[.027*z,.0],'legH',g['r'][1]); c.cap('soleH',L2[-1][:-1],e-a,7,'soleH',rel=.3)
    S.extras(c,X,pr); M=c.build(); M['mirror']=mirror_index(M); return M
FLEG=[[.42,.72,1.2],[.42,.73,1.05],[.41,.755,.80],[.40,.765,.58],[.395,.765,.40],[.39,.775,.24],[.39,.785,.12],[.39,.79,0]]
HLEG=[[.40,-.75,1.3],[.40,-.75,1.05],[.390,-.795,.82],[.375,-.85,.60],[.365,-.872,.42],[.36,-.868,.25],[.36,-.853,.12],[.36,-.848,0]]
EYE=dict(C=(.318,1.672,1.955),look=(.90,.42,-.08),R=.0335,open=(59,29,-26),tilt=-12)
_a=np.radians(47); _b=np.array([np.sin(_a),-np.cos(_a),0]); _n=np.array([np.cos(_a),np.sin(_a),0]) # ear plate: backwards-out, and its front side
_E=lambda b,z,o=0: np.array([.375,1.335,2.17])+_b*b+_n*o+[0,0,z]
EAR=dict(root=[(.4,1.40,2.405),(.4,1.35,2.32),(.4,1.325,2.19),(.4,1.335,2.07),(.4,1.375,1.965)],
    rim=[_E(.135,.285,.060),_E(.262,.283,.05),_E(.365,.225,0),_E(.425,.105,-.03),_E(.412,-.035,-.03),_E(.368,-.170,-.01),_E(.300,-.285,.02),_E(.218,-.372,.035),_E(.150,-.362,.035)])
def ear_depth(u,v):
    """curl of the plate: hollow near the root, top edge rolled forwards, soft waves towards the rim"""
    s=np.sin(np.pi*np.clip(u,0,1)); hollow=.034*np.sin(np.pi*v)*s; wave=.026*v*v*np.sin(u*11+.6)*s**.5
    roll=np.exp(-(u/.17)**2)*np.clip((v-.10)/.80,0,1)**1.6 # the top edge folds over to the front
    return _n*(hollow+wave*.8+.088*roll)+np.array([0,0,-.062*roll])-_b*(.020*roll)
def tip(c,loop,m=(.030,1.890,.118),k=1.):
    """trunk tip: a finger on the front edge (in the sculpt) and two nostrils"""
    ids=c.cap('tip',loop,6,3,'trunk',mid=True,push=P([0,.01,-.015])); h=c.cut('tip',2,4,1,2); a=nrm(np.array([0,.04,-.07])); b=np.array([0,a[2],-a[1]])*-1; m=np.array(m);  th=np.radians([135,45,-0,-45,-135,180]); ring=lambda r,d: m+np.outer(np.cos(th)*r*.80*k,[1.,0,0])+np.outer(np.sin(th)*r*1.15*k,b)-a*d*k
    c.fix(h,ring(.0200,.0),None); pts=[ring(.0185,.010),ring(.0190,.030),ring(.0170,.065),ring(.011,.10)]; I=c.tube('nostril',[P(q) for q in pts],'trunk',first=h,closed=True,pin=1,rel=0); c.cap('nosein',I[-1][:-1],2,1,'trunk',pin=1,rel=0)
TUSK=[[.195,1.765,1.73,.050,.050],[.212,1.845,1.47,.050,.050],[.236,1.95,1.20,.048,.048],[.246,2.11,.99,.043,.043],[.232,2.30,.875,.034,.034],[.200,2.46,.855,.021,.021],[.182,2.535,.865,.008,.008]]
NAILS=dict(F=((.39,.785),(-74,-37,0,37,74),(.047,.054,.058,.054,.047)),H=((.36,-.853),(-60,-20,20,60),(.048,.056,.056,.048)))
def extras(c,X,pr):
    from .cage import cast
    s=EYE; X.ball(c,'eyeball',np.array(s['C']),s['look'],s['R']); X.sweep(c,'tusk',TUSK,12,'tusk',nr=16)
    for k,((x,f),ang,wd) in NAILS.items():
        for i,(a,w) in enumerate(zip(ang,wd)):
            d=np.array([np.sin(np.radians(a)),np.cos(np.radians(a)),0]); lat=np.array([d[1],-d[0],0]); z=[-.004,.012,.030,.049,.064]; g=P(cast(pr,[[x+d[0]*.2,f+d[1]*.2,max(q,.02)] for q in z],-d)); g=P(g); wz=[1.,1.03,1.,.86,.50]; tk=[.0150,.0150,.0140,.0120,.0085]; bend=lambda u,t,o,a,b,T: o-np.outer((o@a)**2/.36,d)
            X.sweep(c,f'nail{k}{i}',[[p[0]+d[0]*(-.0075),p[1]+d[1]*(-.0075),q,w*m,t] for p,q,m,t in zip(g,z,wz,tk)],12,'nail',lat=lat,up=d,nr=7,shape=bend)
# ---------------------------------------------------------------- texture layout
SHEETS=('Head','Body'); HERO=('ear','eye','lid')
def GROUP(k,part,side):
    n,r,j=k; S='LR'[side]
    if part=='ear': return ('earB' if n=='ear' and j<8 else 'earF')+S
    if part=='eye': return ('eyeB' if n=='eyeball0' or (n=='eyeball' and r<2) else 'eyeF')+S
    if part=='lid' and n=='lidcap': return 'lidcap'+S
    if part in ('head','lid'): return 'head'
    if n in('nostril','nosein'): return 'nost'+S
    if part=='trunk': return 'trunk' if n!='tip' else 'tip'
    if part=='tusk': return ('tusk' if n=='tusk' else n)+S
    if part=='nail': return n+S
    if part in ('legF','legH','soleF','soleH'): return part+S
    return part
def sheet_of(g): return 0 if g[:3] in ('ear','eye','lid','hea','tru','tip','tus','mou','nos') else 1
def uv_scale(g): return {'eyeF':4.,'eyeB':.8,'lidc':.5,'mout':.55,'sole':.6,'tail':1.,'head':1.2,'trun':1.35,'earF':1.4,'earB':1.15,'tusk':1.2,'tip':1.5,'nost':.7}.get(g[:4],1.3 if g[:4]=='nail' else (.3 if g[:5] in('tusk0','tusk1') else 1.))
def CUT(a,b,n,g,mid):
    if not mid: return False
    z=.5*(a[2]+b[2])
    if g=='torso': return n[2]<-.05 or (n[1]>.6 and z<1.99)
    if g=='head': return n[2]<.1 and z<1.72
    if g in('trunk',): return n[1]>0
    if g=='tail': return n[1]<0
    if g=='mouth': return n[2]>0
    return False
CUTCOL=[('legF',10),('legH',10),('tusk',6)]+[(f'nail{k}{i}',9) for k in 'FH' for i in range(5)]
def uv_version():
    import inspect; return ''.join(inspect.getsource(f) for f in (GROUP,sheet_of,uv_scale,CUT)).encode()+repr(CUTCOL).encode()
# ---------------------------------------------------------------- skeleton and weights
NT=12
def skeleton():
    from .rig import Skeleton
    s=Skeleton(); A=s.add; A('Root',None,(0,0,0),(0,.35,0)); A('Hips','Root',(0,-.80,2.02),(0,-.42,2.08)); A('Spine1','Hips',(0,-.42,2.08),(0,.0,2.14)); A('Spine2','Spine1',(0,0,2.14),(0,.42,2.14)); A('Chest','Spine2',(0,.42,2.14),(0,.92,2.08)); A('Neck','Chest',(0,.92,2.08),(0,1.22,2.06)); A('Head','Neck',(0,1.22,2.06),(0,1.80,2.20)); A('Jaw','Head',(0,1.27,1.80),(0,1.64,1.34))
    c=spline(np.array(TRUNK)[:,:3],200); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; i0=np.argmin(abs(c[:,2]-1.40)); t=np.linspace(d[i0],d[-1],NT+1); pts=[tuple(np.interp(x,d,c[:,k]) for k in range(3)) for x in t]; s.chain('Trunk','Head',pts)
    s.chain('Tail','Hips',[(0,-1.20,1.885),(0,-1.300,1.70),(0,-1.312,1.48),(0,-1.304,1.24),(0,-1.290,.98),(0,-1.276,.71),(0,-1.262,.45)])
    def side(sd,m):
        e=[np.array(EAR['root'])[2]+_b*b+np.array([0,0,z]) for b,z in ((0,.02),(.12,.01),(.24,-.01),(.36,-.03))]; s.chain('Ear','Head',[m(p) for p in e],(0,0,1),sd)
        A('Scapula'+sd,'Chest',m((.30,.66,2.42)),m((.40,.92,1.62))); A('UpperArm'+sd,'Scapula'+sd,m((.40,.92,1.62)),m((.415,.64,1.24))); A('Forearm'+sd,'UpperArm'+sd,m((.415,.64,1.24)),m((.40,.765,.58))); A('Hand'+sd,'Forearm'+sd,m((.40,.765,.58)),m((.39,.76,.20))); A('FrontFoot'+sd,'Hand'+sd,m((.39,.76,.20)),m((.39,.87,.05))); A('FrontToe'+sd,'FrontFoot'+sd,m((.39,.87,.05)),m((.39,.98,.03)))
        A('Thigh'+sd,'Hips',m((.33,-.81,1.80)),m((.40,-.60,1.06))); A('Shin'+sd,'Thigh'+sd,m((.40,-.60,1.06)),m((.365,-.885,.42))); A('Hock'+sd,'Shin'+sd,m((.365,-.885,.42)),m((.36,-.878,.19))); A('HindFoot'+sd,'Hock'+sd,m((.36,-.878,.19)),m((.36,-.768,.05))); A('HindToe'+sd,'HindFoot'+sd,m((.36,-.768,.05)),m((.36,-.655,.03)))
        E=np.array(EYE['C']); L=nrm(np.array(EYE['look'],float)); A('Eye'+sd,'Head',m(E),m(E+L*.08),(0,0,1)); A('LidUp'+sd,'Head',m(E),m(E+(L+[0,0,.6])*.06),(0,0,1)); A('LidLow'+sd,'Head',m(E),m(E+(L-[0,0,.6])*.06),(0,0,1))
    s.mirror(side); return s.done()
RIG=dict(spine=['Hips','Spine1','Spine2','Chest','Neck','Head'],planes=[((0,-.42,2.),(0,1,.05)),((0,.0,2.),(0,1,0)),((0,.42,2.),(0,1,0)),((0,1.00,2.0),(0,1,-.10)),((0,1.23,2.0),(0,1,.25))],width=[.26,.24,.26,.20,.13],
    scap=((.80,.30),(1.95,.48),.62),leg=dict(F=([.17,.13,.075,.05],6),H=([.19,.11,.07,.05],9)),ear=(.09,.09),tail=.09,headparts=('eye','lid','ear','tusk','trunk'),trunk=(NT,.085,1.50,.24),sheath=(1.295,.085,.21),
    jaw=dict(o=(0,1.27,1.80),ax=(0,.37,-.46),L=.55,soft=(.12,.30),lower=lambda k: (k[0]=='face' and k[1]>=11) or (k[0]=='body' and k[1]>=28 and k[2]>=16)),hoof=False)
