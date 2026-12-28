"""Thai swamp buffalo bull, 1.40 m at the shoulder. Anatomy as a signed distance field."""
import numpy as np
from .shape import Shape,P,spline,nrm
_O=np.array([0,1.185,1.335]); _t=np.radians(41); _ax=np.array([0,np.cos(_t),-np.sin(_t)]); _up=np.array([0,np.sin(_t),np.cos(_t)])
def H(x,s,h):
    """head frame: x to the left, s along the face from the poll to the nose, h above (+) or below (-) the line of the forehead"""
    return tuple(_O+_ax*s+_up*h+np.array([x*1.10,0,0]))
HR=(41,0,0) # rotation of head pieces is pitch down
BOX=((-.62,-1.0,-.03),(.62,1.72,1.62)); HEAD=(0,1.34,1.14,.98)
LIP=[(0,.551,-.137),(.040,.541,-.141),(.072,.509,-.148),(.091,.452,-.152),(.094,.392,-.150),(.096,.352,-.143)]
EYE=dict(C=H(.1100,.150,-.052),look=(.84,.54,.03),R=.0245,open=(62,27,-25),tilt=-24)
HORN=[[*H(.060,.046,-.044),.062,.044],[*H(.120,.044,-.040),.060,.043],[*H(.215,.034,-.040),.055,.039],[*H(.315,-.002,-.032),.048,.034],[*H(.405,-.074,-.014),.040,.028],[*H(.455,-.172,.006),.031,.022],[*H(.455,-.280,.020),.021,.015],[*H(.405,-.370,.026),.011,.009],[*H(.360,-.410,.026),.004,.0035]]
TAIL=[[0,-.740,1.228,.044],[0,-.802,1.182,.036],[0,-.830,1.08,.028],[0,-.826,.92,.022],[0,-.818,.74,.018],[0,-.810,.545,.013]]
def shape():
    s=Shape(); B=s.bump; C=s.crease; h=H
    s.loft([[-.712,1.13,.88,.100,1.0,2,2],[-.695,1.195,.84,.145,1.03,2,2],[-.655,1.272,.77,.195,1.07,1.9,2],[-.560,1.335,.68,.255,1.07,1.75,2.1],[-.445,1.352,.61,.305,1.02,1.65,2.2],[-.30,1.322,.545,.350,.98,1.65,2.3],[-.08,1.302,.505,.375,.95,1.7,2.3],[.14,1.325,.505,.368,.95,1.7,2.3],[.32,1.402,.53,.332,.98,1.65,2.2],[.46,1.440,.565,.295,1.0,1.6,2.1],[.60,1.402,.63,.25,1.04,1.7,2.],[.72,1.33,.74,.205,1.07,1.9,2.],[.82,1.27,.84,.16,1.08,2,2]],cap=(.05,.12))
    # neck and throat
    s.tube([[0,.60,1.04,.225,.30,.34],[0,.76,1.07,.180,.250,.285],[0,.90,1.10,.145,.205,.225],[0,1.03,1.135,.122,.175,.180],[0,1.14,1.17,.108,.150,.150]],k=.10,n=30,cap=(.12,.10))
    # masses of shoulder, arm, haunch, thigh
    s.ell((.205,.47,1.08),(.115,.165,.31),.10,R=(-8,0,-6)); s.ell((.215,.43,.80),(.10,.165,.17),.10,R=(12,0,0)); s.ell((0,.66,.80),(.13,.13,.17),.12)
    s.ell((.180,-.500,1.03),(.140,.215,.27),.11,R=(0,0,-5)); s.ell((.212,-.420,.80),(.105,.150,.18),.10,R=(20,0,0)); s.ell((.150,-.650,.86),(.085,.085,.24),.08,R=(-4,0,0)) # last one: hamstrings, from the pin bone to the hock
    # legs: half width | front | back
    s.tube([[.225,.445,.90,.100,.165,.165],[.222,.43,.70,.088,.118,.140],[.208,.440,.55,.070,.078,.092],[.197,.448,.44,.055,.058,.062],[.192,.455,.365,.055,.060,.054],[.188,.448,.28,.041,.043,.044],[.184,.446,.20,.039,.040,.046],[.181,.450,.140,.046,.049,.056],[.179,.480,.090,.051,.056,.052],[.178,.496,.045,.057,.064,.049]],k=.06,mir=True,n=34,up=(0,1,0),cap=(.10,.02))
    s.tube([[.20,-.50,1.00,.135,.23,.22],[.216,-.475,.82,.112,.180,.235],[.212,-.530,.68,.084,.140,.190],[.202,-.610,.57,.058,.090,.120],[.194,-.698,.470,.049,.060,.062],[.188,-.712,.375,.039,.044,.046],[.182,-.706,.245,.037,.040,.043],[.177,-.700,.155,.045,.048,.054],[.175,-.671,.098,.051,.056,.052],[.174,-.652,.045,.057,.064,.049]],k=.07,mir=True,n=36,up=(0,1,0),cap=(.10,.02))
    # tail
    s.tube([[0,-.65,1.245,.058,.05,.05]]+[r+[r[3]]*2 for r in TAIL[:2]],k=.045,n=14,up=(0,1,0),cap=(.03,.03)); s.tube([r+[r[3]*.98]*2 for r in TAIL],k=.008,n=40,up=(0,1,0),cap=(.03,.012))
    # head
    s.tube([[*h(0,-.015,-.100),.114,.094,.112,2.4,2],[*h(0,.07,-.106),.137,.108,.130,2.6,2],[*h(0,.15,-.110),.135,.112,.142,2.7,2],[*h(0,.24,-.108),.117,.106,.128,2.6,2.1],[*h(0,.33,-.101),.102,.095,.110,2.6,2.2],[*h(0,.41,-.094),.098,.086,.102,2.5,2.3],[*h(0,.470,-.093),.103,.078,.099,2.3,2.3],[*h(0,.516,-.100),.094,.060,.088,2.2,2.3]],k=.055,n=44,cap=(.06,.036))
    s.ell(h(.068,.110,-.180),(.048,.105,.086),.06,R=(-30,0,0))                           # cheek muscle
    s.ell(h(.098,.145,-.048),(.037,.050,.037),.030,R=(-41,0,0))                          # eye socket
    s.ell(h(.070,.036,-.042),(.060,.058,.048),.030); s.ell(h(.094,.041,-.043),(.050,.070,.053),.022)                                      # root of the horn
    s.ell(h(0,.010,-.040),(.085,.055,.050),.040)                                         # poll
    s.ell(h(.058,.494,-.054),(.036,.040,.034),.024,R=(-41,0,0))                          # wing of the nostril
    s.ell(h(0,.478,-.176),(.070,.060,.034),.026,R=(-41,0,0))                             # chin
    B(h(0,.09,-.004),(.055,.07,.03),.007,(-41,0,0)); B(h(0,.23,.0),(.030,.08,.03),-.004,(-41,0,0)); B(h(.100,.30,-.070),(.022,.075,.030),-.008,(-41,0,0)); B(h(.080,.085,-.030),(.02,.03,.02),-.006)
    C([h(.118,.175,-.085),h(.106,.26,-.104),h(.095,.34,-.104)],.014,-.007)                # cheek bone
    C([h(*q) for q in LIP],.0065,.0065)  # line of the mouth
    C([h(0,.542,-.058),h(0,.556,-.100),h(0,.552,-.130)],.005,.004,False)                                  # groove under the nose
    # relief of the body
    C([(.05,-.38,1.355),(.15,-.40,1.345),(.235,-.44,1.29),(.272,-.49,1.18),(.18,-.52,1.05)],.055,-.010); B((.235,-.415,1.290),(.070,.080,.055),.020)   # hook bones
    B((0,-.765,.98),(.030,.07,.16),-.018); B((.110,-.715,1.155),(.045,.045,.045),.020); B((.30,-.27,1.14),(.09,.11,.12),-.030); B((.17,-.615,1.25),(.08,.08,.06),-.014)
    C([(.02,.36,1.29),(.11,.40,1.385),(.20,.46,1.28),(.265,.52,1.12),(.262,.545,.96),(.17,.54,.83)],.042,-.016)          # spine of the shoulder blade
    C([(.34,.30,1.40),(.25,.28,1.19),(.335,.27,1.02),(.345,.27,.83),(.50,.27,.68)],.055,.014)                           # behind the shoulder
    C([(.27,.70,1.45),(.17,.70,1.27),(.20,.70,1.10),(.19,.72,.92),(.33,.74,.79)],.05,.012)
    C([(0,-.76,1.12),(0,-.76,1.25),(0,-.45,1.36),(0,-.1,1.30),(0,.2,1.34),(0,.5,1.41),(0,.75,1.34),(0,.90,1.20)],.030,-.010,False)
    C([(.17,-.05,.73),(.29,-.16,.72),(.30,-.27,.70),(.27,-.36,.66),(.16,-.44,.61)],.05,-.014)                           # skin fold from the belly to the stifle
    B((.235,-.365,.71),(.055,.045,.06),.014); B((.194,-.770,.482),(.022,.022,.035),.016); B((.195,.505,.37),(.038,.022,.045),.006); B((.215,.30,.69),(.045,.035,.045),.012)
    C([(.150,-.655,.62),(.165,-.710,.52),(.17,-.735,.46)],.016,.007); C([(.240,-.655,.62),(.228,-.715,.51)],.014,.007) # hollow in front of the Achilles tendon
    C([(.19,.415,.30),(.186,.412,.20)],.010,-.004); C([(.188,-.751,.37),(.182,-.745,.23)],.010,-.004)       # tendons
    s.ell((0,-.30,.575),(.055,.11,.05),.07); s.ell((.050,-.520,.640),(.044,.060,.085),.030); B((0,.05,.50),(.12,.5,.06),.010)
    return s
NH=22; H0=26; NR=37
TAILR=dict(root=((0,-.690,1.300),(0,-.706,1.172),.066),start=.075)
# numbers of the cage; the cartoon buffalo brings its own set and uses the same code
BAR=dict(f=(-.690,.62),z=([-.7,-.45,.62],[1.03,.98,1.02]),tilt=([-.69,-.55,.5,.62],[-10,0,0,-2]),up=.6,side=.45,down=.62)
NECK=[dict(f=f,z=z,tilt=t,up=.32,side=.3,down=.36) for f,z,t in ((.715,1.06,-4),(.81,1.08,-7),(.90,1.10,-6),(.985,1.125,1),(1.055,1.150,11),(1.115,1.170,23))]
HRING=[dict(f=H(0,s,h)[1],z=H(0,s,h)[2],tilt=np.interp(s,[.03,.10],[33,41]),up=.2,side=.2,down=.25) for s,h in ((.030,-.100),(.070,-.100),(.108,-.102),(.146,-.104),(.184,-.103),(.226,-.099),(.270,-.092),(.314,-.086),(.358,-.080),(.400,-.074),(.440,-.070))]
FACE=dict(s=[(.486,-.012),(.514,-.027),(.534,-.049),(.547,-.077),(.553,-.108),(.551,-.137),(.541,-.158),(.521,-.184),(.493,-.204)],w=[.074,.088,.098,.102,.100,.096,.086,.076,.066],s0=.455)
NOSTRIL=dict(c=(.060,.521,-.058),n=(.74,.60,.26),k=1.25,sk=.42); MOUTH=dict(c=(0,.36,-.130),k=1.); LIFT=.0
EYEP=dict(r=(H0+1,H0+4),j=(7,9),nr=3,socket=(2.25,1.95),rings=None); EARP=dict(r=(H0-2,H0-1),j=(6,12),t=([0,.25,.8,1],[.022,.012,.008,.0045]),base=.030)
LEGP=dict(F=(15,19,list(np.linspace(.60,.10,17))+[.072,.046]),H=(1,6,list(np.linspace(.64,.105,17))+[.074,.046]),r=(.24,.30))
def cage(pr,S=None):
    from .cage import Cage,mirror_index
    from . import parts as X
    import sys
    S=S or sys.modules[__name__]; H=S.H; _ax,_up=S._ax,S._up; c=Cage(); AL=[(0,0),(11,92),(12,108),(18,158),(22,180)]; AF=[(0,0),(6,52),(12,104),(16,140),(22,180)]; b=S.BAR
    mix=lambda a,b,t: [(j,(1-t)*np.interp(j,*zip(*a))+t*np.interp(j,*zip(*b))) for j in range(NH+1)]
    R=[dict(f=f,z=np.interp(f,*b['z']),tilt=np.interp(f,*b['tilt']),up=b['up'],side=b['side'],down=b['down'],ang=AL if i<19 else mix(AL,AF,.4)) for i,f in enumerate(np.linspace(*b['f'],20))]+[dict(r,ang=AF) for r in S.NECK+S.HRING]
    n=len(R); assert n==NR; B=X.rings(c,pr,R,NH,lambda r,j:'torso' if r<H0-2 else 'head')
    c.cap('rump',B[0],10,6,'torso',mid=True,push=P([0,-.07,0])); X.tail(c,'rump',(1,3,1),S.TAIL,14,**S.TAILR,pr=pr)
    # muzzle
    F=c.cap('face',B[-1],10,6,'head',mid=True); fr=S.FACE
    for r in range(1,10):
        s,h=fr['s'][r-1]; E=P(c.v[F[r][6]])
        for k in range(6): u=k/6; p=np.array(H(fr['w'][r-1]*np.sin(u*np.pi/2)**.9,s-(s-fr['s0'])*(1-np.cos(u*np.pi/2)),h)); c.v[F[r][k]]=P(p*(1-u**6)+E*u**6)
    # nostrils: comma shaped, opening forwards and outwards
    g=S.NOSTRIL; ks=g['k']; hole=c.cut('face',2,4,2,4); hc=np.array(H(*g['c'])); nn=nrm(np.array(_ax)*g['n'][1]+np.array([g['n'][0],0,0])+_up*g['n'][2]); hx=nrm(np.cross(_up,nn)); hx=hx if hx[0]>0 else -hx; hu=np.cross(hx,nn); hu=hu if hu@_up>0 else -hu; th=np.radians([135,90,45,0,-45,-90,-135,180]); ring=lambda a,b,d,sk=0.: hc+(np.outer(np.cos(th)*a+sk*np.sin(th)*a,hx)+np.outer(np.sin(th)*b*(1+.45*np.cos(th)),hu)-nn*d)*ks
    k_=g['sk']; c.fix(hole,ring(.0215,.0118,0,k_),pr); I=c.tube('nostril',[P(ring(.0185,.0104,.005,k_)),P(ring(.0150,.0104,.016,k_*.6)),P(ring(.0115,.0105,.034)+_ax*-.004*ks),P(ring(.007,.007,.055)-_ax*.012*ks)],'head',first=hole,closed=True,pin=1,rel=0); c.cap('nosein',I[-1][:-1],2,2,'head',pin=1,rel=0)
    # mouth: closed lips, a pocket behind them
    nm=4; path=[F[6][k] for k in range(6)]+[B[n-1-k][12] for k in range(nm+1)]; mp=spline([H(*q) for q in S.LIP],len(path)); c.fix(path,mp,pr); c.v[path[0]][0]=0
    dup=c.slit(path,lambda k:(k[0]=='face' and k[1]>=6) or (k[0]=='body' and k[1]>=n-1-nm and k[2]>=12)); U=path[:-1]; L=[dup[i] for i in U]; m=S.MOUTH; cen=np.array(H(*m['c'])); km=m['k']
    def step(k,op,dp): return lambda p,s,t: cen*[1,0,0]+np.array([p[0]*k,0,0])+(np.array([0,1,1])*(p*(1-dp)+cen*dp))+_up*(op*km*s*(1-t*.8) if s else 0)
    X.mouth(c,U,L,path[-1],[step(.93,.0012,.07),step(.82,.004,.20),step(.70,.012,.45),step(.52,.018,.85),step(.18,.010,1.15)])
    # eye, ear, legs
    e=S.EYE; g=S.EYEP; loop=c.cut('body',*g['r'],*g['j']); X.eye(c,pr,loop,g['nr'],np.array(e['C']),e['look'],e['R'],open_=e['open'],tilt=e['tilt'],socket=g['socket'],rings=g['rings'])
    g=S.EARP; loop=c.cut('body',*g['r'],*g['j']); X.ear(c,pr,loop,g['j'][1]-g['j'][0],9,S.EAR['root'],S.EAR['rim'],S.ear_depth,lambda u,v: np.interp(v,*g['t'])*np.ones_like(u),base=g['base'])
    g=S.LEGP; a,e,z=g['F']; loop=c.cut('body',a,e,12,18); L1=X.leg(c,pr,loop,e-a,S.FLEG,z,'legF',g['r'][0]); c.cap('soleF',L1[-1][:-1],e-a,6,'soleF',rel=.3)
    a,e,z=g['H']; loop=c.cut('body',a,e,12,18); L2=X.leg(c,pr,loop,e-a,S.HLEG,z,'legH',g['r'][1]); c.cap('soleH',L2[-1][:-1],e-a,6,'soleH',rel=.3)
    S.extras(c,X,pr); M=c.build(); M['mirror']=mirror_index(M); return M
FLEG=[[.222,.43,.75],[.215,.435,.62],[.205,.442,.52],[.197,.448,.44],[.192,.453,.365],[.188,.448,.28],[.184,.446,.20],[.181,.450,.14],[.179,.475,.09],[.178,.490,.045]]
HLEG=[[.215,-.50,.80],[.212,-.550,.68],[.202,-.620,.57],[.194,-.699,.470],[.188,-.713,.375],[.182,-.707,.245],[.177,-.702,.155],[.175,-.675,.098],[.174,-.658,.045]]
_e0=np.array(H(.114,.034,-.112)); _ed=nrm(np.array([.90,-.36,-.16])); _eu=nrm(np.array([.16,.10,.95])-_ed*(np.array([.16,.10,.95])@_ed)); _en=np.cross(_ed,_eu); _en=_en if _en[1]>0 else -_en # ear: length, height, facing forwards
_E=lambda l,h,o=0: _e0+_ed*l+_eu*h+_en*o
EAR=dict(root=[_E(-.010,.036),_E(-.012,.020),_E(-.012,.0),_E(-.012,-.018),_E(-.010,-.036)],rim=[_E(.050,.054),_E(.115,.064),_E(.190,.054),_E(.255,.028),_E(.300,-.004),_E(.255,-.032),_E(.190,-.054),_E(.110,-.066),_E(.048,-.058)])
def ear_depth(u,v):
    """leaf rolled into a trough that opens forwards"""
    s=np.sin(np.pi*np.clip(v,0,1)); w=(2*u-1)**2; return _en*(-.034*np.sin(np.pi*np.clip(v*.72+.10,0,1))*(1-w)+.012*w*s)+_eu*(-.006*s)
def claw(c,name,x,f,sd,L=.112,W=.052,h=.066,part='hoof',yaw=7):
    """one half of the cloven hoof; sd = +1 outer, -1 inner half; the toe points forwards and a little apart"""
    n=16; t=2*np.pi*np.arange(n)/n; pts=[]; yw=np.radians(yaw*sd); cy,sy=np.cos(yw),np.sin(yw)
    for z,k,b in ((.000,1.0,0),(.08*h,1.03,0),(.30*h,.99,-.054*L),(.58*h,.93,-.125*L),(.83*h,.87,-.19*L),(h,.78,-.23*L)):
        a=np.cos(t); o=np.sin(t); px=o*W/2*k*(1-.42*np.clip(a,0,1)**2.2)*(1.0+.10*(-a).clip(0)); px=np.where(px*sd<0,px*.82,px); pf=(a*np.where(a>0,.60,.40)*L)*k+b; pts.append(P(np.c_[x+px*cy+pf*sy,f+pf*cy-px*sy,np.full(n,z)]))
    ids=c.tube(name,pts,part,closed=True,pin=1,rel=0); c.cap(name+'0',ids[0][:-1],4,4,part,pin=1,rel=0,push=P([0,0,.006])); c.cap(name+'1',ids[-1][:-1],4,4,part,pin=1,rel=0,push=P([0,0,.010]))
def extras(c,X,pr):
    s=EYE; X.ball(c,'eyeball',np.array(s['C']),s['look'],s['R'])
    def tri(u,t,o,a,b,T): r=1+.16*np.cos(3*(t+.35))*(1-u)**.7; return o*r[:,None]
    X.sweep(c,'horn',HORN,16,'horn',lat=tuple(_ax),up=tuple(_up),nr=26,shape=tri)
    for k,(x,f) in dict(F=(.178,.515),H=(.174,-.632)).items():
        claw(c,'hoof'+k+'o',x+.0285,f,1); claw(c,'hoof'+k+'i',x-.0285,f+.002,-1)
        for sd in (1,-1): p=np.array([x+.004+.024*sd,(.412 if k=='F' else -.740),.128]); X.sweep(c,'dew'+k+('o' if sd>0 else 'i'),[[*(p+[0,.016,.010]),.009,.008],[*p,.0115,.0095],[*(p+[.001*sd,-.006,-.015]),.0095,.0080],[*(p+[.002*sd,-.007,-.026]),.0055,.0045]],8,'hoof',lat=(1,0,0),up=(0,-1,0),nr=5)
# ---------------------------------------------------------------- texture layout
SHEETS=('Head','Body'); HERO=('ear','eye','lid','horn','hoof')
def GROUP(k,part,side):
    n,r,j=k; S='LR'[side]
    if part=='ear': return ('earB' if n=='ear' and j<6 else 'earF')+S
    if part=='eye': return ('eyeB' if n=='eyeball0' or (n=='eyeball' and r<2) else 'eyeF')+S
    if part=='lid' and n=='lidcap': return 'lidcap'+S
    if n in('nostril','nosein'): return 'nost'+S
    if part in ('head','lid'): return 'head'
    if part=='horn': return ('horn' if n=='horn' else n)+S
    if part=='hoof': return n+S
    if part in ('legF','legH','soleF','soleH'): return part+S
    return part
def sheet_of(g): return 0 if g[:3] in ('ear','eye','lid','hea','hor','mou','nos') else 1
def uv_scale(g): return {'eyeF':3.,'eyeB':.8,'lidc':.5,'mout':.55,'sole':.4,'tail':1.,'head':1.35,'earF':1.25,'earB':1.05,'horn':1.15,'hoof':1.5,'dewF':1.1,'dewH':1.1,'nost':.9}.get(g[:4],1.)*(.3 if g[:5] in('horn0','horn1') else .6 if g[:4]=='hoof' and g[6:7] in('0','1') else 1.)
def CUT(a,b,n,g,mid):
    if not mid: return False
    z=.5*(a[2]+b[2]); f=-.5*(a[1]+b[1])
    if g=='torso': return n[2]<-.05 or (n[1]>.6 and z<1.18)
    if g=='head': return (n[2]<-.1 and f<1.60)
    if g=='tail': return n[1]<0
    if g=='mouth': return n[2]>0
    return False
CUTCOL=[('legF',9),('legH',10),('horn',4)]+[(f'hoof{k}{i}',8) for k in 'FH' for i in 'oi']+[(f'dew{k}{i}',4) for k in 'FH' for i in 'oi']
def uv_version():
    import inspect; return ''.join(inspect.getsource(f) for f in (GROUP,sheet_of,uv_scale,CUT)).encode()+repr(CUTCOL).encode()

# ---------------------------------------------------------------- skeleton and weights
def skeleton():
    from .rig import Skeleton
    s=Skeleton(); A=s.add; A('Root',None,(0,0,0),(0,.25,0)); A('Hips','Root',(0,-.51,1.17),(0,-.30,1.18)); A('Spine1','Hips',(0,-.30,1.18),(0,-.02,1.18)); A('Spine2','Spine1',(0,-.02,1.18),(0,.26,1.20)); A('Chest','Spine2',(0,.26,1.20),(0,.62,1.16)); A('Neck1','Chest',(0,.62,1.14),(0,.90,1.15)); A('Neck2','Neck1',(0,.90,1.15),H(0,-.02,-.07)); A('Head','Neck2',H(0,-.02,-.07),H(0,.50,-.05)); A('Jaw','Head',H(0,.07,-.150),H(0,.47,-.165))
    t=spline(TAIL,120); pts=[tuple(t[i,:3]) for i in np.linspace(4,119,7).round().astype(int)]; s.chain('Tail','Hips',pts)
    def side(sd,m):
        s.chain('Ear','Head',[m(tuple(_E(l,0))) for l in (-.01,.09,.18,.27)],(0,0,1),sd)
        A('Scapula'+sd,'Chest',m((.13,.40,1.35)),m((.215,.60,.97))); A('UpperArm'+sd,'Scapula'+sd,m((.215,.60,.97)),m((.216,.355,.735))); A('Forearm'+sd,'UpperArm'+sd,m((.216,.355,.735)),m((.193,.452,.375))); A('Hand'+sd,'Forearm'+sd,m((.193,.452,.375)),m((.181,.447,.145))); A('FrontFoot'+sd,'Hand'+sd,m((.181,.447,.145)),m((.178,.490,.062))); A('FrontToe'+sd,'FrontFoot'+sd,m((.178,.490,.062)),m((.178,.570,.020)))
        A('Thigh'+sd,'Hips',m((.165,-.535,1.09)),m((.232,-.370,.745))); A('Shin'+sd,'Thigh'+sd,m((.232,-.370,.745)),m((.195,-.712,.478))); A('Hock'+sd,'Shin'+sd,m((.195,-.712,.478)),m((.177,-.700,.156))); A('HindFoot'+sd,'Hock'+sd,m((.177,-.700,.156)),m((.174,-.657,.062))); A('HindToe'+sd,'HindFoot'+sd,m((.174,-.657,.062)),m((.174,-.575,.020)))
        E=np.array(EYE['C']); L=nrm(np.array(EYE['look'],float)); A('Eye'+sd,'Head',m(E),m(E+L*.05),(0,0,1)); A('LidUp'+sd,'Head',m(E),m(E+(L+[0,0,.6])*.04),(0,0,1)); A('LidLow'+sd,'Head',m(E),m(E+(L-[0,0,.6])*.04),(0,0,1))
    s.mirror(side); return s.done()
RIG=dict(spine=['Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head'],planes=[((0,-.30,1.),(0,1,.05)),((0,-.02,1.),(0,1,0)),((0,.26,1.),(0,1,0)),((0,.64,1.05),(0,1,-.05)),((0,.90,1.12),(0,1,.1)),(H(0,-.015,-.10),(0,.95,-.30))],width=[.15,.14,.15,.12,.11,.085],
    scap=((.42,.17),(1.12,.24),.60),leg=dict(F=([.11,.055,.035,.022],8),H=([.12,.055,.040,.022],9)),ear=(.045,.045),tail=.045,headparts=('eye','lid','ear','horn'),
    jaw=dict(o=H(0,.06,-.13),ax=tuple(_ax),L=.42,soft=(.05,.45),lower=lambda k: (k[0]=='face' and k[1]>=6) or (k[0]=='body' and k[1]>=NR-1-7 and k[2]>=12+(k[1]<NR-1-4)*3)),hoof=True)
