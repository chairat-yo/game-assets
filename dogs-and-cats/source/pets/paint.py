"""Coat colours and markings. A coat is a list of layers painted one over the other in the coordinates of the average animal,
so 'white blaze' or 'saddle' is written once and fits every breed."""
import numpy as np
from . import kern as K,fields as F,body as Bd
from .fields import S01
from .imgs import lin
PAL=dict(brick=(176,124,110),wolftan=(160,124,90),deeprust=(120,66,36),black=(24,22,22),jet=(15,14,15),white=(240,235,226),snow=(247,245,240),ivory=(238,226,203),cream=(228,207,170),wheat=(212,181,136),straw=(206,172,118),gold=(186,138,82),honey=(204,152,88),fawn=(203,164,116),lightfawn=(216,186,146),apricot=(214,158,106),orange=(190,130,80),red=(134,80,48),fox=(172,110,68),deer=(164,110,70),mahogany=(104,54,32),rust=(136,86,54),tan=(166,120,80),lighttan=(194,148,102),brown=(92,56,36),liver=(78,44,30),choc=(66,38,28),tawny=(156,112,68),blue=(112,117,126),slate=(66,68,73),steel=(114,118,124),grey=(126,124,122),silver=(180,178,174),lightgrey=(196,194,188),charcoal=(52,50,52),isabella=(170,144,126),lilac=(176,158,154),pink=(212,176,160),skin=(206,158,140),greyskin=(96,88,90),darkskin=(66,54,54),cinnamon=(160,104,68),seal=(58,38,32),ruddy=(148,104,72),sand=(208,184,148),bronze=(150,104,60),biscuit=(222,196,156),wolf=(150,138,122),beige=(206,186,160))
def rgb(c): return lin(PAL[c] if isinstance(c,str) else c)
_T={}
def tpl(kind):
    if kind not in _T: _T[kind]=Bd.Pet(dict(Bd.DOG if kind=='dog' else Bd.CAT)); _T[kind].shape()
    return _T[kind]
def headxyz(d,p):
    q=(np.asarray(p,np.float32)-d.O.astype(np.float32))/d.SU; return q[:,0],q@d.ax.astype(np.float32),q@d.up.astype(np.float32)/np.float32(d.hd)
def poly(q,pts,n=40):
    """distance from points q to a curve"""
    from .shape import spline
    c=spline(np.asarray(pts,float),n)[:,:3].astype(np.float32); o=np.full(len(q),9.,np.float32)
    for a in c: o=np.minimum(o,((q-a)**2).sum(1))
    return np.sqrt(o)
def on_skin(q,pts,n=26):
    """distance from skin points q to a curve that is laid onto the skin first"""
    from .shape import spline
    c=spline(np.asarray(pts,float),n)[:,:3].astype(np.float32); s_=q[::7]; c=np.stack([s_[((s_-a)**2).sum(1).argmin()] for a in c]); c[1:-1]=(c[:-2]+c[1:-1]*2+c[2:])/4; o=np.full(len(q),9.,np.float32); near=np.flatnonzero(((q>c.min(0)-.12)&(q<c.max(0)+.12)).all(1)); p=q[near]; m=o[near]      # farther away nothing is drawn
    for a,b in zip(c[:-1],c[1:]): d=b-a; v=p-a; t=np.clip((v@d)/max(float(d@d),1e-9),0,1)[:,None]; v=v-t*d; m=np.minimum(m,(v*v).sum(1))
    o[near]=m; return np.sqrt(o)
def regions(kind,m):
    """nose leather, lips and eyelid rims as soft masks over the texels of a map"""
    d=tpl(kind); part=np.array(m['m'])>>1; head=np.isin(part,[F.PARTS.index(k) for k in ('head','lid')]); i=np.flatnonzero(head); p=np.array(m['p'])[i]; x,a,h=headxyz(d,p); z=d.nz; o={k:np.zeros(len(part),np.float32) for k in ('nose','lip','rim')}; cat=kind=='cat'
    ns=1. if cat else d.p['NOSE']*1.04; e=np.sqrt((x/(.066 if cat else .150*ns))**2+((a-z[1]-(.025 if cat else .03))/(.055 if cat else .105*ns))**2+((h-z[2]+(.004 if cat else .0))/(.052 if cat else .118*ns))**2); near=(a>z[1]-.03)|(~np.bool_(cat)&(a>z[1]-.075)); g=np.array(m['g'])[i]; o['nose'][i]=S01(g[:,8]+K.fbm(p,60,2,.5,seed=9)*.03,*((.56,.72) if cat else (.52,.70)))
    q=np.stack([np.abs(x),a,h],1); far=np.abs(h-d.lip[3][2])<.3; j=np.flatnonzero(far&(a>.7)); w=(.018,.030) if cat else (.026,.050); o['lip'][i]=S01(g[:,9],.70,.95) if cat else S01(g[:,9],.70,.95)*(.45+.55*S01(a,.95,1.25))
    ph=np.flatnonzero((np.abs(x)<.03)&(a>z[1]-.02)&(h<z[2])&(h>d.lip[0][2]-.02)); o['lip'][i[ph]]=np.maximum(o['lip'][i[ph]],1-S01(np.abs(x[ph]),.006,.018))
    l=np.array(m['g'])[:,3]; o['rim']=S01(l,.60,.76)*(part==F.PARTS.index('lid')); hid=((np.array(m['m'])&1)>0)&head; o['nose'][hid]=1; o['hid']=hid; return o
EVEN=dict(mask=5,blaze=5,muzzle=5,headcol=4,spectacles=4,tan=3,saddle=4,irish=4,husky=4,points=4,van=4,patches=4,eartips=3)      # width in texels
class Canvas:
    even=0
    """texels of the pattern sheet with everything a marking may ask for"""
    def __init__(s,kind,size=1024,seed=1,toon=False):
        s.kind=kind; s.size=size; s.seed=seed; s.toon=toon; m=s.m=F.maps(kind,size); s.idx=np.array(m['idx']); s.p=np.array(m['p']); s.n=np.array(m['n'],np.float32)*np.float32([1,-1,1]); g=np.array(m['g']); s.tail_u,s.tail_j,s.ear_v,s.lid,s.head,s.leg,s.tail,s.mth,s.nosef,s.lipf,s.ear_u=g.T; s.base=None; s.part=np.array(m['m'])>>1; s.sub=((np.array(m['m'])&1)>0).astype(np.float32); s.d=tpl(kind); s.N=len(s.p); w=.010 if toon else .016; s.q=s.p+np.stack([K.fbm(s.p,9,2 if toon else 4,.55,seed=seed*7+k) for k in range(3)],1)*w; s.x,s.a,s.h=headxyz(s.d,s.q); s.is_=lambda *k: np.isin(s.part,[F.PARTS.index(j) for j in k]); s.ear=s.is_('ear').astype(np.float32); s.head=np.clip(s.head-s.ear,0,1); s.legF=s.is_('legF','soleF')|(s.is_('toe','claw')&(s.q[:,1]>0))|(s.is_('torso')&(s.q[:,1]>0)); s.trunk=np.clip(1-s.head-s.leg-s.tail-s.ear,0,1); d=s.d; v=d.N1-d.N0; s.nk=((s.q-d.N0)@v/(v@v)).astype(np.float32); s.w=.012 if toon else .035; s.col=np.repeat(rgb('white')[None],s.N,0); s.reg=regions(kind,m); s.skin=None
    def e(s,v,a,w=None): w=s.w if w is None else w; return S01(v,a-w,a+w)      # soft step at a
    def put(s,c,m,k=1.,soft=False):
        """a cartoon knows no half transparent paint: there a weak layer is a flat mixture with the ground colour, so nothing shows through"""
        c=rgb(c) if not isinstance(c,np.ndarray) else c; m=np.asarray(m,np.float32)
        if s.toon and s.base is not None and not soft and k<1: c=s.base*(1-k)+c*k; k=1.
        if s.toon and s.even: m=s.calm(m,s.even)      # no torn borders where the mesh is pinched, beside the eyes and at the corner of the mouth
        m=np.clip((s.crisp(m) if s.toon else m)*k,0,1)[:,None]; s.col=s.col*(1-m)+c*m; return s
    def calm(s,m,r=9):
        """a cartoon marking without ragged bits: the mask is evened out before its border is drawn"""
        if not s.toon: return m
        n=s.size; a=np.zeros(n*n,np.float32); a[s.idx]=m; w=np.zeros(n*n,np.uint8); w[s.idx]=1; return K.blur(a.reshape(n,n),w.reshape(n,n),r).ravel()[s.idx]
    def crisp(s,m):
        """a soft mask as a drawn shape: its border is one texel wide, however slowly the mask changes there"""
        if not hasattr(s,'cv'): n=s.size; c=np.zeros(n*n,bool); c[s.idx]=True; j=lambda d: np.where(c[np.clip(s.idx+d,0,n*n-1)],np.clip(s.idx+d,0,n*n-1),s.idx); s.nb=[j(1),j(-1),j(n),j(-n)]; s.cv=np.zeros(n*n,np.float32)
        s.cv[s.idx]=m; a,b,c,d=(s.cv[i] for i in s.nb); g=np.maximum(np.hypot(a-b,c-d)*.5,.0012); return np.clip((m-.5)/(g*1.5)+.5,0,1)
    def noise(s,f,o=3,seed=0): return K.fbm(s.p,f,o,.55,seed=s.seed*31+seed)
    # ---- regions of the body
    def back(s): return s.e(s.q[:,2],.80,.10)*(1-s.leg)*(1-s.head)*(1-s.ear)
    def under(s): return S01(-s.n[:,2],.05,.75)*((1-s.head))*((1-s.ear))*((1-s.tail))
# ---------------------------------------------------------------- layers: name -> function(canvas, colour, *options)
def solid(C,c,var=1.):
    """one colour with the light and dark parts every coat has"""
    C.put(c,np.ones(C.N)); C.base=rgb(c); z=C.p[:,2]; n=C.n; 
    if C.toon: return
    sh=.10*S01(z,.55,.95)-.10*S01(-n[:,2],0,.8)*(1-C.leg)-.05*S01(.35-z,0,.3); sh=sh+.05*C.noise(4,3,1)+.06*C.ear; C.col=C.col*np.exp(-sh*1.5*var)[:,None]
def pale(C,c,k=.8):
    """lighter underside: belly, chest, inside of the legs, cheeks, under the tail"""
    x,a,h=C.x,C.a,C.h; q=C.q; m=S01(-C.n[:,2]+.40*S01(.70-q[:,2]+(0. if C.toon else .035*C.noise(7,3,41)),0,.17),.10,.95)*(1-C.head)*(1-C.ear)*((C.leg<.45) if C.toon else 1-.85*S01(C.leg,.3,.8))*(1-S01(C.nk,.35,.70)*S01(.45-C.n[:,1],0,.3)); m=np.maximum(m,(S01(C.n[:,1],.45,.9) if C.toon else .62*S01(C.n[:,1],.25,1.05))*C.e(.86-q[:,2],0,.10 if C.toon else .22)*(1-C.head)*(1-C.ear)*(1-C.tail)); inner=C.leg*S01(-np.sign(q[:,0])*C.n[:,0],.0,.7)
    if C.toon: cx=np.where(C.legF,C.d.F['wr'][0],C.d.H['ho'][0]); inner=C.leg*S01(cx-.006-np.abs(q[:,0]),-.008,.008)*C.e(.56-q[:,2],0,.03)      # one clean line down the leg
    m=np.maximum(m,inner*.85); m=m if C.toon else np.maximum(m,C.leg*S01(-C.n[:,1],.3,.9)*.55); m=np.maximum(m,C.head*C.e(a,.24,.05)*np.maximum(C.e(-h-1.0*np.maximum(.60-a,0),.10,.08),.8*C.e(-h-.25*(a-1),-.02,.08)*(a>.9))); m=np.maximum(m,C.tail*S01(np.abs(C.tail_j),.62,.85)*(.9 if C.kind=='dog' else 0. if C.toon else .35)*S01(C.tail_u,.04,.16)); C.put(c,C.calm(m),k)
def dark(C,c,k=.7):
    """darker hair along the back, on the ears and the end of the tail"""
    q=C.q; m=S01(q[:,2],.74,.97)*S01(C.n[:,2],-.1,.7)*(1-C.head)*(1-C.leg); m=np.maximum(m,C.tail*(1-S01(np.abs(C.tail_j),.30,.6))); m=np.maximum(m,C.ear*.8*(1-C.sub)); m=np.maximum(m,C.head*C.e(C.h,.24,.10)*.7); m=m*(.75+.35*C.noise(14,3,2)); C.put(c,m,k)
def saddle(C,c,lo=.70,k=1.):
    """black saddle or blanket over back and sides"""
    q=C.q; f=q[:,1]; d=C.d; line=lo+.05*np.sin(f*5)+.26*S01(f,.12,.36)+.05*S01(-f,.25,.5); m=C.e(q[:,2],0,.045)*0+S01(q[:,2]-line,-C.w*1.6,C.w*1.6)*(1-C.head)*(1-C.ear)*(1-S01(C.nk,.45,.95))*(1-S01(f,.28,.40)*S01(C.n[:,1]-.35*C.n[:,2],-.10,.22)); m=m*(1-C.tail)+C.tail*(1-S01(np.abs(C.tail_j)-.15*C.tail_u,.55,.75)); C.put(c,m,k)
def tan(C,c,k=1.,spots=True):
    """tan points of a black-and-tan coat: brow spots, muzzle sides and cheeks, chest, lower legs, under the tail"""
    x,a,h=np.abs(C.x),C.a,C.h; q=C.q; z=q[:,2]; m=C.leg*C.e(-z-.10*C.n[:,1]+.06*(np.sign(q[:,0])*C.n[:,0]<-.2),-.30,.035); m=np.maximum(m,C.leg*C.e(-np.sign(q[:,0])*C.n[:,0],.45,.15)*C.e(-z,-.44,.05))
    mz=C.head*C.e(a,1.02,.06)*C.e(-h-.10*(a-1.),-.060,.03)*C.e(-C.n[:,2],-.34,.16); ch=C.head*C.e(-h,.10,.05)*C.e(a,.72,.10); m=np.maximum(m,np.maximum(mz,ch)); m=np.maximum(m,C.head*C.e(-h,.20,.05)*C.e(a,.45,.1)*.9)
    if spots: e=C.d.eyep; m=np.maximum(m,C.head*C.e(-np.sqrt(((x-e[0]*.72)/.8)**2+(a-e[1]-.03)**2+(h-e[2]-.155)**2),-.055,.018))
    f=q[:,1]; m=np.maximum(m,((1-C.head)*(1-C.leg)*(1-C.ear))*C.e(-np.sqrt(((np.abs(q[:,0])-.095)/1.25)**2+((z-.70)/.75)**2),-.058,.018)*C.e(C.n[:,1],.35,.1)); m=np.maximum(m,(C.tail*S01(np.abs(C.tail_j),.70,.85)+((1-C.tail)*(1-C.leg))*C.e(-f,.47,.02)*C.e(.90-z,0,.03)*C.e(.075-np.abs(q[:,0]),0,.02))); C.put(c,m,k)
def mask(C,c,k=1.,size=0.):
    """dark muzzle, reaching up to the eyes"""
    if C.toon and k<.36: return      # only a breath of soot: too little for a drawn shape
    if C.toon:      # drawn: the same on both sides, a round end on the bridge of the nose, nothing around the eyes
        x,a,h=headxyz(C.d,C.p); x=np.abs(x); C.put(c,C.head*S01(a+.22*np.clip(-h,-1,.45)-.10*x+size-(.05+5.5*x*x)*S01(h,-.06,.08),.99,1.01)*S01(h,-.70,-.54),k); return
    c={'black':(40,35,33),'jet':(44,39,37)}.get(c,c) if isinstance(c,str) and not C.toon else c      # black hair that still shows the form of the muzzle
    x,a,h=np.abs(C.x),C.a,C.h; m=C.head*C.e(a+.22*np.clip(-h,-1,.45)-.10*x+size+(0 if C.toon else .05*C.noise(9,3,3)),1.0,.09 if C.toon else .19)*C.e(h,-.62,.08); e=C.d.eyep; m=np.maximum(m,C.head*C.e(-np.sqrt((x-e[0])**2+(a-e[1])**2+(h-e[2])**2),-.13-size*.5,.04)*.85); C.put(c,m,k)
def ears(C,c,k=1.): C.put(c,np.maximum(C.ear,C.head*(C.ear_v>.01))*(.45+.55*S01(C.ear_v,.02,.24)),k); C.put(c,C.head*C.e(-poly(np.stack([np.abs(C.x),C.a,C.h],1),[C.d.earp,np.array(C.d.earp)+[.01,-.05,0]],3),-.10,.05),k*.55)
def eartips(C,c,v=.62,k=1.): C.put(c,C.ear*S01(C.ear_v+C.noise(11,2,6)*.03,v-(.02 if C.toon else .16),v+(.02 if C.toon else .16)),k)
def headcol(C,c,k=1.,back=.0): C.put(c,np.maximum(np.maximum(C.head,C.ear),C.e(C.nk,.98-back,.05)*((1-C.leg))),k)
def blaze(C,c,w=.07,k=1.,muz=1.,top=.35):
    """white stripe between the eyes that widens over the muzzle"""
    x,a,h=np.abs(C.x),C.a,C.h; wd=w*np.interp(a,[top-.1,top+.05,.75,.95,1.10,1.3,1.6,2.2],[0,.75,.8,1.,1.35*muz+.2,1.9*muz+.3,2.6*muz+.4,3.4*muz+.4]); m=C.head*C.e(wd-x,0,.016)*(h>-.02-.30*S01(a,1.02,1.12)*muz)*C.e(a,top,.04); m=m*(C.e(h-np.interp(a,*np.array([(q[1],q[2]) for q in C.d.lip[::-1]]).T),.004,.008) if C.kind=='dog' else 1); C.put(c,m,k)      # above the lip: white on the lower lip reads as teeth
def muzzle(C,c,k=1.,size=0.): x,a,h=np.abs(C.x),C.a,C.h; C.put(c,C.head*np.maximum(C.e(a-.25*h+size,1.10,.05),C.e(-h+.10*(a-1),.13-size,.05)*C.e(a,.75,.06)),k)
def chest(C,c,k=1.,size=0.,up=.95):
    """white shirt front: throat, forechest, underside"""
    q=C.q; m=C.trunk*C.e(C.n[:,1]*.9-C.n[:,2]*.40-np.abs(q[:,0])*1.3+size,.34,.10)*C.e(q[:,1],.18,.05)*(1-C.e(C.nk,up,.06)); m=np.maximum(m,C.head*C.e(-C.h-1.0*np.maximum(.60-C.a,0),.40-size,.05)*(up>.9)); C.put(c,C.calm(m),k)
def belly(C,c,k=1.,hi=0.): q=C.q; C.put(c,C.trunk*C.e(-C.n[:,2]+hi,.45,.12)*C.e(.66-q[:,2]+hi*.4,0,.04)*(q[:,1]<.45) if not C.toon else C.calm((C.trunk>.3)*C.e(-C.n[:,2]+hi,.45,.12)*C.e(.66-q[:,2]+hi*.4,0,.04)*(q[:,1]<.45)),k)
def collar(C,c,k=1.,w=.30): C.put(c,((1-C.head)*(1-C.ear))*C.e(w-np.abs(C.nk-.42+.35*S01(C.n[:,1],0,1)*0),0,.06)*((1-C.leg)),k)
def socks(C,c,hi=.16,k=1.,rear=None):
    z=C.q[:,2]+C.noise(7,2,5)*.018; C.put(c,C.leg*C.e(np.where(C.legF,hi,hi if rear is None else rear)-z,0,.012),k)
def crest(C,c,k=1.):
    """long hair on the crown, the ears and down the nape of an otherwise bare dog"""
    C.put(c,np.maximum(np.maximum(C.head*C.e(C.h-(.9*np.clip(C.a-.68,0,1) if C.toon else 0),.13,.05)*C.e(-C.a,-1. if C.toon else -.80,.06),C.ear),C.trunk*C.e(C.nk,.30,.06)*S01(C.n[:,2],-.25,.10)),k)
def tailtip(C,c,u=.70,k=1.): C.put(c,C.tail*C.e(C.tail_u+C.noise(12,2,6)*.03,u,.04),k)
def patches(C,c,amount=.5,scale=2.4,k=1.,head=1.,seed=0):
    """large irregular patches; amount = share of the body they cover"""
    n=K.fbm(C.q*[1.25,1,1],scale,2,.45,seed=C.seed*13+seed); t=np.quantile(n[::17],1-amount); n=n-(1.1*S01(C.leg,.15,1.) if amount<.75 and not C.toon else 0); m=C.e(n,t,.05 if not C.toon else .02); m=m*(1-np.maximum(C.head,C.ear)) if head==0 else m; C.put(c,m*((1-C.leg) if amount<.75 and C.toon else 1),k)
def spots(C,c,scale=16.,size=.36,k=1.,leg=1.,seed=0):
    """round spots of a Dalmatian"""
    q=C.p+np.stack([K.fbm(C.p,14,2,.5,seed=40+k_) for k_ in range(3)],1)*.006; w=K.worley(q*np.where(C.head+C.ear>.5,1.7,np.where(C.leg+C.tail>.5,1.35,1.))[:,None].astype(np.float32),scale,seed=C.seed+seed,jitter=.78); r=size*(.55+.75*w[:,2]); C.put(c,S01(r-w[:,0],-.03 if C.toon else -.05,.03 if C.toon else .05)*(w[:,2]>.10),k*leg)
def tick(C,c,dens=.5,scale=60.,k=.9,seed=0):
    """fine flecks: ticking and roan"""
    w=K.worley(C.p,scale,seed=C.seed+9+seed); w2=K.worley(C.p,scale*2.1,seed=C.seed+19+seed); g=.62+.5*C.noise(3,2,7); m=np.maximum(S01(dens*.62*g*(.5+w[:,2])-w[:,0],-.10,.08),.8*S01(dens*.60*g*(.5+w2[:,2])-w2[:,0],-.12,.10)); C.put(c,m,k*(.55 if C.toon else 1))
def merle(C,c,amount=.42,k=1.,seed=0):
    """ragged dark patches on a diluted ground"""
    n=K.fbm(C.q,5.5,4,.62,seed=C.seed*5+seed); t=np.quantile(n[::17],1-amount); C.put(c,S01(n,t-.02,t+(.06 if C.toon else .10)),k); n2=K.fbm(C.q,13,3,.6,seed=C.seed*5+3); C.put(c,S01(n2,1.5,1.75),k*.9)
def stripes(C,f,freq,wob,lo,hi,seed=8,cut=.25):
    """ragged stripes across the direction f"""
    w=f*freq+C.noise(2.4,2,seed)*wob; return S01(np.abs((w%1.)-.5)*2+cut*C.noise(8,2,seed+1),lo,hi)
def brindle(C,c,k=.85,dark=.5):
    """brindle: thin, broken, wandering dark streaks that partly run together; dark 0..1 = how much of the coat they cover"""
    q=C.q; lo=.86-.62*dark+(.16 if C.toon else 0); k=k*.62 if C.toon else k; w0=C.noise(3.,2,8); w1=C.noise(9.,2,9); br=C.noise(3.4,2,10); fine=C.noise(17.,2,11)
    st=lambda w,sh: S01(np.abs(((w+w0*.75+w1*.16+sh)%1.)-.5)*2+.22*fine+.34*br,lo,lo+.34); a=lambda f,g: np.maximum(st(f*17.+g*3.,0.),.85*st(f*27.-g*4.+w1*.2,.37))
    m=C.trunk*a(q[:,1]+.22*(q[:,2]-.7),q[:,2])+C.leg*a(q[:,2]*1.2,q[:,1])+C.tail*a(C.tail_u*.55,0*q[:,0])+(C.head+C.ear)*a(C.a*.26+C.h*.10,C.h*.2+np.abs(C.x)*.25); C.put(c,np.clip(m,0,1)*(1.-.22*C.head if C.toon else .86+.14*S01(fine,-.6,.6))+.16*(1-np.clip(m,0,1)),k)
def sable(C,c,k=.6): # black-tipped hair
    n=C.noise(26,3,12); q=C.q; m=S01(C.q[:,2],.50,.90)*((1-C.head))*((1-C.leg))*S01(C.n[:,2],-.5,.6)+.4*C.ear+.45*C.head*C.e(C.h,.20,.08)+C.tail*(.35+.65*S01(C.tail_u,.72,.9)); C.put(c,np.clip(m,0,1)*(1 if C.toon else S01(n,-1.1,.9)),k)
def spectacles(C,c,k=.8): # pale marks of the northern breeds around dark spectacles
    x,a,h=np.abs(C.x),C.a,C.h; e=C.d.eyep; m=C.head*C.e(a,.24,.05)*np.maximum(C.e(-h-.10*(a-1)+.02-1.1*np.maximum(.66-a,0)-.05*C.noise(9,3,45)*(not C.toon),.0,.05),C.e(-np.sqrt(((x-e[0]*.66)/.75)**2+(a-e[1]-.02)**2+((h-e[2]-.115)/.8)**2),-.068,.02 if C.toon else .055)*(1. if C.toon else .55)); m=np.maximum(m,C.head*C.e(a,1.12,.05)*C.e(-h,-.06,.04)); C.put(c,m,k)
def urajiro(C,c='ivory',k=.9): spectacles(C,c,k*.85); pale(C,c,k); chest(C,c,k,.05); socks(C,c,.10,k*.8)
def husky(C,c='white',k=1.):
    x,a,h=np.abs(C.x),C.a,C.h; pale(C,c,k); spectacles(C,c,k); chest(C,c,k,.12); belly(C,c,k,.25); m=C.leg*C.e(.50-C.q[:,2]+.12*(C.n[:,1])-.05,0,.05); C.put(c,m,k); C.put(c,C.head*C.e(.10-x-.35*S01(h,.18,.45)*.35,0,.03)*C.e(a,.70,.05),k*.9)
def ridge(C,c,k=.8):
    """the ridge of hair that grows forwards along the back, with a crown on each side of its front end"""
    q=C.q; x=np.abs(q[:,0]); f=q[:,1]; w=np.interp(f,[-.52,-.30,.0,.12,.19,.25],[.004,.012,.020,.026,.044,.0]); m=C.trunk*S01(C.n[:,2],.2,.6)*S01(w-x,-.010,.008)*(1-S01(C.nk,.0,.5)); edge=C.trunk*S01(C.n[:,2],.2,.6)*np.exp(-((x-w-.010)/.007)**2)*(w>.006)*(1-S01(C.nk,.0,.5)); C.col*=(1+.22*edge*(not C.toon))[:,None].astype(np.float32); C.put(c,m,k)
def grizzle(C,c,k=.35):
    if C.toon: return
    C.put(c,S01(C.noise(40,3,14),-.3,1.2),k)
def irish(C,c='white',k=1.): blaze(C,c,.075,k); muzzle(C,c,k,-.02); chest(C,c,k,.12); collar(C,c,k,.22); belly(C,c,k,.1); socks(C,c,.30,k,.24); tailtip(C,c,.74,k)
# ---------------------------------------------------------------- cats
def points(C,c,k=1.,strength=1.):
    """colourpoint: dark face (right round the eyes), ears, legs and tail, fading into the pale body"""
    x,a,h=np.abs(C.x),C.a,C.h; C.pointed=True; m=C.head*S01(a-.35*np.maximum(h-.18,0)-.45*x+.10*S01(-h,0,.3)*0,.40,.86); e=C.d.eyep; m=np.maximum(m,C.head*C.e(-np.sqrt((x-e[0])**2+(a-e[1])**2+(h-e[2])**2),-C.d.p['ER']-(.085 if C.toon else .045),.03 if C.toon else .05)*(1. if C.toon else .8)); m=np.maximum(m,C.ear.astype(np.float32)); m=np.maximum(m,C.leg*S01(.42-C.q[:,2],0,.34)); m=np.maximum(m,C.tail*S01(C.tail_u,-.05,.12)); C.put(c,m*strength,k)
def tabby(C,c,kind='mackerel',k=.9):
    q=C.p; x,a,h=np.abs(C.x),C.a,C.h; z=q[:,2]; up=S01(z+(0. if C.toon else .04*C.noise(6,3,42)),*((.40,.55) if kind in('spotted','rosette') else (.44,.66))); up=up if C.toon else .30+.70*up; e=C.d.eyep; f=q[:,1]; body=C.trunk; nz=C.noise(2.6,2,21); bold=dict(mackerel=0.,toyger=-.06,classic=0.,spotted=0.,rosette=0.,ticked=.1)[kind]
    if kind in('mackerel','toyger'):
        fr=(11.5 if C.toon else 12.5) if kind=='mackerel' else 8.5; g=C.noise(5.,2,22); th=0. if C.toon or kind!='mackerel' else .10; m=stripes(C,f+.10*(z-.75)*np.sign(f+.1),fr,.46,.44+bold+th*.6,.66+bold+th*1.4,21,.16)*up*(1-.80*S01(-g,.35,.9)*(kind=='mackerel'))
    elif kind=='classic':
        wx,wz=C.noise(4.5,3,31)*.022,C.noise(4.5,3,32)*.018; c0=np.array([-.10,.70]); r=np.sqrt(((f+wx-c0[0])*.72)**2+((z+wz-c0[1]-.10*(f-c0[0]))*1.40)**2)+nz*.012; m=S01(np.cos(r*34.)+(0. if C.toon else .16*C.noise(16,3,43)),-.10,.50)*S01(.235-r,0,.03); m=np.maximum(m,stripes(C,f+.28*(z-.72)*np.sign(f),6.0,.85,.40,.60,23,.10)*S01(r,.215,.25)*up)
    elif kind in('spotted','rosette'):
        w=K.worley((C.p*np.array([1,.66,1.10],np.float32)+C.noise(5,2,24)[:,None]*.010).astype(np.float32),13.5 if kind=='spotted' else 11.5,seed=C.seed,jitter=.60); r=(.37 if kind=='spotted' else .49)*(.85+.40*w[:,2]); m=S01(r-w[:,0],-.03,.045)*up
        if kind=='rosette': hole=S01(.19+.08*w[:,2]-w[:,0],-.04,.05); C.put('ruddy',S01(.42-w[:,0],0,.08)*up*body,.55*k); m=m*(1-hole)*(1-.80*S01(C.noise(13,2,25),.50,.90))
    else: m=np.zeros(C.N)      # ticked: bars only on head, legs and tail
    m=m*body*(1. if C.toon else .80+.20*S01(C.noise(34,2,44),-.7,.5)); tk=kind=='ticked'; m=np.maximum(m,S01(.018-np.abs(q[:,0]),-.008,.008)*S01(C.n[:,2],.3,.7)*body*(f<.36)*(not tk))
    lg=stripes(C,z+.045*C.n[:,1],15 if kind!='toyger' else 11.5,.22,.50+bold,.72+bold,26,.08); m=np.maximum(m,C.leg*lg*S01(z,.09,.15)*(.35 if tk else .95 if C.toon else .80)); tl=stripes(C,C.tail_u,8.5,.10,.42,.58,27,.05); m=np.maximum(m,C.tail*np.maximum(tl*(.4 if tk else 1)*S01(C.tail_u,-.05,.06),S01(C.tail_u,.86,.92)))
    M=np.zeros(C.N,np.float32); H=C.head>.5; Q=np.stack([x,a,h],1)[H]          # the M on the forehead, lines from the corner of the eye, bars on the cheek
    from .shape import P; d_=C.d; pr=d_.shape().pack()
    def line(pts,w_):
        y=K.project(P(np.array([d_.h(*p_) for p_ in pts])).astype(np.float32),pr,it=8,maxstep=.03); y=(np.c_[y[:,0],-y[:,1],y[:,2]]-d_.O)/d_.SU; pts=np.c_[y[:,0],y@d_.ax,y@d_.up/d_.hd].tolist(); M[H]=np.maximum(M[H],S01(w_-poly(Q,pts,50),-.013,.013))
    line([(.045,.60,.46),(.055,.78,.41),(.075,.93,.29)],.022); line([(.075,.92,.30),(.12,.85,.35),(.16,.81,.34),(.19,.86,.26)],.020); line([(.16,.81,.34),(.18,.62,.39),(.16,.40,.42)],.022); line([(.018,.5,.46),(.02,.25,.45),(.03,.03,.38)],.016); line([(e[0]+.11,e[1]-.12,e[2]-.01),(.42,.62,.02),(.45,.40,-.02),(.40,.18,-.06)],.024); line([(.28,.95,-.06),(.40,.70,-.13),(.42,.45,-.17),(.36,.25,-.22)],.021); line([(.30,.62,.36),(.30,.40,.38),(.27,.15,.34)],.020); m=np.maximum(m,M*C.head)
    nb=stripes(C,C.nk,2.6,.12,.52,.72,28,.08); m=np.maximum(m,body*nb*S01(C.nk,.10,.3)*S01(C.n[:,1],-.3,.4)*(.3 if tk else .85)); C.put(c,m,k)
def catpale(C,c='ivory',k=.8):
    """white chin and whisker pads, pale rings round the eyes, pale belly"""
    x,a,h=np.abs(C.x),C.a,C.h; e=C.d.eyep; H=C.head; m=H*np.maximum(C.e(-h,.17,.04)*C.e(a,.75,.1),.8*C.e(a,1.12,.05)*C.e(-h,.02,.04)); r=np.sqrt((x-e[0])**2+(a-e[1])**2+(h-e[2])**2); m=np.maximum(m,H*C.e(-r,-.165 if not C.toon else -.150,.025)*(.50 if not C.toon else .75)); C.put(c,m,k); pale(C,c,k*.55)
def ticking(C,c,k=.5):
    if C.toon: C.put(c,np.ones(C.N),k*.22,True); return
    C.put(c,S01(C.noise(75,3,33),-.6,.9)*(.55+.45*S01(C.n[:,2],-.6,.5)),k)
def tortie(C,c,amount=.5,scale=6.,k=1.,seed=2): n=K.fbm(C.q,scale,4,.65,seed=C.seed*3+seed); t=np.quantile(n[::17],1-amount); C.put(c,S01(n,t-.06,t+.10),k)
def van(C,c,k=1.): x,a,h=np.abs(C.x),C.a,C.h; m=np.maximum(C.head*C.e(h+.10*(a<.6)-.55*np.maximum(a-.72,0)*2,.17,.03)*C.e(x,.035,.012),C.tail*C.e(C.tail_u,-.02,.02)); m=np.maximum(m,C.ear*.95); C.put(c,m,k)
def lykoi(C,c='white',k=.5):
    if C.toon: C.put(c,np.ones(C.N),.25,True); C.put('greyskin',C.head*C.e(C.a,1.05,.05),.9); return
    C.put(c,S01(C.noise(120,2,35),-.6,.9)*(.55+.45*S01(C.noise(7,2,36),-.5,.5)),k); C.put('greyskin',C.head*np.maximum(C.e(C.a,1.08,.05),C.e(-np.sqrt((np.abs(C.x)-C.d.eyep[0])**2+(C.a-C.d.eyep[1])**2+(C.h-C.d.eyep[2])**2),-.17,.03)),.9)
def toes(C,k=.55):
    """shade in the gaps between the toes"""
    from .body import TOES; q=C.p; p=C.d.p['PAW']*1.06; m=np.zeros(C.N,np.float32)
    for A,z in ((C.d.F,1.),(C.d.H,.93)):
        x0,f0=A['pa'][:2]; c=.052*p*z*1.04; x=np.abs(q[:,0])-x0; f=q[:,1]-f0; on=S01(f,.030*p,.060*p)*S01(.060*p-q[:,2],0,.02)*(np.abs(f)<.14)
        for g,w in ((0.,.0040),(-.4725*c,.0036),(.4725*c,.0036)): m=np.maximum(m,on*np.exp(-((x-g)/(w*p*(1.4 if C.toon else 1.)))**2))
    C.col=C.col*(1-k*np.clip(m*C.leg*(~C.is_('claw','soleF','soleH','toe')),0,1))[:,None]
def innerear(C,c='skin',k=.62,hairy=.6,hang=False):
    """inside of the ear: a border of fur, thin warm skin that gets dark towards the opening, hairs that reach in from the front edge"""
    base=np.median(C.col[(C.ear>.5)&(C.sub<.5)],0); m=C.ear*C.sub; u,v=C.ear_u,C.ear_v; lum=float(base.mean()); w=np.abs(u)
    if hang: C.put(base*(.72 if C.toon else .80)+rgb(c)*.05,m,1.); return
    zig=lambda f,p=0.: np.abs(((v*f+p)%1.)-.5)*2
    if C.toon:
        C.put(base,m,1.); q=min(1.,.42+lum*1.6); pink=lin((240,172,160))*q; open_=m*S01(.70-.16*v-w,-.02,.02)*S01(.80-v,-.02,.02); C.put(pink.astype(np.float32),open_,1.); C.put((pink*np.array([.50,.42,.46])).astype(np.float32),open_*S01(.36-v-.20*w*w-.10*(u<0),-.02,.02),1.)
        C.put((base*.72+(base*.4+rgb('ivory')*.6)*.28).astype(np.float32),m*S01(-u-.62+.52*zig(3.2,.25)*(1-v)-.30*v,-.03,.03)*S01(.72-v,-.02,.02),1.); return
    k=k*(1-.45*S01(w,.58,.92))*(1-S01(v,.80,.98)*.7); skin=rgb(c)*(.80 if C.kind=='cat' else .58)*(.35+.65*min(1,lum*4)); C.put((skin+base*(.22 if C.kind=='cat' else .42)).astype(np.float32),m,1.); C.put(base.astype(np.float32),m,1-k); deep=S01(.62-v,0,.60)*S01(.95-w,0,.7); C.col*=(1-.62*m*deep)[:,None]
    st=S01(C.noise(46,2,41)+.8*C.noise(13,2,47),-.55,.75); hair=S01(-u+.30-.75*v,-.10,.75); C.put((base*.45+(base*.3+rgb('ivory')*.7)*.55).astype(np.float32),m*hair*st*S01(.96-v,0,.3),hairy); C.put(base.astype(np.float32),m*S01(u,.55,.95)*st,.7*hairy)
def wrinkles(C,k=.5,body=0.,style='face'):
    """folds of loose skin drawn as soft shade with a light crest beside it (they are finer than the mesh)"""
    H=np.flatnonzero(C.head>.5); q=np.stack([np.abs(C.x),C.a,C.h],1)[H]; wob=C.noise(5,2,51)[H]*.010; f=np.ones(C.N,np.float32); cat=C.kind=='cat'; e=C.d.eyep
    def line(pts,w,s,shift=(0,0,.030)):
        d=on_skin(q,pts)+wob; d2=on_skin(q,(np.array(pts)+shift).tolist())+wob; f[H]*=1-.62*s*k*np.exp(-(d/w)**2); f[H]*=1+.22*s*k*np.exp(-(d2/w)**2)
    if cat:
        for i,(x0,s) in enumerate(((.035,1.),(.095,.8),(.155,.6))): line([(x0,1.0-.05*i,.22),(x0*1.1,.86,.35-.01*i),(x0*1.5,.68,.42-.02*i)],.013,s,(.022,0,0))
        line([(.30,.70,-.10),(.36,.50,-.16),(.36,.30,-.18)],.014,.8); line([(.27,.74,-.17),(.33,.52,-.24),(.33,.30,-.27)],.014,.6)
    else:
        for a,h,s in ((.95,.27,1.),(.86,.335,.9),(.75,.385,.7)): line([(0,a,h),(.09,a+.02,h+.012),(.20,a-.03,h-.035),(.27,a-.10,h-.09)],.026,s)
        line([(.040,1.02,.17),(.050,.97,.26),(.035,.90,.32)],.022,1.,(.04,0,0)); line([(.05,1.04,.10),(.15,1.02,.06),(.22,.98,-.06),(.24,.94,-.20)],.028,1.,(.0,-.05,.0)); line([(.30,.86,-.02),(.33,.74,-.14),(.30,.60,-.28)],.028,.8)
        if k>.7: line([(0,.64,.42),(.10,.65,.42),(.22,.60,.36),(.28,.54,.26)],.026,.8); line([(.115,1.0,.20),(.125,.93,.29),(.10,.86,.35)],.022,.8,(.03,0,0)); line([(.34,.72,.06),(.37,.60,-.08),(.34,.50,-.24)],.028,.8); line([(0,1.13,.12),(.09,1.12,.10),(.17,1.10,.0),(.20,1.06,-.12)],.024,.8,(.0,-.04,.0))
    if body:
        z=C.p[:,2]; y=C.p[:,1]; where=(.30+.70*np.maximum(S01(C.nk,-.55,.20),C.leg*S01(z,.22,.40)*.9))*np.clip(1-C.head*.75-C.ear-C.tail*.7,0,1)*S01(z,.10,.22) if not cat else (.18+.82*np.maximum(S01(C.nk,-.2,.35),C.leg*S01(z,.34,.50)))*np.clip(1-C.head*.8-C.ear-C.tail*.8,0,1)
        ph=np.sin((58. if cat else 46.)*(y*.80+z*.50+np.abs(C.p[:,0])*.35)+C.noise(3.0,3,52)*3.6+C.noise(9,2,53)*.8); amp=S01(C.noise(4.5,2,54),-1.1,.5)*where*body*k; f*=1-np.minimum(.44*amp,.40 if not C.toon else .16)*np.clip(-ph,0,1)**3+.10*amp*np.clip(ph,0,1)
    C.col*=f[:,None]
LAYERS={k:v for k,v in globals().items() if callable(v) and k in('solid','pale','dark','saddle','tan','mask','ears','eartips','headcol','blaze','muzzle','chest','belly','collar','socks','tailtip','patches','spots','tick','merle','brindle','sable','spectacles','urajiro','husky','grizzle','irish','points','tabby','catpale','ticking','tortie','van','lykoi','innerear','wrinkles','ridge','crest')}
def face(C):
    """drawn accents of the cartoons: brows that make the look friendly, and the dots of the whiskers"""
    x,a,h=np.abs(C.x),C.a,C.h; e=C.d.eyep; H=np.flatnonzero(C.head>.5); q=np.stack([x,a,h],1)[H]; cat=C.kind=='cat'; m=np.zeros(C.N,np.float32)
    if not cat:
        d=on_skin(q,[(e[0]*.62,e[1]+.03,e[2]+.292),(e[0]*.95,e[1]-.01,e[2]+.272),(e[0]*1.24,e[1]-.08,e[2]+.205)]); m[H]=S01(.0165-d,-.005,.005); L=(C.col@np.float32([.2126,.7152,.0722]))[:,None]; C.col=np.where((m>.5)[:,None],np.where(L>.045,C.col*np.float32([.60,.50,.46]),C.col*2.2+.02),C.col).astype(np.float32)
    else:
        z=C.d.m
        for r in range(3):
            for c in range(3): p=(.095+.030*c+.012*r,1+z*(.66-.20*c),-.040-.045*r); d=np.sqrt(((q-np.array(p))**2).sum(1)); m[H]=np.maximum(m[H],S01(.0125-d,-.004,.004))
        C.col=(C.col*(1-.55*m)[:,None]).astype(np.float32)
def lids(C):
    """the lids of the cartoons have the colour of the fur above the eye, so that a closed eye is a drawn line and not a pale patch"""
    x,a,h=np.abs(C.x),C.a,C.h; e=C.d.eyep; r=C.d.p['ER']; d=np.sqrt((x-e[0])**2+(a-e[1])**2+(h-e[2])**2); lid=C.part==F.PARTS.index('lid'); near=C.kind!='cat' or getattr(C,'pointed',False)
    for sg in (1,-1):
        me=C.x*sg>0; ring=(C.part==F.PARTS.index('head'))&me&(d>(1.10 if near else 1.9)*r)&(d<(1.50 if near else 2.7)*r)&((x>e[0]*1.05) if near else True)&(h>e[2]+(.2 if near else .6)*r); l=lid&me
        if ring.sum()<20 or not l.any(): continue
        c=np.median(C.col[ring],0); C.col[l]=c
def grade(C):
    """colour script of the cartoons: cleaner, richer colours, and blacks as a blue-black that still shows light, shadow and drawn lines"""
    L=(C.col@np.float32([.2126,.7152,.0722]))[:,None]; k=1+.15*S01(L[:,0],.02,.12)[:,None]; c=np.maximum(L+(C.col-L)*k,0); C.col=np.clip(c*1.05+np.float32([.056,.049,.078])*np.exp(-L/.020),0,1).astype(np.float32)
def curls(C,size=.085,k=1.):
    """little drawn curls for the woolly coats"""
    f=1/size; w=K.worley(C.p,f,seed=C.seed+61,jitter=.72); up=K.worley(C.p+np.float32([0,0,-.004]),f,seed=C.seed+61,jitter=.72); L=(C.col@np.float32([.2126,.7152,.0722]))[:,None]; m=S01(.075-np.abs(w[:,0]-.30),0,.035)*S01(up[:,0]-w[:,0],.004,.020)*(w[:,2]>.30)*(1-C.head*C.e(C.a,.80,.06))*(1-C.leg*C.e(-C.p[:,2],-.07,.02)); m=(m*k)[:,None]; C.col=(C.col*(1-m)+np.where(L<.09,C.col*2.1+.012,C.col*.60)*m).astype(np.float32)
def coat(kind,layers,seed=1,toon=False,size=1024,inner='skin',hairy=.6,hang=False):
    C=Canvas(kind,size,seed,toon)
    for l in layers: l=(l,) if isinstance(l,str) else l; kw=l[-1] if isinstance(l[-1],dict) else {}; C.even=EVEN.get(l[0],0); LAYERS[l[0]](C,*[a for a in l[1:] if not isinstance(a,dict)],**kw)
    C.even=0; C.lock=C.col.copy()      # colour of the locks: also inside the ear they have the colour of the coat
    if inner: innerear(C,inner,.76 if not toon else .9,hairy,hang)
    if toon: lids(C); face(C); grade(C)
    return C
# ---------------------------------------------------------------- the parts without fur
EYES=dict(paleblue=((64,108,156),(158,196,224)),sapphire=((36,72,144),(104,158,222)),brown=((40,22,12),(98,58,30)),dark=((26,14,10),(58,33,20)),amber=((120,70,22),(206,142,58)),hazel=((92,66,30),(168,128,64)),blue=((52,92,142),(150,196,226)),ice=((96,140,172),(204,226,238)),green=((62,98,44),(166,186,92)),gold=((150,92,20),(238,186,64)),copper=((128,58,18),(222,124,44)),yellow=((160,124,28),(240,214,96)),aqua=((40,112,112),(140,206,190)),odd=None)
def details(kind,m,eye='brown',nose='black',lips=None,pads=None,claws=None,sclera=.5,inner='pink',toon=False):
    """colours at full size for nose, lips, lids, eyes, claws, pads, mouth. Returns (texels, colours, coverage)"""
    part=np.array(m['m'])>>1; d=tpl(kind); g=regions(kind,m)
    if toon:      # drawn edges, not soft ones; the upper lid is one bold line, the lower one a thin line
        l=np.array(m['g'])[:,3]; xx,_,hh=headxyz(d,np.array(m['p'])); hh=hh-d.eyep[2]; up=S01(hh,-.02,.05); inner_=.26*S01((d.eyep[0]-np.abs(xx))/d.p['ER'],.35,.85)*(1-up); g=dict(g,nose=S01(g['nose'],.40,.60),lip=S01(g['lip'],.40,.75),rim=S01(l-((.66-.16*up) if kind=='dog' else (.56-.24*up+inner_)),-.05,.05)*(part==F.PARTS.index('lid')))
    cov=np.maximum(np.maximum(g['nose'],g['lip']*(.92 if kind=='dog' else (1. if toon else .80))),g['rim']); bare=np.isin(part,[F.PARTS.index(k) for k in('eye','claw','teeth','tongue','mouth','soleF','soleH')]); cov=np.where(bare,1,cov); i=np.flatnonzero(cov>.004); p=np.array(m['p'])[i]; pt=part[i]; o=np.zeros((len(i),3),np.float32); is_=lambda *k: np.isin(pt,[F.PARTS.index(j) for j in k])
    nc=rgb(nose); lc=rgb(lips) if lips else nc*(.9 if kind=='dog' else .7); w=K.worley(p,150 if kind=='dog' else 240,seed=4); o[:]=nc; bump=S01(w[:,1]-w[:,0],.02,.30)[:,None]; o=o*(1. if toon else (.55+.55*bump) if kind=='dog' else (.88+.14*bump)); l=(g['lip'][i]>g['nose'][i]); o[l]=lc*.95; r=g['rim'][i]>.02; o[r]=(rgb('jet') if nose!='pink' else lin((104,78,70))) if kind=='cat' else lc*.8; hid=g['hid'][i]; o[hid]=nc*.18
    pc=rgb(pads) if pads else nc*.9+.004; s=is_('soleF','soleH'); o[s]=pc*(.6+.5*S01(K.worley(p[s],110,seed=6)[:,0],.1,.6)[:,None]); k=is_('claw'); cc=rgb(claws) if claws else np.maximum(nc*1.3,.02); o[k]=cc; k=is_('teeth'); o[k]=lin((236,224,198)); k=is_('tongue'); o[k]=lin((204,104,106)); k=np.flatnonzero(is_('mouth')); y=S01(np.array(m['g'])[i[k],7],.10,.75)[:,None]; o[k]=lin((128,56,58))*y+lin((26,14,15))*(1-y)
    if toon and kind=='dog': x_,a_,h_=headxyz(d,p); z_=d.nz; s_=S01(1-np.hypot((x_-.035)/.050,(h_-z_[2]-.040)/.024),0,.25)*(g['nose'][i]>.5)*(a_>z_[1]-.05); o=o*(1-.75*s_[:,None])+lin((206,200,214))*.75*s_[:,None]
    e=np.flatnonzero(is_('eye'))
    if len(e):
        E=d.eye; q=p[e].copy(); sx=np.sign(q[:,0]); q[:,0]=np.abs(q[:,0]); q=(q-E['C'])/E['R']; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9); L=E['look']; sd=np.cross([0,0,1.],L); sd/=np.linalg.norm(sd); up=np.cross(L,sd); c_=np.clip(q@L,-1,1); t=np.degrees(np.arccos(c_)); a=q@sd; b=q@up; l=np.maximum(np.hypot(a,b),1e-6); A,B=a/l*t,b/l*t; cat=kind=='cat'; R0=58. if cat else 47.
        cols=[EYES[x] for x in (eye if isinstance(eye,(tuple,list)) else (eye,eye))]; th=np.arctan2(b,a); fib=(.5+.5*np.sin(th*46+3*np.sin(th*7)))*.5+.5*(.5+.5*np.sin(th*83+1.3)); out=np.empty((len(e),3),np.float32)
        for sg,(c0,c1) in zip((1,-1),cols):
            k=sx==sg if sg==1 else sx<=0; r=t[k]/R0; mix=np.clip(1.12-r*.75+.28*(fib[k]-.5)-.10*(B[k]/R0),0,1)[:,None]; out[k]=lin(c0)*(1-mix)+lin(c1)*mix
        r=t/R0; out*=(1-.80*S01(r,.80,1.0))[:,None]; pu=np.sqrt((A/(9. if cat else 19.))**2+(B/(38. if cat else 19.))**2) if not cat else np.abs(A)/(9.5*np.sqrt(np.clip(1-(B/40.)**2,1e-4,1)))+(np.abs(B)>40)*9; out=out*S01(pu,.92,1.10)[:,None]+lin((6,5,6))*(1-S01(pu,.92,1.10))[:,None]; sc=lin((190,176,164))*sclera*(1-.6*S01(t,64,92))[:,None]; w=S01(r,.98,1.06)[:,None]; out=out*(1-w)+sc*w; o[e]=out
    return i,o,cov[i]

def eye_image(kind,eye='brown',size=256,toon=False,sclera=.5):
    """both eyes seen along the gaze, left eye in the left half (the edge of the picture is 92 degrees away from the gaze)"""
    from .imgs import srgb8
    cat=kind=='cat'; N=size*2 if toon else size; y,x=np.mgrid[0:N,0:N]; a=((x+.5)/N-.5)/.49; b=-((y+.5)/N-.5)/.49; r=np.hypot(a,b); t=np.minimum(r,1.02)*92; A=a/np.maximum(r,1e-6)*t; B=b/np.maximum(r,1e-6)*t; th=np.arctan2(b,a); out=[]; cols=[EYES['sapphire' if cat and k=='blue' else k] for k in (eye if isinstance(eye,(tuple,list)) else (eye,eye))]
    A0=A.copy(); TURN=(13. if not cat else 5.) if not toon else (13. if not cat else 9.)
    for side,(c0,c1) in enumerate(cols):
        A=A0-TURN; t=np.hypot(A,B); th=np.arctan2(B,A)
        c0,c1=lin(c0),lin(c1)
        if not cat and not toon and c0[0]>c0[2]*1.5: c0,c1=c0*.80,c1*.74      # brown to amber dog eyes are deeper than those of a cat
        if toon:
            c1=c1 if cat else c1*1.35+.012      # the colour of a dog's eye still shows in a drawing
            R0=68. if cat else 63.; k=t/R0; c=np.where((B+.004*A*A>6)[...,None],c0*.80+c1*.20,c1); g=S01(np.hypot(A/1.25,B+R0*.62)/(R0*.44),1.04,.96)[...,None]; c=c*(1-.30*g)+.30*g*np.minimum(1,c1*1.5+.10); c=c*(1-S01(k,.86,.90))[...,None]+c0*.35*S01(k,.86,.90)[...,None]; pu=np.hypot(A/25.,B/42.) if cat else t/33.; m=S01(pu,.97,1.03)[...,None]; c=lin((18,14,22))*(1-m)+c*m
            for hx,hy,hr in ((-17,23,15.5),(17,-20,7.5)): m=S01(np.hypot(A-hx*(1-2*side),B-hy),hr-1,hr+1)[...,None]; c=1.*(1-m)+c*m
            w=S01(k,1.,1.03)[...,None]; c=c*(1-w)+lin((246,242,236))*w
        else:
            pale=not cat and c0[2]>c0[0]; R0=74. if cat else 68. if pale else 61.; k=t/R0; rng=np.random.default_rng(3); fib=np.zeros_like(t)
            for f,p,am in ((23,.3,.5),(47,1.1,.6),(83,2.2,.6),(131,.7,.5)): fib+=am*np.sin(th*f+p+1.6*np.sin(th*(f//6)+p*3)+k*1.5)
            pr=(20. if cat else 23.); v=np.clip((k-pr/R0)/(1-pr/R0),0,1); m=np.clip(1.05-v*.80+.16*fib*(.4+.6*v)-.18*np.clip(B/R0,0,1),0,1)[...,None]; c=c0*(1-m)+c1*m; c=c*(1+.35*np.exp(-((v-.22)/.10)**2))[...,None]; c=c*(1-(.62 if cat else .86)*S01(k,.80,1.02))[...,None]; pu=np.hypot(A/35.,B/43.) if cat else t/(31. if pale else 25.); m=S01(pu,.90,1.12)[...,None]; c=c*(.80 if pale else 1.); c=lin((5,4,5))*(1-m)+c*m      # a blue dog eye with a small pupil stares
            sc=lin((196,180,166) if cat else (120,98,84))*sclera*(.20 if cat else 1.)*(1-.65*S01(t,62,90))[...,None]*np.array([1.,.92,.88]); w=S01(k,.98,1.07)[...,None]; c=c*(1-w)+sc*w; c=c*(1-.50*S01(B,10,42))[...,None]      # shade of the upper lid
            for hx,hy,hr,ha in ((-11,17,7.5,.85),(12,-15,9.,.10)): m=ha*(1-S01(np.hypot(A0-hx*(1-2*side),(B-hy)*1.1),hr*.55,hr))[...,None]; c=c*(1-m)+np.float32([.92,.95,1.])*m      # the sky in the eye: without it an eye in the shade looks dead
        if toon: c=c.reshape(size,2,size,2,3).mean((1,3))
        out.append(c)
    return srgb8(np.concatenate(out,1).astype(np.float32))
