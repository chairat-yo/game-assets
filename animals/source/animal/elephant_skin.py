"""Skin of the elephant: relief on the dense mesh, then colours on the sheets."""
import numpy as np
from . import kern as K
from .sculpt import S01,crease
G=lambda x,c,w: np.exp(-((x-c)/w)**2).astype(np.float32)
def sure(t,N):
    """1 where the skin has one clear direction, 0 where directions meet; cells there become round instead of swirling"""
    d=K.tdir(t,N,0.); q=lambda v: t[:,0]*v[:,0]**2+t[:,1]*v[:,1]**2+t[:,2]*v[:,2]**2+2*(t[:,3]*v[:,0]*v[:,1]+t[:,4]*v[:,0]*v[:,2]+t[:,5]*v[:,1]*v[:,2]); a=q(d); b=t[:,0]+t[:,1]+t[:,2]-q(N)-a; return S01((a-b)/np.maximum(a+b,1e-6),.10,.75)
def folds(p,N,t,tr):
    """the two coarse crease networks, the same for the relief and for the painter: tr = 1 on the trunk"""
    w=(p+.030*np.stack([K.fbm(p,3.5,3,.5,k) for k in (131,132,133)],1)+.0060*np.stack([K.fbm(p,17.,2,.5,k) for k in (134,135,136)],1)).astype(np.float32); a=.30*K.fbm(p,2.1,2,.5,137)
    c=sure(t,N); return K.cracks(w,K.tdir(t,N,a),N,.105,1+(3.6+2.*tr)*c,21),K.cracks(w,K.tdir(t,N,.8*a+.12),N,.050,1+(3.6+4.*tr)*c,22)
def trunk_rings(p,mod):
    """creases that run round the trunk like rings on a worm: distance to the nearest one in metres, its strength, the spacing there, and the strength of the trunk area"""
    from .shape import spline
    c=spline(np.array(mod.TRUNK)[:,:3],400); T=np.gradient(c,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; o=np.argsort(c[:,2]); sg=np.sign(p[:,0]); x,f,z=np.abs(p[:,0]),-p[:,1],p[:,2]
    fc=np.interp(z,c[o,2],c[o,1]); s=np.interp(z,c[o,2],L[o])+(f-fc)*np.interp(z,c[o,2],T[o,1]); an=np.arctan2(x,f-fc) # 0 in front, pi behind
    lam=np.interp(L,[0,.45,1.1,L[-1]],[.050,.043,.028,.017]); ph0=np.r_[0,np.cumsum(np.diff(L)/(.5*(lam[1:]+lam[:-1])))]; ph=np.interp(s,L,ph0); lm=np.interp(s,L,lam).astype(np.float32)
    ph=ph+.62*K.fbm(p,4.5,3,.5,141)+.30*K.fbm(p,15.,2,.5,142)-.55*np.clip(an-.9,0,2.2)**1.3*.45; i=np.floor(ph); q=np.c_[i*1.37,an*1.1+sg*(an>.25)*7,0*i].astype(np.float32); w=S01(K.fbm(q,1.,2,.5,143),-.75,.35); d=np.abs(ph-i-.5)*lm
    d2=np.abs(ph*2-np.floor(ph*2)-.5)*lm*.5; w2=.45*S01(K.fbm(q*1.9+5,1.,2,.5,144),.0,.8)*(d2<d); d=np.where(w2>0,np.minimum(d,d2),d); w=np.where((w2>0)&(d2<=d),np.maximum(w2,0),w); return d.astype(np.float32),w.astype(np.float32),lm,(1-.55*S01(an,1.9,2.5)).astype(np.float32)
def fan(p,mod):
    """loose folds that spread from the corner of the mouth over the cheek to the root of the ear and the throat: distance, strength, area"""
    m=np.array(mod.MOUTH['path'][-1]); x,f,z=np.abs(p[:,0]),-p[:,1],p[:,2]; u,v=m[1]+.035-f,z-m[2]+.01; rho=np.sqrt(u*u+v*v+.35*np.maximum(m[0]-x,0)**2)+1e-6; th=np.arctan2(v,u); st=np.radians(13.5); w=th/st+.50*K.fbm(p,5.,3,.5,151)+.18*K.fbm(p,19.,2,.5,152); i=np.floor(w); d=np.abs(w-i-.5)*st*np.maximum(rho,.02)
    k=S01(K.fbm(np.c_[i*1.7,rho*4.,np.sign(p[:,0])*3].astype(np.float32),1.,2,.5,153),-.8,.25); a=S01(rho,.02,.07)*S01(-rho,-.44,-.24)*S01(-th,-1.75,-1.15)*S01(th,-2.2,-1.7)*S01(u,-.03,.05); return d.astype(np.float32),k.astype(np.float32),a.astype(np.float32)
def relief(D):
    r=D.rest; x=np.abs(r[:,0]); f=-r[:,1]; z=r[:,2]; C={}
    pm={k:D.pmask(k) for k in ('torso','head','trunk','legF','legH','ear','tail','lid','mouth','tusk','nail','eye')}
    nos=D.mask(lambda k,p,c:k[0] in('nostril','nosein')); skin=1-np.clip(pm['tusk']+pm['nail']+pm['eye']+pm['mouth']+nos,0,1); trunk=pm['trunk']; legs=pm['legF']+pm['legH']; ear=pm['ear']; ev=D.grid('ear',0); eu=D.grid('ear',1)
    # torn, wavy rim of the ear
    tip=(np.array(D.mod.EAR['rim'])[4]-np.array(D.mod.EAR['root'])[2]); side=np.sign(r[:,0]); rim=S01(ev,.55,1.)*ear*(f>-9); n=K.fbm(np.c_[x*0+side*7,f,z],9.,3,.55,61); nk=np.clip(K.fbm(np.c_[x*0+side*3,f,z],21.,2,.5,62)-.75,0,1)
    d=np.c_[side*(x-.40),-(f-1.33),(z-2.05)]; d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6); D.shift(-d*(rim*(.014*n+.055*nk))[:,None]); r=D.rest
    D.flowfield(lambda k: 'r' if k[0] in ('ear',) else 'j',7)
    cg=D.cage; isT,isL,isE,isH=cg(lambda k,p,c:p=='trunk',1),cg(lambda k,p,c:p[:3]=='leg',1),cg(lambda k,p,c:p=='ear',1),cg(lambda k,p,c:p in('head','lid'),1); isB=np.clip(1-isT-isL-isE-isH,0,1)
    n1=K.fbm(r,1.7,4,.5,3); n2=K.fbm(r,7.,4,.55,5); n3=K.fbm(r,30.,3,.5,7); E=np.array(D.mod.EYE['C']); de=np.sqrt((x-E[0])**2+((f-E[1])*.95)**2+((z-E[2])*1.1)**2)
    # ribs, just readable under the hide
    D.h+=pm['torso']*.0032*(1+.8*n1)*np.cos((f+.16*(z-1.9)-.05+.02*n1)/.150*2*np.pi)*S01(f,-.45,-.15)*S01(-f,-.50,-.25)*S01(z,1.45,1.8)*S01(-z,-2.55,-2.2)
    # big soft folds where the skin hangs loose: neck, armpit, flank, knees, cheek
    fo,fw=folds(r,D.n,D.X.up(D.tensor),trunk); puff=lambda o,w,lo: np.sqrt(np.clip(o[:,0]/w,0,1))*(lo+(1-lo)*o[:,1])+(1-lo)*(1-o[:,1])
    loose=np.clip(.10+1.0*G(f,1.03,.22)*S01(z,2.55,1.7)*S01(1.1-x,0,.8)+.30*G(f,.42,.20)*S01(z,2.0,1.2)+.45*G(f,-.36,.24)*S01(z,2.1,1.35)+.7*G(z,1.02,.18)*legs+.65*G(z,.34,.11)*legs+.25*n1,0,1.4)*(1-.92*np.clip(pm['head'],0,1))*(1-trunk)*(1-ear)*(1-.8*pm['lid'])
    big=puff(fo,.022,.25); D.h+=skin*loose*.0085*(D.A.smooth(big,.6,1)-.75)
    # main wrinkles: long lines around neck, trunk and legs. The painter cuts them where the field changes sign; here only the soft pillows between them
    ca=puff(fw,.0105,.30)
    joint=np.clip(G(z,.38,.14)+G(z,1.06,.18),0,1); amp=np.clip(.0030*(1+.6*n1+.4*n2),.0008,.0055)*(1-np.clip(legs,0,1)*(.62-.42*joint)); tz=S01(f,1.56,1.80); amp=amp*(1-trunk)+trunk*.0010
    td,tw,tl,ta=trunk_rings(r,D.mod); tu=S01(2.06-z,0,.40)*trunk; tp=np.sqrt(np.clip(td/(.42*tl),0,1)); D.h+=skin*tu*ta*(tl/.040)*.0062*tw*(tp-.70); fd,fw_,fa=fan(r,D.mod); fa=fa*pm['head']; D.h+=skin*fa*(.35+.65*fw_)*.0060*(np.sqrt(np.clip(fd/.016,0,1))-.70); amp=amp*(1-.72*ear); amp=amp*(1-.70*np.clip(pm['head'],0,1)*(1-.5*S01(1.75-z,0,.2))); D.h+=skin*amp*(ca-.65)
    # how deep each set of lines is cut, by region: deepest on neck, cheek, trunk and joints, faint on the crown and the back
    hd=pm['head']; za=.30*pm['torso']+legs*(.22+.40*joint)+.10*trunk+.22*hd+.12*ear+.8*pm['tail']+pm['torso']*(.75*G(f,1.08,.30)*S01(z,2.62,2.2)+.35*G(f,.45,.25)*S01(z,2.2,1.6)+.40*G(f,-.42,.28)*S01(z,2.1,1.5))+hd*.12*S01(1.92-z,0,.25)+.20*legs*joint; smooth=1-np.clip(hd+trunk,0,1)*np.clip(.82*S01(z,1.40,1.85)*S01(f,1.42,1.68)+.25*S01(K.fbm(r,5.,3,.5,95),-.1,.9),0,.88); za*=(1-.55*S01(z,2.25,2.6)*hd)*smooth*np.clip(.80+.55*K.fbm(r,3.1,3,.5,91),.25,1.4)
    zb=(.42*pm['torso']+legs*(.30+.30*joint)+.16*trunk+.30*hd+.14*ear)*np.clip(.85+.8*K.fbm(r,4.3,3,.5,92),0,1.6)*(1-.5*S01(z,2.3,2.7)); zc=(.16*pm['torso']+legs*(.20+.20*joint)+.08*trunk+.14*hd+.14*ear)*np.clip(.8+.9*K.fbm(r,4.9,3,.5,93),0,1.6)*(1-.5*S01(z,2.3,2.7)); zb*=smooth; zc*=smooth; eyeside=1-np.exp(-(de/.085)**4)
    # rings of folds around the eye, bags below it
    ez=(z-E[2])+.18*(f-E[1]); el=np.sqrt((f-E[1]+.012)**2*.42+np.where(ez>0,1.25,.80)*ez**2+(x-E[0])**2*.3); an=np.arctan2(ez,f-E[1]); er=skin*np.exp(-((el-.055)/.030)**2)*(1-trunk)*(.45+.55*np.clip(np.sin(an*1.5+2.2)+.6*n2,0,1)); D.h+=er*.0042*(crease(np.cos(2*np.pi*(el+.010*n1+.004*n2)/.0165))-.65)
    D.h+=skin*(1-trunk)*(.0034*np.exp(-((el-.0305)/.006)**2)-.0034*np.exp(-((el-.0445)/.0062)**2)*np.clip(.25+np.sin(an)*1.1,0,1)-.004*np.exp(-((el-.050)/.005)**2)*np.clip(-np.sin(an)-.1,0,1))
    # veins on the ear
    vh=D.stripes(2,np.float32(.105*isE+.2*(1-isE)),wob=.9,wf=5.,seed=51,ani=.8,it=140); vh2=D.stripes(3,np.float32(.045*isE+.2*(1-isE)),ang=.5,wob=1.2,wf=9.,seed=52,ani=.3,it=140); vm=ear*S01(ev,.02,.25)*S01(1-ev,.03,.45); vein=vm*np.maximum(np.exp(-(vh/.13)**2),.45*np.exp(-(vh2/.16)**2)); D.h+=.0026*vein
    # skin fold over the top of each toenail, and the rolled lip round the root of the tusk
    from mathutils.kdtree import KDTree
    def reach(sel,zone,lim):
        ix=np.flatnonzero(sel); ix=ix[::max(1,len(ix)//60000)]; k=KDTree(len(ix)); [k.insert(q,j) for j,q in enumerate(r[ix].tolist())]; k.balance(); jx=np.flatnonzero(zone); o=np.full(len(r),9.,np.float32); o[jx]=[k.find(q)[2] for q in r[jx].tolist()]; return np.minimum(o,lim)
    dn=reach(pm['nail']>.5,(z<.15)&(pm['nail']<.5),.05); D.h+=skin*(.0050*np.exp(-((dn-.011)/.0075)**2)-.0030*np.exp(-(dn/.0045)**2))*S01(z,.0,.03); dt=reach((pm['tusk']>.5)&(z<1.56),(pm['tusk']<.5)&(z<1.62)&(z>1.20)&(f>1.6),.08); D.h+=skin*(.0075*np.exp(-((dt-.017)/.011)**2)-.0055*np.exp(-(dt/.0055)**2))
    # gland behind the eye: a small wet slit
    gl=np.exp(-(((f-E[1]+.175)/.0035)**2+((z-E[2]-.045)/.020)**2))*hd; D.h-=.0060*gl
    # cracked plates, 5 to 9 mm
    w=K.worley(r+.0016*np.c_[n3,n2,n1],1/.0085,5); e1=np.clip((w[:,1]-w[:,0])/.32,0,1); D.h+=skin*.0008*(e1-1)*(1-.5*ear)
    cav=np.clip(1-ca,0,1)*.45*np.clip(amp/.0034,.4,1.4)+(1-e1)*.3; D.h+=skin*.0006*n2
    C.update(**{'t%d'%k: t for k,t in enumerate(D.X.up(D.tensor).T)},zg=(np.clip(loose*.75+.04*pm['torso'],0,1.1)*eyeside*skin).astype(np.float32),za=(za*eyeside*skin).astype(np.float32),zb=(zb*eyeside*skin).astype(np.float32),zc=(zc*eyeside*skin).astype(np.float32),nos=nos,mdeep=np.clip(-D.away(lambda k,p,c:p=='mouth',.10),0,.10)/.10,ear_v=ev,dn=dn,dt=dt,gland=gl.astype(np.float32),fanz=(fa*skin).astype(np.float32),trz=(tu*ta*skin).astype(np.float32),cav=cav.astype(np.float32),skin=skin,n1=n1,n2=n2,cell=w[:,2],vein=vein,**{'m_'+k:q for k,q in pm.items()}); D.finish(); return C
POINTS=True
def paint(S,D):
    from .paint import lin,mix
    c=S.c; p=S.p; x=np.abs(p[:,0]); f=-p[:,1]; z=p[:,2]; N=S.N; up=np.clip(N[:,2],-1,1); one=np.ones(len(p),np.float32); m=lambda k: np.clip(c['m_'+k],0,1)
    a1=K.fbm(p,2.3,5,.55,41); a2=K.fbm(p,9.,4,.55,42); a3=K.fbm(p,38.,4,.6,43); a4=K.fbm(p,190.,3,.6,44); cav=np.clip(c['cav'],0,1)*.35; sk=np.clip(c['skin'],0,1)
    # the lines themselves, a couple of millimetres wide
    w1=K.fbm(p,24.,3,.55,101); w2=K.fbm(p,62.,3,.55,102); w3=K.fbm(p,130.,2,.5,103); fade=lambda fr,sd,lo,hi: S01(K.fbm(p,fr,3,.55,sd),lo,hi)
    # creases are borders of long narrow cells that lie along the skin: they join at sharp angles, keep uneven distances and differ in depth
    from .paint import chunks
    tn=np.stack([c['t%d'%k] for k in range(6)],1); wp=p+(.0065*np.stack([K.fbm(p,9.,3,.5,k) for k in (121,122,123)],1)+.0016*np.stack([K.fbm(p,48.,2,.5,k) for k in (124,125,126)],1)).astype(np.float32)
    sr=chunks(lambda i: sure(tn[i],N[i]),len(p))
    def net(gap,asp,ang,sd,turn=.30): return chunks(lambda i: K.cracks(wp[i],K.tdir(tn[i],N[i],np.float32(ang if np.isscalar(ang) else ang[i])+np.float32(turn)*K.fbm(p[i],3.2,3,.5,sd+200)),N[i],gap,1+((asp if np.isscalar(asp) else asp[i])-1)*sr[i],sd),len(p))
    ln=lambda o,w,lo=.25: np.exp(-(o[:,0]/w)**1.4)*(lo+(1-lo)*o[:,1]); puff=lambda o,w: np.sqrt(np.clip(o[:,0]/w,0,1)); tr=m('trunk')
    n1_=net(.0300,5.+3.*tr,0.,11); n2_=net(.0185,3.2+2.*tr,.12,12); n3_=net(.0260,3.4,.85-.25*tr,13); both=chunks(lambda i: np.concatenate(folds(p[i],N[i],tn[i],tr[i]),1),len(p)); fo,fw=both[:,:4],both[:,4:]
    ga=ln(n1_,.0020)*c['za']*(.30+.85*fade(6.,111,-.6,.6)); gb=ln(n2_,.0012)*(.55*c['za']+.5*c['zb'])*(.10+.95*fade(9.,112,-.35,.6)); gc=ln(n3_,.0013,.1)*c['zc']*(.04+1.*fade(7.,113,-.25,.7)); gr=ln(fw,.0024,.2)*np.clip(c['za']*(.95+.2*tr),0,1.2)*(.35+.75*fade(5.,115,-.6,.6)); gg=ln(fo,.0034,.1)*np.clip(c['zg'],0,1.2)*(.15+.95*fade(4.,114,-.4,.6))
    td,tw,tl,_=trunk_rings(p,D.mod); gt=np.exp(-(td/(.0011+.018*tl))**1.4)*(.12+.88*tw)*c['trz']; fd,fk,_=fan(p,D.mod); gf=np.exp(-(fd/.0030)**1.4)*(.15+.85*fk)*c['fanz']; ga=np.maximum(np.maximum(.75*ga,gr),np.maximum(gt,gf)); wide=np.exp(-fw[:,0]/.0060)*(.25+.75*fw[:,1])*c['za']; wg=np.exp(-fo[:,0]/.011)*(.1+.9*fo[:,1])*np.clip(c['zg'],0,1.2); pf=puff(n1_,.009)*(.35+.65*n1_[:,1]); cut=1-(1-.62*np.clip(ga,0,1))*(1-.42*np.clip(gb,0,1))*(1-.34*np.clip(gc,0,1))*(1-.75*np.clip(gg,0,1)); cav=np.clip(cav+cut+.12*wide+.12*wg,0,1)
    base=mix(lin([90,83,77])[None],lin([106,95,86])[None],S01(a1,-.9,.9)); base=mix(base,lin([75,70,67])[None],.55*S01(a2,.1,1.3))
    # dust and dried earth: on top surfaces, the crown, the back and on ridges
    dust=np.clip(.10+.62*S01(up,.05,.9)*S01(z,1.4,2.3)+.30*S01(-z,-.55,-.05)+.16*a1+.12*a2,0,1); dust=dust*(1-.65*cav); base=mix(base,lin([134,120,103])[None],.50*dust)
    red=np.clip(S01(a1+.5*a2,.35,1.5)*S01(z,1.7,2.4)*S01(up,.0,.7),0,1); base=mix(base,lin([122,98,78])[None],.26*red)
    # damp dark skin: under the eye, armpits, belly
    base=base*(1-.28*S01(-up,.2,.9)*S01(z,.7,1.2))[:,None]
    eye=D.mod.EYE; E=np.array(eye['C']); de=np.sqrt(((x-E[0])*.55)**2+(f-E[1]+.01)**2+(z-E[2])**2); base=base*(1-.42*np.exp(-(de/.085)**2))[:,None]
    streak=G(f,E[1]-.10+.25*(z-E[2]+.1),.022)*S01(E[2]-z,.02,.08)*S01(z,E[2]-.34,E[2]-.12)*S01(x,.18,.26); base=base*(1-.35*np.clip(streak,0,1)*(1+.5*a3))[:,None]
    # pale freckled skin: ear rims, front of the trunk, cheeks
    ev=c['ear_v']; pal=m('ear')*np.clip(S01(ev+.10*a1+.06*a2,.72,1.10)*1.1*(.45+.55*S01(2.30-z,0,.35))+.12*a2-.06,0,1)+m('trunk')*S01(f,1.80,1.93)*np.clip(.62-.30*S01(z,1.2,1.9)+.55*a2+.3*a1,0,1)+m('head')*S01(z,1.55,1.9)*S01(2.12-z,0,.35)*S01(f,1.62,1.80)*np.clip(.25+.6*a2,0,1)
    fr=K.worley(p+.004*np.c_[a3,a2,a1],1/.013,71); fr2=K.worley(p,1/.0062,72); spots=np.maximum(S01(.40-fr[:,0]+.12*a2,0,.12)*(fr[:,2]>.35),S01(.42-fr2[:,0],0,.14)*(fr2[:,2]>.6)); edge=S01(K.fbm(p,26.,4,.6,73)+1.5*(np.clip(pal,0,1)-.55),-.10,.22); pal=np.clip(pal,0,1)*(.25+.75*edge); base=mix(base,lin([168,136,120])[None],.52*pal*(1-.90*spots))
    # cracks keep the dirt
    base=base*(1-.60*cav**1.05*sk)[:,None]; base=base*(1+.10*(c['cell']-.5)+.07*a4+.06*a3)[:,None]; rough=np.clip(.80+.08*dust-.05*a3+.08*cav-.10*np.exp(-(de/.05)**2),.45,1); h=.00016*a4+.00030*w3+c['za']*.0012*pf-.0022*ga-.0011*gb-.0010*gc-.0040*gg-.0018*wg
    base=mix(base,base*.52,np.clip(1.1*np.exp(-(c['dt']/.0070)**2)*sk+.9*np.exp(-(c['dn']/.0050)**2)*sk,0,1)); gs=np.exp(-((f-E[1]+.178+.06*(E[2]-z))/.016)**2)*S01(z,E[2]-.16,E[2]-.02)*S01(E[2]+.06-z,0,.03)*m('head'); base=base*(1-.30*np.clip(gs*(1+.6*a3),0,1)-.4*c['gland'])[:,None]; rough=np.clip(rough-.22*gs,.35,1)
    # horn
    n=m('nail'); 
    if n.max()>0: s1=K.fbm(np.c_[p[:,0]*1.,p[:,1]*1.,p[:,2]*.12],240.,3,.6,81); nc=mix(lin([138,123,104])[None],lin([88,77,66])[None],np.clip(.35+.35*a2+.25*s1+.8*S01(.022-z,0,.03),0,1)); nc=nc*(1-.35*S01(K.fbm(np.c_[p[:,0]*140,p[:,1]*140,p[:,2]*9],1.,2,.5,84),.8,1.4))[:,None]; base=mix(base,nc,n); rough=rough*(1-n)+n*(.55+.08*s1); h=h+n*.00012*s1
    t=m('tusk')
    if t.max()>0: 
        tl=S01(f,1.78,2.5); s2=K.fbm(np.c_[p[:,0]*220,(p[:,1]*.55+p[:,2]*.75)*14,(p[:,2]*.6+p[:,1]*.6)*150],1.,3,.6,82); tc=mix(lin([178,150,108])[None],lin([214,200,170])[None],S01(tl+.18*a2,.08,.5)); hc=S01(K.fbm(np.c_[p[:,0]*300,(p[:,1]*.55+p[:,2]*.75)*3,(p[:,2]*.6+p[:,1]*.6)*210],1.,2,.5,83),.95,1.35); tc=mix(tc,lin([104,82,58])[None],.45*hc); tc=mix(tc,lin([120,88,56])[None],np.clip(.55*S01(s2,.7,1.7)*(1-.6*tl)+.5*(1-S01(tl,.0,.16)),0,1)); tc=mix(tc,lin([150,128,98])[None],.35*S01(tl+.15*a2,.80,1.)); tc=mix(tc,lin([92,72,52])[None],.62*np.clip(np.exp(-np.maximum(f-1.85,0)/.055)*(1+.7*s2+.4*a2),0,1)); base=mix(base,tc,t); rough=rough*(1-t)+t*np.clip(.36+.10*a2+.12*S01(s2,.6,1.6),.2,.7); h=h-t*.00025*S01(s2,.9,1.7)
    mo=m('mouth')
    if mo.max()>0: md=np.clip(c['mdeep']+.05*a3,0,1); base=mix(base,mix(lin([78,68,64])[None],mix(lin([124,86,80])[None],lin([84,56,54])[None],S01(1.60-f,0,.14)),S01(md,.30,.72))*(1+.12*a3)[:,None],mo); rough=rough*(1-mo)+mo*(.60-.22*S01(md,.2,.6))
    e=m('eye')
    if e.max()>0:
        L=np.array(eye['look'],float); L/=np.linalg.norm(L); q=np.c_[x,f,z]-E; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9); an=np.degrees(np.arccos(np.clip(q@L,-1,1))); th=np.arctan2(q@np.array([0,0,1.]),q@np.cross(L,[0,0,1.])); ir=K.fbm(np.c_[np.cos(th)*3,np.sin(th)*3,an*.03],2.2,3,.6,91); iris=mix(lin([46,31,20])[None],lin([98,69,43])[None],np.clip(.40+.6*ir,0,1)*S01(an,11,26)); ec=mix(lin([6,5,5])[None],iris,S01(an,10.5,12.5)); ec=mix(ec,lin([30,19,13])[None],S01(an,29,35)); ec=mix(ec,lin([84,62,52])[None],S01(an,37,44)); base=mix(base,ec,e); rough=rough*(1-e)+e*.07; h=h*(1-e)
    base=base*(1-.75*np.clip(c['nos'],0,1))[:,None]+np.clip(c['nos'],0,1)[:,None]*lin([70,40,36])[None]*.25; rough=rough*(1-.4*np.clip(c['nos'],0,1))
    lid=m('lid')*np.exp(-(np.abs(np.linalg.norm(np.c_[x,f,z]-E,axis=1)-eye['R']*1.03)/.006)**2); base=base*(1-.55*lid)[:,None]; rough=rough*(1-.45*lid)
    return np.clip(base,0,1),np.clip(rough,.04,1),0*one,h.astype(np.float32)
HAIR=[dict(n=30,root=(40,34,30),tip=(66,54,45),spread=.20,curl=.06,thick=7.5,short=.5,foot=.62),dict(solid=6,root=(62,51,43),tip=(104,88,73)),dict(n=9,root=(16,13,12),tip=(30,24,20),spread=.25,curl=.06,thick=6.5,short=.6,foot=1.),dict(n=12,root=(34,28,25),tip=(80,64,50),spread=.16,curl=.08,thick=6.5,short=.45,foot=.9)]
def hair(c,g):
    """g: v,q,n of the low mesh, w4 = (idx, w), skeleton s, mod. Adds the cards to c"""
    from .shape import P,nrm
    v,q,n=g['v'],g['q'],g['n']; ix,w=g['w4']; r=c.rng; x=np.abs(v[:,0]); f=-v[:,1]; z=v[:,2]; mod=g['mod']; m=g['mask']
    # tail: two rows of long bristles, front and back, and a tip tuft
    s=g['s']; tl=[s.i[f'Tail{i}'] for i in range(1,7)]; tail=np.flatnonzero(m('tail')&(z<.90))
    def put(zz,a,d,L,W,bend,turn): j=tail[np.argmin(np.linalg.norm(v[tail]-np.array([a[0]*.03,1.265+a[1]*.03,zz]),axis=1))]; c.add(v[j]-n[j]*.006,n[j],nrm(np.array(d)),L,W,0,ix[j],w[j],4,bend,turn=turn,key='tail')
    for i in range(132):  # two rows of stiff bristles along the front and back edge of the last part: short and standing off at the top, long and hanging at the end
        sg=1 if i%2 else -1; h=r.random()**1.5; L=(.215-.12*h)*r.uniform(.75,1.15); out=(.42+.30*h)*r.uniform(.6,1.25); put(.452+.36*h,nrm(np.array([r.normal(0,.35),sg*1.,0])),(r.normal(0,.09),sg*out,-1.),L,r.uniform(.030,.042),(0,-sg*out*L*.45,-.02*L),np.pi/2+r.normal(0,.5))
    for i in range(46):   # the end: a full brush all round
        t=r.uniform(0,2*np.pi); a=np.array([np.sin(t),np.cos(t),0]); L=r.uniform(.15,.30); o=r.uniform(.02,.20); put(r.uniform(.445,.475),a,(a[0]*o*.6,a[1]*o,-1.),L,r.uniform(.034,.046),(-a[0]*o*L*.3,-a[1]*o*L*.3,0),r.uniform(-1.4,1.4))
    # crown, brow and back: lone wiry bristles, in loose patches, swept back, no two alike; they catch the light on the outline
    from . import kern as K
    from .hair import scatter
    pt=np.c_[v[:,0],f,z]; patch=np.clip(.55+1.5*K.fbm(pt,7.,3,.5,41),.06,1.4); N=900
    pdf=(np.clip((z-2.22)/.42,0,1)**1.3*((f>1.15)&m('head')&(x>.03))+.13*((f<1.15)&(z>2.55)&m('torso')))*patch; ff,bw=scatter(r,v,q,pdf.astype(np.float32),N)
    sw=np.stack([K.fbm(pt,3.,2,.5,s_) for s_ in (51,52,53)],1)
    for k in range(N):
        ids=q[ff[k]]; p=(v[ids]*bw[k][:,None]).sum(0); nn=nrm((n[ids]*bw[k][:,None]).sum(0)); j=ids[np.argmax(bw[k])]; L=float(np.clip(.048*np.exp(r.normal(0,.42)),.018,.115)); lay=r.uniform(.15,1.)
        d=nn+lay*np.array([0,.55,.05])+.9*sw[j]*np.array([1,1,.6])+r.normal(0,.16,3); d=d-nn*min(0,float(d@nn)-.35); b=L*r.uniform(.05,.34)*(np.array([0,.5,-.55])+r.normal(0,.35,3))
        c.add(p-nn*.002,nn,d,L,r.uniform(.0010,.0017),1,ix[j],w[j],3 if L>.05 else 2,b,key='bristle',taper=.85,slot=(int(r.integers(1,5)),6))
    # chin
    ch=np.flatnonzero(g['mask']('head')&(f>1.45)&(z<1.52)&(z>1.27)&(x<.09)&(n[:,2]<.2)) 
    for k in range(34): j=ch[r.integers(len(ch))]; c.add(v[j]-n[j]*.002,n[j],n[j]*.7+np.array([0,-.2,-1.]),r.uniform(.05,.085),.036,3,ix[j],w[j],2,(0,.0,-.012),key='chin')
    lashes(c,g,mod.EYE,12,.050,.020,2)
def lashes(c,g,E,n,L,W,col):
    """upper lashes along the lid edge, pointing out and down"""
    from .shape import P,nrm
    C=np.array(E['C']); f=nrm(np.array(E['look'],float)); fw=nrm(np.array([0,1.,0])-f*f[1]); up=np.cross(fw,f); up=up if up[2]>0 else -up; t=np.radians(E['tilt']); fw,up=fw*np.cos(t)+up*np.sin(t),up*np.cos(t)-fw*np.sin(t); s=g['s']
    for sd,b in ((1,'LidUp_L'),(-1,'LidUp_R')):
        for k in range(n):
            u=-.82+1.64*k/(n-1); az=np.radians(E['open'][0])*u; el=np.radians(E['open'][1])*np.sqrt(max(0,1-u*u))*1.02; dr=np.cos(el)*(np.cos(az)*f+np.sin(az)*fw)+np.sin(el)*up; p=C+dr*E['R']*1.07; d=nrm(dr*1.0+fw*np.sin(az)*.35+up*-.38); m=np.array([sd,1,1]); q=lambda a: P(np.asarray(a)*m); c.add(q(p),nrm(q(dr*.6+up)),q(d),L*(1-.35*u*u)*c.rng.uniform(.85,1.1),W,col,np.array([s.i[b]]*4,np.int32),np.array([1,0,0,0],np.float32),2,q(up*L*.22),turn=0.,key='lash')
