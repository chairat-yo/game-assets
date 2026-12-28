"""Hide of the buffalo: relief on the dense mesh, then colours on the sheets."""
import numpy as np
from . import kern as K
from .shape import P
from .sculpt import S01,crease
from .buffalo import _O,_ax,_up,TAIL
G=lambda x,c,w: np.exp(-((x-c)/w)**2).astype(np.float32)
def headframe(r): q=np.c_[np.abs(r[:,0]),-r[:,1],r[:,2]]-_O; return (q@_ax).astype(np.float32),(q@_up).astype(np.float32)
def lipline(mod,r):
    """distance to the line of the lips, and how far above (+) or below (-) it a point is"""
    from .shape import spline
    q=np.array([mod.H(*a) for a in spline(np.array(mod.LIP,float),60)],np.float32); a=np.c_[np.abs(r[:,0]),-r[:,1],r[:,2]].astype(np.float32); d=np.full(len(a),9.,np.float32); k=np.zeros(len(a),int); ok=np.flatnonzero(np.linalg.norm(a-q[25],axis=1)<.35)
    for i,p in enumerate(q): e=np.linalg.norm(a[ok]-p,axis=1); b=e<d[ok]; d[ok[b]]=e[b]; k[ok[b]]=i
    return d,((a-q[k])@_up).astype(np.float32),k
def relief(D):
    r=D.rest; x=np.abs(r[:,0]); f=-r[:,1]; z=r[:,2]; sH,hH=headframe(r); C={}
    pm={k:D.pmask(k) for k in ('torso','head','legF','legH','ear','tail','lid','mouth','horn','hoof','eye')}; nos=D.mask(lambda k,p,c:k[0] in('nostril','nosein')); skin=1-np.clip(pm['horn']+pm['hoof']+pm['eye']+pm['mouth']+nos,0,1); legs=pm['legF']+pm['legH']; ear=pm['ear']; hd=pm['head']; ev=D.grid('ear',0); hu=np.maximum(D.grid('horn',0),(D.mask(lambda k,p,c:k[0]=='horn1')>.3).astype(np.float32))
    ld,ls,ln=lipline(D.mod,r); near=np.exp(-(ld/.009)**2)*np.clip(hd,0,1)*(1-pm['mouth']); u3=np.array([0,-_up[1],_up[2]]); D.shift((-u3*np.sign(ls)[:,None]*np.minimum(np.abs(ls),.0035)[:,None]*near[:,None]).astype(np.float32)); r=D.rest
    D.flowfield(lambda k: 'r' if k[0]=='ear' else 'j'); cg=D.cage; isL,isE,isH=cg(lambda k,p,c:p[:3]=='leg',1),cg(lambda k,p,c:p=='ear',1),cg(lambda k,p,c:p in('head','lid'),1); isB=np.clip(1-isL-isE-isH,0,1)
    n1=K.fbm(r,3.,4,.5,3); n2=K.fbm(r,13.,4,.55,5); n3=K.fbm(r,55.,3,.5,7); E=np.array(D.mod.EYE['C'])
    pad=np.clip(S01(sH-.35*hH+.004*n2,.503,.517)*S01(.139+hH,0,.008)*S01(.090-.28*np.maximum(-.06-hH,0)-x+.003*n2,0,.010)*hd,0,1) # bare nose
    # ribs and the soft folds of neck, brisket, elbow and stifle
    br=S01(K.fbm(r,5.,3,.5,8),-.7,.5); D.h+=pm['torso']*.0019*br*np.cos((f+.42*(z-.95)+.035*n1)/(.088+.02*(f+.05))*2*np.pi)*S01(f+.42*(z-.95),-.32,-.02)*S01(-f-.42*(z-.95),-.32,-.08)*S01(z,.66,.96)*S01(-z,-1.24,-1.02)
    big=D.lines(2,np.float32(.105*isB+.080*isL+.075*isH+.08*isE),wob=.35,wf=2.5,seed=3,it=220); neck=G(f,.86,.17)*(1-hd)
    loose=np.clip(.10+1.1*neck*S01(1.30-z,0,.22)+.9*G(f,.68,.12)*S01(1.0-z,0,.2)+.8*G(f,.27,.10)*S01(.95-z,0,.2)+.8*G(f,-.30,.10)*S01(.85-z,0,.15)+.7*G(z,.60,.07)*legs+.25*hd*S01(.16-sH,0,.1)*S01(-hH,.12,.18)+.15*n1,0,1.5)*(.35+.65*S01(K.fbm(r,7.,3,.5,9),-.6,.45))*(1-ear)*(1-pad)*(1-.8*pm['lid']); D.h+=skin*loose*.0046*(np.clip(np.abs(big)/.6,0,1)-.65)
    # fine wrinkles
    a=D.lines(3,np.float32(.036*isB+.030*isL+.028*isH+.034*isE),wob=.25,wf=2.2,seed=11,ani=1.,it=300); ca=np.clip(np.abs(a)/.6,0,1); amp=np.clip(.0007*(1+.5*n1)+.0011*neck+.0007*loose,.0002,.003)*(1-.6*ear)*(1-pad)*(1-.80*np.clip(hd,0,1))*(1-.55*np.clip(legs,0,1))*(.15+.85*S01(K.fbm(r,9.,3,.5,10),-.55,.5)); D.h+=.6*skin*amp*(ca-.65)
    b=D.lines(3,np.float32(.034*isB+.028*isL+.027*isH+.034*isE),ang=np.float32(.85),wob=.3,wf=2.5,seed=21,ani=1.,it=260); cb=np.clip(np.abs(b)/.6,0,1)
    # hair lies along the body, down the legs and back from the nose
    d=K.tdir(D.X.up(D.tensor),D.n,np.pi/2+.25*n1); w=np.random.default_rng(5).normal(0,1,D.nv).astype(np.float32); hair=D.A.smear(r,d,w,8.,14 if D.lev>4 else 7); hair/=max(hair.std(),1e-6); hair=np.clip(hair,-2.5,2.5); D.log('hair'); ht=np.stack([d[:,0]**2,d[:,1]**2,d[:,2]**2,d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2]],1).astype(np.float32); wz=skin*(1-pad)*(1-.6*ear); calm=(1-.75*np.clip(hd,0,1))*(1-.45*np.clip(legs,0,1)); za=np.clip(.05+1.0*neck+.55*loose+.10*legs+.28*n1,0,1.2)*wz*calm; zb=np.clip(.02+.45*neck+.30*loose+.10*legs+.28*n2,0,1)*wz*calm; dens=np.clip(.45+.5*S01(z,1.0,1.4)*S01(f,.2,.6)+.6*hd*S01(.28-sH,0,.2)*S01(hH,-.09,-.03)+.35*legs+.25*n1,0,1.3)*(1-pad); D.h+=skin*dens*.00030*hair
    # eye
    ez=(z-E[2])+.45*(f-E[1]); e2=(f-E[1])-.45*(z-E[2]); el=np.sqrt(e2**2*.45+np.where(ez>0,1.25,.85)*ez**2+(x-E[0])**2*.3); an=np.arctan2(ez,e2); er=skin*np.exp(-((el-.036)/.017)**2); D.h+=er*(.45+.4*n1)*.0022*(crease(np.cos(2*np.pi*(el+.006*n1+.002*n2)/.0095))-.65)+skin*(.0020*np.exp(-((el-.0205)/.004)**2)-.0032*np.exp(-((el-.0295)/.003)**2)*np.clip(.25+1.1*np.sin(an),0,1)-.0022*np.exp(-((el-.033)/.0035)**2)*np.clip(-np.sin(an)-.1,0,1))
    # pebbled nose
    w=K.worley(r,1/.0052,5); e1=np.clip((w[:,1]-w[:,0])/.30,0,1); D.h+=pad*.0008*(e1-1); ph=np.exp(-(x/.0022)**2)*pad; D.h-=.0016*ph
    # horns: growth rings, strongest near the base, and fine grain along the length
    hn=pm['horn']; ln=hu*.95+.004*n2; rp=2*np.pi*(ln/.034+.55*K.fbm(np.c_[hu*9.,0*hu,0*hu],1.,3,.5,34))+.9*n2; ring=1.25*(np.abs(np.cos(rp*.5))**.7*2-1)*.8+.3*np.cos(2.7*rp); k=S01(.78-hu,0,.55); g=K.fbm(np.c_[r[:,0]*1.,r[:,1],r[:,2]],70.,3,.6,33); D.h+=hn*(.0021*k*(.6+.5*n2)*ring+.0005*(1-.6*hu)*g)
    hf=pm['hoof']; D.h+=hf*(.00035*np.cos(2*np.pi*(z+.004*n2)/.021)+.0003*n3)
    cav=np.clip((1-ca)*.12*np.clip(amp/.0015,.4,1.5)+(1-cb)*.10+.16*np.clip(-hair,0,2)*.5,0,1)*(1-pad)+pad*(1-e1)*.8
    C.update(**{f'ht{i}':ht[:,i] for i in range(6)},sa=a,sb=b,sg=big,za=za.astype(np.float32),zb=zb.astype(np.float32),zg=(loose*wz).astype(np.float32),ear_in=D.mask(lambda k,p,c:k[0]=='ear' and k[2]>=7),cav=cav.astype(np.float32),skin=skin,pad=pad,hair=hair,dens=dens,ear_v=ev,horn_u=hu,ring=ring.astype(np.float32),lip=ld,nos=nos,mdeep=np.clip(-D.away(lambda k,p,c:p=='mouth',.07),0,.07)/.07,big=big,**{'m_'+k:q for k,q in pm.items()}); D.finish(); return C
POINTS=True
def whole(S,D):
    """what needs the picture and not only the point: combed hair and the lines of the creases"""
    c=S.c; p=S.p; dens=np.clip(c['dens'],0,1)
    # every hair: noise combed along the lie of the coat, in two lengths and slightly crossed
    HT=[f'ht{i}' for i in range(6)]; s0=S.strands(HT,26.,5); s1_=S.strands(HT,15.,6,turn=.16); st=.62*s0+.55*s1_; clump=S.strands(HT,46.,7,turn=-.08); clump=S.blur(clump,3); clump/=max(clump.std(),1e-6); hs=np.clip(c['skin'],0,1)*(1-np.clip(c['pad'],0,1)); st=(np.clip(st,-2.6,2.6)*(.45+.65*dens)+.45*np.clip(clump,-2.5,2.5)*dens)*hs
    w1=K.fbm(p,42.,3,.55,101); w2=K.fbm(p,110.,3,.55,102); fd=lambda fr,sd,lo,hi: S01(K.fbm(p,fr,3,.55,sd),lo,hi); A_=c['sa']+.15*w1+.08*w2; B_=c['sb']+.16*w1+.08*w2; G_=c['sg']+.14*w1+.05*w2; ga=S.lines(A_,.0016)*c['za']*(.15+.9*fd(12.,111,-.5,.6)); gb=np.maximum(S.lines(B_,.0011),.6*S.lines(np.abs(A_)-.66+.12*w2,.0009))*c['zb']*(.1+.9*fd(14.,112,-.4,.6)); gg=S.lines(G_,.0030)*np.clip(c['zg'],0,1.2)*(.1+.9*fd(8.,114,-.3,.6))
    for k in HT: del c[k]
    return {k:a.astype(np.float32) for k,a in dict(l_st=st,l_ga=ga,l_gb=gb,l_gg=gg).items()}
def paint(S,D):
    from .paint import lin,mix
    c=S.c; p=S.p; x=np.abs(p[:,0]); f=-p[:,1]; z=p[:,2]; N=S.N; up=np.clip(N[:,2],-1,1); one=np.ones(len(p),np.float32); m=lambda k: np.clip(c['m_'+k],0,1); sH,hH=headframe(p); hd=m('head')+m('lid')
    a1=K.fbm(p,4.,5,.55,41); a2=K.fbm(p,16.,4,.55,42); a3=K.fbm(p,70.,4,.6,43); a4=K.fbm(p,330.,2,.6,44); cav=np.clip(c['cav'],0,1); hair=c['hair']; dens=np.clip(c['dens'],0,1)
    st,ga,gb,gg=(c[k] for k in ('l_st','l_ga','l_gb','l_gg')); cav=np.clip(cav+.85*ga+.55*gb+.85*gg,0,1); L=lambda *q: lin(q)[None]
    base=mix(L(56,53,52),L(82,77,73),S01(a1,-.9,.9)); base=mix(base,L(46,42,40),.6*S01(a2+.4*a1,.2,1.4))
    brown=np.clip(.55*S01(z,1.12,1.38)*S01(f,.05,.55)+.85*hd*S01(.33-sH,0,.22)*S01(hH,-.10,-.02)+.25*S01(f,.5,.9)*(1-hd)+.10*a1,0,1); base=mix(base,L(62,50,43),.60*brown)
    # sun-bleached dust on the back, dried mud on belly, flanks and legs
    dust=np.clip(.55*S01(up,.25,.95)*S01(z,1.1,1.3)*(1-.6*brown)+.10*a1,0,1); base=mix(base,L(134,122,108),.50*dust)
    mu=K.fbm(p,3.4,5,.55,47); mud=S01(mu+1.0*S01(.86-z,0,.5)-.35*S01(z,.7,1.2)+.25*G(f,-.55,.25)*S01(1.15-z,0,.3),.55,1.25)*(1-hd)*c['skin']; ck=K.worley(p+.002*np.c_[a3,a2,a1],1/.017,72); crack=np.clip((ck[:,1]-ck[:,0])/.12,0,1); base=mix(base,L(124,115,102)*(1+.14*a3)[:,None],.62*mud*(.45+.55*crack))
    # white stockings and the pale bands on the throat
    sk=np.clip((S01(.44-z+.03*a1,-.12,.24)*S01(z+.03*a2,.09,.20)*m('legF')+S01(.42-z+.03*a1,-.12,.24)*S01(z+.03*a2,.10,.21)*m('legH'))*(.72+.30*a2+.15*a3)*(.62+.38*S01(N[:,1]*-1+.25*a2,-.6,.7)),0,1); base=mix(base,L(150,139,125),.62*sk)
    ch=np.clip(G(f+.55*(z-.86)+.014*a1,.745,.034)*S01(1.05-z,0,.14)+.9*G(f+.60*(z-.74)+.014*a1,.600,.036)*S01(.92-z,0,.14),0,1)*(1-hd)*m('torso')*(.70+.35*a2+.12*a3); base=mix(base,L(166,156,142),.66*np.clip(ch,0,1)*np.clip(1+.16*st,.5,1.4))
    # face: rust above the nose, pale lips and chin, dark round the eye
    rust=np.clip(G(sH,.455,.045)*S01(.088-x,0,.045)+.45*S01(sH,.25,.44)*S01(.060-x-.10*(.45-sH),0,.03),0,1)*S01(hH,-.075,-.035)*hd*(1-c['pad']); base=mix(base,L(108,72,49),.44*rust*np.clip(.8+.3*a2+.22*st,.2,1.3))
    und=hd*np.clip(S01(.172-sH+.014*a2+.008*st,0,.10)*S01(hH+.062,0,.05)*S01(.108-x,0,.035),0,1); base=mix(base,L(43,35,30),.66*und*np.clip(.85+.3*a2+.25*st,.3,1.2)) # the skin under the forelock lies in the shade of the hair
    pale=np.clip(S01(-hH,.146,.170)*S01(sH,.36,.47)+.75*S01(-hH,.108,.132)*S01(sH,.44,.50)*S01(x,.045,.075),0,1)*hd*(1-c['pad']); base=mix(base,L(168,155,140),.72*pale*np.clip(.8+.35*a2+.12*st,.2,1.2)); spot=np.exp(-(((sH-.205)/.016)**2+((hH+.098)/.013)**2))+.8*np.exp(-(((sH-.300)/.017)**2+((hH+.150)/.014)**2)); base=mix(base,L(158,147,133),.55*np.clip(spot,0,1)*hd*np.clip(.8+.4*a2+.15*st,.2,1.2)); E=np.array(D.mod.EYE['C']); de=np.linalg.norm((np.c_[x,f,z]-E)*[.6,1,1],axis=1); base=base*(1-.45*np.exp(-(de/.036)**2)*hd)[:,None]
    inner=m('ear')*np.clip(c.get('ear_in',0*one),0,1); base=mix(base,L(140,100,89),.62*inner*S01(1.05-c['ear_v'],.05,.5)*(.85+.3*a2)); base=mix(base,L(150,136,120),.55*m('ear')*S01(c['ear_v'],.80,1.0))
    base=base*(1-.62*np.exp(-(c['lip']/.0042)**2)*np.clip(hd,0,1))[:,None]
    # hair by hair variation, dirt in the creases
    base=base*(1-.50*cav**1.1*np.clip(c['skin'],0,1))[:,None]; base=base*np.clip(1+.17*st+.07*hair*dens+.03*a4+.05*a3,.3,2)[:,None]; rough=np.clip(.66+.14*mud+.10*dust-.05*a3+.08*cav-.035*st,.38,1); h=(.00016*st+.00003*a4+.00035*mud*crack-.0020*ga-.0010*gb-.0030*gg).astype(np.float32)
    pad=np.clip(c['pad'],0,1); base=mix(base,mix(L(25,24,27),L(46,42,43),S01(a2,-.5,1.2))*(1-.35*cav)[:,None],pad); rough=rough*(1-pad)+pad*(.24+.10*np.clip(a2,0,1)+.12*cav); no=np.clip(c['nos'],0,1); base=mix(base,L(30,20,20),no); rough=rough*(1-no)+.35*no
    t=m('horn')
    if t.max()>0: u=c['horn_u']; s1=K.fbm(np.c_[p[:,0],p[:,1],p[:,2]],55.,4,.6,81); hc=mix(L(50,48,48),L(102,98,93),np.clip(.46+.24*c['ring']*S01(.8-u,0,.5)+.22*s1+.12*a2,0,1)); hc=mix(hc,L(34,32,33),S01(u+.08*s1,.60,.92)); hc=mix(hc,L(128,112,92),.35*S01(a2+.4*s1,.7,1.6)*S01(.7-u,0,.4)); base=mix(base,hc*(1+.08*a4)[:,None],t); rough=rough*(1-t)+t*np.clip(.62-.26*S01(u,.45,.95)+.10*s1,.25,.85); h=h*(1-t)+t*.00012*s1
    t=m('hoof')
    if t.max()>0: hc=mix(L(38,35,34),L(66,59,53),np.clip(.25+.35*a2+.2*a3+.5*S01(.018-z,0,.02),0,1)); hc=mix(hc,L(112,102,88),.45*S01(a2+.8*a1+1.2*S01(.03-z,0,.03),.6,1.6)); base=mix(base,hc*(1+.06*a4)[:,None],t); rough=rough*(1-t)+t*(.50+.12*a3)
    mo=m('mouth')
    if mo.max()>0: md=np.clip(c['mdeep']+.05*a3,0,1); base=mix(base,mix(L(52,45,45),mix(L(118,74,74),L(74,46,48),S01(.44-sH,0,.12)),S01(md,.38,.75))*(1+.12*a3)[:,None],mo); rough=rough*(1-mo)+mo*(.55-.22*S01(md,.2,.6)) # the lips are grey well inside the mouth, pink only starts at the gums
    e=m('eye')
    if e.max()>0:
        eye=D.mod.EYE; Lk=np.array(eye['look'],float); Lk/=np.linalg.norm(Lk); q=np.c_[x,f,z]-E; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9); an=np.degrees(np.arccos(np.clip(q@Lk,-1,1))); sd=np.cross(Lk,[0,0,1.]); sd/=np.linalg.norm(sd); uu=np.cross(sd,Lk); qx,qy=np.degrees(np.arcsin(np.clip(q@sd,-1,1))),np.degrees(np.arcsin(np.clip(q@uu,-1,1))); th=np.arctan2(qy,qx); ir=K.fbm(np.c_[np.cos(th)*3,np.sin(th)*3,an*.03],2.2,3,.6,91); iris=mix(L(26,17,13),L(62,41,27),np.clip(.5+.5*ir,0,1)*S01(an,16,38)); pu=np.sqrt((qx/24)**2+(qy/11)**2); ec=mix(L(6,5,6),iris,S01(pu,.92,1.08)); ec=mix(ec,L(20,13,10),S01(an,38,42)); ec=mix(ec,L(66,48,42),S01(an,44,52)); base=mix(base,ec,e); rough=rough*(1-e)+e*.06; h=h*(1-e)
    lid=m('lid')*np.exp(-(np.abs(np.linalg.norm(np.c_[x,f,z]-E,axis=1)-D.mod.EYE['R']*1.03)/.004)**2); base=base*(1-.6*lid)[:,None]; rough=rough*(1-.5*lid)
    return np.clip(base,0,1),np.clip(rough,.04,1),0*one,h.astype(np.float32)
HAIR=[dict(n=40,root=(38,31,27),tip=(62,50,40),spread=.18,curl=.10,thick=6.5,short=.64,foot=.62),dict(n=24,root=(66,58,52),tip=(94,83,74),spread=.16,curl=.08,thick=3.2,short=.45,foot=.95),dict(n=12,root=(14,12,12),tip=(24,20,18),spread=.22,curl=.05,thick=6.0,short=.6,foot=1.),dict(n=18,root=(41,34,30),tip=(72,60,51),spread=.20,curl=.10,thick=4.6,short=.42,foot=1.)]
def hair(c,g):
    from .shape import nrm
    from .hair import scatter
    from .elephant_skin import lashes
    v,q,n=g['v'],g['q'],g['n']; ix,w=g['w4']; r=c.rng; x=np.abs(v[:,0]); f=-v[:,1]; z=v[:,2]; mod=g['mod']; m=g['mask']; sH,hH=headframe(v); g_=g['grid']
    def put(pdf,N,fn):
        ff,bw=scatter(r,v,q,pdf.astype(np.float32),N)
        for k in range(N): ids=q[ff[k]]; p=(v[ids]*bw[k][:,None]).sum(0); nn=nrm((n[ids]*bw[k][:,None]).sum(0)); j=ids[np.argmax(bw[k])]; fn(p,nn,ix[j],w[j],j)
    # tail switch
    tl=np.flatnonzero(m('tail')&(z<.78))
    for i in range(104):  # a full switch: it swells below the tail bone and runs out to a loose point
        zz=r.uniform(.530,.575) if i<52 else r.uniform(.57,.75); a=r.uniform(0,2*np.pi); o=np.array([np.sin(a),np.cos(a),0]); j=tl[np.argmin(np.linalg.norm(v[tl]-(np.array([0,.814,zz])+o*.015),axis=1))]; L=r.uniform(.15,.32) if i<52 else r.uniform(.12,.22); k=r.uniform(.10,.30); c.add(v[j]-n[j]*.004,n[j],nrm(o*k+[0,0,-1.]),L,r.uniform(.034,.046),0,ix[j],w[j],4,-o*k*L*r.uniform(.75,1.05)+np.array([r.normal(0,.010),r.normal(0,.010),0]),turn=r.uniform(-.9,.9),key='tail')
    ev,ef=g_('ear',0),m('ear'); sd=np.sign(v[:,0]); ed=lambda s: np.array([s*mod._ed[0],-mod._ed[1],mod._ed[2]]); en=lambda s: np.array([s*mod._en[0],-mod._en[1],mod._en[2]]); eu=lambda s: np.array([s*mod._eu[0],-mod._eu[1],mod._eu[2]]); rr=np.array([x*0+0,f,z]).T; H_=((np.c_[x,f,z]-mod._e0)@mod._eu)
    edge=ef*np.clip((ev-.80)/.15,0,1)
    put(edge*np.where(H_>.0,.12+.5*S01((np.c_[x,f,z]-mod._e0)@mod._ed,.20,.28),1.),84,lambda p,nn,i,ww,j: c.add(p,nrm(nn*.3+en(sd[j])*.7),ed(sd[j])*r.uniform(.45,1.)+eu(sd[j])*(.8 if H_[j]>0 else -1.)*r.uniform(.3,1.)+en(sd[j])*.15,r.uniform(.024,.046),.024,1,i,ww,2,(0,0,-.010),face=1.,key='ear'))
    front=ef*g['inner']*np.clip(1.1-ev*1.3,0,1); put(front*np.clip(1.3-ev*2.0,0,1),64,lambda p,nn,i,ww,j: c.add(p-nn*.001,nn,ed(sd[j])*1.+nn*.45+eu(sd[j])*r.normal(0,.3),r.uniform(.045,.080),.020,1,i,ww,2,-nn*.010,face=1.,key='earin'))
    # hair of the poll, the forehead and the crest of the neck
    poll=(m('head')&(sH<.165)&(hH>-.05)&(x<.10))*np.clip((.165-sH)/.15,0,1)**1.5; fw=lambda s: np.array([0,-_ax[1],_ax[2]]); hv=np.flatnonzero((m('head')>.5)&(sH<.30)&(hH>-.09)); near=lambda P_: hv[np.argmin(((v[hv]-P_)**2).sum(1))]
    def on(P_):
        """the point of the smooth skin under P_, and its normal: a blend of the nearest vertices, so the locks do not line up with the mesh"""
        d2=((v[hv]-P_)**2).sum(1); k=np.argpartition(d2,10)[:10]; o=np.exp(-d2[k]/(.45*d2[k].max()+1e-9)); o/=o.sum(); N_=nrm((n[hv[k]]*o[:,None]).sum(0)); return P_-N_*float((P_-(v[hv[k]]*o[:,None]).sum(0))@N_),N_
    from . import kern as K
    sway=np.stack([K.fbm(np.c_[v[:,0],f,z],14.,3,.55,e) for e in (61,62)],1)
    def lock(p,nn,i,ww,j):
        """one lock of the poll: laid along the skin, a little higher in the middle than at its tip"""
        d=nrm(fw(0)+np.array([np.sign(v[j,0])*.35*x[j]/.08+r.normal(0,.20)+.75*sway[j,0],0,0])); d=nrm(d-nn*float(d@nn)); L=r.uniform(.030,.088)*(.40+.60*np.clip((.14-sH[j])/.09,0,1))*(1+.35*sway[j,1]); lift=r.uniform(.4,1.)
        a,na=on(p+d*L*.5); q1=a+na*(.004+.008*lift)-p; d2=nrm(d+np.array([r.normal(0,.12),0,0])); d2=nrm(d2-na*float(d2@na)); b,nb=on(a+d2*L*.5); q2=b+nb*(.0025+.0065*lift*r.random())-p; dL=4*q1-q2
        c.add(p-nn*.002,nrm(nn+r.normal(0,.17,3)),dL,float(np.linalg.norm(dL)),r.uniform(.008,.0135),3,i,ww,4,2*q2-4*q1,turn=r.uniform(-.45,.45),face=1.,key='poll')
    put(poll,1150,lock)
    chin=(m('head')&(sH>.36)&(hH<-.145))*1.; put(chin,40,lambda p,nn,i,ww,j: c.add(p-nn*.001,nn,nn*.6+np.array([0,-.35,-.9]),r.uniform(.014,.028),.018,1,i,ww,1,(0,0,-.004),key='chin'))
    lashes(c,g,mod.EYE,12,.030,.013,2)
