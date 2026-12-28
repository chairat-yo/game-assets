"""Painted look of the cartoon buffalo."""
import numpy as np
from . import kern as K
from .sculpt import S01
from .toon import L,edge,shade,eye,lidline,mix,stroke,blob
from .buffalo_toon import _O,_ax,_up,LIP
G=lambda x,c,w: np.exp(-((x-c)/w)**2).astype(np.float32)
def headframe(r): q=np.c_[np.abs(r[:,0]),-r[:,1],r[:,2]]-_O; return (q@_ax).astype(np.float32),(q@_up).astype(np.float32)
RINGS=[.10,.19,.28,.37,.46,.55]
def relief(D):
    r=D.rest; x=np.abs(r[:,0]); f=-r[:,1]; z=r[:,2]; C={}; pm={k:D.pmask(k) for k in ('torso','head','legF','legH','ear','tail','lid','mouth','horn','hoof','eye','tuft','tailtuft')}; hu=np.maximum(D.grid('horn',0),(D.mask(lambda k,p,c:k[0]=='horn1')>.3).astype(np.float32))
    D.flowfield(lambda k:'r' if k[0]=='ear' else 'j'); g=np.zeros_like(x)
    for u in RINGS: g=np.maximum(g,np.exp(-((hu-u)/.011)**2))
    g*=pm['horn']; D.h-=.006*g; knee=(pm['legF']+pm['legH'])*np.maximum(np.exp(-((z-.335-.05*np.abs(x-.222))/.007)**2),.8*np.exp(-((z-.300-.05*np.abs(x-.222))/.006)**2))*S01(f-np.where(f>0,.318,-.395),.03,.08); D.h-=.004*knee
    C.update(line=np.maximum(g,knee),blush=blob(r,D.mod.H(.24,.275,-.235)),ear_v=D.grid('ear',0),ear_in=D.mask(lambda k,p,c:k[0]=='ear' and k[2]>=7),lid_r=D.grid('lid',0),horn_u=hu,nos=D.away(lambda k,p,c:k[0] in('nostril','nosein')),lips=D.away(lambda k,p,c:p=='mouth'),**{'m_'+k:q for k,q in pm.items()}); D.finish(); return C
def paint(S,D):
    c=S.c; p=S.p; x=np.abs(p[:,0]); f=-p[:,1]; z=p[:,2]; N=S.N; one=np.ones(len(p),np.float32); m=lambda k: np.clip(c['m_'+k],0,1); wob=K.fbm(p,5.,2,.5,3)*.012; sH,hH=headframe(p); hd=np.clip(m('head')+m('lid'),0,1); legs=np.clip(m('legF')+m('legH'),0,1)
    base=mix(L(92,84,108),L(122,112,134),S01(z,.25,1.25)); belly=edge(.36-z+wob*.5+.26*S01(-N[:,2],.0,.75),.004)*m('torso')*edge(.24-f,.006)*edge(f+.42,.006)*edge(.15-x+wob*.4,.006); base=mix(base,L(158,146,160),.85*belly)
    # cream socks, two chevrons on the chest
    zz=.030*np.abs(((np.arctan2(p[:,0]-np.sign(p[:,0])*.222,f-np.where(f>0,.32,-.39))/np.pi*4.)%2)-1); base=mix(base,L(244,226,202),edge(.255-z+zz,.004)*legs)
    arc=lambda z0,k,w,hx: edge(w*np.clip(1-(x/hx)**1.8,0,1)**.8-np.abs(z-z0-k*(np.sqrt(x*x+.035**2)-.035))/np.sqrt(1+k*k)*1.25-.001,.0025)*(x<hx); base=mix(base,L(240,222,200),np.clip(arc(.488,.95,.034,.270),0,1)*np.clip(m('torso')+m('legF'),0,1)*(f>.14))
    # pale muzzle
    mz=edge(np.minimum(sH-.285-.10*S01(hH,-.26,-.14),-.128-hH+.62*np.maximum(x-.085,0)+wob*.4),.004)*hd; base=mix(base,mix(L(236,206,184),L(248,228,206),S01(hH,-.32,-.16)),mz); pd=edge(.10*(1-(np.clip(x/.138,0,3)**2.6+np.clip(np.abs(hH+.140)/.090,0,3)**2.6)),.006)*edge(sH-.385,.006)*hd; base=mix(base,mix(L(64,52,66),L(98,84,100),S01(hH,-.20,-.06)),pd); base=mix(base,L(168,152,170),.8*edge(.10*(1-((x-.0)/.050)**2-((hH+.086)/.011)**2),.010)*pd)
    ear=edge(.80-c['ear_v']+wob*2,.02)*S01(c['ear_in'],.45,.55)*m('ear'); base=mix(base,mix(L(228,130,136),L(246,176,170),S01(c['ear_v'],.1,.9)),ear)
    E=np.array(D.mod.EYE['C']); ch=c['blush']/.056; base=mix(base,L(240,132,138),.60*S01(1-ch,-.10,.45)*hd*(x>.10)*(1-mz)); q=np.c_[x,f,z]-E; br=np.sqrt(((x-E[0]*.93)/.062)**2+((q@_up-.128-.10*(x-E[0]))/.0125)**2); base=mix(base,L(58,42,56),edge(1-br,.10)*hd*(q@_up>.05))
    lp=c['lips']; ln=.0058; base=mix(base,L(50,30,46),edge(ln-lp,.0014)*(lp>-.0001)*hd); inside=np.maximum(np.maximum(stroke(f,z,[(.26,1.02),(.385,.90),(.415,.75),(.385,.62)],.0055),stroke(f,z,[(-.19,.84),(-.115,.72),(-.105,.60),(-.155,.50)],.0055)),stroke(f,z,[(.115,.64),(.150,.55),(.165,.46)],.0046))*S01(x,.17,.23)*np.clip(m('torso')+legs,0,1); base=mix(base,L(58,44,68),.85*inside); base=mix(base,L(62,48,72),.75*np.clip(c['line']*1.6-.25,0,1)*(1-m('horn'))); base=shade(base,c,N,z,tint=(112,84,140))
    u=c['horn_u']; t=m('horn'); hc=mix(L(224,192,150),L(250,232,200),S01(N[:,2],-.5,.8)); hc=mix(hc,L(84,60,66),edge(u-.70+.02*np.sin(8*np.arctan2(N[:,2],N[:,0])),.012)); hc=mix(hc,L(170,124,96),.85*np.clip(c['line']*1.7-.2,0,1)); hc=mix(hc,L(150,110,130),.45*np.clip((1-c['ao'])*1.4,0,1)); base=mix(base,hc,t)
    base=mix(base,mix(L(52,40,54),L(92,74,86),S01(N[:,2],-.3,.9)),m('hoof')); base=mix(base,mix(L(74,40,40),L(128,74,56),S01(N[:,2],-.3,.9)),np.clip(m('tuft')+m('tailtuft'),0,1)); base=mix(base,mix(L(50,30,46),L(196,80,92),S01(-lp,.012,.030)),edge(.0002-lp,.0004)); base=mix(base,L(34,22,34),edge(.0065-c['nos'],.0014)*(1-m('horn')))
    rough=.72*one; rough=rough*(1-t)+.38*t; base=lidline(base,S,D); base,rough=eye(base,rough,S,D,iris=((52,30,26),(138,84,50))); return np.clip(base,0,1),rough,0*one,0*one
