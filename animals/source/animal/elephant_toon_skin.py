"""Painted look of the cartoon elephant."""
import numpy as np
from . import kern as K
from .sculpt import S01,crease
from .toon import L,edge,shade,eye,lidline,mix,stroke,blob
G=lambda x,c,w: np.exp(-((x-c)/w)**2).astype(np.float32)
RING=[1.085,.985,.89,.80,.715,.635,.56,.49,.42,.35,.285]
def ringlines(mod,p,w):
    """folds that wrap round the trunk, by turns from the left and from the right, closer together towards the tip; tapered ends"""
    from .shape import spline
    c=spline(np.array(mod.TRUNK)[:,:3],200); o=np.argsort(c[:,2]); f=-p[:,1]; z=p[:,2]; an=np.degrees(np.arctan2(p[:,0],f-np.interp(z,c[o,2],c[o,1]))); out=np.zeros(len(p),np.float32)
    for i,zz in enumerate(RING):
        a0,a1=((-118,52),(-52,118))[i%2] if i%3 else (-108,108); u=np.clip((an-a0)/(a1-a0),0,1); ok=(an>a0)&(an<a1); d=np.abs(z-zz+.016*np.cos(np.radians(an))-.016); t=w*np.sin(np.pi*u)**.95*np.interp(zz,[.3,1.1],[.80,1.08]); out=np.maximum(out,np.where(ok,S01(t-d,-.0013,.0013),0))
    return out
def relief(D):
    r=D.rest; x=np.abs(r[:,0]); f=-r[:,1]; z=r[:,2]; C={}; pm={k:D.pmask(k) for k in ('torso','head','trunk','legF','legH','ear','tail','lid','mouth','tusk','nail','eye','tuft','tailtuft')}; ev=D.grid('ear',0); lr=D.grid('lid',0)
    D.flowfield(lambda k:'r' if k[0]=='ear' else 'j')
    # a few bold folds on the trunk, at the knees and over the toes
    lines=np.clip(ringlines(D.mod,r,.0085)*pm['trunk'],0,1); D.h-=.0060*lines
    knee=(pm['legF']+pm['legH'])*np.maximum(np.exp(-((z-.335-.05*np.abs(x-.268))/.008)**2),.8*np.exp(-((z-.295-.05*np.abs(x-.268))/.007)**2))*S01(f-np.where(f>0,.352,-.37),.05,.11); D.h-=.005*knee
    C.update(line=knee,blush=blob(r,(.33,np.array(D.mod.EYE['C'])[1]-.105,np.array(D.mod.EYE['C'])[2]-.205)),ear_v=ev,ear_in=D.mask(lambda k,p,c:k[0]=='ear' and k[2]>=9),lid_r=lr,nos=D.away(lambda k,p,c:k[0] in('nostril','nosein')),lips=D.away(lambda k,p,c:p=='mouth'),**{'m_'+k:q for k,q in pm.items()}); D.finish(); return C
def paint(S,D):
    c=S.c; p=S.p; x=np.abs(p[:,0]); f=-p[:,1]; z=p[:,2]; N=S.N; one=np.ones(len(p),np.float32); m=lambda k: np.clip(c['m_'+k],0,1); wob=K.fbm(p,5.,2,.5,3)*.012
    base=mix(L(112,134,168),L(134,156,188),S01(z,.3,1.5)); belly=np.maximum(edge(.50-z+wob*.5+.34*S01(-N[:,2],.0,.75),.004)*(m('torso'))*edge(.20-f,.006)*edge(f+.42,.006)*edge(.17-x+wob*.4,.006),edge(1.0-f+wob*.5+0*z,.010)*m('trunk')*S01(1.03-z,0,.02)*(N[:,1]>0)); base=mix(base,L(172,190,212),.85*np.clip(belly,0,1))
    ear=edge(1.0-c['ear_v']*1.0-.14+wob*2,.02)*S01(c['ear_in'],.45,.55)*S01(c['ear_v'],.165,.205)*m('ear'); base=mix(base,mix(L(238,150,158),L(248,186,182),S01(c['ear_v'],.1,.9)),ear)
    E=np.array(D.mod.EYE['C']); ch=c['blush']/.078; base=mix(base,L(242,142,152),.62*S01(1-ch,-.10,.45)*m('head')*(x>.12)); br=np.sqrt(((x-E[0]*.84)/.070)**2+((z-E[2]-.218-.02*(x-.25)+4.2*(x-.25)**2)/(.0175-.05*np.abs(x-.24)))**2); base=mix(base,L(66,78,112),edge(1-br,.10)*m('head')*(f>.75))
    inside=np.maximum(np.maximum(stroke(f,z,[(.30,1.00),(.43,.88),(.475,.72),(.455,.60)],.0058),stroke(f,z,[(-.20,.93),(-.115,.80),(-.095,.66),(-.135,.55)],.0058)),stroke(f,z,[(.135,.70),(.165,.60),(.175,.50)],.0048))*S01(x,.20,.26)*np.clip(m('torso')+m('legF')+m('legH'),0,1); base=mix(base,L(64,76,114),.85*np.maximum(inside,ringlines(D.mod,p,.0060)*m('trunk'))); base=mix(base,L(70,84,122),.80*np.clip(c['line']*1.6-.25,0,1)); base=shade(base,c,N,z)
    base=mix(base,mix(L(255,240,214),L(244,214,186),S01(.05-z,0,.05)),m('nail')); t=m('tusk'); base=mix(base,mix(L(244,226,196),L(255,248,230),S01(f,1.02,1.16)),t); base=mix(base,mix(L(52,60,92),L(80,92,132),S01(N[:,2],-.2,.8)),np.clip(m('tuft')+m('tailtuft'),0,1)); lp=c['lips']; base=mix(base,L(44,36,62),edge(.0060-lp,.0014)); base=mix(base,mix(L(44,36,62),L(204,84,96),S01(-lp,.014,.034)),edge(.0002-lp,.0004)); base=mix(base,L(58,48,78),edge(.0065-c['nos'],.0014))
    rough=.72*one; rough=rough*(1-t)+.35*t; base=lidline(base,S,D); base,rough=eye(base,rough,S,D); return np.clip(base,0,1),rough,0*one,0*one
