"""Subdivision of the relaxed cage with every level pulled back onto the sculpt."""
import numpy as np
from . import kern as K
from .shape import P,nrm
from .cage import untangle,slack
def part_verts(M,name,side=None):
    m=np.zeros(len(M['v']),bool); m[M['q'][[i for i,(p,s) in enumerate(zip(M['part'],M['side'])) if p==name and (side is None or s==side)]].ravel()]=True; return m
def inside(M,name):
    """vertices whose faces all belong to parts starting with a name"""
    a=np.zeros(len(M['v']),bool); b=a.copy(); on=np.array([p.startswith(name) for p in M['part']]); a[M['q'][on].ravel()]=True; b[M['q'][~on].ravel()]=True; return a&~b
def pocket(M,side):
    """vertices that belong only to the pocket behind the eyelids"""
    on=np.array([k[0]=='lidcap' or (k[0]=='lid' and k[1]>=4) for k in M['keys']]); a=np.zeros(len(M['v']),bool); b=a.copy(); a[M['q'][on&(np.asarray(M['side'])==side)].ravel()]=True; b[M['q'][~on].ravel()]=True; return a&~b
def spheres(M,mod):
    """eyeballs stay round, lids stay outside them"""
    C=P(np.array(mod.EYE['C'],float)); out=[]
    for s in (0,1): c=C*[1-2*s,1,1]; out.append((c,mod.EYE['R'],part_verts(M,'eye',s),part_verts(M,'lid',s)&~pocket(M,s)))
    return out
def keep_round(v,sp,masks):
    for (c,R,_,_),(e,l) in zip(sp,masks):
        d=v[e]-c; v[e]=c+R*nrm(d); d=v[l]-c; r=np.linalg.norm(d,axis=1,keepdims=True); near=(r[:,0]<1.6*R); d=np.where(near[:,None]&(r<1.035*R),d/np.maximum(r,1e-9)*1.035*R,d); v[l]=c+d
    return v
def tuck(v,m,pr,depth=.005):
    """the pocket of the mouth must not come out through the throat"""
    i=np.flatnonzero(m)
    for _ in range(6):
        p=v[i]; d=K.sdf(p,pr); out=d>-.4*depth
        if not out.any(): break
        _,n=K.project(p,pr,w=np.zeros(len(p),np.float32),it=1,normals=True); v[i[out]]=p[out]-n[out]*(np.clip(d[out],-depth,.05)+depth)[:,None]
    return v
class Multi:
    """levels[i] = (positions, quads); attributes can be pushed through the same steps with up()"""
    def __init__(s,M,v,pr,mod,lev,it=3):
        s.M=M; s.top=[]; s.w=1-M['pin'].astype(np.float32); s.w[inside(M,'sole')]=0; s.sp=spheres(M,mod); m=[(a[2].astype(np.float32),a[3].astype(np.float32)) for a in s.sp]; q=M['q']; v=np.asarray(v,np.float32); s.levels=[(v,q)]; w=s.w; mid=M['mid'].astype(np.float32); sl=slack(M)*s.w; mo=inside(M,'mouth').astype(np.float32); v=tuck(v.copy(),mo>.5,pr); s.levels=[(v,q)]
        for l in range(lev):
            T=K.Topo(q,len(v)); v=T.up(v); w=T.up(w,False); sl=T.up(sl,False); mo=T.up(mo,False); mid=T.up(mid,False); m=[(T.up(a,False),T.up(b,False)) for a,b in m]; q=T.nq; v=K.project(v,pr,w=w,it=it); v[:,2]=np.where(w>.5,np.maximum(v[:,2],0),v[:,2]); v[mid>.999,0]=0; v=untangle(v,q,pr,(sl>.2).astype(np.float32),it=60,mid=mid>.999,log=f' level {l+1}') if l<2 else v; v=tuck(v,mo>.999,pr); v=keep_round(v,s.sp,[(a>.999,b>.999) for a,b in m]); s.top.append(T); s.levels.append((v.astype(np.float32),q)); s.wl=w
    def up(s,a,frm=0,to=None,smooth=False):
        for T in s.top[frm:to]: a=T.up(a,smooth)
        return a
