"""Skeleton, skin weights and pose maths shared by the animals. Pose rotations are written about the model's own axes
(x = left, f = forward, z = up) at the bone's head, so 'pitch 10 degrees' means the same thing for every bone."""
import numpy as np
from . import kern as K
from .shape import P,nrm
def eyeaxes(E):
    """directions along and across the slit between the lids of the left eye: towards the nose, up (x,f,z), and the gaze"""
    L=np.array(E['look'],float); L/=np.linalg.norm(L); a=np.array([0,1.,0])-L*L[1]; a/=np.linalg.norm(a); b=np.cross(a,L); b=b if b[2]>0 else -b; t=np.radians(E['tilt']); return a*np.cos(t)+b*np.sin(t),b*np.cos(t)-a*np.sin(t),L
def axrot(ax,deg):
    """rotation matrix in Blender axes about an (x,f,z) axis; positive = right hand rule in (x,f,z) mirrored so that pitch>0 lifts what is in front"""
    a=np.asarray(ax,float); a=P(a/np.linalg.norm(a)); t=np.radians(deg); c,s=np.cos(t),np.sin(t); x,y,z=a; C=1-c
    return np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],[y*x*C+z*s,c+y*y*C,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,c+z*z*C]])
def pitch(d): return axrot((1,0,0),-d)      # nose up
def yaw(d): return axrot((0,0,1),d)         # to the left
def roll(d): return axrot((0,1,0),-d)       # top leans left
def euler(p=0,y=0,r=0): return yaw(y)@pitch(p)@roll(r)
def rotvec(v): 
    a=np.linalg.norm(v); return np.eye(3) if a<1e-12 else axrot(P(np.asarray(v)/a),np.degrees(a))
def to_quat(R):
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; q=[.25*s,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s]
    else:
        i=int(np.argmax(np.diag(R))); j,k=(i+1)%3,(i+2)%3; s=np.sqrt(max(1e-12,1+R[i,i]-R[j,j]-R[k,k]))*2; q=[0,0,0,0]; q[0]=(R[k,j]-R[j,k])/s; q[1+i]=.25*s; q[1+j]=(R[j,i]+R[i,j])/s; q[1+k]=(R[k,i]+R[i,k])/s
    q=np.array(q); return q/np.linalg.norm(q)
def from_quat(q): w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def slerp(a,b,t):
    d=a@b; b=b if d>=0 else -b; d=abs(d); q=a*(1-t)+b*t if d>.9995 else (lambda o: (a*np.sin((1-t)*o)+b*np.sin(t*o))/np.sin(o))(np.arccos(d)); return q/np.linalg.norm(q)
class Skeleton:
    """bones: name, parent, head (x,f,z), tail (x,f,z), z-axis hint"""
    def __init__(s): s.names=[]; s.par=[]; s.head=[]; s.tail=[]; s.hint=[]; s.i={}
    def add(s,name,parent,head,tail,hint=(1,0,0)): s.i[name]=len(s.names); s.names.append(name); s.par.append(s.i[parent] if parent else -1); s.head.append(P(np.array(head,float))); s.tail.append(P(np.array(tail,float))); s.hint.append(P(np.array(hint,float))); return name
    def chain(s,base,parent,pts,hint=(1,0,0),suffix='',start=1):
        for k in range(len(pts)-1): parent=s.add(f'{base}{k+start}{suffix}',parent,pts[k],pts[k+1],hint)
        return parent
    def mirror(s,fn):
        for sd,g in (('_L',1),('_R',-1)): fn(sd,lambda p,g=g: (g*p[0],p[1],p[2]))
    def done(s):
        s.head=np.array(s.head); s.tail=np.array(s.tail); s.hint=np.array(s.hint); s.n=len(s.names); y=nrm(s.tail-s.head); x=nrm(np.cross(y,np.cross(s.hint,y))); s.B=np.stack([x,y,np.cross(x,y)],2); return s   # rest axes: columns x, y, z of each bone
    def fk(s,R,T=None):
        """R: name -> 3x3 rotation about model axes; T: name -> translation (Blender axes). returns world 3x3 and head positions"""
        W=np.empty((s.n,3,3)); H=np.empty((s.n,3))
        for b in range(s.n):
            p=s.par[b]; r=R.get(s.names[b]); t=None if T is None else T.get(s.names[b])
            if p<0: H[b]=s.head[b]+(0 if t is None else t); W[b]=np.eye(3) if r is None else r
            else: H[b]=H[p]+W[p]@(s.head[b]-s.head[p]+(0 if t is None else t)); W[b]=W[p] if r is None else W[p]@r
        return W,H
    def skin(s,v,Wt,W,H): 
        """linear blend skinning. Wt: (idx nv,4), (w nv,4)"""
        ix,w=Wt; o=np.zeros_like(v,dtype=np.float32); M=W.astype(np.float32); t=(H-np.einsum('bij,bj->bi',W,s.head)).astype(np.float32)
        for k in range(ix.shape[1]): o+=w[:,k:k+1]*(np.einsum('nij,nj->ni',M[ix[:,k]],v)+t[ix[:,k]])
        return o
    def basis(s,R,name): B=s.B[s.i[name]]; return B.T@R@B
S01=lambda x: (lambda t: t*t*(3-2*t))(np.clip(x,0,1))
def chain_w(v,joints,widths):
    """weights along a chain: joints = list of (point, axis) in (x,f,z) between consecutive bones; widths = blend half width"""
    n=len(joints); k=[S01(.5+.5*((v-P(np.array(p,float)))@nrm(P(np.array(a,float))))/w) for (p,a),w in zip(joints,widths)]; out=np.zeros((len(v),n+1)); c=np.ones(len(v))
    for i in range(n): out[:,i]=c*(1-k[i]); c=c*k[i]
    out[:,n]=c; return out
def chain_from(s,names,v,width,last=None):
    """chain_w for bones already in the skeleton: planes at each joint halve the angle between the two bones"""
    J=[]; Wd=[]
    for a,b in zip(names[:-1],names[1:]):
        i,j=s.i[a],s.i[b]; ax=nrm(nrm(s.tail[i]-s.head[i])+nrm(s.tail[j]-s.head[j])); ax=P(np.array(last,float)) if last is not None and b==names[-1] else ax; w=width if np.isscalar(width) else width[len(Wd)]; tip=last is not None and b==names[-1]; w=w*.5 if tip else w; J.append((P(s.head[j]-(ax*w*.8 if tip else 0)),P(ax))); Wd.append(w)
    return chain_w(v,J,Wd)
def diffuse(M,seed,it,w=1.,keep=None):
    """spread a cage mask over its neighbours; keep: vertices that hold their value"""
    A=K.Adj(M['q'],len(M['v'])); a=np.asarray(seed,np.float32).copy(); s0=a.copy()
    for _ in range(it):
        a=A.smooth(a,w,1)
        if keep is not None: a[keep]=s0[keep]
    return a
def top4(W,n=4):
    """keep the four strongest bones per vertex"""
    ix=np.argsort(-W,axis=1)[:,:n]; w=np.take_along_axis(W,ix,1); w=np.where(w<.004,0,w); return ix.astype(np.int32),(w/w.sum(1,keepdims=True)).astype(np.float32)
# ---------------------------------------------------------------- legs
def leg_ik(s,W,H,R,up,lo,hand,foot,target,flex,Rfoot,bend,twist=0.):
    """two-bone solve with a soft stop before the leg is straight; returns by how many metres the foot misses: up + (lo with hand bent by flex) reach the ankle target (Blender axes). bend: direction (x,f,z) the middle joint points to"""
    iu,il,ih,iy=s.i[up],s.i[lo],s.i[hand],s.i[foot]; p=s.par[iu]; base=H[p]+W[p]@(s.head[iu]-s.head[p]); a0=s.head[il]-s.head[iu]; Rh=pitch(flex); b0=(s.head[ih]-s.head[il])+Rh@(s.head[iy]-s.head[ih]); la,lb=np.linalg.norm(a0),np.linalg.norm(b0); d=target-base; L=np.linalg.norm(d); x=L/(la+lb); k=.965; x=x if x<k else k+(.9985-k)*(1-np.exp(-(x-k)/(.9985-k))); L2=max(x*(la+lb),abs(la-lb)*1.02); over=abs(L-L2); L=L2; d=nrm(d)
    pole=P(np.array(bend,float)); pole=nrm(pole-d*(pole@d)); ca=np.clip((la*la+L*L-lb*lb)/(2*la*L),-1,1); sa=np.sqrt(1-ca*ca); knee=base+d*(la*ca)+pole*(la*sa); tip=base+d*L
    def align(v0,h0,v1,h1): # rotation taking the frame (v0,h0) onto (v1,h1)
        f=lambda v,h: (lambda x: np.stack([x,nrm(np.cross(np.cross(x,h),x)),nrm(np.cross(x,h))],1))(nrm(v)); return f(v1,h1)@f(v0,h0).T
    side=P(np.array([1.,0,0])); hs=nrm(np.cross(d,pole)); hs=hs if hs@side>0 else -hs; Wu=align(a0,side,knee-base,hs); Wl=align(b0,side,tip-knee,hs)
    R[up]=W[p].T@Wu; R[lo]=Wu.T@Wl; R[hand]=Rh; R[foot]=(Wl@Rh).T@Rfoot; return over
# ---------------------------------------------------------------- weights
def sheath(mod,v,end,r0,r1):
    """1 on the skin that lies over the buried part of a tusk, 0 from r1 away. The tusk stands in the skull, so its sheath stays with the head and the trunk bends between and below the tusks"""
    t=np.array(mod.TUSK)[:,:3]; k=np.linspace(0,len(t)-1,120); ax=np.stack([np.interp(k,np.arange(len(t)),t[:,j]) for j in range(3)],1); ax=ax[ax[:,2]>=end]; d=np.min(np.linalg.norm(np.c_[np.abs(v[:,0]),-v[:,1],v[:,2]][:,None]-ax[None],axis=2),1); return 1-S01((d-r0)/(r1-r0))
def ease_lip(M,v,W,trunk,face,cols,L):
    """the underside of the trunk grows out of the upper lip, level with the third trunk bone. Let it take over the bones one by one along the skin, within L metres, instead of all at once at the lip: a raised trunk then stretches ten rows a little and not one row twelve times"""
    q=M['q']; e=np.unique(np.sort(np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]),1),axis=0); on=trunk|face; e=e[on[e].all(1)]; l=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1); c=W[:,cols]@np.arange(len(cols)); D=np.where(trunk&face&(c>1.2),0.,9.)
    if not (D==0).any(): return W
    for _ in range(60): h=D.copy(); np.minimum.at(D,e[:,0],h[e[:,1]]+l); np.minimum.at(D,e[:,1],h[e[:,0]]+l)
    t=np.clip(D/L,0,1); k=.12+.88*(.5*t+.5*S01(t)); c2=np.clip(c*k,0,len(cols)-1.001); i=c2.astype(int); w=np.zeros((len(v),len(cols))); r=np.arange(len(v)); w[r,i]=1-(c2-i); w[r,i+1]=c2-i; tot=W[:,cols].sum(1,keepdims=True); b=(np.clip((1-k)*5,0,1)*(on&(c>1e-3)))[:,None]; W=W.copy(); W[:,cols]=W[:,cols]*(1-b)+w*tot*b; return W
def weights(mod,s,M,v):
    """cage weights: chains cut by planes at the joints, blended between parts by spreading masks over the skin. mod.RIG holds the numbers"""
    C=mod.RIG; n=len(v); part=M['part']; keys=M['keys']; q=M['q']; f=-v[:,1]; z=v[:,2]; W=np.zeros((n,s.n)); bi=lambda k: s.i[k]
    def seed(sel): a=np.zeros(n,np.float32); a[q[[i for i,(k,p) in enumerate(zip(keys,part)) if sel(k,p)]].ravel()]=1; return a
    def over(mask,cols,w):
        nonlocal W
        a=np.zeros_like(W); a[:,cols]=w; W=W*(1-mask[:,None])+a*mask[:,None]
    W[:,[bi(k) for k in C['spine']]]=chain_w(v,C['planes'],C['width']); hd=seed(lambda k,p: p in C['headparts'] or k[0] in('face','nostril','nosein'))>0; W[hd]=0; W[hd,bi('Head')]=1; EY=mod.EYE
    for sd,g in (('_L',1),('_R',-1)):
        on=g*v[:,0]; me=on>0; (a,ra),(b,rb),am=C['scap']; reach=S01(on/(.55*np.abs(v[:,0]).max()*.55)); over(np.exp(-((f-a)/ra)**2-((z-b)/rb)**2)*reach*am,[bi('Scapula'+sd)],1.)
        for k,ch in dict(F=('UpperArm','Forearm','Hand','FrontFoot','FrontToe'),H=('Thigh','Shin','Hock','HindFoot','HindToe')).items():
            wd,it=C['leg'][k]; end=lambda q_,p: p=='sole'+k or q_[0][:5]=='nail'+k or q_[0][:5]=='hoof'+k or q_[0][:4]=='dew'+k
            m0=seed(lambda q_,p: p=='leg'+k or end(q_,p))*me; hold=(seed(lambda q_,p: (p=='leg'+k and q_[1]>=2) or end(q_,p))*me)>0; far=np.clip(diffuse(M,m0,it,.75,keep=hold),0,1); names=[c+sd for c in ch]; over(S01(far),[bi(c) for c in names],chain_from(s,names,v,wd,last=(0,1,0)))
            hf=(seed(lambda q_,p: q_[0][:5]=='hoof'+k)*me)>0; W[hf]=0; W[hf,bi(ch[4]+sd)]=1; dw=(seed(lambda q_,p: q_[0][:4]=='dew'+k)*me)>0; W[dw]=0; W[dw,bi(ch[2]+sd)]=.4; W[dw,bi(ch[3]+sd)]=.6
        E=[f'Ear{i}'+sd for i in (1,2,3)]; e=diffuse(M,seed(lambda k,p: p=='ear')*me,2,.6,keep=seed(lambda k,p: p=='ear' and k[1]>=1)>0); over(np.clip(e,0,1),[bi(x) for x in E],chain_from(s,E,v,C['ear']))
        a=(seed(lambda k,p: p=='eye')>0)&me; W[a]=0; W[a,bi('Eye'+sd)]=1; c=np.array(EY['C'])*[g,1,1]; t=np.zeros(n)
        for i,(k,p) in enumerate(zip(keys,part)):
            if k[0]=='lid':
                for j,rr in zip(M['qk'][i],(k[1],k[1],k[1]+1,k[1]+1)):
                    if me[j]: t[j]=[0,.45,.95,1,1,1][min(rr,5)]
        t[((seed(lambda k,p: k[0]=='lidcap')>0)&me)]=.5;   # the hidden back of the lid follows half way
        u=S01(.5+.5*((np.c_[v[:,0]*g,f,z]-np.array(EY['C']))@eyeaxes(EY)[1])/(EY['R']*.30)); over(t,[bi('LidUp'+sd),bi('LidLow'+sd)],np.c_[u,1-u])
    T=[x for x in s.names if x[:4]=='Tail']; a=seed(lambda k,p: p=='tail'); over(np.clip(diffuse(M,a,3,.7,keep=a>0),0,1),[bi(x) for x in T],chain_from(s,T,v,C['tail']))
    tt=seed(lambda k,p: p=='tailtuft')>0; W[tt]=0; W[tt,bi(T[-1])]=.75; W[tt,bi(T[-2])]=.25
    if 'trunk' in C: nt,wd,top,soft=C['trunk']; T=[f'Trunk{i}' for i in range(1,nt+1)]; tk=seed(lambda k,p: p=='trunk')>0; h=tk*S01((top-z)/soft); tm=np.maximum(diffuse(M,h,3,.6),h); tm[seed(lambda k,p: p in('tusk','mouth'))>0]=0; tm=tm*(1-sheath(mod,v,*C['sheath'])); over(np.clip(tm,0,1),[bi(x) for x in T],chain_from(s,T,v,wd)); W=ease_lip(M,v,W,tk,seed(lambda k,p: k[0]=='face')>0,[bi('Head')]+[bi(x) for x in T],4.2*wd)
    J=C['jaw']; jw=seed(lambda k,p: J['lower'](k)); mg=max(k[2] for k in keys if k[0]=='mouth')+1
    for i,k in enumerate(keys):
        if k[0]=='mouth':
            for j,cj in zip(M['qk'][i],(k[2],k[2]+1,k[2]+1,k[2])): jw[j]=max(jw[j],S01((cj-mg/2+1.5)/3))
    al=((v-P(np.array(J['o'],float)))@nrm(P(np.array(J['ax'],float))))/J['L']; jm=np.where(jw>0,jw,diffuse(M,jw,4,.6,keep=jw>=1))*S01((al+J['soft'][0])/J['soft'][1])
    if 'trunk' in C: jm[tk]=0
    over(np.clip(jm,0,1),[bi('Jaw')],1.); W=np.where(W<1e-4,0,W); return W/W.sum(1,keepdims=True)
