"""Skeleton, skin weights and pose maths of the dogs and cats. Pose rotations are written about the model's own axes
(x = left, f = forward, z = up) at the bone's head, so 'pitch 10 degrees' means the same thing for every bone."""
import math,numpy as np
from . import kern as K
from .body import LIPQ
from .shape import P,nrm
def eyeaxes(E):
    """directions along and across the slit between the lids of the left eye: towards the nose, up (x,f,z), and the gaze"""
    L=np.array(E['look'],float); L/=np.linalg.norm(L); a=np.array([0,1.,0])-L*L[1]; a/=np.linalg.norm(a); b=np.cross(a,L); b=b if b[2]>0 else -b; t=np.radians(E['tilt']); return a*np.cos(t)+b*np.sin(t),b*np.cos(t)-a*np.sin(t),L
def axrot(ax,deg):
    """rotation matrix in Blender axes about an (x,f,z) axis; positive = right hand rule in (x,f,z) mirrored so that pitch>0 lifts what is in front"""
    a=np.asarray(ax,float); a=P(a/np.linalg.norm(a)); t=np.radians(deg); c,s=np.cos(t),np.sin(t); x,y,z=a; C=1-c
    return np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],[y*x*C+z*s,c+y*y*C,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,c+z*z*C]])
def pitch(d): t=np.radians(d); c,s=math.cos(t),math.sin(t); return np.array([[1.,0,0],[0,c,s],[0,-s,c]])      # nose up
def yaw(d): t=np.radians(d); c,s=math.cos(t),math.sin(t); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])         # to the left
def roll(d): t=np.radians(d); c,s=math.cos(t),math.sin(t); return np.array([[c,0,s],[0,1.,0],[-s,0,c]])       # top leans left
def euler(p=0,y=0,r=0):
    """yaw(y)@pitch(p)@roll(r)"""
    p,y,r=math.radians(p),math.radians(y),math.radians(r); a,b=math.cos(p),math.sin(p); c,s=math.cos(y),math.sin(y); e,f=math.cos(r),math.sin(r); return np.array([[c*e+s*b*f,-s*a,c*f-s*b*e],[s*e-c*b*f,c*a,s*f+c*b*e],[-a*f,-b,a*e]])
def cr(a,b): (x,y,z),(u,v,w)=a.tolist(),b.tolist(); return np.array((y*w-z*v,z*u-x*w,x*v-y*u))      # cross product of two single vectors
def n1(v): return v/max(math.sqrt(v@v),1e-12)
def rotvec(v): 
    a=np.linalg.norm(v); return np.eye(3) if a<1e-12 else axrot(P(np.asarray(v)/a),np.degrees(a))
def to_quat(R):
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; q=[.25*s,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s]
    else:
        i=int(np.argmax(np.diag(R))); j,k=(i+1)%3,(i+2)%3; s=np.sqrt(max(1e-12,1+R[i,i]-R[j,j]-R[k,k]))*2; q=[0,0,0,0]; q[0]=(R[k,j]-R[j,k])/s; q[1+i]=.25*s; q[1+j]=(R[j,i]+R[i,j])/s; q[1+k]=(R[k,i]+R[i,k])/s
    q=np.array(q); return q/np.linalg.norm(q)
def quats(M):
    """to_quat for a whole list of matrices at once"""
    M=np.asarray(M,float); a,b,c,d,e,f,g,h,i=M.reshape(-1,9).T; Q=np.stack([np.stack(x,1) for x in((1+a+e+i,h-f,c-g,d-b),(h-f,1+a-e-i,d+b,c+g),(c-g,d+b,1-a+e-i,h+f),(d-b,c+g,h+f,1-a-e+i))],1)
    q=Q[np.arange(len(M)),np.argmax(np.stack([a+e+i,a-e-i,e-a-i,i-a-e],1),1)]; return q/np.linalg.norm(q,axis=1,keepdims=True)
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
def leg_ik(s,W,H,R,up,lo,hand,foot,target,flex,Rfoot,WB,p0,bend=None,bw=0.,floor=0.):
    """two-bone solve with a soft stop before the leg is straight; returns by how many metres the foot misses: up + (lo with hand bent by flex) reach the ankle target (Blender axes).
    p0: where the middle joint points in the standing animal. It swings with the leg inside the body (WB), so it never jumps, not even upside down; bend, bw: another direction (x,f,z) and how much it counts.
    floor: height the middle joint must keep; where it would go lower, the elbow swings outwards"""
    iu,il,ih,iy=s.i[up],s.i[lo],s.i[hand],s.i[foot]; p=s.par[iu]; base=H[p]+W[p]@(s.head[iu]-s.head[p]); a0=s.head[il]-s.head[iu]; Rh=pitch(flex); b0=(s.head[ih]-s.head[il])+Rh@(s.head[iy]-s.head[ih]); la,lb=math.sqrt(a0@a0),math.sqrt(b0@b0); d=target-base; L=math.sqrt(d@d); x=L/(la+lb); k=.965; x=x if x<k else k+(.9985-k)*(1-np.exp(-(x-k)/(.9985-k))); L2=max(x*(la+lb),abs(la-lb)*1.02); over=abs(L-L2); L=L2; d=n1(d)
    r=n1(s.head[iy]-s.head[iu]); q=WB.T@d; ax=cr(r,q); c=max(float(r@q),-.97); pl=p0*c+cr(ax,p0)+ax*(ax@p0)/(1+c); pl=n1(pl) if bend is None or bw<=0 else n1(n1(pl)*(1-bw)+n1(P(np.array(bend,float)))*bw); pole=WB@pl; pole=n1(pole-d*(pole@d)); ca=min(1.,max(-1.,(la*la+L*L-lb*lb)/(2*la*L))); sa=math.sqrt(1-ca*ca); n_=(floor-base[2]-d[2]*la*ca)/max(la*sa,1e-6)
    if floor>0 and pole[2]<n_: lat=cr(d,pole); lat=lat if (WB.T@lat)[0]*s.head[iu][0]>0 else -lat; g=math.hypot(pole[2],lat[2]); f=math.atan2(lat[2],pole[2])-math.acos(min(1.,max(-1.,n_/max(g,1e-9)))); f=min(max(f if f>-1. else 0.,0.),2.); pole=pole*math.cos(f)+lat*math.sin(f)
    knee=base+d*(la*ca)+pole*(la*sa); tip=base+d*L
    def align(v0,h0,v1,h1): # rotation taking the frame (v0,h0) onto (v1,h1)
        def f(v,h): x=n1(v); z=n1(cr(x,h)); return np.array((x,cr(z,x),z)).T
        return f(v1,h1)@f(v0,h0).T
    side=P(np.array([1.,0,0])); hs=n1(cr(d,pole)); hs=hs if cr(r,p0)@side>0 else -hs; Wu=align(a0,side,knee-base,hs); Wl=align(b0,side,tip-knee,hs)
    R[up]=W[p].T@Wu; R[lo]=Wu.T@Wl; R[hand]=Rh; R[foot]=(Wl@Rh).T@Rfoot; return over
# ---------------------------------------------------------------- bones of a dog or cat
SPINE=('Hips','Spine1','Spine2','Chest','Neck1','Neck2','Head'); FL=('UpperArm','Forearm','Hand','Paw'); HL=('Thigh','Shin','Hock','HindPaw')
def tongue(d):
    """places along the head: root of the tongue, its middle joint, its tip, and the edge of the lower lip"""
    ln=max(d.m,.08); a2=1+ln*(.70 if d.cat else .76); return .92,.92+.54*(a2-.92),a2,(1.06+.84*ln if d.cat else .985+ln+.07*float(np.clip((.5-ln)/.35,0,1)))
def skeleton(d):
    """bones from the landmarks of a breed"""
    p=d.p; t,T,L=d.t,d.T,d.L; r,e=d.fr,d.fs; h=lambda *a: tuple(d.h(*a)); s=Skeleton(); s.add('Root',None,(0,0,0),(0,.15,0)); z=lambda f,k: d.top(f)-k*T
    hp=(0,r+.20*t,z(r+.20*t,.26)); sp=[hp,(0,r+.34*t,z(r+.34*t,.20))]; ce=e-.40*t; a=sp[-1]; m=(0,.5*(a[1]+ce),.5*(a[2]+z(ce,.26))); c=(0,ce,z(ce,.26)); n0=(0,e-.17*t,L+.70*T); n2=np.array(h(0,.20,-.14)); nm=tuple(.5*(np.array(n0)+n2)+d.nd*0)
    s.add('Hips','Root',hp,a); s.add('Spine1','Hips',a,m); s.add('Spine2','Spine1',m,c); s.add('Chest','Spine2',c,n0); s.add('Neck1','Chest',n0,nm); s.add('Neck2','Neck1',nm,tuple(n2)); s.add('Head','Neck2',tuple(n2),h(0,1+d.m,.02)); s.add('Jaw','Head',h(0,.68,-.13),h(0,1+.85*d.m,-.34*p['MD']))
    tc=np.array(d.tailcurve(True))[:,:3]; k=np.linspace(0,len(tc)-1,6); q=[tuple(np.array([np.interp(x,np.arange(len(tc)),tc[:,j]) for j in range(3)])) for x in k]; par='Hips'
    for i in range(5): par=s.add(f'Tail{i+1}',par,q[i],q[i+1])
    from . import ears; pts,_,o,*_=ears.sheet(d); mid=pts[:,3]; E=d.eye; F,Hh=d.F,d.H; ax,upv,L_=eyeaxes(E); k=p['PAW']
    for sd,g in (('_L',1),('_R',-1)):
        m_=lambda q: (g*q[0],q[1],q[2]); s.add('Ear1'+sd,'Head',m_(o),m_(mid[4])); s.add('Ear2'+sd,'Ear1'+sd,m_(mid[4]),m_(mid[8])); C=E['C']; s.add('Eye'+sd,'Head',m_(C),m_(C+L_*E['R']*1.2))
        for n,b in (('LidUp',.35),('LidLow',-.35)): s.add(n+sd,'Head',m_(C),m_(C+(L_+upv*b)*E['R']*1.2))
        j=lambda A: (A[0],A[1],.050*k); s.add('Scapula'+sd,'Chest',m_(F['top']),m_(F['sh'])); par='Scapula'+sd
        for n,a,b in (('UpperArm',F['sh'],F['el']),('Forearm',F['el'],F['wr']),('Hand',F['wr'],j(F['pa'])),('Paw',j(F['pa']),(F['to'][0],F['to'][1],.018*k))): par=s.add(n+sd,par,m_(a),m_(b))
        par='Hips'
        for n,a,b in (('Thigh',Hh['hip'],Hh['kn']),('Shin',Hh['kn'],Hh['ho']),('Hock',Hh['ho'],j(Hh['pa'])),('HindPaw',j(Hh['pa']),(Hh['to'][0],Hh['to'][1],.018*k))): par=s.add(n+sd,par,m_(a),m_(b))
    a0,a1,a2,_=tongue(d); z=lambda a: (-.33*p['MD'] if not d.cat else d.lip[0][2]-.04); s.add('Tongue1','Jaw',h(0,a0,z(a0)),h(0,a1,z(a1))); s.add('Tongue2','Tongue1',h(0,a1,z(a1)),h(0,a2,z(a2)))
    return s.done()
def weights(S):
    """weights of the cage of the average animal; the shared layout makes them fit every breed. S: model.Shared"""
    d=S.t.d; s=skeleton(d); M=S.M; v=S.t.v; n=len(v); W=np.zeros((n,s.n)); bi=lambda k: s.i[k]; q=M['q']; keys=M['keys']; part=M['part']; t=d.t
    def seed(sel): a=np.zeros(n,np.float32); a[q[[i for i,(k,p) in enumerate(zip(keys,part)) if sel(k,p)]].ravel()]=1; return a
    def over(mask,cols,w):
        nonlocal W
        a=np.zeros_like(W); a[:,cols]=w; W=W*(1-mask[:,None])+a*mask[:,None]
    J=[(P(s.head[bi(b)]),P(nrm(nrm(s.tail[bi(a)]-s.head[bi(a)])+nrm(s.tail[bi(b)]-s.head[bi(b)])))) for a,b in zip(SPINE[:-1],SPINE[1:])]; W[:,[bi(k) for k in SPINE]]=chain_w(v,J,[.10*t,.10*t,.10*t,.10*t,.09*t,.10*d.SU/.21*.6])
    inner=seed(lambda k,p: p in('eye','teeth','tongue','mouth') or k[0] in('face','nostril','nosein')); face=S.head*S01((S.a-.30)/.25); over(np.maximum(inner,face*(1-S.ear)),[bi('Head')],1.)
    for sd,g in (('_L',1),('_R',-1)):
        me=(g*v[:,0]>0)*1.; F=d.F; f,z=S.p[:,1],S.p[:,2]; sc=np.exp(-((f-F['sh'][1]+.05*t)/(.13*t))**2-((z-(F['sh'][2]+.08))/(.17))**2)*S01(g*S.p[:,0]/.09)*S.body; over(np.clip(sc*.85,0,1),[bi('Scapula'+sd)],1.)
        for k,ch,wd,it in (('F',FL,(.034,.024,.016),10),('H',HL,(.046,.024,.016),12)):
            # the skin behind the elbow belongs to the trunk: it does not follow a leg that reaches forward
            end=lambda q_,p: p=='sole'+k or q_[0][:5]=='claw'+k or q_[0][:4]=='toe'+k; m0=seed(lambda q_,p: p=='leg'+k or end(q_,p))*me; hold=(seed(lambda q_,p: (p=='leg'+k and q_[1]>=2) or end(q_,p))*me)>0; far=np.clip(diffuse(M,m0,it,.75,keep=hold),0,1); all_=S01(far); far=far*np.where(hold,1,1-S01((F['el'][1]-.030*t-f)/(.085*t))) if k=='F' else far; far=diffuse(M,far,3,.5) if k=='F' else far; names=[c+sd for c in ch]; (over(np.clip(.85*(all_-S01(far)),0,1),[bi('Scapula'+sd)],1.) if k=='F' else 0); over(S01(far),[bi(c) for c in names],chain_from(s,names,v,wd)); cl=(seed(lambda q_,p: q_[0][:5]=='claw'+k or q_[0][:4]=='toe'+k)*me)>0; W[cl]=0; W[cl,bi(ch[3]+sd)]=1
        E=['Ear1'+sd,'Ear2'+sd]; e=diffuse(M,seed(lambda k,p: p=='ear')*me,1,.5,keep=seed(lambda k,p: p=='ear' and k[1]>=1)>0); u=S01((S.t.ear_v-.32)/.36); over(np.clip(e,0,1)*me*S01(S.ear+S.t.ear_v*4+.35*(e>.2)),[bi(x) for x in E],np.c_[1-u,u])
        a=(seed(lambda k,p: p=='eye')>0)&(me>0); W[a]=0; W[a,bi('Eye'+sd)]=1; l=np.zeros(n)
        for i,k in enumerate(keys):
            if k[0]=='lid':
                for j,rr in zip(M['qk'][i],(k[1],k[1],k[1]+1,k[1]+1)):
                    if me[j]: l[j]=[0,.45,.95,1,1,1][min(rr,5)]
        # a lid turns about the line through both corners of the eye: less towards the corners, so that upper and lower lid meet on one curve
        E_=d.eye; A_,B_,L_=eyeaxes(E_); r_=np.c_[v[:,0]*g,f,z]-np.array(E_['C']); ph=np.degrees(np.arctan2(r_@B_,r_@L_)); o1,o2=E_['open'][1],-E_['open'][2]; u=(ph>0)*1.; over(l*np.where(ph>0,np.clip(ph/o1,0,1),np.clip(-ph/o2,0,1)),[bi('LidUp'+sd),bi('LidLow'+sd)],np.c_[u,1-u])
    T=[f'Tail{i}' for i in range(1,6)]; a=seed(lambda k,p: p=='tail'); u=np.clip(.06+.94*S.t.tail_u,0,1)*5-.5; c=np.clip(u,0,3.999); i=np.clip(np.floor(c),0,3).astype(int); tw=np.zeros((n,5)); r_=np.arange(n); fr_=S01((c-i-.15)/.7); tw[r_,i]=1-fr_; tw[r_,i+1]=fr_; off=a<.5; tw[off]=[1,0,0,0,0]; over(np.clip(diffuse(M,a,2,.6,keep=a>0),0,1),[bi(x) for x in T],tw)
    low=lambda k: (k[0]=='face' and k[1]>=LIPQ) or k[0] in('teethD','fangD','tongue'); jw=seed(lambda k,p: low(k)); nm=max(k[2] for k in keys if k[0]=='mouth')+1
    for i,k in enumerate(keys):
        if k[0]=='mouth':
            for j,cj in zip(M['qk'][i],(k[2],k[2]+1,k[2]+1,k[2])): jw[j]=max(jw[j],S01((cj-nm/2+1.0)/2))
    up_=seed(lambda k,p: (k[0]=='face' and k[1]<LIPQ) or k[0] in('teethU','fangU','nostril','nosein','eyeball','lid') or p=='eye')>0; a_,h_=S.a,S.h; lipz=np.interp(a_,[q_[1] for q_ in d.lip][::-1],[q_[2] for q_ in d.lip][::-1]); under=S01((lipz-h_)/.045)*S01((a_-.62)/.30)*(S.head>.5); seedj=np.maximum(jw,under*(~up_)); jm=diffuse(M,seedj,2,.5,keep=(jw>0)|up_); jm[up_]=0; mth=seed(lambda k,p: k[0]=='mouth')>0; jm[mth]=np.maximum(jm[mth],jw[mth]); over(np.clip(jm,0,1),[bi('Jaw')],1.)
    a0,_,a2,_=tongue(d); g_=seed(lambda k,p: p=='tongue'); u=(S.a-a0)/(a2-a0); u1=S01((u-.08)/.26); u2=S01((u-.40)/.28); over((g_>0)*1.,[bi('Jaw'),bi('Tongue1'),bi('Tongue2')],np.c_[1-u1,u1*(1-u2),u1*u2])
    W=np.where(W<1e-3,0,W); W/=W.sum(1,keepdims=True); mi=M['mirror']; m_=[s.i[b[:-2]+('_R' if b[-1]=='L' else '_L')] if b[-2:] in('_L','_R') else i for i,b in enumerate(s.names)]; W=.5*(W+W[mi][:,m_]); W0=S.T.up(W.astype(np.float32),False); return s,top4(W0)
