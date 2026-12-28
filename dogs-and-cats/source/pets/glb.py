"""Writes game files (binary glTF 2.0) straight from arrays, using only what the core format allows, so every importer can read them."""
import os
import numpy as np,json,struct
C=np.array([[1,0,0],[0,0,1],[0,-1,0]],np.float64)           # Blender axes -> glTF: x left, y up, z forward
CT={np.dtype(np.float32):5126,np.dtype(np.uint16):5123,np.dtype(np.uint8):5121,np.dtype(np.uint32):5125,np.dtype(np.int16):5122}
I3=np.eye(3)
class Glb:
    def __init__(s,gen='dogs-and-cats generator'): s.b=bytearray(); s.j=dict(asset=dict(version='2.0',generator=gen),scene=0,scenes=[],nodes=[],meshes=[],materials=[],textures=[],images=[],samplers=[dict(magFilter=9729,minFilter=9987,wrapS=10497,wrapT=10497)],accessors=[],bufferViews=[],skins=[],animations=[]); s.ext=set()
    def view(s,data,target=None,stride=None):
        while len(s.b)%4: s.b.append(0)
        v=dict(buffer=0,byteOffset=len(s.b),byteLength=len(data)); s.b+=data
        if target: v['target']=target
        if stride: v['byteStride']=stride
        s.j['bufferViews'].append(v); return len(s.j['bufferViews'])-1
    def acc(s,a,typ,norm=False,target=None,mm=False):
        a=np.ascontiguousarray(a); d=a; st=None; w=a.dtype.itemsize*(a.shape[1] if a.ndim>1 else 1)
        if target==34962 and w%4: d=np.zeros((len(a),-(-w//4)*4//a.dtype.itemsize),a.dtype); d[:,:a.shape[1]]=a; st=d.shape[1]*a.dtype.itemsize
        x=dict(bufferView=s.view(d.tobytes(),target,st),componentType=CT[a.dtype],count=len(a),type=typ)
        if norm: x['normalized']=True
        if mm: b=a.reshape(len(a),-1); x['min']=b.min(0).tolist(); x['max']=b.max(0).tolist()
        s.j['accessors'].append(x); return len(s.j['accessors'])-1
    def index(s,i): i=np.asarray(i).ravel(); return s.acc(i.astype(np.uint16 if i.max()<65535 else np.uint32),'SCALAR',target=34963)
    def image(s,data,name,mime='image/jpeg'): s.j['images'].append(dict(name=name,mimeType=mime,bufferView=s.view(data))); s.j['textures'].append(dict(source=len(s.j['images'])-1,sampler=0)); return len(s.j['textures'])-1
    def material(s,**k): s.j['materials'].append(k); return len(s.j['materials'])-1
    def node(s,**k): s.j['nodes'].append(k); return len(s.j['nodes'])-1
    def geometry(s,v,n,uv,ix,w,scale,color=None):
        """vertex buffers: Blender axes in, glTF axes out; weights as bytes that add up to 255"""
        r=np.floor(w*255+.5).astype(np.int32); r[np.arange(len(r)),r.argmax(1)]+=255-r.sum(1); ix=np.where(r>0,ix,0); u=np.clip(np.c_[uv[:,0],1-uv[:,1]],0,1); a=dict(POSITION=s.acc((v@C.T*scale).astype(np.float32),'VEC3',target=34962,mm=True),NORMAL=s.acc(unit(n@C.T).astype(np.float32),'VEC3',target=34962),TEXCOORD_0=s.acc((u*65535+.5).astype(np.uint16),'VEC2',True,34962),JOINTS_0=s.acc(ix.astype(np.uint8),'VEC4',target=34962),WEIGHTS_0=s.acc(r.astype(np.uint8),'VEC4',True,34962))
        if color is not None: a['COLOR_0']=s.acc((np.clip(np.c_[color,np.ones(len(color))],0,1)*65535+.5).astype(np.uint16),'VEC4',True,34962)
        return a
    def head(s,at,k,v,scale):
        """the same vertex buffers, but only their first k entries (v: the positions of these)"""
        o={}
        for q,i in at.items():
            x=dict(s.j['accessors'][i],count=k)
            if q=='POSITION': b=(v@C.T*scale).astype(np.float32); x['min']=b.min(0).tolist(); x['max']=b.max(0).tolist()
            s.j['accessors'].append(x); o[q]=len(s.j['accessors'])-1
        return o
    def skeleton(s,sk,scale,parent_children):
        """joint nodes in rest pose and the skin"""
        B=np.einsum('ij,bjk->bik',C,sk.B); H=sk.head@C.T*scale; first=len(s.j['nodes']); from .rig import to_quat
        for b,nm in enumerate(sk.names):
            p=sk.par[b]; R=B[b] if p<0 else B[p].T@B[b]; t=H[b] if p<0 else B[p].T@(H[b]-H[p]); q=to_quat(R); s.node(name=nm,translation=[round(float(x),6) for x in t],rotation=[round(float(x),7) for x in (q[1],q[2],q[3],q[0])])
        for b,p in enumerate(sk.par):
            if p>=0: s.j['nodes'][first+p].setdefault('children',[]).append(first+b)
            else: parent_children.append(first+b)
        ibm=np.zeros((sk.n,4,4),np.float32)
        for b in range(sk.n): ibm[b,:3,:3]=B[b].T; ibm[b,:3,3]=-B[b].T@H[b]; ibm[b,3,3]=1
        a=s.acc(ibm.transpose(0,2,1).reshape(sk.n,16),'MAT4'); s.j['skins'].append(dict(joints=list(range(first,first+sk.n)),inverseBindMatrices=a,skeleton=first)); s.first=first; s.home={}; s.step=(0.,'',0.,'');  s.sk=sk; s.B=B; s.scale=scale; s.rest=[np.array(s.j['nodes'][first+b]['translation']) for b in range(sk.n)]; return len(s.j['skins'])-1
    def clip(s,name,frames,fps,tol=.0012):
        """rotations and moves of one clip. Bones that stay put are left out, and so are the frames that a straight line between their
        neighbours gives to within tol (a quarter of a degree); all bones of a clip share one time line and one block of data"""
        from .rig import quats
        sk=s.sk; n=len(frames); q=[]; v=[]; home=[]
        for b,nm in enumerate(sk.names):
            R=[f[0].get(nm) for f in frames]
            if not any(r is not None for r in R): home.append(b)
            else:
                L=(sk.B[sk.par[b]].T if sk.par[b]>=0 else C); Q=quats(L@np.array([I3 if r is None else r for r in R])@sk.B[b]); Q*=np.cumprod(np.r_[1,np.where((Q[1:]*Q[:-1]).sum(1)<0,-1,1)])[:,None]
                c_=2*np.degrees(np.arccos(np.minimum((Q[1:]*Q[:-1]).sum(1),1.))); s.step=max(s.step,(float(c_.max())*fps/60,nm,round(float(c_.argmax())/fps,2),name)) if len(c_) else s.step
                Q=Q[:,[1,2,3,0]]; Q=Q if Q[0]@Q[0]>0 else -Q; still=np.abs(Q-Q[0]).max()<6e-4; rest=np.array(s.j['nodes'][s.first+b]['rotation'])
                if still and min(np.abs(Q[0]-rest).max(),np.abs(Q[0]+rest).max())<6e-4: home.append(b); continue
                q.append((b,Q,still))
            T=[(f[1] or {}).get(nm) for f in frames]
            if any(t is not None and np.abs(t).max()>1e-6 for t in T): L=(sk.B[sk.par[b]].T if sk.par[b]>=0 else C); v.append((b,np.array([s.rest[b]+(0 if t is None else L@np.asarray(t)*s.scale) for t in T],np.float32)))
        X=np.concatenate([Q for _,Q,_ in q]+[V/s.scale*.7 for _,V in v],1); keep=[0]; i=0
        while i<n-1:
            j=i+1
            while j<n-1 and j-i<14:
                u=(np.arange(i+1,j+1)-i)/(j+1-i); e=X[i]*(1-u[:,None])+X[j+1]*u[:,None]-X[i+1:j+1]
                if np.abs(e).max()>tol: break
                j+=1
            keep.append(j); i=j
        keep=np.array(keep); tm=s.acc((keep/fps).astype(np.float32),'SCALAR',mm=True); t2=s.acc(np.array([0,(n-1)/fps],np.float32),'SCALAR',mm=True); ch=[]; sa=[]; blob=b''; at=len(s.j['bufferViews'])
        for path,L in (('rotation',q),('translation',[(b,V,False) for b,V in v])):
            for b,Q,still in L:
                D=Q[[0,-1]] if still else Q[keep]; D=np.round(D*32767).astype(np.int16) if path=='rotation' else D.astype(np.float32); s.j['accessors'].append(dict(bufferView=at,byteOffset=len(blob),componentType=CT[D.dtype],count=len(D),type='VEC4' if path=='rotation' else 'VEC3',**({'normalized':True} if path=='rotation' else {}))); blob+=D.tobytes()
                sa.append(dict(input=t2 if still else tm,output=len(s.j['accessors'])-1)); ch.append(dict(sampler=len(sa)-1,target=dict(node=s.first+b,path=path)))
        assert s.view(blob)==at
        for b in home:
            if sk.names[b]=='Root': continue
            if b not in s.home: s.home[b]=s.acc(np.round(np.array([s.j['nodes'][s.first+b]['rotation']]*2)*32767).astype(np.int16),'VEC4',True)
            sa.append(dict(input=t2,output=s.home[b])); ch.append(dict(sampler=len(sa)-1,target=dict(node=s.first+b,path='rotation')))
        s.j['animations'].append(dict(name=name,channels=ch,samplers=sa)); return len(keep)
    def save(s,path):
        while len(s.b)%4: s.b.append(0)
        s.j['buffers']=[dict(byteLength=len(s.b))]; j={k:v for k,v in s.j.items() if v or k=='scene'}
        if s.ext: j['extensionsUsed']=sorted(s.ext)
        t=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode(); t+=b' '*(-len(t)%4); L=12+8+len(t)+8+len(s.b)
        with open(path+'.part','wb') as f: f.write(struct.pack('<III',0x46546C67,2,L)+struct.pack('<II',len(t),0x4E4F534A)+t+struct.pack('<II',len(s.b),0x004E4942)); f.write(s.b)
        os.replace(path+'.part',path); return L      # never a half written file under the final name
def unit(v): return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
