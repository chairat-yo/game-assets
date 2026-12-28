"""Where every texel lies on the animal. Worked out once per species on the average animal and reused by all breeds:
because all share one mesh layout, 'the left cheek' is the same texels on a pug and on a greyhound."""
import numpy as np,os,hashlib
from . import kern as K, body as Bd
from .shape import P,nrm,spline
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,'..','data'); WORK=os.environ.get('PETS_WORK') or os.path.join(HERE,'..','work')
S01=lambda x,a=0.,b=1.: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x,np.float32)-a)/(b-a),0,1))
PARTS=['torso','head','ear','lid','eye','claw','teeth','tongue','mouth','tail','legF','legH','soleF','soleH','toe']
_uv={}
def uvmap(kind):
    if kind not in _uv: _uv[kind]=np.load(os.path.join(DATA,kind+'.npz'))
    return _uv[kind]
def grid(M,name,ax,of=None):
    """column or row number of a grid as a vertex field"""
    a=np.zeros(len(M['v']),np.float32); w=np.zeros_like(a); off=[(0,0),(0,1),(1,1),(1,0)]
    for f,k in enumerate(M['keys']):
        if k[0]==name:
            for c in range(4): i=M['qk'][f,c]; a[i]+=k[1+ax]+off[c][ax]; w[i]+=1
    return a/np.maximum(w,1),w>0
def across(M):
    """place across the ear: -1 at the front edge, 1 at the back edge"""
    a=np.zeros(len(M['v']),np.float32); f=[i for i,k in enumerate(M['keys']) if k[0]=='ear']; n=max(M['keys'][i][2] for i in f)+1; h=n//2-1
    for i in f:
        for c,o in enumerate((0,1,1,0)): j=(M['keys'][i][2]+o)%n; a[M['qk'][i,c]]=(j if j<=h else n-1-j)/h*2-1
    return a
def spread(M,seed,it=4,w=.6): return K.Adj(M['q'],len(M['v'])).smooth(np.asarray(seed,np.float32),w,it)
def part_mask(M,names):
    a=np.zeros(len(M['v']),np.float32); s=np.array([p in names for p in M['part']]); a[M['q'][s].ravel()]=1; return a
def flow(d,M,v,n):
    """direction of growth on every cage vertex (Blender axes): backwards and down over the body, down the legs, from the nose back over the skull, out along ears and tail"""
    q=M['q']; f=-v[:,1]; z=v[:,2]; ax,up=d.ax,d.up; h=part_mask(M,('head','lid','eye','ear')); leg=part_mask(M,('legF','legH','soleF','soleH','claw','toe')); tail=part_mask(M,('tail',)); ear=part_mask(M,('ear',))
    D=np.tile([0,-1.,-.42],(len(v),1)); H=np.outer(np.ones(len(v)),-ax+up*.10)+np.c_[np.sign(v[:,0])*.35,0*f,0*f]; b=spread(M,h,6)[:,None]; D=D*(1-b)+H*b; b=spread(M,leg,5)[:,None]; D=D*(1-b)+np.array([0,-.22,-1.])*b; front=np.clip(-n[:,1],0,1)[:,None]*(1-b); D=D+np.array([0,0,-.9])*front*(1-spread(M,h,3)[:,None])
    c=np.array(d.tailcurve())[:,:3]; T=nrm(np.gradient(c,axis=0)); i=np.argmin(np.linalg.norm(np.c_[v[:,0],f,z][:,None]-c[None],axis=2),1); b=spread(M,tail,1,.3)[:,None]; D=D*(1-b)+T[i]*b; e=np.zeros((len(v),3))
    for f_,k in enumerate(M['keys']):  # along the ear: from one ring to the next
        if k[0]=='ear': a=M['qk'][f_]; e[a]+=P(.5*(v[a[3]]+v[a[2]]-v[a[0]]-v[a[1]]))
    b=ear[:,None]*(np.linalg.norm(e,axis=1,keepdims=True)>0); return P(nrm(D*(1-b)+nrm(e+1e-12)*b))
class Template:
    """the average animal of a species with its fields on the cage"""
    def __init__(s,kind):
        s.kind=kind; s.d=d=Bd.Pet(dict(Bd.DOG if kind=='dog' else Bd.CAT)); s.M,s.v=M,v=Bd.fitted(d); s.n=K.vnormals(v,M['q']); s.D=flow(d,M,v,s.n); s.tail_u,on=grid(M,'tail',0); s.tail_u=s.tail_u/10.; s.tail_j=grid(M,'tail',1)[0]/4.; end=(part_mask(M,('tail',))>0)&~on; s.tail_u[end]=1.; s.tail_j[end]=.5; s.ear_v=grid(M,'ear',0)[0]/8.; s.lid=grid(M,'lid',0)[0]/5.
        s.soft=[S01(spread(M,part_mask(M,a),i,.55),.15,.85) for a,i in ((('head','lid','eye','ear','mouth','teeth','tongue'),7),(('legF','legH','soleF','soleH','claw','toe'),7),(('tail',),2))]+[grid(M,'mouth',0)[0]/4.,M['nose'],M['lipf'],across(M)]
    def level(s,l):
        """mesh after l subdivisions, on the sculpt"""
        v,q=s.v,s.M['q']; w=(1-s.M['pin']).astype(np.float32); T=[]
        for _ in range(l): t=K.Topo(q,len(v)); v=t.up(v); w=t.up(w,False); q=t.nq; v=K.project(v,s.d.pr,w=w,it=3); T.append(t)
        def up(a):
            for t in T: a=t.up(np.asarray(a,np.float32),False)
            return a
        return v,q,up
def put(path,write):
    """write under a private name and rename, so that several processes can share the cache"""
    if os.path.exists(path): return
    t=path+'.%d.tmp'%os.getpid()
    with open(t,'wb') as f: write(f)
    try: os.replace(t,path)
    except OSError: os.remove(t)      # another process was faster
def maps(kind,size):
    """dict of arrays over the covered texels, cached on disk. p: place on the average animal (x,f,z); a,h,x: place on the head in skull units"""
    os.makedirs(WORK,exist_ok=True); src=b''.join(open(os.path.join(HERE,f),'rb').read() for f in ('fields.py','body.py','ears.py','tails.py','cage.py','parts.py'))+open(os.path.join(DATA,kind+'.npz'),'rb').read(); tag=hashlib.md5(src).hexdigest()[:10]; base=os.path.join(WORK,f'{kind}_{size}_{tag}'); keys=['idx','p','n','D','g','m']
    if not os.path.exists(base+'_m.npy'):
        t=Template(kind); v,q,up=t.level(2); n=K.vnormals(v,q); uv=uvmap(kind)['uv'].reshape(-1,8); one=np.ones(len(uv),np.uint8); buf=lambda a: K.raster(q,2,uv,one,np.asarray(a,np.float32),size)
        im,cov=buf(np.c_[v,n]); idx=np.flatnonzero(cov.ravel()).astype(np.int32); take=lambda i: i.reshape(size*size,-1)[idx]; pn=take(im); D=take(buf(up(t.D))[0]); N=nrm(pn[:,3:]); D=nrm(D-N*(D*N).sum(1,keepdims=True)); g=np.concatenate([take(buf(np.c_[up(t.tail_u),up(t.tail_j),up(t.ear_v),up(t.lid)])[0]),take(buf(np.c_[tuple(up(a) for a in t.soft)])[0])],1)
        F=len(uv); pid=np.zeros(F*4,np.float32); G=uvmap(kind)['group']; code=np.array([PARTS.index(x) for x in t.M['part']],float); sub=np.array([1. if g_.startswith(('earF','hid','eyeF')) else 0. for g_ in G]); qq=np.arange(F*4).reshape(-1,4); c4=np.repeat(np.c_[code,sub],4,0); mm,_=K.raster(qq,0,uv,one,c4.astype(np.float32),size); mm=np.round(take(mm)).astype(np.uint8); m=mm[:,0]*2+mm[:,1]
        im2=np.zeros((size*size,6),np.float32); im2[idx]=pn
        for k,a in zip(['im','cov']+keys,(im2.reshape(size,size,6),cov,idx,np.c_[pn[:,0],-pn[:,1],pn[:,2]].astype(np.float32),N.astype(np.float16),D.astype(np.float16),g.astype(np.float32),m)): put(base+f'_{k}.npy',lambda f: np.save(f,a))
    r={k:np.load(base+f'_{k}.npy',mmap_mode='r') for k in keys}; r['base']=base; r['size']=size; return r
