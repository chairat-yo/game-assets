"""ctypes access to the Rust kernels (source/kern)."""
import ctypes as C, numpy as np, os
_d=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','kern','target','release','kern.dll'))
F=np.float32; I=np.int32
def _p(a): return a.ctypes.data_as(C.c_void_p) if a is not None else None
def _f(a): return np.ascontiguousarray(a,F)
def _i(a): return np.ascontiguousarray(a,I)
Z=C.c_size_t; fl=C.c_float; ci=C.c_int; cu=C.c_uint32
for n in ('edges','adjacency'): getattr(_d,n).restype=Z
def sdf(p,pr):
    p=_f(p); o=np.empty(len(p),F); _d.sdf(_p(p),Z(len(p)),_p(pr[0]),Z(len(pr[0])),_p(pr[1]),Z(len(pr[1])),_p(o)); return o
def project(p,pr,w=None,it=6,maxstep=.05,normals=False):
    p=_f(p).copy(); w=np.ones(len(p),F) if w is None else _f(w); n=np.empty_like(p) if normals else None
    _d.project(_p(p),Z(len(p)),_p(w),_p(pr[0]),Z(len(pr[0])),_p(pr[1]),Z(len(pr[1])),ci(it),fl(maxstep),_p(n)); return (p,n) if normals else p
def fbm(p,freq,octaves=4,gain=.5,seed=1):
    p=_f(p); o=np.empty(len(p),F); _d.fbm(_p(p),Z(len(p)),fl(freq),ci(octaves),fl(gain),cu(seed),_p(o)); return o
def worley(p,freq,seed=1,jitter=1.):
    p=_f(p); o=np.empty((len(p),3),F); _d.worley(_p(p),Z(len(p)),fl(freq),cu(seed),fl(jitter),_p(o)); return o
def cracks(p,d,n,gap,asp=4.,seed=1,jit=1.):
    """crease network whose cells are stretched along d: distance to the nearest crease (m), its strength 0..1, cell number, distance to the next one"""
    p,d,n=_f(p),_f(d),_f(n); a=_f(np.broadcast_to(np.float32(asp),(len(p),)).copy()); o=np.empty((len(p),4),F); _d.cracks(_p(p),_p(d),_p(n),_p(a),Z(len(p)),fl(gap),cu(seed),fl(jit),_p(o)); return o
class Topo:
    """one level of a quad mesh with its edge table"""
    def __init__(s,q,nv):
        s.q=_i(q); s.nv=int(nv); n=len(s.q); ep=np.empty(8*n,I); s.fe=np.empty(4*n,I); s.ne=int(_d.edges(_p(s.q),Z(n),_p(ep),_p(s.fe))); s.ep=ep[:2*s.ne].copy(); s.nq=None
    def up(s,a,smooth=True):
        a=_f(a); one=a.ndim==1; a=a.reshape(len(a),-1); a=np.ascontiguousarray(a); n=len(s.q); nc=a.shape[1]; o=np.empty((s.nv+s.ne+n,nc),F); q=np.empty((4*n,4),I)
        _d.cc(_p(s.q),Z(n),Z(s.nv),_p(s.ep),Z(s.ne),_p(s.fe),_p(a),Z(nc),ci(int(smooth)),_p(o),_p(q)); s.nq=q; return o[:,0] if one else o
class Adj:
    def __init__(s,q,nv):
        q=_i(q); s.nv=nv; s.st=np.empty(nv+1,I); s.nb=np.empty(8*len(q),I); _d.adjacency(_p(q),Z(len(q)),Z(nv),_p(s.st),_p(s.nb))
    def smooth(s,a,w=1.,it=1):
        a=_f(a).copy(); sh=a.shape; a=np.ascontiguousarray(a.reshape(s.nv,-1)); w=_f(np.broadcast_to(np.asarray(w,F),(s.nv,)).copy()); _d.smooth(_p(s.st),_p(s.nb),Z(s.nv),_p(a),Z(a.shape[1]),_p(w),ci(it)); return a.reshape(sh)
    def stripes(s,p,d,lam,ani,h,r=.35,g=0.,it=400,dt=.05):
        p,d=_f(p),_f(d); lam=_f(np.broadcast_to(lam,(s.nv,)).copy()); ani=_f(np.broadcast_to(ani,(s.nv,)).copy()); h=_f(h).copy(); _d.stripes(_p(p),Z(s.nv),_p(s.st),_p(s.nb),_p(d),_p(lam),_p(ani),_p(h),fl(r),fl(g),ci(it),fl(dt)); return h
    def smear(s,p,d,h,power=3.,it=10):
        p,d,h=_f(p),_f(d),_f(h).copy(); _d.smear(_p(p),Z(s.nv),_p(s.st),_p(s.nb),_p(d),_p(h),fl(power),ci(it)); return h
def vnormals(p,q):
    p,q=_f(p),_i(q); o=np.empty_like(p); _d.vnormals(_p(p),Z(len(p)),_p(q),Z(len(q)),_p(o)); return o
def raster(q,lev,buv,mask,a,size,img=None,cov=None):
    q=_i(q); buv=_f(buv); mask=np.ascontiguousarray(mask,np.uint8); a=np.ascontiguousarray(_f(a).reshape(len(a),-1)); nc=a.shape[1]
    if img is None: img=np.zeros((size,size,nc),F); cov=np.zeros((size,size),np.uint8)
    _d.raster(_p(q),Z(len(q)),ci(lev),_p(buv),_p(mask),_p(a),Z(len(a)),Z(nc),Z(size),_p(img),_p(cov)); return img,cov
def raster_tri(uv,a,size):
    uv=_f(uv); a=_f(a); nt=len(uv); nc=a.shape[-1]; img=np.zeros((size,size,nc),F); cov=np.zeros((size,size),np.uint8); _d.raster_tri(_p(uv),_p(a),Z(nt),Z(nc),Z(size),_p(img),_p(cov)); return img,cov
def dilate(img,cov,it=16):
    _d.dilate(_p(img),_p(cov),Z(img.shape[0]),Z(img.shape[2]),ci(it)); return img
def occl(tp,tr,p,n,rays=48,dist=1.,ground=0.,inside=False):
    tp,tr,p,n=_f(tp),_i(tr),_f(p),_f(n); o=np.empty(len(p),F); _d.occl(_p(tp),Z(len(tp)),_p(tr),Z(len(tr)),_p(p),_p(n),Z(len(p)),ci(rays),fl(dist),fl(ground),ci(int(inside)),_p(o)); return o
_d.pack.restype=fl
def pack(uv,isl,res=420):
    """place uv islands in the unit square; returns the new uv (n,4,2)"""
    uv=_f(uv).reshape(-1,4,2); ids,isl=np.unique(isl,return_inverse=True); n=len(ids); o=np.zeros((n,3),F); s=_d.pack(_p(uv),_p(_i(isl)),Z(len(uv)),Z(n),Z(res),_p(o)); assert s>0,'does not fit'; out=np.empty_like(uv)
    for i in range(n):
        m=isl==i; u=uv[m].reshape(-1,2); lo,hi=u.min(0),u.max(0); w,h=np.ceil((hi-lo)*s)+3; p=(u-lo)*s+1; r=int(o[i,0]); x,y=p.T
        q={0:(x,y),1:(h-y,x),2:(w-x,h-y),3:(y,w-x)}[r]; out[m]=((np.stack(q,1)+o[i,1:])/res).reshape(-1,4,2)
    return out
def shot(p,tri,n,cam,w,h,aa=2,rays=4,sun=(-.6,-.9,1.1),col=None,gloss=.05):
    """fast clay picture; returns h,w,4 with the top row first. cam: dict(o,aim,ortho or fov)"""
    from .shape import nrm
    o=np.array(cam['o'],float); f=nrm(np.array(cam['aim'],float)-o); r=nrm(np.cross(f,[0,0,1.])); u=np.cross(r,f); sc=cam['ortho']/2 if 'ortho' in cam else np.tan(np.radians(cam['fov'])/2)
    c=_f(np.r_[o,r,u,f,[sc,float('ortho' in cam)]]); p,tri,n=_f(p),_i(tri),_f(n); out=np.empty((h,w,4),F); col=None if col is None else _f(col)
    _d.shot(_p(p),Z(len(p)),_p(tri),Z(len(tri)),_p(n),_p(col),_p(c),Z(w),Z(h),ci(aa),ci(rays),_p(_f(sun)),fl(gloss),_p(out)); return out
def tris(q): q=np.asarray(q); return np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]]) if q.shape[1]==4 else q
def png(a,path):
    """write h,w,3/4 floats 0..1 (top row first) as PNG with the standard library"""
    import zlib,struct
    a=(np.clip(a,0,1)*255+.5).astype(np.uint8); h,w,c=a.shape; raw=np.concatenate([np.zeros((h,1),np.uint8),a.reshape(h,-1)],1).tobytes(); ch=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(path,'wb').write(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',w,h,8,{1:0,3:2,4:6}[c],0,0,0))+ch(b'IDAT',zlib.compress(raw,3))+ch(b'IEND',b''))
def tdir(t,n,ang=0.):
    t,n=_f(t),_f(n); a=_f(np.broadcast_to(np.asarray(ang,F),(len(t),)).copy()); o=np.empty((len(t),3),F); _d.tdir(_p(t),_p(n),_p(a),Z(len(t)),_p(o)); return o
def bend(im,h,cov,k=1.): _d.bend(_p(im),_p(_f(h)),_p(cov),Z(im.shape[0]),fl(k)); return im
def blur(a,cov,r): a=_f(a).copy(); _d.blur(_p(a),_p(cov),Z(a.shape[0]),Z(r)); return a
def zdist(im,a,cov): o=np.empty(cov.shape,F); _d.zdist(_p(im),_p(_f(a)),_p(cov),Z(cov.shape[0]),_p(o)); return o
def lic(im,d,noise,cov,half): o=np.empty(cov.shape,F); _d.lic(_p(im),_p(_f(d)),_p(_f(noise)),_p(cov),Z(cov.shape[0]),Z(int(half)),_p(o)); return o
