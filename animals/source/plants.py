"""Trees and sugar palms for the background: leaf clumps as real geometry, a few variants, placed as instances."""
import bpy,numpy as np,math
from animal import kern as K
def mesh(name,v,q,n=None,tone=None,mats=(),mi=None):
    """quads (last index -1 = triangle) with optional custom normals and a per-vertex (tone, kind) attribute"""
    q=np.asarray(q,np.int32); m=bpy.data.meshes.new(name); tri=q[:,3]<0; cnt=np.where(tri,3,4); lp=q[q>=0]; m.vertices.add(len(v)); m.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); m.loops.add(len(lp)); m.loops.foreach_set('vertex_index',lp); m.polygons.add(len(q)); m.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(cnt)[:-1]].astype(np.int32))
    if tone is not None: a=m.attributes.new('tone','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',np.asarray(tone,np.float32).ravel())
    for x in mats: m.materials.append(x)
    m.polygons.foreach_set('use_smooth',np.ones(len(q),bool)); m.update()
    if n is not None: m.normals_split_custom_set_from_vertices(np.asarray(n,np.float32))
    return m
def tube(p,r,k=7):
    p=np.asarray(p,float); r=np.broadcast_to(r,(len(p),)); t=np.gradient(p,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True); a=np.cross(t,[.31,.95,.02]); a/=np.linalg.norm(a,axis=1,keepdims=True); b=np.cross(t,a); th=np.arange(k)/k*2*np.pi; v=p[:,None]+(a[:,None]*np.cos(th)[None,:,None]+b[:,None]*np.sin(th)[None,:,None])*np.asarray(r)[:,None,None]; i=np.arange(k); q=np.concatenate([np.stack([j*k+i,j*k+(i+1)%k,(j+1)*k+(i+1)%k,(j+1)*k+i],1) for j in range(len(p)-1)]); return v.reshape(-1,3),q,((v-p[:,None])).reshape(-1,3)
class Bag:
    def __init__(s): s.v=[]; s.q=[]; s.n=[]; s.t=[]; s.k=0
    def add(s,v,q,n,t): n=np.asarray(n,float); n=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); s.v.append(v); s.q.append(np.where(np.asarray(q)<0,-1,np.asarray(q)+s.k)); s.n.append(n); s.t.append(np.broadcast_to(t,(len(v),3))); s.k+=len(v)
    def mesh(s,name,mats): return mesh(name,np.concatenate(s.v),np.concatenate(s.q),np.concatenate(s.n),np.concatenate(s.t),mats)
def unit(a): a=np.asarray(a,float); return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def leaves(b,r,c,pr,m,size,crown,R,others=None,flat=.80,droop=.10):
    """m leaf clumps on the skin of a puff at c with radius pr; crown, R: middle and half axes of the whole crown, for shading"""
    u=r.normal(0,1,(m,3)); u[:,2]+=.35; u=unit(u); p=c+u*(pr*r.uniform(.55,1.12,m))[:,None]*[1,1,flat]
    if others is not None and len(others[0]): k=np.linalg.norm((p[:,None]-others[0][None])/[1,1,flat],axis=2)<others[1][None]*.62; ok=~k.any(1); p,u=p[ok],u[ok]
    m=len(p)
    if not m: return
    nn=unit(u*.75+r.normal(0,.60,(m,3))); a=unit(np.cross(nn,r.normal(0,1,(m,3)))); e=np.cross(nn,a); s=r.uniform(*size,m)[:,None]; d=np.array([0,0,-droop]); v=np.stack([p-a*s*1.35,p-e*s*.55+d*.3,p+a*s*1.35+d,p+e*s*.55+d*.3],1).reshape(-1,3); sm=unit((p-crown)/R); nm=np.repeat(u*.70+sm*.45+nn*.35,4,0)
    depth=np.clip((np.linalg.norm((p-c)/[1,1,flat],axis=1)/pr-.50)*2.,.10,1); lit=np.clip(.42+.45*((p-crown)/(R*1.1))[:,2]+.28*u[:,2],.04,1)*depth; b.add(v,np.arange(4*m).reshape(-1,4),nm,np.repeat(np.stack([r.random(m),lit,np.zeros(m)],1),4,0))
KIND=dict(round=dict(H=(8.,10.5),lobes=(5,8),out=(1.7,2.6),up=(.36,.50),lz=(.52,.88),puff=(.62,1.05),n=(7,11),spread=(1.10,1.10,1.05),flat=.92),
    rain=dict(H=(9.,11.5),lobes=(7,10),out=(3.0,5.2),up=(.30,.36),lz=(.72,.90),puff=(.55,.95),n=(8,12),spread=(1.5,1.5,.42),flat=.60),
    tall=dict(H=(12.,15.),lobes=(7,10),out=(.9,2.1),up=(.46,.55),lz=(.58,.95),trunk=.0165,puff=(.55,.95),n=(6,9),spread=(1.05,1.05,.95),flat=.90),
    mango=dict(H=(6.,7.8),lobes=(6,9),out=(1.3,2.1),up=(.22,.30),lz=(.42,.86),puff=(.65,1.0),n=(7,10),spread=(1.05,1.05,1.0),flat=.95))
def broadleaf(seed,mats,count=13500,kind='round'):
    """a trunk that forks into limbs; every limb carries its own lobe of small leaf puffs, with gaps in between"""
    r=np.random.default_rng(seed); b=Bag(); K_=KIND[kind]; H=r.uniform(*K_['H']); up=r.uniform(*K_['up'])*H; bend=r.normal(0,.045,2)*H; fork=np.array([bend[0]*.5,bend[1]*.5,up]); base=K_.get('trunk',.024)*H; tr=np.array([[0,0,-.4],[bend[0]*.10,bend[1]*.10,up*.45],fork]); v,q,m=tube(tr,[base*1.25,base*.85,base*.72],8); b.add(v,q,m,(r.random(),.35,1)); L=r.integers(*K_['lobes']); az0=r.uniform(0,6.283); C=[]; Rr=[]; lobe=[]
    for k in range(L):
        az=az0+k*2.39996+r.normal(0,.30); o=r.uniform(*K_['out'])*(.45 if k==0 else 1.); z=H*r.uniform(*K_['lz'])*(1.04 if k==0 else 1.); e=np.array([fork[0]+math.cos(az)*o,fork[1]+math.sin(az)*o,z-.5]); mid=fork+(e-fork)*[.42,.42,.62]+r.normal(0,.16,3); v,q,m=tube([fork-[0,0,.15],mid,e],[base*.48,base*.30,base*.12],6); b.add(v,q,m,(r.random(),.30,1)); n=r.integers(*K_['n']); w=np.array(K_['spread'])*r.uniform(.80,1.15); g=r.normal(0,.55,(n,3)); g[:,2]=np.abs(g[:,2])*.9-.15 if kind=='rain' else g[:,2]*1.05+.10; cc=e+g*w+[0,0,.25]; rr=r.uniform(*K_['puff'],n)
        for t in cc[r.permutation(n)[:3]]: v,q,m=tube([mid+(e-mid)*.6,(e+t)/2+r.normal(0,.10,3),t],[base*.14,base*.09,base*.04],4); b.add(v,q,m,(r.random(),.30,1))
        C.append(cc); Rr.append(rr)
    C=np.concatenate(C); Rr=np.concatenate(Rr); crown=(C.min(0)+C.max(0))/2; R=(C.max(0)-C.min(0))/2+Rr.mean(); per=(Rr**2/np.sum(Rr**2)*count).astype(int)
    for k in range(len(C)): o=np.arange(len(C))!=k; near=o&(np.linalg.norm(C-C[k],axis=1)<Rr[k]+Rr); leaves(b,r,C[k],Rr[k],per[k],(.075,.165),crown,R,(C[near],Rr[near]),K_['flat'])
    return b.mesh('tree%d'%seed,mats)
def fan(b,r,s,d,a,R,tone,lit,dead,M=30,half=2.25,droop=.10):
    """one palmyra leaf: stiff blades joined for half their length, free pointed tips; s: where the stalk meets the blade, d: its direction, a: sideways"""
    n=np.cross(d,a); n=n if n[2]>=0 else -n; th=np.linspace(-half,half,M); dt=th[1]-th[0]; dr=np.cos(th)[:,None]*d+np.sin(th)[:,None]*a; pe=-np.sin(th)[:,None]*d+np.cos(th)[:,None]*a; L=R*(1-.22*(np.abs(th)/half)**2)*r.uniform(.93,1.05,M); w=(L*.56*np.tan(dt/2)*1.06)[:,None]; cup=(.10*np.cos(th*.5)**2)[:,None]*n*R; mid=s+dr*(L*.56)[:,None]-cup*.4; tip=s+dr*L[:,None]-cup*0+np.array([0,0,-1.])*(droop*R*r.uniform(.5,1.5,M))[:,None]; v=np.stack([np.broadcast_to(s+d*.02,mid.shape),mid-pe*w,tip,mid+pe*w],1); sg=np.where(np.arange(M)%2,1.,-1.)[:,None]; nn=unit(n+pe*.42*sg+dr*.12); t=np.zeros((M,4,3)); t[...,0]=np.clip(tone+r.normal(0,.10,(M,1)),0,1); t[...,1]=lit*np.array([.62,.92,1.05,.92]); t[...,2]=dead; b.add(v.reshape(-1,3),np.arange(4*M).reshape(-1,4),np.repeat(nn,4,0),t.reshape(-1,3))
def sugar_palm(seed,mats):
    """palmyra (tan tanot): tall ringed trunk, an open round head of separate fans on long stalks, a few dead ones hanging"""
    r=np.random.default_rng(seed); b=Bag(); H=r.uniform(8.5,14.8); lean=r.normal(0,.055,2)*H; wob=r.normal(0,.018,2)*H; z=np.linspace(-.3,H,int(H*3.2)); t=np.clip(z/H,0,1); p=np.c_[lean[0]*t**1.6+wob[0]*np.sin(t*np.pi),lean[1]*t**1.6+wob[1]*np.sin(t*np.pi),z]; v,q,m=tube(p,(.165+.13*np.clip(1-t*4,0,1)**2+.025*np.exp(-((t-.45)/.22)**2))*(1+.05*(np.arange(len(z))%2)),10); b.add(v,q,m,np.repeat(np.c_[r.uniform(.2,.9,len(z)),.55+.25*(np.arange(len(z))%2),np.ones(len(z))],10,0)); top=p[-1]; N=r.integers(25,33)
    for k in range(N):
        u=(k+.5)/N; el=math.asin(np.clip(.985-1.30*u,-1,1))+r.normal(0,.07); az=k*2.39996+r.normal(0,.22); d=np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)]); L=r.uniform(1.15,1.60)*(1-.25*max(0,1-u*5)); sag=np.array([0,0,-.16*L]); s=top+d*L+sag; o=top+[0,0,-.25*u]; v,q,m=tube([o,top+d*L*.5+sag*.2,s],[.045,.030,.022],4); b.add(v,q,m,(r.random(),.65,.25)); d2=unit(d+[0,0,-.22]); up=unit(np.array([0,0,1.])-d2*d2[2]+1e-6); side=np.cross(d2,up); tw=r.normal(0,.55); a=side*math.cos(tw)+up*math.sin(tw); lit=np.clip(.66+.34*math.sin(el),.30,1.); fan(b,r,s,d2,a,r.uniform(.92,1.18),r.uniform(.15,.8),lit,0. if u<.86 else .55,droop=.08+.10*u)
    for k in range(r.integers(5,11)):
        az=r.uniform(0,6.283); d=unit([math.cos(az)*.45,math.sin(az)*.45,-1]); L=r.uniform(.7,1.2); s=top+[0,0,-.35]+np.array([math.cos(az),math.sin(az),0])*.42+d*L*.55; v,q,m=tube([top+[0,0,-.2],top+[math.cos(az)*.40,math.sin(az)*.40,-.35],s],[.035,.03,.02],4); b.add(v,q,m,(r.random(),.5,1)); a=unit(np.cross(d,r.normal(0,1,3))); fan(b,r,s,d,a,r.uniform(.70,.95),r.random(),.62,1.,M=20,half=.95,droop=.12)
    return b.mesh('palm%d'%seed,mats)
def bamboo(seed,mats):
    """a clump of arching canes with drooping sprays"""
    r=np.random.default_rng(seed); b=Bag(); n=r.integers(26,36); P=[]; crown=np.array([0,0,5.]); R=np.array([3.4,3.4,4.5])
    for k in range(n):
        az=r.uniform(0,6.283); o=r.uniform(.05,.75); H=r.uniform(6.,9.5); out=r.uniform(.8,3.2); t=np.linspace(0,1,9); x=o+out*t**2.4; z=H*(t-.20*t**4*(out/2.2)); p=np.c_[x*math.cos(az),x*math.sin(az),z-.2]; v,q,m=tube(p,.045*(1-t*.8),4); b.add(v,q,m,(r.random(),.8,.15)); 
        for tt in np.linspace(.38,1,11): q_=np.array([np.interp(tt,t,p[:,i]) for i in range(3)])+r.normal(0,.16,3); leaves(b,r,q_,r.uniform(.30,.52),24,(.05,.12),crown,R,None,.75,.16)
    return b.mesh('bamboo%d'%seed,mats)
def bush(seed,mats):
    r=np.random.default_rng(seed); b=Bag(); n=r.integers(9,15); c=np.c_[r.normal(0,1.2,n),r.normal(0,1.2,n),r.uniform(.15,1.5,n)]; rr=r.uniform(.45,.85,n); crown=np.array([0,0,.5]); R=np.array([2.2,2.2,1.7])
    for k in range(n): o=np.arange(n)!=k; leaves(b,r,c[k],rr[k],330,(.06,.13),crown,R,(c[o],rr[o]),.85)
    return b.mesh('bush%d'%seed,mats)
def tufts(seed,mats):
    """tall grass and reeds that hide the feet of the trees"""
    r=np.random.default_rng(seed); b=Bag(); m=700; p=np.c_[r.normal(0,1.6,m),r.normal(0,1.0,m),np.zeros(m)]; h=r.uniform(.5,1.5,m)[:,None]; d=r.normal(0,.28,(m,3)); d[:,2]=1; a=unit(np.cross(d,r.normal(0,1,(m,3)))); w=.028; v=np.stack([p-a*w,p+a*w,p+d*h+a*w*.3,p+d*h-a*w*.3],1).reshape(-1,3); t=np.zeros((m,4,3)); t[...,0]=r.uniform(.5,1,(m,1)); t[...,1]=[.25,.25,1.,1.]; t[...,2]=.18; b.add(v,np.arange(4*m).reshape(-1,4),np.broadcast_to([0,-.3,1.],v.shape),t.reshape(-1,3)); return b.mesh('tuft%d'%seed,mats)
def scatter(eye,fwd,half,mats,seed=91,ground=lambda p: np.zeros(len(p)),far=1.):
    """a loose forest edge 95 to 260 m away, thicker in places, sugar palms on the field dykes in front of it. half: half angle in degrees"""
    r=np.random.default_rng(seed); T=[broadleaf(100+k,mats,kind=x) for k,x in enumerate(('round','rain','mango','tall','round','mango','rain','round'))]+[bamboo(150,mats),bamboo(151,mats)]; Pm=[sugar_palm(200+k,mats) for k in range(7)]; B=[bush(300+k,mats) for k in range(4)]; G=[tufts(400+k,mats) for k in range(2)]; col=bpy.data.collections.new('plants'); bpy.context.scene.collection.children.link(col); fw=np.asarray(fwd,float)[:2]; fw/=np.linalg.norm(fw); rt=np.array([-fw[1],fw[0]]); out=0
    def put(ms,p,s,z=0.):
        nonlocal out
        o=bpy.data.objects.new('p',ms); o.location=(p[0],p[1],z); o.rotation_euler=(r.normal(0,.03),r.normal(0,.03),r.uniform(0,6.283)); o.scale=(s*r.uniform(.9,1.1),s*r.uniform(.9,1.1),s); col.objects.link(o); out+=1
    def spot(n,a,b): th=np.radians(r.uniform(-half,half,n)); d=np.sqrt(r.uniform(a*a,b*b,n)); return np.asarray(eye)[:2]+fw*(d*np.cos(th))[:,None]+rt*(d*np.sin(th))[:,None]
    k=half/180; TP=np.array([1.2,.7,1.3,.55,1.2,1.3,.5,1.2,.8,.8]); TP/=TP.sum()
    for p in spot(int(2600*k),120*far,300*far):
        g=K.fbm(np.array([[p[0],p[1],0]],np.float32),.016,3,.5,77)[0]+.10
        if g>-.05: put(T[r.choice(len(T),p=TP)],p,r.uniform(.72,1.30)*np.clip(.75+g*1.2,.6,1.3),-.3)
    for p in spot(int(2900*k),112*far,215*far):
        g=K.fbm(np.array([[p[0],p[1],0]],np.float32),.016,3,.5,77)[0]+.10
        if g>-.16: put(B[r.integers(4)],p,r.uniform(.7,1.7),-.2)
    for p in spot(int(420*k),104*far,160*far): put(G[r.integers(2)],p,r.uniform(.8,1.6),-.05)
    c=spot(int(40*k)+3,96*far,190*far)
    for p in c:
        for j in range(r.integers(1,5)): put(Pm[r.integers(7)],p+r.normal(0,6.5,2),r.uniform(.80,1.12),-.2)
    return out
def leaf_material(lit=True,haze=(140.,900.),air=(.50,.56,.62),strength=.62):
    """leaf and bark colours; lit=False gives flat pictures for the viewer (colour, then normal and distance)"""
    m=bpy.data.materials.new('leaf'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes.new; Lk=nt.links.new; ou=next(x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'); b=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'); A=N('ShaderNodeAttribute'); A.attribute_name='tone'; sp=N('ShaderNodeSeparateXYZ'); Lk(A.outputs['Vector'],sp.inputs[0]); oi=N('ShaderNodeObjectInfo')
    def ramp(f,*st): x=N('ShaderNodeValToRGB'); [x.color_ramp.elements.new(.5) for _ in st[2:]]; [(setattr(e,'position',s[0]),setattr(e,'color',(*s[1],1))) for e,s in zip(x.color_ramp.elements,st)]; Lk(f,x.inputs[0]); return x.outputs[0]
    def mul(a,c): x=N('ShaderNodeMix'); x.data_type='RGBA'; x.blend_type='MULTIPLY'; x.inputs[0].default_value=1; Lk(a,x.inputs[6]); Lk(c,x.inputs[7]); return x.outputs[2]
    leaf=mul(mul(ramp(sp.outputs[0],(0.,(.036,.058,.017)),(.7,(.072,.098,.030)),(1.,(.128,.138,.050))),ramp(oi.outputs['Random'],(0.,(.75,.95,.85)),(.5,(1.,1.,1.)),(1.,(1.30,1.08,.72)))),ramp(sp.outputs[1],(0.,(.16,.17,.20)),(.85,(1.12,1.12,1.02)))); mx=N('ShaderNodeMix'); mx.data_type='RGBA'; Lk(sp.outputs[2],mx.inputs[0]); Lk(leaf,mx.inputs[6]); mx.inputs[7].default_value=(.105,.085,.062,1); col=mx.outputs[2]
    if not lit: return m,col,ou,N,Lk,sp
    Lk(col,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.55; b.inputs['Specular IOR Level'].default_value=.25; tl=N('ShaderNodeBsdfTranslucent'); Lk(col,tl.inputs[0]); m1=N('ShaderNodeMixShader'); m1.inputs[0].default_value=.30; Lk(b.outputs[0],m1.inputs[1]); Lk(tl.outputs[0],m1.inputs[2]); cd=N('ShaderNodeCameraData'); mr=N('ShaderNodeMapRange'); mr.inputs[1].default_value=haze[0]*.35; mr.inputs[2].default_value=haze[1]; mr.inputs[3].default_value=0; mr.inputs[4].default_value=1; Lk(cd.outputs['View Distance'],mr.inputs[0]); em=N('ShaderNodeEmission'); em.inputs[0].default_value=(*air,1); em.inputs[1].default_value=strength; m2=N('ShaderNodeMixShader'); Lk(mr.outputs[0],m2.inputs[0]); Lk(m1.outputs[0],m2.inputs[1]); Lk(em.outputs[0],m2.inputs[2]); Lk(m2.outputs[0],ou.inputs[0]); return m
