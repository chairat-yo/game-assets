"""Lays out the shared UV map of a species once, in Blender. Result: data/dog.npz, data/cat.npz. Usage: ./blender.sh uvmap.py dog cat"""
import bpy,sys,numpy as np,os,time
from pets import body as Bd,kern as K
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data'); os.makedirs(OUT,exist_ok=True)
def group(k,part,side):
    n,r,j=k; S='LR'[side]
    if part=='ear': return ('earB' if n=='ear' and j<7 else 'earF')+S      # back and rim edge / open side
    if part=='eye': return ('eyeB' if n=='eyeball0' or (n=='eyeball' and r<2) else 'eyeF')+S
    if n=='lidcap' or n in('nostril','nosein'): return 'hid'+n+S
    if part in('head','lid'): return 'head'
    if part in('legF','legH','soleF','soleH','claw','teeth','toe'): return n+S if part in('claw','teeth','toe') else part+S
    return part
SCALE=dict(toeF=1.0,toeH=1.0,head=1.75,earB=1.25,earF=1.25,eyeF=2.4,eyeB=.5,hidl=.3,hidn=.8,legF=1.05,legH=1.0,sole=.55,claw=1.1,teet=1.2,tong=.9,mout=.55,tail=.9,tors=1.)
COL=dict(**{f'toe{l}{i}':6 for l in 'FH' for i in range(4)},legF=8,legH=9,clawF0=2,clawF1=2,clawF2=2,clawF3=2,clawH0=2,clawH1=2,clawH2=2,clawH3=2,teethU=2,teethD=2,fangU=2,fangD=2)
def cut(a,b,n,g):
    z=.5*(a[2]+b[2])
    if g=='torso': return n[2]<-.02 or n[1]>.55 or (n[1]<-.45 and n[2]<.35)
    if g=='head': return n[2]<-.15
    if g=='tail': return n[1]*0+True if False else n[2]<0
    if g in('mouth','tongue'): return n[2]>0
    return False
def layout(kind):
    d=Bd.Pet(dict(Bd.DOG if kind=='dog' else Bd.CAT)); M,v=Bd.fitted(d); q=M['q']; G=[group(k,p,s) for k,p,s in zip(M['keys'],M['part'],M['side'])]; names=sorted(set(G)); gid=np.array([names.index(x) for x in G]); n=K.vnormals(v,q); E={}
    for f,x in enumerate(q.tolist()):
        for c in range(4): a,b=x[c],x[(c+1)%4]; E.setdefault((min(a,b),max(a,b)),[]).append(f)
    C={e for e,l in E.items() if len(l)==1 or gid[l[0]]!=gid[l[-1]]}; tr=[k[1] for k in M['keys']]
    for e,l in E.items():
        if e not in C and M['mid'][e[0]] and M['mid'][e[1]]:
            g=G[l[0]]
            if g=='tail': # underside of the tail: the last column
                if M['keys'][l[0]][0]=='tail' and M['keys'][l[0]][2]==3: C.add(e)
            elif cut(v[e[0]],v[e[1]],.5*(n[e[0]]+n[e[1]]),g): C.add(e)
    byk={(k,s):f for f,(k,s) in enumerate(zip(M['keys'],M['side']))}
    for nm,j in COL.items():
        for s in (0,1):
            r=0
            while ((nm,r,j),s) in byk:
                w=set(q[byk[(nm,r,j),s]].tolist())&set(q[byk[(nm,r,j-1),s]].tolist())
                if len(w)==2: C.add(tuple(sorted(w)))
                r+=1
    bpy.ops.wm.read_factory_settings(use_empty=True); me=bpy.data.meshes.new('u'); me.from_pydata(v.tolist(),[],q.tolist()); o=bpy.data.objects.new('u',me); bpy.context.scene.collection.objects.link(o); ek=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ek); me.edges.foreach_set('use_seam',[tuple(sorted(e)) in C for e in ek.reshape(-1,2).tolist()])
    bpy.context.view_layer.objects.active=o; o.select_set(True); me.uv_layers.new(name='UVMap'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.object.mode_set(mode='OBJECT')
    def flat(method,**k):
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method=method,margin=0,correct_aspect=False,**k); bpy.ops.object.mode_set(mode='OBJECT'); u=np.empty(len(q)*8,np.float32); o.data.uv_layers['UVMap'].data.foreach_get('uv',u); u=u.reshape(-1,4,2); A=.5*((u[:,2,0]-u[:,0,0])*(u[:,3,1]-u[:,1,1])-(u[:,2,1]-u[:,0,1])*(u[:,3,0]-u[:,1,0])); return u,[g for i,g in enumerate(names) if not np.isfinite(A[gid==i]).all() or np.abs(A[gid==i]).sum()<1e-9 or min((A[gid==i]>0).mean(),(A[gid==i]<0).mean())>.02*(g in('head','torso','legFL','legHL','tail'))+.5*(g not in('head','torso','legFL','legHL','tail'))]
    for way in (('MINIMUM_STRETCH',dict(iterations=60,use_subsurf_data=False)),('ANGLE_BASED',{}),('CONFORMAL',{})):
        u,bad=flat(way[0],**way[1]); print(kind,way[0],'bad parts:',bad)
        if not bad: break
    assert not bad,'no way to flatten '+str(bad)
    p=list(range(len(q)))
    def find(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for e,l in E.items():
        if e not in C and len(l)==2: p[find(l[0])]=find(l[1])
    isl=np.unique([find(i) for i in range(len(q))],return_inverse=True)[1]; a3=.5*np.linalg.norm(np.cross(v[q[:,2]]-v[q[:,0]],v[q[:,3]]-v[q[:,1]]),axis=1); ar=lambda u: .5*np.abs((u[:,2,0]-u[:,0,0])*(u[:,3,1]-u[:,1,1])-(u[:,2,1]-u[:,0,1])*(u[:,3,0]-u[:,1,0])); Au=ar(u)
    for i in range(isl.max()+1):
        m=isl==i; g=G[np.flatnonzero(m)[0]]; k=np.sqrt(a3[m].sum()/max(Au[m].sum(),1e-12))*SCALE.get(g[:4],1.); u[m]=(u[m]-u[m].reshape(-1,2).mean(0))*k; P3=v[q[m]].reshape(-1,3); U2=u[m].reshape(-1,2); c=np.linalg.lstsq(np.c_[P3-P3.mean(0)],U2,rcond=None)[0][2]; th=np.arctan2(c[0],c[1]); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); u[m]=(U2@R.T).reshape(-1,4,2)
    t=time.time(); uv=K.pack(u,isl,res=520); print(kind,'islands',isl.max()+1,'filled %.2f'%ar(uv).sum(),'%.1fs'%(time.time()-t),{g:round(float(np.sqrt(ar(uv)[gid==i].sum()/a3[gid==i].sum())*2048),0) for i,g in enumerate(names) if g[:4] in('head','tors','legF','earB','tail')})
    np.savez_compressed(os.path.join(OUT,kind+'.npz'),uv=uv.astype(np.float32),isl=isl.astype(np.int16),v=v.astype(np.float32),q=q.astype(np.int32),group=np.array(G)); return uv,G
if __name__=='__main__':
    for k in sys.argv[sys.argv.index('--')+1:]: layout(k)
