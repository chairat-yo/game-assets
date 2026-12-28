"""UV layout of the cage: seams are chosen by part, Blender unwraps and packs, results are cached."""
import bpy,bmesh,numpy as np,hashlib,os,pickle,importlib
from . import base,preview as pv,kern as K
def seam_groups(M,mod):
    """island key per face + extra cuts inside an island as a set of vertex pairs"""
    G=[]; g=mod.GROUP
    for k,p,s in zip(M['keys'],M['part'],M['side']): G.append(g(k,p,s))
    return G
def layout(name,rounds=30):
    mod=importlib.import_module('animal.'+name); pr,M,v=base.get(name,rounds); h=hashlib.md5(v.tobytes()+open(__file__,'rb').read()+repr(mod.SHEETS).encode()+mod.uv_version()).hexdigest(); p=os.path.join(base.W,name+'_uv.pkl')
    if os.path.exists(p):
        k,r=pickle.load(open(p,'rb'))
        if k==h: return pr,M,v,r
    q=M['q']; G=seam_groups(M,mod); names=sorted(set(G)); gid=np.array([names.index(x) for x in G]); n=K.vnormals(v,q); E={}
    for f,x in enumerate(q.tolist()):
        for c in range(4): a,b=x[c],x[(c+1)%4]; E.setdefault((min(a,b),max(a,b)),[]).append(f)
    cut={e for e,l in E.items() if len(l)==1 or gid[l[0]]!=gid[l[-1]]}; src=M['src']
    for e,l in E.items():
        if e not in cut and mod.CUT(v[e[0]],v[e[1]],.5*(n[e[0]]+n[e[1]]),G[l[0]],M['mid'][e[0]] and M['mid'][e[1]]): cut.add(e)
    cols=mod.CUTCOL
    for f,k in enumerate(M['keys']):
        for (nm,j) in cols:
            if k[0]==nm and k[2]==j: # the edge at column j of this grid, found through the shared vertices with column j-1
                pass
    byk={}
    for f,(k,s) in enumerate(zip(M['keys'],M['side'])): byk[k,s]=f
    for (nm,j) in cols:
        for s in (0,1):
            r=0
            while ((nm,r,j),s) in byk:
                N=max(kk[0][2] for kk in byk if kk[0][0]==nm)+1; a,b=byk[(nm,r,j),s],byk.get(((nm,r,(j-1)%N),s)); w=set(q[a].tolist())&set(q[b].tolist()) if b is not None else ()
                if len(w)==2: cut.add(tuple(sorted(w)))
                r+=1
    pv.reset(); o=pv.mesh('uv',v,q); me=o.data; ek=np.empty(len(me.edges)*2,np.int32); me.edges.foreach_get('vertices',ek); me.edges.foreach_set('use_seam',[tuple(sorted(e)) in cut for e in ek.reshape(-1,2).tolist()])
    bpy.context.view_layer.objects.active=o; o.select_set(True); me.uv_layers.new(name='UVMap'); out=np.zeros((len(q),4,2),np.float32); sheet=np.array([mod.SHEETS[mod.sheet_of(x)] if False else mod.sheet_of(x) for x in G]); L=me.uv_layers['UVMap'].data
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='MINIMUM_STRETCH',iterations=40,use_subsurf_data=False,margin=.0,correct_aspect=False) if 'MINIMUM_STRETCH' in [i.identifier for i in bpy.ops.uv.unwrap.get_rna_type().properties['method'].enum_items] else bpy.ops.uv.unwrap(method='ANGLE_BASED')
    bpy.ops.object.mode_set(mode='OBJECT'); L=o.data.uv_layers['UVMap'].data; u=np.empty(len(q)*8,np.float32); L.foreach_get('uv',u); u=u.reshape(-1,4,2)
    import time; t0=time.time(); print('unwrapped',np.isfinite(u).all())
    # equal texel density, then the wanted emphasis per island
    a3=lambda P,Q: .5*np.linalg.norm(np.cross(P[Q[:,2]]-P[Q[:,0]],P[Q[:,3]]-P[Q[:,1]]),axis=1); A=a3(v,q); d1,d2=u[:,2]-u[:,0],u[:,3]-u[:,1]; Au=.5*np.abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]); isl=islands(q,E,cut)
    for i in range(isl.max()+1):
        m=isl==i; k=np.sqrt(A[m].sum()/max(Au[m].sum(),1e-12))*mod.uv_scale(G[np.flatnonzero(m)[0]]); u[m]=(u[m]-u[m].reshape(-1,2).mean(0))*k
        # upright: the island's up in the model points up in the picture
        P3=v[q[m]].reshape(-1,3); U2=u[m].reshape(-1,2); c=np.linalg.lstsq(np.c_[P3-P3.mean(0)],U2,rcond=None)[0][2]; th=np.arctan2(c[0],c[1]); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); u[m]=(U2@R.T).reshape(-1,4,2)+np.array([(i%10)*6.,(i//10)*6.])
    for s in range(len(mod.SHEETS)):
        m=sheet==s; out[m]=K.pack(u[m],isl[m])
        print('pack %.1fs'%(time.time()-t0)); x=out[m]; print(mod.SHEETS[s],'uv range',x.min(),x.max(),'filled %.2f'%(.5*np.abs((x[:,2,0]-x[:,0,0])*(x[:,3,1]-x[:,1,1])-(x[:,2,1]-x[:,0,1])*(x[:,3,0]-x[:,1,0])).sum()),'mm per px at 4K %.2f'%(np.sqrt(A[m].sum()/.5/np.abs((x[:,2,0]-x[:,0,0])*(x[:,3,1]-x[:,1,1])-(x[:,2,1]-x[:,0,1])*(x[:,3,0]-x[:,1,0])).sum())/4096*1000))
    r=dict(uv=out,sheet=sheet,group=G,island=isl); pickle.dump((h,r),open(p,'wb')); return pr,M,v,r
def islands(q,E,cut):
    p=list(range(len(q)))
    def f(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for e,l in E.items():
        if e not in cut and len(l)==2: p[f(l[0])]=f(l[1])
    r=np.array([f(i) for i in range(len(q))]); return np.unique(r,return_inverse=True)[1]
