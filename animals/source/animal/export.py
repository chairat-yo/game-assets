"""Game files of one animal: three levels of detail, skeleton, clips -> GLB, FBX and .blend"""
import bpy,os,json,importlib,numpy as np
from mathutils import Matrix
from . import base,model,rig,kern as K,motion as mo
from .paint import Faces,tris_of
from .shape import P
LOD=3
THAI=dict(elephant='ช้างไทย',buffalo='ควายไทย',elephant_toon='ช้างไทย (การ์ตูน)',buffalo_toon='ควายไทย (การ์ตูน)')
LINE=dict(elephant_toon=((26,30,54),.0085),buffalo_toon=((36,26,42),.0080))     # colour and width (m) of the drawn outline
SOCKET=dict(elephant=(('Seat','Neck',1.18),('TrunkTip','Trunk12',None),('Mouth','Jaw',None)),buffalo=(('Seat','Spine2',.10),('Mouth','Jaw',None)),elephant_toon=(('Seat','Neck',.50),('TrunkTip','Trunk12',None),('Mouth','Jaw',None)),buffalo_toon=(('Seat','Spine2',.02),('Mouth','Jaw',None)))
srgb=lambda c: [((x/255+.055)/1.055)**2.4 if x>10 else x/3294.6 for x in c]
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps=mo.FPS; bpy.context.scene.unit_settings.system='METRIC'
# ---------------------------------------------------------------- skeleton
def armature(name,s,g):
    d=bpy.data.armatures.new(name+'_Rig'); o=bpy.data.objects.new(name+'_Rig',d); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active=o; o.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
    for i,n in enumerate(s.names):
        b=d.edit_bones.new(n); b.head=s.head[i]; b.tail=s.tail[i]; b.align_roll(s.B[i][:,2].tolist())
        if s.par[i]>=0: b.parent=d.edit_bones[s.names[s.par[i]]]
    v=g['v']; out={}
    for n,p,f in SOCKET[name]:
        t=s.tail[s.i[p]]
        if f is not None: m=(np.abs(v[:,0])<.06)&(np.abs(-v[:,1]-f)<.05); t=np.array([0,-f,v[m][:,2].max()])
        b=d.edit_bones.new('Socket_'+n); b.head=t; b.tail=t+np.array([0,-.10,0]); b.align_roll((0,0,1)); b.parent=d.edit_bones[p]; b.use_deform=False; out[n]=['Socket_'+n,[round(float(x),3) for x in (t[0],t[2],-t[1])]]
    bpy.ops.object.mode_set(mode='OBJECT'); E=max(np.abs(np.array(d.bones[n].matrix_local.to_3x3())-s.B[i]).max() for i,n in enumerate(s.names)); assert E<2e-3,'bone axes differ by %.4f'%E
    for b in o.pose.bones: b.rotation_mode='QUATERNION'
    return o,out
def actions(o,s,clips,SP):
    """one action per clip, a key on every frame"""
    from bpy_extras import anim_utils
    o.animation_data_create(); info={}
    for c,(sec,loop,fn,spd) in clips.items():
        F,_=mo.sample(s,SP,fn,sec,loop); n=len(F); a=bpy.data.actions.new(c); a.use_fake_user=True; a.use_frame_range=True; a.frame_start=0; a.frame_end=n-1; a.use_cyclic=bool(loop); sl=a.slots.new(id_type='OBJECT',name=o.name); bag=anim_utils.action_ensure_channelbag_for_slot(a,sl); fr=np.arange(n,dtype=np.float32)
        def curves(b,prop,V):
            for k in range(V.shape[1]):
                fc=bag.fcurves.new(f'pose.bones["{b}"].{prop}',index=k,group_name=b); fc.keyframe_points.add(n); fc.keyframe_points.foreach_set('co',np.stack([fr,V[:,k]],1).ravel()); fc.keyframe_points.foreach_set('interpolation',np.full(n,1,np.int32)); fc.update()
        for i,b in enumerate(s.names):
            B=s.B[i]; R=[f[0].get(b) for f in F]
            if any(r is not None for r in R):
                Q=np.array([rig.to_quat(np.eye(3) if r is None else B.T@r@B) for r in R]); sg=np.cumprod(np.r_[1,np.where((Q[1:]*Q[:-1]).sum(1)<0,-1,1)]); curves(b,'rotation_quaternion',Q*sg[:,None])
            T=[(f[1] or {}).get(b) for f in F]
            if any(t is not None and np.abs(t).max()>1e-7 for t in T): curves(b,'location',np.array([np.zeros(3) if t is None else B.T@np.asarray(t) for t in T]))
        info[c]=dict(seconds=round((n-1)/mo.FPS,4),loop=bool(loop),**({'speed':round(float(spd),3)} if spd else {}))
    return info
# ---------------------------------------------------------------- meshes
def mesh(name,s,v,F,uv,mat,w4,n=None,arm=None):
    """F: Faces; uv per loop; mat per face; n: vertex normals (None = smooth shading)"""
    me=bpy.data.meshes.new(name); nf=len(F.start); cnt=np.diff(np.r_[F.start,len(F.loops)]); me.vertices.add(len(v)); me.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); me.loops.add(len(F.loops)); me.loops.foreach_set('vertex_index',F.loops.astype(np.int32)); me.polygons.add(nf); me.polygons.foreach_set('loop_start',F.start.astype(np.int32)); me.polygons.foreach_set('material_index',np.asarray(mat,np.int32)); me.uv_layers.new(name='UVMap').data.foreach_set('uv',np.asarray(uv,np.float32).ravel()); me.polygons.foreach_set('use_smooth',np.ones(nf,bool)); me.update(calc_edges=True); bad=me.validate(verbose=False); assert not bad,name+': broken faces'
    if n is not None: me.normals_split_custom_set_from_vertices(np.asarray(n,np.float32))
    o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); ix,w=w4; vg=[o.vertex_groups.new(name=b) for b in s.names]
    for k in range(4):
        for b in np.unique(ix[:,k]):
            m=(ix[:,k]==b)&(w[:,k]>0); q=np.round(w[m,k],4); I=np.flatnonzero(m)
            for x in np.unique(q): vg[b].add(I[q==x].tolist(),float(x),'ADD')
    if arm: o.parent=arm; md=o.modifiers.new('Armature','ARMATURE'); md.object=arm
    return o
class Part:
    """one soup of faces with everything per vertex, so that skin, hair and outline end up in one object"""
    def __init__(s,v,q,t,uvq,uvt,mq,mt,w4,n): s.v,s.q,s.t,s.uvq,s.uvt,s.mq,s.mt,s.w4,s.n=v,q,t,uvq,uvt,mq,mt,w4,n
def join(L):
    o=0; q,t,uq,ut,mq,mt=[],[],[],[],[],[]
    for p in L: q.append(p.q+o); t.append(p.t+o); uq.append(p.uvq); ut.append(p.uvt); mq.append(p.mq); mt.append(p.mt); o+=len(p.v)
    c=np.concatenate; F=Faces(c(q),c(t)); return c([p.v for p in L]),F,c([c(uq).reshape(-1,2),c(ut).reshape(-1,2)]),c([c(mq),c(mt)]),(c([p.w4[0] for p in L]),c([p.w4[1] for p in L])),c([p.n for p in L])
E3=np.zeros((0,3),np.int32); U3=np.zeros((0,3,2),np.float32)
def skin_part(v,F,uv,sh,w4,n): nq=len(F.q); uv=np.asarray(uv); return Part(v,F.q,F.t,uv[:4*nq].reshape(-1,4,2),uv[4*nq:].reshape(-1,3,2),sh[:nq],sh[nq:],w4,n)
def hair_part(h,keep,slot,wide=1.):
    """hair cards; keep: share of cards to use per kind"""
    q=h['q']; new=np.r_[True,q[1:,0]!=q[:-1,3]]; card=np.cumsum(new)-1; rn=np.random.default_rng(3).permutation(card.max()+1)/(card.max()+1); k=np.array([keep(x) for x in h['key']]); use=rn[card]<k; q=q[use]
    if not len(q): return None
    ids=np.unique(q); m=np.full(len(h['v']),-1); m[ids]=np.arange(len(ids)); v=h['v'].copy()
    if wide!=1:
        for a,b in ((0,1),(3,2)): i,j=h['q'][:,a],h['q'][:,b]; c=(h['v'][i]+h['v'][j])/2; v[i]=c+(h['v'][i]-c)*wide; v[j]=c+(h['v'][j]-c)*wide
    return Part(v[ids],m[q],E3,h['uv'][q],U3,np.full(len(q),slot),np.zeros(0,int),(h['ix'][ids],h['w'][ids]),h['n'][ids])
def hull_part(v,F,n,uv,w4,width,slot,keep):
    """inverted hull: the skin again, a little larger and inside out, so only its far side is drawn round the silhouette"""
    nq=len(F.q); uv=np.asarray(uv); kq,kt=keep[:nq],keep[nq:]; q,t=F.q[kq],F.t[kt]; ids=np.unique(np.r_[q.ravel(),t.ravel()]); m=np.full(len(v),-1); m[ids]=np.arange(len(ids)); uq=uv[:4*nq].reshape(-1,4,2)[kq]; ut=uv[4*nq:].reshape(-1,3,2)[kt]
    return Part(v[ids]+n[ids]*width[ids,None],m[q][:,::-1],m[t][:,::-1] if len(t) else E3,uq[:,::-1],ut[:,::-1],np.full(len(q),slot),np.full(len(t),slot),(w4[0][ids],w4[1][ids]),-n[ids])
def hollow(v,tr,tv,n):
    """thinner line in tight hollows, where the hull would come out through the other side of the fold"""
    o=K.occl(tv,tr,v+n*.003,n,rays=96,dist=.055,ground=-1.); return np.clip((o-.35)/.45,.12,1).astype(np.float32)
def heat(v,F,m,free,r,steps=3,tol=1e-4):
    """blurs vectors on the skin over a real distance r in metres, the same however dense the mesh is (heat flow in a few implicit steps, solved by conjugate gradients)"""
    E=[]; W=[]; A=np.zeros(len(v)); L=lambda a,b: np.linalg.norm(v[a]-v[b],axis=1)+1e-7
    for f in (F.q,F.t):
        if not len(f): continue
        k=f.shape[1]; g=f[free[f].all(1)]; s=[L(g[:,i],g[:,(i+1)%k]) for i in range(k)]; ar=np.linalg.norm(np.cross(v[g[:,2]]-v[g[:,0]],v[g[:,k-1]]-v[g[:,1]]) if k==4 else np.cross(v[g[:,1]]-v[g[:,0]],v[g[:,2]]-v[g[:,0]]),axis=1)/2
        for i in range(k): E.append(g[:,[i,(i+1)%k]]); W.append(np.minimum(.5*(s[(i+1)%k]+s[i-1])/2/s[i],8.) if k==4 else np.full(len(g),.29)); np.add.at(A,g[:,i],ar/k)
    e=np.concatenate(E); w=np.concatenate(W); on=A>0; N=len(v); D=np.where(on,A,1.); t=r*r/2/steps; a,b=e[:,0],e[:,1]; dg=np.bincount(np.r_[a,b],np.r_[w,w],N); M=(D+t*dg)[:,None]
    def op(x): d=(x[a]-x[b])*w[:,None]; o=D[:,None]*x; return o+t*np.stack([np.bincount(a,d[:,k],N)-np.bincount(b,d[:,k],N) for k in range(3)],1)
    x=m.astype(np.float64).copy()
    for _ in range(steps):
        rhs=D[:,None]*x; q=rhs-op(x); z=q/M; p=z.copy(); rz=(q*z).sum(0); r0=np.sqrt((rhs*rhs/M).sum(0))
        for _ in range(900):
            Ap=op(p); al=rz/np.maximum((p*Ap).sum(0),1e-30); x+=al*p; q-=al*Ap; z=q/M; r1=(q*z).sum(0)
            if (np.sqrt(r1)<tol*r0).all(): break
            p=z+p*(r1/np.maximum(rz,1e-30)); rz=r1
    m=m.astype(np.float64).copy(); m[on]=x[on]; return m
def calm(v,F,n,hold,thin,it,soft=None,lid=None,r=.17):
    """shading normals of a much smoother animal, so that light and shadow of the flat shading meet in one clean curve. hold: parts that keep their own normals and do not take part; thin: ears and hair, smoothed only a little"""
    nq=len(F.q); e=np.concatenate([F.q[:,[0,1]],F.q[:,[1,2]],F.q[:,[2,3]],F.q[:,[3,0]]]+([F.t[:,[0,1]],F.t[:,[1,2]],F.t[:,[2,0]]] if len(F.t) else [])); e=np.unique(np.sort(e,1),axis=0); m=n.astype(np.float64).copy(); N=len(v)
    for free,k_ in ((hold<.5,max(4,it//10)),):
        d=e[free[e[:,0]]&free[e[:,1]]]; a=np.r_[d[:,0],d[:,1]]; b=np.r_[d[:,1],d[:,0]]; c=np.bincount(a,minlength=N); f=np.where(c>0,.62,0.)[:,None]; c=np.maximum(c,1)[:,None]
        for _ in range(k_): m=m*(1-f)+f*np.stack([np.bincount(a,m[b,k],N) for k in range(3)],1)/c
    m=heat(v,F,m,(hold<.5)&(thin<.5),r)
    if lid is not None: # the lids take the light of the skin around them, or the eye gets a ring of its own
        L=(lid>.5)&(hold<.5); fr=(hold<.5)&((thin<.5)|L); d=e[(L[e[:,0]]|L[e[:,1]])&fr[e[:,0]]&fr[e[:,1]]]; a=np.r_[d[:,0],d[:,1]]; b=np.r_[d[:,1],d[:,0]]; k=L[a]; a,b=a[k],b[k]; i,a=np.unique(a,return_inverse=True); c=np.bincount(a)[:,None]
        for _ in range(600): m[i]=np.stack([np.bincount(a,m[b,k_],len(i)) for k_ in range(3)],1)/c
    if soft is not None: # the inside of the mouth on its own, so that light and shade meet in one curve there too
        d=e[(soft[e[:,0]]>.5)&(soft[e[:,1]]>.5)]; a=np.r_[d[:,0],d[:,1]]; b=np.r_[d[:,1],d[:,0]]; c=np.bincount(a,minlength=N); f=np.where(c>0,.62,0.)[:,None]; c=np.maximum(c,1)[:,None]
        for _ in range(max(6,it//6)): m=m*(1-f)+f*np.stack([np.bincount(a,m[b,k],N) for k in range(3)],1)/c
    m/=np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-9); return m.astype(np.float32)
KEEP=('eye','horn','nail','hoof','tusk','mouth'); THIN=('ear','tuft','tailtuft','lid')
def line_width(g,M,up,w0,X):
    """outline width per vertex: thin round eyes, lids, mouth and nails"""
    mod=g['mod']; f=np.ones(len(M['v']),np.float32)
    for k,p in enumerate(M['part']): f[M['q'][k]]=np.minimum(f[M['q'][k]],{'lid':.35,'mouth':.1,'nail':.75,'hoof':.9,'tusk':.85,'tuft':.75,'tailtuft':.85,'horn':.95}.get(p,1.))
    E=P(np.array(mod.EYE['C'],float)); R=mod.EYE['R']
    for sg in (1,-1): d=np.linalg.norm(M['v']-E*[sg,1,1],axis=1)/R; f=np.minimum(f,np.clip((d-1.05)/1.6,.30,1))
    return f*w0
# ---------------------------------------------------------------- materials
def material(name,tex,sheet,toon):
    m=bpy.data.materials.new(f'M_{name}_{sheet}'); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); N=nt.nodes.new; L=nt.links.new; out=N('ShaderNodeOutputMaterial'); b=N('ShaderNodeBsdfPrincipled'); L(b.outputs[0],out.inputs[0]); out.location=(500,0); b.location=(150,0); hair=sheet=='Hair'
    def img(tag,data,y):
        im=bpy.data.images.load(os.path.join(tex,f'T_{name}_{sheet}{tag}')); im.colorspace_settings.name='Non-Color' if data else 'sRGB'; n=N('ShaderNodeTexImage'); n.image=im; n.location=(-550,y); return n
    c=img('.png' if hair else '_BC.jpg',False,300); L(c.outputs[0],b.inputs['Base Color'])
    if hair:
        t=N('ShaderNodeMath'); t.operation='GREATER_THAN'; t.inputs[1].default_value=.42; L(c.outputs[1],t.inputs[0]); L(t.outputs[0],b.inputs['Alpha']); b.inputs['Roughness'].default_value=.62; b.inputs['Specular IOR Level'].default_value=.3; m.use_backface_culling=False; return m
    nm=N('ShaderNodeNormalMap'); nm.location=(-150,-350); L(img('_N.jpg',True,-350).outputs[0],nm.inputs['Color']); L(nm.outputs[0],b.inputs['Normal']); o=img('_ORM.jpg',True,-30); sp=N('ShaderNodeSeparateColor'); sp.location=(-200,-30); L(o.outputs[0],sp.inputs[0]); L(sp.outputs[1],b.inputs['Roughness']); L(sp.outputs[2],b.inputs['Metallic']); m.use_backface_culling=True
    g=bpy.data.node_groups.get('glTF Material Output')
    if g is None: g=bpy.data.node_groups.new('glTF Material Output','ShaderNodeTree'); g.interface.new_socket('Occlusion',in_out='INPUT',socket_type='NodeSocketFloat')
    n=N('ShaderNodeGroup'); n.node_tree=g; n.location=(150,-420); L(sp.outputs[0],n.inputs[0]); return m
def outline_material(name):
    m=bpy.data.materials.new(f'M_{name}_Outline'); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); e=nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value=(*srgb(LINE[name][0]),1); o=nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0],o.inputs[0]); m.use_backface_culling=True; return m
# ---------------------------------------------------------------- all together
def build(name,out):
    clear(); g=model.load(name); s=g['s']; mod=g['mod']; toon=name.endswith('_toon'); arm,sock=armature(name,s,g); tex=os.path.abspath(f'{out}/{name}/textures'); M=g['M']; X=g['X']; import pickle; U=pickle.load(open(base.W+'/'+name+'_dense/meta.pkl','rb'))['U']
    slots=list(mod.SHEETS)+(['Hair'] if g['hair'] is not None else [])+(['Outline'] if toon else []); mats=[outline_material(name) if k=='Outline' else material(name,tex,k,toon) for k in slots]; HS=slots.index('Hair') if 'Hair' in slots else -1; OS=slots.index('Outline') if toon else -1; objs=[]; tri=[]
    nc=len(M['v']); vc=X.levels[1][0][:nc]; qc=M['q']; Fc,uvc,shc,own=model.close_throat(vc,Faces(qc,E3),np.asarray(U['uv'],np.float32).reshape(-1,2),np.asarray(U['sheet'],int)); wc=rig.top4(g['W0']); ncn=model.normals(vc,Fc); show=np.array([p not in('eye','mouth') and k[0]!='lidcap' for p,k in zip(M['part'],M['keys'])]); show=np.r_[show,show[own]]
    lw=line_width(g,M,X.up,LINE[name][1],X) if toon else None
    for l in range(LOD):
        if l==0:
            pk=(lambda K_: np.max([g['mask'](p).astype(np.float32) for p in set(M['part']) if p in K_],0)) if toon else None; L=[skin_part(g['v'],g['faces'],g['uv'],g['sheet'],g['w4'],calm(g['v'],g['faces'],g['n'],pk(KEEP),pk(THIN),420,pk(('mouth',)),pk(('lid',))) if toon else g['n'])]
            if toon: L.append(hull_part(g['v'],g['faces'],g['n'],g['uv'],g['w4'],g['up'](lw)*hollow(g['v'],K.tris(X.levels[1][1]),X.levels[1][0],g['n']),OS,show[g['cf']]))
        else:
            if toon: hc,tc,mc,lc=(np.zeros(nc,np.float32) for _ in range(4)); [x.__setitem__(np.unique(qc[[p in K_ for p in M['part']]]),1) for x,K_ in ((hc,KEEP),(tc,THIN),(mc,('mouth',)),(lc,('lid',)))]
            L=[skin_part(vc,Fc,uvc.reshape(-1,2),shc,wc,calm(vc,Fc,ncn,hc,tc,70,mc,lc) if toon else ncn)]
            if toon: L.append(hull_part(vc,Fc,ncn,uvc.reshape(-1,2),wc,lw*hollow(vc,K.tris(X.levels[1][1]),X.levels[1][0],ncn),OS,show))
        if HS>=0:
            hp=hair_part(g['hair'],(lambda k:1.1) if l==0 else (lambda k: .55 if k!='tail' else .8) if l==1 else (lambda k: .22 if k in('ear','tail','poll') else 0.),HS,(1,1.45,2.3)[l])
            if hp: L.append(hp)
        v,F,uv,mt,w4,n=join(L); o=mesh(f'{name}_LOD{l}',s,v,F,uv,mt,w4,n if l<2 else None,arm); [o.data.materials.append(m) for m in mats]
        if l==2: # collapse edges, keep the hair cards out of it
            md=o.modifiers.new('Less','DECIMATE'); md.ratio=.30; md.use_collapse_triangulate=True; o.modifiers.move(1,0); hv=np.unique(F.loops[np.repeat(mt==HS,np.diff(np.r_[F.start,len(F.loops)]))]) if HS>=0 else np.zeros(0,int)
            if len(hv): vg=o.vertex_groups.new(name='_free'); vg.add(np.setdiff1d(np.arange(len(v)),hv).tolist(),1.,'ADD'); md.vertex_group='_free'
            arm.data.pose_position='REST'; o.modifiers['Armature'].show_viewport=False; dg=bpy.context.evaluated_depsgraph_get(); me=bpy.data.meshes.new_from_object(o.evaluated_get(dg)); old=o.data; o.modifiers.remove(o.modifiers['Less']); o.data=me; me.name=f'{name}_LOD2'; bpy.data.meshes.remove(old); o.modifiers['Armature'].show_viewport=True; arm.data.pose_position='POSE'
            if len(hv): o.vertex_groups.remove(o.vertex_groups['_free'])
            if toon: # take the calm normals over from before the collapse, skin and outline apart
                from mathutils.kdtree import KDTree
                me=o.data; nv=len(me.vertices); co=np.empty(nv*3,np.float32); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); lm=np.repeat(mt,np.diff(np.r_[F.start,len(F.loops)])); mk=np.zeros(len(v),int); mk[F.loops]=lm; q=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('material_index',q); lv=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv); lt=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_total',lt); k2=np.zeros(nv,int); k2[lv]=np.repeat(q,lt); nn=np.zeros((nv,3),np.float32)
                for k in np.unique(k2):
                    ids=np.flatnonzero(mk==k); kd=KDTree(len(ids)); [kd.insert(v[i],j) for j,i in enumerate(ids)]; kd.balance()
                    for i in np.flatnonzero(k2==k): nn[i]=n[ids[kd.find(co[i])[1]]]
                me.normals_split_custom_set_from_vertices(nn)
            for x in o.data.vertices: # collapsing edges adds up weights: back to the four strongest bones
                w=sorted(((g.weight,g.group) for g in x.groups),reverse=True); t=sum(q for q,_ in w[:4]) or 1.
                for q,k in w[4:]: o.vertex_groups[k].remove([x.index])
                for q,k in w[:4]: o.vertex_groups[k].add([x.index],q/t,'REPLACE')
        else:
            md=o.modifiers.new('Tri','TRIANGULATE'); md.quad_method='FIXED'; md.ngon_method='BEAUTY'; o.modifiers.move(1,0); dg=bpy.context.evaluated_depsgraph_get(); o.modifiers['Armature'].show_viewport=False; dg.update(); me=bpy.data.meshes.new_from_object(o.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg); old=o.data; o.modifiers.remove(o.modifiers['Tri']); o.data=me; bpy.data.meshes.remove(old); me.name=o.name; o.modifiers['Armature'].show_viewport=True; assert len(me.vertices)==len(v); me.normals_split_custom_set_from_vertices(np.asarray(n,np.float32))   # set again: triangulating shifts stored normals
        o.data.calc_loop_triangles(); tri.append(len(o.data.loop_triangles)); mi=np.empty(len(o.data.polygons),np.int32); o.data.polygons.foreach_get('material_index',mi); print(o.name,'verts',len(o.data.vertices),'tris',tri[-1],{slots[i]:int((mi==i).sum()) for i in np.unique(mi)},flush=True); objs.append(o)
    from .moves import Mover
    mv=Mover(name,mod,s); clips=actions(arm,s,mv.clips(),mv.SP); arm.animation_data.action=bpy.data.actions['Idle']; arm.animation_data.action_slot=bpy.data.actions['Idle'].slots[0]; v=g['v']
    info=dict(key=name,name=name.replace('_toon',' (cartoon)').capitalize(),thai=THAI[name],style='cel-shaded' if toon else 'realistic',height=round(float(v[:,2].max()),3),length=round(float(np.ptp(v[:,1])),3),width=round(float(np.ptp(v[:,0])),3),tris=tri,bones=len(arm.data.bones),clips=clips,sockets=sock,materials=[m.name for m in mats])
    return arm,objs,info
def write(name,out,arm,objs,info,what='glb,fbx,blend'):
    d=f'{out}/{name}'; os.makedirs(d,exist_ok=True); pics=[i for i in bpy.data.images if i.filepath]; full={i.name:os.path.abspath(bpy.path.abspath(i.filepath)) for i in pics}; sizes={}
    def pick(L): bpy.ops.object.select_all(action='DESELECT'); [x.select_set(True) for x in [arm]+L]; bpy.context.view_layer.objects.active=arm
    if 'glb' in what:
        for l,o in enumerate(objs):
            for i in pics: i.filepath=full[i.name] if l==0 else os.path.abspath(f'{base.W}/{name}_lod/{l}_{os.path.basename(full[i.name])}'); i.reload()
            pick([o]); p=f'{d}/{name}_LOD{l}.glb'; bpy.ops.export_scene.gltf(filepath=os.path.abspath(p),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='ACTIONS',export_force_sampling=True,export_frame_step=1,export_tangents=True,export_yup=True,export_apply=False,export_skins=True,export_image_format='AUTO',export_optimize_animation_size=True,export_def_bones=False,export_materials='EXPORT',export_extras=False,export_vertex_color='NONE',export_reset_pose_bones=True); sizes[os.path.basename(p)]=round(os.path.getsize(p)/1e6,1)
        for i in pics: i.filepath=full[i.name]; i.reload()
    if 'fbx' in what:
        pick(objs); p=f'{d}/{name}.fbx'; bpy.ops.export_scene.fbx(filepath=os.path.abspath(p),use_selection=True,object_types={'ARMATURE','MESH'},apply_scale_options='FBX_SCALE_ALL',axis_forward='-Z',axis_up='Y',add_leaf_bones=False,bake_anim=True,bake_anim_use_all_actions=True,bake_anim_use_nla_strips=False,bake_anim_force_startend_keying=True,bake_anim_simplify_factor=.05,use_tspace=True,use_mesh_modifiers=False,mesh_smooth_type='OFF',path_mode='RELATIVE',use_triangles=False); sizes[os.path.basename(p)]=round(os.path.getsize(p)/1e6,1)
    if 'blend' in what:
        for l,o in enumerate(objs): c=bpy.data.collections.new(f'LOD{l}'); bpy.context.scene.collection.children.link(c); bpy.context.scene.collection.objects.unlink(o); c.objects.link(o); bpy.context.view_layer.layer_collection.children[c.name].hide_viewport=l>0; c.hide_render=l>0
        p=os.path.abspath(f'{d}/{name}.blend'); bpy.ops.wm.save_as_mainfile(filepath=p,compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_as_mainfile(filepath=p,compress=True); sizes[os.path.basename(p)]=round(os.path.getsize(p)/1e6,1)
        for x in (p+'1',): os.path.exists(x) and os.remove(x)
    info['files_mb']=sizes; json.dump(info,open(f'{d}/info.json','w',encoding='utf8'),ensure_ascii=False,indent=1); print(name,sizes,flush=True)
