"""final pictures from the exported GLB files: hero.py shot out.png width samples
A field with real grass geometry, sky light, a low sun and a camera with depth of field."""
import bpy,sys,os,math,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mathutils import Vector,Matrix
from animal import kern as K
a=sys.argv[sys.argv.index('--')+1:]; shot,out,W,spp=a[0],os.path.abspath(a[1]),int(a[2]),int(a[3]); t0=time.time()
# key: animals (file, clip, second, x, forward, turn), camera (x,f,z), aim, lens, f-stop, focus object, sun (azimuth, height), aspect, grass
S=dict(
 elephant=dict(who=[('elephant','Walk',.55,0,0,0)],cam=(4.3,8.4,1.55),aim=(.0,.45,1.30),lens=52,fs=4.,sun=(-10,36),asp=.62),
 buffalo=dict(who=[('buffalo','Idle',1.2,0,0,0)],cam=(2.75,4.55,.95),aim=(.08,.12,.80),lens=52,fs=3.2,sun=(-14,36),asp=.62),
 elephant_face=dict(who=[('elephant','Idle',2.4,0,0,0)],cam=(3.45,4.55,1.85),aim=(.16,1.42,1.86),lens=62,fs=4.5,sun=(-2,37),asp=.75),
 buffalo_face=dict(who=[('buffalo','Idle',2.4,0,0,0)],cam=(1.45,3.0,1.22),aim=(.08,1.10,1.17),lens=66,fs=4.,sun=(-14,36),asp=.75),
 trumpet=dict(who=[('elephant','Trumpet',1.35,0,0,0)],cam=(6.1,5.3,1.15),aim=(0,.72,1.62),lens=42,fs=4.5,sun=(2,34),asp=.62),
 graze=dict(who=[('buffalo','Graze',1.3,0,0,0),('elephant','Idle',3.,3.9,-6.6,-95)],cam=(-3.0,3.6,.80),aim=(.55,-.3,.98),lens=40,fs=3.5,sun=(6,35),asp=.56),
 pair=dict(who=[('elephant','Idle',5.2,1.25,-.6,24),('buffalo','Idle',1.2,-1.45,1.0,-10)],cam=(3.3,9.6,1.45),aim=(-.05,.1,1.22),lens=50,fs=5.6,sun=(-38,35),asp=.62),
 side_e=dict(who=[('elephant','Walk',0.,0,0,0)],cam=(9.5,.4,1.5),aim=(0,.4,1.32),lens=60,fs=8.,sun=(62,34),asp=.68),
 side_b=dict(who=[('buffalo','Walk',0.,0,0,0)],cam=(6.6,.1,.9),aim=(0,.1,.80),lens=62,fs=6.,sun=(62,34),asp=.64))[shot]
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; P=lambda x,f,z: Vector((x,-f,z)); feet=[]
for name,clip,sec,x,f,turn in S['who']:
    old=set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=os.path.abspath(f'../{name}/{name}_LOD0.glb')); new=[o for o in bpy.data.objects if o not in old]; arm=next(o for o in new if o.type=='ARMATURE')
    act=next(c for c in bpy.data.actions if c.name.split('.')[0].split('_')[0]==clip and c.get('used') is None); arm.animation_data_create()
    for tr in list(arm.animation_data.nla_tracks): arm.animation_data.nla_tracks.remove(tr)
    arm.animation_data.action=act; arm.animation_data.action_slot=act.slots[0]; fr=sec*sc.render.fps; bpy.context.view_layer.update()
    root=bpy.data.objects.new('place_'+name,None); sc.collection.objects.link(root); top=arm
    while top.parent: top=top.parent
    top.parent=root; root.location=P(x,f,0); root.rotation_euler[2]=math.radians(turn); sc.frame_set(int(fr),subframe=fr%1)
    for o in new:
        if o.type!='MESH': continue
        if not any(m.type=='ARMATURE' for m in o.modifiers): o.hide_render=True; continue   # helper shapes of the importer
        for m in o.material_slots:
            nt=m.material.node_tree; b=next((n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'),None)
            if b and '_Hair' not in m.material.name: b.inputs['Specular IOR Level'].default_value=.42
    dg=bpy.context.evaluated_depsgraph_get()
    for b in arm.pose.bones:
        if b.name[:9] in('FrontFoot','HindFoot_'): feet.append(tuple(root.matrix_world@top.matrix_world.inverted()@Vector((0,0,0))) and tuple((arm.matrix_world@b.head)[:]))
    for c in list(bpy.data.actions):
        if c.get('used') is None: c['used']=1
bpy.context.view_layer.update(); feet=np.array(feet); print('feet',np.round(feet,2).tolist()); cam=P(*S['cam']); aim=P(*S['aim']); fw=(aim-cam).normalized(); fw2=np.array([fw.x,fw.y])/np.hypot(fw.x,fw.y); rt=np.array([-fw2[1],fw2[0]]); rng=np.random.default_rng(5)
# ---- ground: gentle swells, patches of earth, clods
def height(p): return .10*K.fbm(np.c_[p,np.zeros(len(p))].astype(np.float32),.045,3,.5,4)+.030*K.fbm(np.c_[p,np.zeros(len(p))].astype(np.float32),.35,3,.5,5)
def bare(p): return np.clip((K.fbm(np.c_[p,np.zeros(len(p))].astype(np.float32),.22,4,.55,6)-.10)/.35,0,1)
h0=lambda p: height(p)*np.clip((np.min(np.linalg.norm(p[:,None]-feet[None,:,:2],axis=2),1)-.35)/2.,0,1)   # flat where the animals stand
n=420; u=np.linspace(-1,1,n); g=np.sign(u)*np.abs(u)**3.2*400+u*4; X,Y=np.meshgrid(g,g); p=np.c_[X.ravel(),Y.ravel()]; z=h0(p)+.006*K.fbm(np.c_[p,p[:,:1]*0].astype(np.float32),4.,4,.6,8)
me=bpy.data.meshes.new('ground'); i=np.arange(n*n).reshape(n,n); q=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); me.vertices.add(n*n); me.vertices.foreach_set('co',np.c_[p,z].astype(np.float32).ravel()); me.loops.add(q.size); me.loops.foreach_set('vertex_index',q.ravel()); me.polygons.add(len(q)); me.polygons.foreach_set('loop_start',np.arange(len(q))*4); me.polygons.foreach_set('use_smooth',np.ones(len(q),bool)); me.update(); me.validate()
gr=bpy.data.objects.new('ground',me); sc.collection.objects.link(gr); m=bpy.data.materials.new('ground'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes.new; Lk=nt.links.new; b=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value=.95; b.inputs['Specular IOR Level'].default_value=.15; tc=N('ShaderNodeNewGeometry')
def noise(s,d,r=.6): x=N('ShaderNodeTexNoise'); x.inputs['Scale'].default_value=s; x.inputs['Detail'].default_value=d; x.inputs['Roughness'].default_value=r; Lk(tc.outputs['Position'],x.inputs['Vector']); return x.outputs[0]
def ramp(f,*st): x=N('ShaderNodeValToRGB'); [x.color_ramp.elements.new(.5) for _ in st[2:]]; [(setattr(e,'position',s[0]),setattr(e,'color',(*s[1],1))) for e,s in zip(x.color_ramp.elements,st)]; Lk(f,x.inputs[0]); return x.outputs[0]
c1=ramp(noise(9,8,.68),(.32,(.060,.040,.024)),(.50,(.125,.088,.055)),(.70,(.215,.160,.105))); c2=ramp(noise(.55,5),(.38,(.11,.10,.035)),(.62,(.17,.135,.070))); mx=N('ShaderNodeMix'); mx.data_type='RGBA'; mx.inputs[0].default_value=.38; Lk(c1,mx.inputs[6]); Lk(c2,mx.inputs[7]); Lk(mx.outputs[2],b.inputs['Base Color']); bp=N('ShaderNodeBump'); bp.inputs['Distance'].default_value=.03; bp.inputs['Strength'].default_value=.9; Lk(noise(22,9,.72),bp.inputs['Height']); Lk(bp.outputs[0],b.inputs['Normal']); me.materials.append(m)
# ---- grass: tufts of bent blades as real geometry, dense near the camera, thinner far away; pressed down under the feet
def blades(cnt,r0,r1,hh,wid,seg,spread,seed):
    r=np.random.default_rng(seed); ang=math.degrees(math.atan(18/S['lens']))*1.25+4; d=np.sqrt(r.uniform(r0*r0,r1*r1,cnt)); th=np.radians(r.uniform(-ang,ang,cnt)); c=np.array([cam.x,cam.y])+fw2*(d*np.cos(th))[:,None]+rt*(d*np.sin(th))[:,None]; gone=bare(c); near=np.min(np.linalg.norm(c[:,None]-feet[None,:,:2],axis=2),1); lush=.55+.9*np.clip(.5+K.fbm(np.c_[c,c[:,:1]*0].astype(np.float32),.8,3,.5,9),0,1.2); keep=(r.random(cnt)>gone*.97)&(near>.05); c,near,lush=c[keep],near[keep],lush[keep]; k=9; c=np.repeat(c,k,0)+r.normal(0,spread,(len(c)*k,2)); near=np.min(np.linalg.norm(c[:,None]-feet[None,:,:2],axis=2),1); L=np.repeat(lush,k)*hh*r.uniform(.35,1.25,len(c))*np.clip((near-.10)/.25,.12,1); a_=r.uniform(0,2*np.pi,len(c)); lean=r.uniform(.15,1.05,len(c)); D=np.c_[np.cos(a_),np.sin(a_)]; w=wid*r.uniform(.6,1.4,len(c)); S_=np.c_[-D[:,1],D[:,0]]; s=np.linspace(0,1,seg+1); V=np.empty((len(c),seg+1,2,3),np.float32); zg=h0(c)-.004
    for j,t in enumerate(s):
        b_=lean*t*t*.75; xy=c+D*(L*b_)[:,None]; hz=zg+L*t*(1-.30*lean*t); ww=w*(1-t**1.6)*.5+.00008
        for e,sg in enumerate((-1,1)): V[:,j,e,:2]=xy+S_*(ww*sg)[:,None]; V[:,j,e,2]=hz
    base=np.arange(len(c))[:,None]*(2*(seg+1)); qs=np.concatenate([np.stack([base[:,0]+2*j,base[:,0]+2*j+1,base[:,0]+2*j+3,base[:,0]+2*j+2],1) for j in range(seg)]); dry=np.clip(.45+.55*K.fbm(np.c_[c,c[:,:1]*0].astype(np.float32),.5,3,.5,12)+r.normal(0,.28,len(c)),0,1); return V.reshape(-1,3),qs,np.repeat(np.stack([dry,r.random(len(c))],1),2*(seg+1),0),np.tile(np.repeat(s,2),len(c))
near0=max(.35,(aim-cam).length*.12); dist=(aim-cam).length; B=[blades(26000,near0,dist*1.25,.105,.0042,4,.045,1),blades(30000,dist*1.1,dist*3.2,.13,.0080,3,.07,2),blades(26000,dist*3.,dist*9.,.17,.022,2,.15,3),blades(16000,dist*8.,dist*26.,.24,.07,2,.4,4)]
o=0; V=[]; Q=[]; C=[]; T=[]
for v,q,c,t in B: V.append(v); Q.append(q+o); C.append(c); T.append(t); o+=len(v)
V=np.concatenate(V); Q=np.concatenate(Q).astype(np.int32); C=np.concatenate(C); T=np.concatenate(T); me=bpy.data.meshes.new('grass'); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); me.loops.add(Q.size); me.loops.foreach_set('vertex_index',Q.ravel()); me.polygons.add(len(Q)); me.polygons.foreach_set('loop_start',np.arange(len(Q),dtype=np.int32)*4); me.polygons.foreach_set('use_smooth',np.ones(len(Q),bool)); at=me.attributes.new('tone','FLOAT_VECTOR','POINT'); at.data.foreach_set('vector',np.c_[C,T].astype(np.float32).ravel()); me.update(); go=bpy.data.objects.new('grass',me); sc.collection.objects.link(go); print('grass faces',len(Q))
m=bpy.data.materials.new('grass'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes.new; Lk=nt.links.new; ou=next(x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'); b=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'); A=N('ShaderNodeAttribute'); A.attribute_name='tone'; sp=N('ShaderNodeSeparateXYZ'); Lk(A.outputs['Vector'],sp.inputs[0])
g1=ramp(sp.outputs[0],(.15,(.080,.135,.024)),(.55,(.195,.235,.058)),(.95,(.44,.36,.175))); g2=N('ShaderNodeMix'); g2.data_type='RGBA'; g2.blend_type='MULTIPLY'; g2.inputs[0].default_value=1; Lk(g1,g2.inputs[6]); Lk(ramp(sp.outputs[2],(0.,(.45,.42,.38)),(.9,(1.25,1.2,1.05))),g2.inputs[7]); Lk(g2.outputs[2],b.inputs['Base Color']); b.inputs['Roughness'].default_value=.5; b.inputs['Specular IOR Level'].default_value=.35; tl=N('ShaderNodeBsdfTranslucent'); Lk(g2.outputs[2],tl.inputs[0]); ms=N('ShaderNodeMixShader'); ms.inputs[0].default_value=.38; Lk(b.outputs[0],ms.inputs[1]); Lk(tl.outputs[0],ms.inputs[2]); Lk(ms.outputs[0],ou.inputs[0]); me.materials.append(m)
# ---- a forest edge far away, already half lost in the haze
def ridge(r,hh,bump,col,haze,seed):
    th=np.linspace(0,2*np.pi,5200,endpoint=False); e=np.c_[np.cos(th),np.sin(th)]; f=lambda fr,o,sd: K.fbm(np.c_[e*fr,e[:,:1]*0].astype(np.float32),1.,o,.55,sd); top=hh*np.clip(.75+.55*f(3.,3,seed),.15,1.6)+bump*np.abs(f(60.,3,seed+1))*2.2+bump*.5*f(330.,3,seed+2); rr=r*(1+.10*f(2.2,3,seed+3)); rows=9; v=[]
    for k in range(rows): t=k/(rows-1); lump=1-.030*np.sqrt(max(0,1-t))*0+.010*K.fbm(np.c_[e*150,np.full((len(e),1),k*.9)].astype(np.float32),1.,3,.6,seed+5); v.append(np.c_[e*(rr*lump*(1+.02*t))[:,None],top*np.sin(t*np.pi/2)-1.])
    v=np.concatenate(v); m_=len(e); i=np.arange(m_); q=np.concatenate([np.stack([k*m_+i,k*m_+(i+1)%m_,(k+1)*m_+(i+1)%m_,(k+1)*m_+i],1) for k in range(rows-1)]).astype(np.int32); me=bpy.data.meshes.new('ridge'); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.loops.add(q.size); me.loops.foreach_set('vertex_index',q.ravel()); me.polygons.add(len(q)); me.polygons.foreach_set('loop_start',np.arange(len(q),dtype=np.int32)*4); me.update(); ob=bpy.data.objects.new('ridge',me); sc.collection.objects.link(ob); m=bpy.data.materials.new('ridge'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes.new; Lk=nt.links.new; ou=next(x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'); b=next(x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value=1; b.inputs['Specular IOR Level'].default_value=0
    tc=N('ShaderNodeNewGeometry'); nz=N('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=.42; nz.inputs['Detail'].default_value=8; nz.inputs['Roughness'].default_value=.75; Lk(tc.outputs['Position'],nz.inputs['Vector']); r_=N('ShaderNodeValToRGB'); r_.color_ramp.elements[0].position=.36; r_.color_ramp.elements[0].color=(*[c*.35 for c in col],1); r_.color_ramp.elements[1].position=.66; r_.color_ramp.elements[1].color=(*[c*1.6 for c in col],1); Lk(nz.outputs[0],r_.inputs[0]); Lk(r_.outputs[0],b.inputs['Base Color']); bp=N('ShaderNodeBump'); bp.inputs['Distance'].default_value=1.2; Lk(nz.outputs[0],bp.inputs['Height']); Lk(bp.outputs[0],b.inputs['Normal']); em=N('ShaderNodeEmission'); em.inputs[0].default_value=(.50,.56,.62,1); em.inputs[1].default_value=1.35; ms=N('ShaderNodeMixShader'); ms.inputs[0].default_value=haze; Lk(b.outputs[0],ms.inputs[1]); Lk(em.outputs[0],ms.inputs[2]); Lk(ms.outputs[0],ou.inputs[0]); me.materials.append(m)
ridge(385.,44.,.35,(.045,.060,.035),.86,51); ridge(330.,20.,.45,(.040,.060,.028),.74,41)
import plants; print('plants',plants.scatter(cam,fw,math.degrees(math.atan(18/S['lens']))*1.15+6,[plants.leaf_material(air=(.54,.57,.56),strength=1.5,haze=(90.,700.))]))
# ---- light
az,el=(math.radians(x) for x in S['sun']); sd=P(math.sin(az)*math.cos(el),math.cos(az)*math.cos(el),math.sin(el)); w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; nt=w.node_tree; N=nt.nodes.new; Lk=nt.links.new; bg=next(x for x in nt.nodes if x.type=='BACKGROUND'); sky=N('ShaderNodeTexSky'); ty=[i.identifier for i in sky.bl_rna.properties['sky_type'].enum_items]; print('sky',ty); sky.sky_type='MULTIPLE_SCATTERING' if 'MULTIPLE_SCATTERING' in ty else ty[-1]; sky.sun_disc=False; sky.sun_elevation=el; sky.sun_rotation=math.atan2(sd.x,sd.y)
for k,v in dict(air_density=1.,dust_density=2.2,aerosol_density=2.2,ozone_density=1.2,altitude=60).items():
    if hasattr(sky,k): setattr(sky,k,v)
# fair weather clouds: noise on a flat layer overhead, brighter than the sky behind it
tc=N('ShaderNodeTexCoord'); sx=N('ShaderNodeSeparateXYZ'); Lk(tc.outputs['Generated'],sx.inputs[0])
def mth(op,a_,b_=0.): x=N('ShaderNodeMath'); x.operation=op; [Lk(v,x.inputs[i]) if hasattr(v,'links') else setattr(x.inputs[i],'default_value',v) for i,v in enumerate((a_,b_))]; return x.outputs[0]
dz=mth('ADD',mth('MAXIMUM',sx.outputs[2],0.),.16); cv=N('ShaderNodeCombineXYZ'); Lk(mth('DIVIDE',sx.outputs[0],dz),cv.inputs[0]); Lk(mth('DIVIDE',sx.outputs[1],dz),cv.inputs[1]); nz=N('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=.95; nz.inputs['Detail'].default_value=9; nz.inputs['Roughness'].default_value=.56; Lk(cv.outputs[0],nz.inputs['Vector'])
cm=mth('MULTIPLY',ramp(nz.outputs[0],(.50,(0,0,0)),(.66,(1,1,1))),ramp(sx.outputs[2],(.02,(0,0,0)),(.16,(1,1,1)))); bw=N('ShaderNodeRGBToBW'); Lk(sky.outputs[0],bw.inputs[0]); lum=mth('ADD',mth('MULTIPLY',bw.outputs[0],1.6),3.4); cl=N('ShaderNodeCombineXYZ'); Lk(mth('MULTIPLY',lum,1.03),cl.inputs[0]); Lk(lum,cl.inputs[1]); Lk(mth('MULTIPLY',lum,.98),cl.inputs[2]); mk=N('ShaderNodeMix'); mk.data_type='RGBA'; Lk(mth('MULTIPLY',cm,.80),mk.inputs[0]); Lk(sky.outputs[0],mk.inputs[6]); Lk(cl.outputs[0],mk.inputs[7])
Lk(mk.outputs[2],bg.inputs[0]); bg.inputs[1].default_value=.082; ca=math.atan2(S['cam'][0]-S['aim'][0],S['cam'][1]-S['aim'][1]); side=1 if math.sin(az-ca)>0 else -1; ra=ca+math.pi-side*.62; rl=bpy.data.lights.new('rim','SUN'); rl.energy=1.0; rl.color=(.80,.90,1.); rl.angle=.35; ro=bpy.data.objects.new('rim',rl); sc.collection.objects.link(ro); ro.rotation_mode='QUATERNION'; ro.rotation_quaternion=P(math.sin(ra)*.8,math.cos(ra)*.8,.6).to_track_quat('Z','Y')
ld=bpy.data.lights.new('sun','SUN'); ld.energy=7.0; ld.color=(1.,.89,.74); ld.angle=.011; lo=bpy.data.objects.new('sun',ld); sc.collection.objects.link(lo); lo.rotation_mode='QUATERNION'; lo.rotation_quaternion=sd.to_track_quat('Z','Y')
# ---- camera
cd=bpy.data.cameras.new('c'); co=bpy.data.objects.new('c',cd); sc.collection.objects.link(co); sc.camera=co; co.location=cam; co.rotation_mode='QUATERNION'; co.rotation_quaternion=(cam-aim).to_track_quat('Z','Y'); cd.lens=S['lens']; cd.sensor_width=36; cd.clip_end=2000; cd.dof.use_dof=True; cd.dof.focus_distance=S.get('focus',(aim-cam).length*.93); cd.dof.aperture_fstop=S['fs']
sc.render.engine='CYCLES'; cy=sc.cycles; cy.samples=spp; cy.use_adaptive_sampling=True; cy.adaptive_threshold=.012; cy.max_bounces=6; cy.diffuse_bounces=3; cy.transparent_max_bounces=12; cy.use_denoising=True; cy.sample_clamp_indirect=6; sc.render.threads_mode='FIXED'; sc.render.threads=7; sc.render.use_persistent_data=False
sc.render.resolution_x=W; sc.render.resolution_y=int(W*S['asp'])//2*2; sc.view_settings.view_transform='AgX'; sc.view_settings.look=next((l for l in ('AgX - Medium High Contrast','AgX - Base Contrast') if l in [i.identifier for i in sc.view_settings.bl_rna.properties['look'].enum_items]),sc.view_settings.look); sc.view_settings.exposure=-.34; sc.render.image_settings.file_format='PNG'; sc.render.filepath=out; print('scene %.1f'%(time.time()-t0),flush=True); bpy.ops.render.render(write_still=True); print('hero %s %.1f'%(shot,time.time()-t0))
