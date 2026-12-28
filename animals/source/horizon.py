"""the viewer's horizon: the same trees as in the renders, all the way round, as a strip picture.
horizon.webp      colour (unlit) with coverage in alpha
horizon_n.webp    direction the leaves face (right, up) and distance haze"""
import bpy,sys,os,math,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import plants
a=sys.argv[sys.argv.index('--')+1:]; W=int(a[0]); spp=int(a[1]); out=a[2]; LO,HI=-1.2,10.8; t0=time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; m,col,ou,N,Lk,sp=plants.leaf_material(lit=False); print('plants',plants.scatter((0,0,1.5),(0,1,0),180,[m],seed=93))
em=N('ShaderNodeEmission'); Lk(em.outputs[0],ou.inputs[0]); g=N('ShaderNodeNewGeometry'); vt=N('ShaderNodeVectorTransform'); vt.vector_type='NORMAL'; vt.convert_from='WORLD'; vt.convert_to='WORLD'; Lk(g.outputs['Normal'],vt.inputs[0])
# frame of the ray: right and up as seen from the middle
cr=N('ShaderNodeVectorMath'); cr.operation='CROSS_PRODUCT'; Lk(g.outputs['Incoming'],cr.inputs[1]); cr.inputs[0].default_value=(0,0,1); nr=N('ShaderNodeVectorMath'); nr.operation='NORMALIZE'; Lk(cr.outputs[0],nr.inputs[0]); dt=N('ShaderNodeVectorMath'); dt.operation='DOT_PRODUCT'; Lk(vt.outputs[0],dt.inputs[0]); Lk(nr.outputs[0],dt.inputs[1]); sx=N('ShaderNodeSeparateXYZ'); Lk(vt.outputs[0],sx.inputs[0])
half=lambda s: (lambda x: (setattr(x,'operation','MULTIPLY_ADD'),x.inputs.__getitem__(1).__setattr__('default_value',.5),x.inputs.__getitem__(2).__setattr__('default_value',.5),Lk(s,x.inputs[0]),x.outputs[0])[-1])(N('ShaderNodeMath'))
cd=N('ShaderNodeCameraData'); mr=N('ShaderNodeMapRange'); mr.inputs[1].default_value=60; mr.inputs[2].default_value=700; Lk(cd.outputs['View Distance'],mr.inputs[0]); cb=N('ShaderNodeCombineXYZ'); Lk(half(dt.outputs['Value']),cb.inputs[0]); Lk(half(sx.outputs[2]),cb.inputs[1]); Lk(mr.outputs[0],cb.inputs[2])
c=bpy.data.cameras.new('c'); o=bpy.data.objects.new('c',c); sc.collection.objects.link(o); sc.camera=o; o.location=(0,0,1.5); o.rotation_euler=(math.pi/2,0,0); c.type='PANO'; c.clip_end=5000
H=c if hasattr(c,'panorama_type') else c.cycles; H.panorama_type='EQUIRECTANGULAR'; H.latitude_min=math.radians(LO); H.latitude_max=math.radians(HI); H.longitude_min=-math.pi; H.longitude_max=math.pi
sc.render.engine='CYCLES'; cy=sc.cycles; cy.use_adaptive_sampling=False; cy.use_denoising=False; cy.max_bounces=0; cy.samples=spp; sc.render.film_transparent=True; sc.render.threads_mode='FIXED'; sc.render.threads=7; sc.render.resolution_x=W; sc.render.resolution_y=round(W*(HI-LO)/360); sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGBA'
for k,(src,vw) in enumerate(((col,'Standard'),(cb.outputs[0],'Raw'))): Lk(src,em.inputs[0]); sc.view_settings.view_transform=vw; em.inputs[1].default_value=1; sc.render.filepath=out+'_%d.png'%k; bpy.ops.render.render(write_still=True); print('pass',k,'%.1f'%(time.time()-t0),flush=True)
