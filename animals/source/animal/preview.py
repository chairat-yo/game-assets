"""Quick renders while modelling."""
import bpy, numpy as np, math, os
from mathutils import Vector as V
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
def mesh(name,v,q,mat=None,smooth=True,uv=None):
    me=bpy.data.meshes.new(name); v=np.asarray(v,np.float32); fc=hasattr(q,'loops'); q=q if fc else np.asarray(q,np.int32); lp,st=(q.loops,q.start) if fc else (q.ravel(),np.arange(0,q.size,q.shape[1],dtype=np.int32)); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel()); me.loops.add(len(lp)); me.loops.foreach_set('vertex_index',lp.astype(np.int32)); me.polygons.add(len(q)); me.polygons.foreach_set('loop_start',st)
    if uv is not None: l=me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',np.asarray(uv,np.float32).ravel())
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.full(len(q),smooth)); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    if mat: me.materials.append(mat)
    return o
def clay(col=(.36,.33,.3),rough=.6,name='clay'):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(*col,1); b.inputs['Roughness'].default_value=rough; return m
def lights(scale=3.,key=(-.6,-.9,1.1),world=.35):
    s=bpy.context.scene; w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; bg=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND'); bg.inputs[0].default_value=(.62,.68,.78,1); bg.inputs[1].default_value=world
    for d,e,a in ((key,3.2,.15),((1.1,.5,.5),.7,.4)):
        l=bpy.data.lights.new('sun','SUN'); l.energy=e; l.angle=a; o=bpy.data.objects.new('sun',l); s.collection.objects.link(o); o.rotation_euler=(-V(d)).to_track_quat('-Z','Y').to_euler()
def daylight(sun=(-.75,-.75,.95),energy=4.2,sky=.55):
    """late morning sun with a soft blue sky, the light of the reference photos"""
    s=bpy.context.scene; w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; bg=next(n for n in w.node_tree.nodes if n.type=='BACKGROUND'); bg.inputs[0].default_value=(.55,.68,.92,1); bg.inputs[1].default_value=sky
    l=bpy.data.lights.new('sun','SUN'); l.energy=energy; l.angle=.02; l.color=(1,.93,.82); o=bpy.data.objects.new('sun',l); s.collection.objects.link(o); o.rotation_euler=(-V(sun)).to_track_quat('-Z','Y').to_euler()
def floor(z=0,col=(.3,.3,.3)):
    return mesh('floor',[(-40,-40,z),(40,-40,z),(40,40,z),(-40,40,z)],[(0,1,2,3)],clay(col,.9,'floor'))
def cam(d,aim,dist=None,ortho=None,lens=70):
    c=bpy.data.objects.get('cam') or bpy.data.objects.new('cam',bpy.data.cameras.new('cam')); s=bpy.context.scene
    if c.name not in s.collection.objects: s.collection.objects.link(c)
    d=V(d).normalized(); c.location=V(aim)+d*(dist or 12); c.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); c.data.type='ORTHO' if ortho else 'PERSP'; c.data.lens=lens; c.data.clip_end=200; c.data.clip_start=.01
    if ortho: c.data.ortho_scale=ortho
    s.camera=c; return c
def render(path,w=640,h=640,spp=12,engine='CYCLES',film=False):
    s=bpy.context.scene
    if engine=='CYCLES':
        import addon_utils; addon_utils.enable('cycles'); s.render.engine=engine; s.cycles.samples=spp; s.cycles.use_denoising=True; s.cycles.max_bounces=4; s.render.use_persistent_data=True
        s.render.threads_mode='FIXED'; s.render.threads=7
    else: s.render.engine=engine
    s.view_settings.view_transform='AgX'; s.render.film_transparent=film
    s.render.resolution_x=w; s.render.resolution_y=h; s.render.resolution_percentage=100; s.render.filepath=os.path.abspath(path); s.render.image_settings.file_format='PNG'; bpy.ops.render.render(write_still=True)
def sheet(paths,out,cols=None,w=None):
    """join pictures with numpy + Blender images"""
    ims=[]
    for p in paths:
        i=bpy.data.images.load(os.path.abspath(p),check_existing=False); W,H=i.size; a=np.empty(W*H*4,np.float32); i.pixels.foreach_get(a); ims.append(a.reshape(H,W,4)); bpy.data.images.remove(i)
    cols=cols or len(ims); H=max(a.shape[0] for a in ims); W=max(a.shape[1] for a in ims); rows=math.ceil(len(ims)/cols); o=np.ones((rows*H,cols*W,4),np.float32)
    for k,a in enumerate(ims): r,c=divmod(k,cols); y=(rows-1-r)*H; o[y:y+a.shape[0],c*W:c*W+a.shape[1]]=a
    save(o,out)
def save(a,out):
    i=bpy.data.images.new('o',a.shape[1],a.shape[0],alpha=True); i.pixels.foreach_set(np.ascontiguousarray(a,np.float32).ravel()); i.filepath_raw=os.path.abspath(out); i.file_format='PNG'; i.save(); bpy.data.images.remove(i)
def shoot(v,T,n,view,mod,W=640,**kw):
    """named clay views; mod gives BOX and HEAD (centre x f z, size)"""
    from . import kern as K
    lo,hi=mod.BOX; fc=(lo[1]+hi[1])/2; zc=(hi[2])/2; span=max(hi[1]-lo[1],hi[2]-lo[2])*1.02; hx,hf,hz,hs=mod.HEAD
    c=np.array([0,-fc,zc]); H=np.array([hx,-hf,hz])
    V={'R':(c,(-1,0,0),span),'L':(c,(1,0,0),span),'F':(np.array([0,0,zc]),(0,-1,0),span),'B':(np.array([0,0,zc]),(0,1,0),span),'T':(c,(0,-1e-3,1),span),'Q':(c,(.8,-1,.18),-span*1.02),'QB':(c,(.9,1,.3),-span*1.05),'QL':(c,(.8,-1,-.25),-span),
       'H':(H,(.95,-1,.1),-hs),'HS':(H,(-1,0,0),hs),'HF':(H,(0,-1,0),hs),'HT':(H,(.4,-1,1.1),-hs),'HB':(H,(1,.8,.3),-hs),'HU':(H,(.5,-1,-.7),-hs)}
    if view in V: a,d,o=V[view]
    else: # custom "x:f:z:size:dx:df:dz"
        q=[float(x) for x in view.split(':')]; a=np.array([q[0],-q[1],q[2]]); d=(q[4],-q[5],q[6]); o=-q[3]
    d=np.array(d,float); d/=np.linalg.norm(d); cust=view not in V; cam=dict(o=a+d*20,aim=a,ortho=o) if o>0 else dict(o=a+d*(-o)*2.3,aim=a,fov=2*np.degrees(np.arctan(.5/2.3*1.0)))
    if cust: return K.shot(v,T,n,cam,W,W,sun=d+np.array([-.45*d[1],.45*d[0],.5]),**kw)
    sun=np.array([d[1]*.55*-1+d[0]*.7,d[0]*.55+d[1]*.7,1.0]) if abs(d[2])<.9 else (-.5,-.6,1.); return K.shot(v,T,n,cam,W,W,sun=sun,**kw)
def pbr(name,stem):
    m=bpy.data.materials.new(name); m.use_nodes=True; n=m.node_tree.nodes; l=m.node_tree.links; b=next(x for x in n if x.type=='BSDF_PRINCIPLED')
    def tex(s,cs): t=n.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(os.path.abspath(stem+s+'.png'),check_existing=True); t.image.colorspace_settings.name=cs; return t
    c=tex('_BaseColor','sRGB'); l.new(c.outputs[0],b.inputs['Base Color']); o=tex('_ORM','Non-Color'); s=n.new('ShaderNodeSeparateColor'); l.new(o.outputs[0],s.inputs[0]); l.new(s.outputs[1],b.inputs['Roughness']); l.new(s.outputs[2],b.inputs['Metallic']); nm=n.new('ShaderNodeNormalMap'); t=tex('_Normal','Non-Color'); l.new(t.outputs[0],nm.inputs['Color']); l.new(nm.outputs[0],b.inputs['Normal']); return m
def view(mod,view):
    """same named views as shoot(), for the Blender camera"""
    lo,hi=mod.BOX; fc=(lo[1]+hi[1])/2; zc=hi[2]/2; span=max(hi[1]-lo[1],hi[2]-lo[2])*1.02; hx,hf,hz,hs=mod.HEAD; c=(0,-fc,zc); H=(hx,-hf,hz)
    V_={'R':(c,(-1,0,0),span),'L':(c,(1,0,0),span),'F':((0,0,zc),(0,-1,0),span),'B':((0,0,zc),(0,1,0),span),'T':(c,(0,-1e-3,1),span),'Q':(c,(.8,-1,.18),-span*1.02),'QB':(c,(.9,1,.3),-span*1.05),'QL':(c,(.8,-1,-.02),-span),'H':(H,(.95,-1,.1),-hs),'HS':(H,(1,0,0),hs),'HF':(H,(0,-1,0),hs),'HT':(H,(.4,-1,1.1),-hs),'HB':(H,(1,.8,.3),-hs),'HU':(H,(.5,-1,-.5),-hs)}
    if view in V_: a,d,o=V_[view]
    else: q=[float(x) for x in view.split(':')]; a=(q[0],-q[1],q[2]); d=(q[4],-q[5],q[6]); o=-q[3]
    return cam(d,a,20,ortho=o) if o>0 else cam(d,a,-o*2.3,lens=36*2.3)
def cutout(name,path,rough=.55):
    m=bpy.data.materials.new(name); m.use_nodes=True; n=m.node_tree.nodes; l=m.node_tree.links; b=next(x for x in n if x.type=='BSDF_PRINCIPLED'); t=n.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(os.path.abspath(path),check_existing=True); l.new(t.outputs[0],b.inputs['Base Color']); l.new(t.outputs[1],b.inputs['Alpha']); b.inputs['Roughness'].default_value=rough; return m
