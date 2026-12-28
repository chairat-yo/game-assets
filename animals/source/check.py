"""opens every shipped GLB and FBX again and tests what a game needs: check.py [names]   (exit code 1 on a fault)"""
import bpy,sys,os,json,numpy as np
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); a=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; bad=[]
def ok(c,what):
    if not c: bad.append(what); print('  FAULT',what)
def fcurves(act):
    if hasattr(act,'fcurves') and len(act.fcurves): return list(act.fcurves)
    return [c for l in act.layers for s in l.strips for b in s.channelbags for c in b.fcurves]
for name in a or ['elephant','buffalo','elephant_toon','buffalo_toon']:
    I=json.load(open(f'{R}/{name}/info.json',encoding='utf8'))
    for f in [f'{name}_LOD0.glb',f'{name}_LOD1.glb',f'{name}_LOD2.glb',f'{name}.fbx']:
        bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps=30; p=f'{R}/{name}/{f}'
        bpy.ops.import_scene.gltf(filepath=p) if f.endswith('glb') else bpy.ops.import_scene.fbx(filepath=p)
        arm=[o for o in bpy.data.objects if o.type=='ARMATURE']; me=[o for o in bpy.data.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)]; ok(len(arm)==1,f'{f}: {len(arm)} skeletons'); arm=arm[0]; tot={}
        for o in me:
            m=o.data; m.calc_loop_triangles(); l=[k for k in ('LOD0','LOD1','LOD2') if k in o.name]; l=l[0] if l else f[-8:-4]; tot[l]=tot.get(l,0)+len(m.loop_triangles); v=np.empty(len(m.vertices)*3); m.vertices.foreach_get('co',v); ok(np.isfinite(v).all(),f'{f}: broken positions in {o.name}'); w=[[g.weight for g in x.groups if g.weight>1e-5] for x in m.vertices]; n=max(map(len,w)); s=np.array([sum(x) for x in w]); ok(n<=4,f'{f}: {o.name} has {n} bones on a vertex'); ok(abs(s-1).max()<.02,f'{f}: {o.name} weights add up to {s.min():.3f}..{s.max():.3f}')
            ok(bool(m.uv_layers),f'{f}: {o.name} has no UV'); u=np.empty(len(m.loops)*2); m.uv_layers[0].data.foreach_get('uv',u); hull=all('Outline' in x.name for x in m.materials if x); ok(hull or (u.min()>=-.001 and u.max()<=1.001),f'{f}: {o.name} UV {u.min():.3f}..{u.max():.3f}'); ar=np.array([t.area for t in m.loop_triangles]); ok((ar<1e-12).mean()<.002,f'{f}: {o.name} {int((ar<1e-12).sum())} empty triangles')
        for l,t in tot.items(): ok(t==I['tris'][int(l[-1])],f'{f}: {l} has {t} triangles, the info file says {I["tris"][int(l[-1])]}')
        cl={}
        for c in bpy.data.actions: k=c.name.split('|')[-1].split('.')[0].split('_')[0]; cl[k]=c
        for k,q in I['clips'].items():
            ok(k in cl,f'{f}: clip {k} is missing ({sorted(cl)})')
            if k in cl: r=cl[k].frame_range; d=(r[1]-r[0])/30; ok(abs(d-q['seconds'])<.05,f'{f}: {k} lasts {d:.2f}, expected {q["seconds"]}')
            if k in cl and q['loop']: g=max(abs(c.evaluate(r[0])-c.evaluate(r[1])) for c in fcurves(cl[k])); ok(g<.002,f'{f}: {k} jumps {g:.4f} at the loop')
        dg=bpy.context.evaluated_depsgraph_get(); arm.data.pose_position='REST'; bpy.context.view_layer.update(); b=np.array([(o.matrix_world@v.co)[:] for o in me for v in o.data.vertices if len(o.data.vertices)]); print(f'{f}: {tot}, {len(arm.data.bones)} bones, {len(cl)} clips, size {np.round(np.ptp(b,0),2).tolist()}, lowest {b[:,2].min():.3f}'); ok(abs(b[:,2].min())<.03,f'{f}: lowest point {b[:,2].min():.3f}'); ok(abs(np.ptp(b,0)[2]-I['height'])<.08,f'{f}: height {np.ptp(b,0)[2]:.2f}'); ok(len(arm.data.bones)>=I['bones'],f'{f}: bones')
        tx=[i for i in bpy.data.images if i.size[0]>0]; ok(len(tx)>0 or f.endswith('fbx'),f'{f}: no textures')
print('faults:',len(bad)); sys.exit(1 if bad else 0)
