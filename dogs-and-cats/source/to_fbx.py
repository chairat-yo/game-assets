"""./blender.sh to_fbx.py [out=folder] file.glb ... : converts finished GLB files to FBX (one file each: mesh, LOD1, skeleton, all clips)
The pictures are written next to the FBX. Vertex colours of the hair go along; FBX has no cutout setting, so set 0.38 on the Hair material."""
import bpy,sys,os
a=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]; out=next((x[4:] for x in a if x.startswith('out=')),None); files=[x for x in a if x.lower().endswith('.glb')]
for f in files:
    f=os.path.abspath(f); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f); n=os.path.splitext(os.path.basename(f))[0]; o=os.path.abspath(out or os.path.dirname(f)); os.makedirs(o,exist_ok=True)
    rig=[x for x in bpy.data.objects if x.type=='ARMATURE']; mesh=[x for x in bpy.data.objects if x.type=='MESH' and x.find_armature()]
    for x in list(bpy.data.objects):
        if x not in rig and x not in mesh and x.type=='MESH': bpy.data.objects.remove(x)       # the importer's own bone shape
    for i in bpy.data.images:
        if i.packed_file and i.size[0]: e={'JPEG':'jpg','PNG':'png'}.get(i.file_format,'png'); i.filepath_raw=os.path.join(o,'%s_%s.%s'%(n,i.name.split('.')[0],e)); i.save()
    for x in mesh:
        if x.name not in bpy.context.view_layer.objects: bpy.context.scene.collection.objects.link(x)       # Blender puts LOD1 into a switched-off collection, and the exporter would leave it out
    bpy.context.view_layer.update()
    for x in bpy.data.objects: x.hide_set(False); x.hide_viewport=False
    bpy.ops.export_scene.fbx(filepath=os.path.join(o,n+'.fbx'),object_types={'ARMATURE','MESH'},add_leaf_bones=False,bake_anim=True,bake_anim_use_all_actions=True,bake_anim_use_nla_strips=False,bake_anim_force_startend_keying=True,bake_anim_simplify_factor=0.,colors_type='SRGB',path_mode='RELATIVE',use_armature_deform_only=False,mesh_smooth_type='FACE')
    print('%s: %d meshes %s, %d bones, %d clips, %.1f MB'%(n,len(mesh),[(x.name,len(x.data.polygons)) for x in mesh],len(rig[0].data.bones),len(bpy.data.actions),os.path.getsize(os.path.join(o,n+'.fbx'))/1e6),flush=True)
