"""Imports the Chiang Mai kit into Unreal Engine 5 (written for 5.3 and later).

1. Enable the plugins "Python Editor Script Plugin" and "Editor Scripting Utilities".
2. Tools > Execute Python Script... and pick this file, or in the Output Log (Cmd: Python):
       import sys; sys.argv = ['', 'styles=NHS', 'only=ThaPhaeGate,Songthaew']; exec(open(r'<path>/import_chiangmai.py').read())
   Arguments, all optional: styles=N|H|S in any mix, only=<asset,asset>, dest=/Game/ChiangMai, nanite=1, src=<folder that holds fbx/ and textures/>

It makes one folder per style with textures, material instances and meshes:
   T_CM_*   BC as sRGB, ORM as masks, N as normal maps (the files are DirectX normals, as Unreal expects)
   M_CM_*   six master materials: Surface, Masked (leaves), Glass, Veil (spray and foam), Glow (lamps), Lumen (lit paper)
   MI_CM_*  one instance per material name; the meshes use the same names, so slots connect by name
   SM_CM_*  static meshes; UCX_ boxes become collision, the LodGroup becomes LOD0..2, Nanite is on for opaque meshes
            SM_CM_*_Clear is the see-through part (glass, water) of the mesh of the same name: put it at the same place, Nanite stays off for it
"""
import os, sys, glob, json
import unreal
arg = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
SRC = arg.get('src') or (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.getcwd())
DEST = arg.get('dest', '/Game/ChiangMai'); STY = dict(N='normal', H='horror', S='stylish'); ONLY = set(filter(None, arg.get('only', '').split(','))); NANITE = arg.get('nanite', '1') == '1'
AT = unreal.AssetToolsHelpers.get_asset_tools(); EL = unreal.EditorAssetLibrary; ME = unreal.MaterialEditingLibrary; P = unreal.MaterialProperty
META = json.load(open(os.path.join(SRC, 'unreal', 'materials.json'), encoding='utf8'))   # material name -> kind and numbers

def node(m, cls, x, y): return ME.create_material_expression(m, cls, x, y)
def par(m, cls, name, x, y, **k):
    e = node(m, cls, x, y); e.set_editor_property('parameter_name', name); [e.set_editor_property(a, b) for a, b in k.items()]; return e
def link(a, o, b, i): ME.connect_material_expressions(a, o, b, i)
def mul(m, a, ao, b, bo, x, y): e = node(m, unreal.MaterialExpressionMultiply, x, y); link(a, ao, e, 'A'); link(b, bo, e, 'B'); return e
def scalar(m, name, v, x, y): return par(m, unreal.MaterialExpressionScalarParameter, name, x, y, default_value=v)

def master(kind):
    path = f'{DEST}/Materials/M_CM_{kind}'
    if EL.does_asset_exist(path): return EL.load_asset(path)
    m = AT.create_asset(f'M_CM_{kind}', f'{DEST}/Materials', unreal.Material, unreal.MaterialFactoryNew()); m.set_editor_property('two_sided', kind in ('Masked', 'Glass', 'Veil', 'Lumen'))
    if kind == 'Glow':
        c = par(m, unreal.MaterialExpressionVectorParameter, 'Colour', -600, 0, default_value=unreal.LinearColor(1, .55, .18, 1)); e = mul(m, c, '', scalar(m, 'Emission', 12., -600, 220), '', -300, 100)
        ME.connect_material_property(c, '', P.MP_BASE_COLOR); ME.connect_material_property(e, '', P.MP_EMISSIVE_COLOR); ME.recompile_material(m); EL.save_loaded_asset(m); return m
    if kind == 'Masked': m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); m.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE); m.set_editor_property('opacity_mask_clip_value', .4)
    if kind in ('Glass', 'Veil'): m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT); m.set_editor_property('translucency_lighting_mode', unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    if kind == 'Surface': m.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_CLEAR_COAT)
    ST = unreal.MaterialSamplerType; T = lambda n, y, s: par(m, unreal.MaterialExpressionTextureSampleParameter2D, n, -1500, y, sampler_type=s)
    bc, orm, nn = T('BaseColor', -400, ST.SAMPLERTYPE_COLOR), T('ORM', 0, ST.SAMPLERTYPE_MASKS), T('Normal', 400, ST.SAMPLERTYPE_NORMAL); vc = node(m, unreal.MaterialExpressionVertexColor, -1500, -700); t = mul(m, mul(m, vc, '', vc, '', -1300, -820), '', scalar(m, 'TintRange', 2., -1300, -940), '', -1200, -760); c = mul(m, bc, 'RGB', t, '', -1100, -500)      # the files carry sqrt(tint / 2), because Unreal keeps 8 bits per channel and nothing above 1
    # slow tone drift over metres in world space, so that repeated bricks and tiles do not look stamped
    w = node(m, unreal.MaterialExpressionWorldPosition, -1900, 800); n = node(m, unreal.MaterialExpressionNoise, -1500, 800); n.set_editor_property('scale', .0033); n.set_editor_property('levels', 3); n.set_editor_property('output_min', 0.); n.set_editor_property('output_max', 1.); link(w, '', n, 'Position')
    lp = node(m, unreal.MaterialExpressionLinearInterpolate, -900, 700); one = scalar(m, 'ToneHigh', 1., -1200, 900); low = scalar(m, 'ToneLow', .85, -1200, 760); link(low, '', lp, 'A'); link(one, '', lp, 'B'); link(n, '', lp, 'Alpha'); c = mul(m, c, '', lp, '', -700, -400)
    ME.connect_material_property(c, '', P.MP_BASE_COLOR); ME.connect_material_property(nn, 'RGB', P.MP_NORMAL)
    r = mul(m, orm, 'G', scalar(m, 'RoughnessScale', 1., -1200, 120), '', -700, 60); ME.connect_material_property(r, '', P.MP_ROUGHNESS); ME.connect_material_property(orm, 'B', P.MP_METALLIC); ao = mul(m, orm, 'R', vc, 'A', -700, 220); ME.connect_material_property(ao, '', P.MP_AMBIENT_OCCLUSION)
    if kind == 'Surface': ME.connect_material_property(scalar(m, 'Coat', 0., -700, 420), '', P.MP_CUSTOM_DATA0); ME.connect_material_property(scalar(m, 'CoatRoughness', .1, -700, 520), '', P.MP_CUSTOM_DATA1)
    if kind == 'Masked': ME.connect_material_property(bc, 'A', P.MP_OPACITY_MASK); ME.connect_material_property(mul(m, c, '', scalar(m, 'LightThrough', .5, -700, 420), '', -400, 420), '', P.MP_SUBSURFACE_COLOR)
    if kind == 'Glass': ME.connect_material_property(scalar(m, 'Opacity', .3, -700, 420), '', P.MP_OPACITY)
    if kind == 'Veil': ME.connect_material_property(bc, 'A', P.MP_OPACITY)
    if kind == 'Lumen': ME.connect_material_property(mul(m, c, '', scalar(m, 'Emission', 4., -700, 420), '', -400, 420), '', P.MP_EMISSIVE_COLOR)
    ME.recompile_material(m); EL.save_loaded_asset(m); return m

def task(f, folder, opt=None):
    t = unreal.AssetImportTask(); t.filename = f; t.destination_path = folder; t.automated = True; t.replace_existing = True; t.save = True
    if opt: t.options = opt
    return t

def textures(k):
    folder = f'{DEST}/{STY[k].capitalize()}/Textures'; fs = [f for f in glob.glob(os.path.join(SRC, 'textures', STY[k], 'T_CM_*.*')) if f.lower().endswith(('.png', '.jpg', '.tga'))]; new = [f for f in fs if not EL.does_asset_exist(f'{folder}/{os.path.splitext(os.path.basename(f))[0]}')]
    AT.import_asset_tasks([task(f, folder) for f in new]); C = unreal.TextureCompressionSettings
    for f in new:
        n = os.path.splitext(os.path.basename(f))[0]; t = EL.load_asset(f'{folder}/{n}')
        if not t: unreal.log_warning(f'texture did not import: {f}'); continue
        kind = n.rsplit('_', 1)[1]; t.set_editor_property('srgb', kind == 'BC'); t.set_editor_property('compression_settings', dict(BC=C.TC_DEFAULT, ORM=C.TC_MASKS, N=C.TC_NORMALMAP)[kind])
        if kind == 'BC' and f.lower().endswith('.png'):                             # leaves: keep as much leaf in the small mips as in the large one, or far trees go bare
            try: t.set_editor_property('do_scale_mips_for_alpha_coverage', True); t.set_editor_property('alpha_coverage_thresholds', unreal.Vector4(0, 0, 0, .4))
            except Exception as e: unreal.log_warning(f'{n}: alpha coverage not set ({e})')
        EL.save_loaded_asset(t)
    return folder

def instances(k, tf):
    folder = f'{DEST}/{STY[k].capitalize()}/Materials'
    for n, q in META.items():
        name = f'MI_CM_{k}_{n}'; path = f'{folder}/{name}'
        if EL.does_asset_exist(path) or (q['kind'] != 'Glow' and not EL.does_asset_exist(f'{tf}/T_CM_{k}_{n}_BC')): continue
        i = AT.create_asset(name, folder, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew()); ME.set_material_instance_parent(i, master(q['kind']))
        if q['kind'] == 'Glow': ME.set_material_instance_vector_parameter_value(i, 'Colour', unreal.LinearColor(*q['colour'], 1))
        else: [ME.set_material_instance_texture_parameter_value(i, p, EL.load_asset(f'{tf}/T_CM_{k}_{n}_{s}')) for p, s in (('BaseColor', 'BC'), ('ORM', 'ORM'), ('Normal', 'N'))]; ME.set_material_instance_scalar_parameter_value(i, 'ToneLow', dict(N=.84, H=.72, S=.97)[k])
        [ME.set_material_instance_scalar_parameter_value(i, a, float(v)) for a, v in q.get('set', {}).items()]
        if q.get('two') or (k == 'S' and q['kind'] == 'Surface'):                                                        # thin cloth is seen from both sides
            try: v = i.get_editor_property('base_property_overrides'); v.set_editor_property('override_two_sided', True); v.set_editor_property('two_sided', True); i.set_editor_property('base_property_overrides', v)
            except Exception as e: unreal.log_warning(f'{name}: please switch on Two Sided by hand ({e})')
        ME.update_material_instance(i); EL.save_loaded_asset(i)
    return folder

def meshes(k, mf):
    folder = f'{DEST}/{STY[k].capitalize()}/Meshes'; fs = sorted(glob.glob(os.path.join(SRC, 'fbx', STY[k], 'SM_CM_*.fbx'))); fs = [f for f in fs if not ONLY or os.path.basename(f)[6:-4].replace('_Clear', '')[:-2] in ONLY]; bad = []
    o = unreal.FbxImportUI(); o.import_mesh = True; o.import_as_skeletal = False; o.import_animations = False; o.import_materials = False; o.import_textures = False; o.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH; d = o.static_mesh_import_data
    for a, b in dict(combine_meshes=True, auto_generate_collision=False, generate_lightmap_u_vs=False, one_convex_hull_per_ucx=True, vertex_color_import_option=unreal.VertexColorImportOption.REPLACE, normal_import_method=unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS, import_mesh_lo_ds=True).items():
        try: d.set_editor_property(a, b)
        except Exception as e: unreal.log_warning(f'option {a}: {e}')
    with unreal.ScopedSlowTask(len(fs), f'Chiang Mai meshes ({STY[k]})') as bar:
        bar.make_dialog(True)
        for f in fs:
            if bar.should_cancel(): break
            n = os.path.splitext(os.path.basename(f))[0]; bar.enter_progress_frame(1, n); AT.import_asset_tasks([task(f, folder, o)]); m = EL.load_asset(f'{folder}/{n}')
            if not m: bad.append(n); continue
            see = False
            for i, s in enumerate(m.static_materials):
                name = str(s.imported_material_slot_name); mi = EL.load_asset(f'{mf}/{name}') if EL.does_asset_exist(f'{mf}/{name}') else None
                if mi: m.set_material(i, mi)
                else: bad.append(f'{n}: no material {name}')
                see |= name.rsplit('_', 1)[-1] in ('glass', 'crystal', 'mistveil')
            if NANITE and not see: q = m.get_editor_property('nanite_settings'); q.enabled = True; q.preserve_area = any(str(s.imported_material_slot_name).split('_')[-1] in META and META[str(s.imported_material_slot_name).split('_')[-1]]['kind'] == 'Masked' for s in m.static_materials); m.set_editor_property('nanite_settings', q)
            EL.save_loaded_asset(m)
    return len(fs), bad

for k in arg.get('styles', 'NHS'):
    tf = textures(k); mf = instances(k, tf); n, bad = meshes(k, mf); unreal.log(f'Chiang Mai {STY[k]}: {n} meshes'); [unreal.log_warning(b) for b in bad]
