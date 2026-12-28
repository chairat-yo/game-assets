@tool
extends EditorScenePostImport
## Godot 4 import script: gives every surface of a Thai Games GLB the cel shader, with the colours stored in the file.
## Select the .glb files, Import dock: switch Generate LODs off (it eats paper-thin leaves) and Ensure Tangents off, set Import Script to this file, Reimport.
## Keep thai_toon.gdshader in the same folder.
## For files loaded while the game runs, call toon(scene, shader) on the generated scene.

func _post_import(scene: Node) -> Object:
	toon(scene, load(get_script().resource_path.get_base_dir() + "/thai_toon.gdshader"))
	return scene

static func toon(node: Node, shader: Shader, done := {}) -> void:
	if node is MeshInstance3D or node.get_class() == "ImporterMeshInstance3D":
		var im = node.mesh
		for i in (im.get_surface_count() if im else 0):
			var m: Material = im.get_surface_material(i) if im is ImporterMesh else im.surface_get_material(i)
			if not (m is BaseMaterial3D): continue
			if m.resource_name.contains("outline"): m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED; continue
			if not done.has(m):
				var t := ShaderMaterial.new(); t.resource_name = m.resource_name; t.shader = shader
				if m.albedo_texture: t.set_shader_parameter("albedo_tex", m.albedo_texture)
				var x = m.get_meta("extras", {}); var k = x.get("toon", {}) if x is Dictionary else {}
				if k.has("shadow"): t.set_shader_parameter("shadow_tint", Vector3(k.shadow[0], k.shadow[1], k.shadow[2]))
				if k.has("gloss"): t.set_shader_parameter("gloss", 0.0 if m.resource_name == "TG_hair" else min(float(k.gloss), 1.2))
				if m.resource_name == "TG_glow": t.set_shader_parameter("shadow_tint", Vector3.ONE)   # lamps shine by themselves
				done[m] = t
			if im is ImporterMesh: im.set_surface_material(i, done[m])
			else: im.surface_set_material(i, done[m])
	for c in node.get_children(): toon(c, shader, done)
