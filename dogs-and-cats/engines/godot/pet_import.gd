# Choose this file as "Import Script" of a dog or cat (Import dock > Advanced, or select many files at once) and reimport.
# It makes the resting and walking clips loop, and gives the cartoons their two shaders. Realistic models keep their materials.
@tool
extends EditorScenePostImport

const HERE := "res://engines/godot/"   # change this if the two shaders live somewhere else
const LOOPS := ["Idle", "Walk", "Trot", "Run", "WalkBack", "TurnLeft", "TurnRight", "Swim", "Sit", "Lie", "Sleep", "Eat", "Drink",
	"Sniff", "BellyUp", "Dig", "Cower", "Happy", "Growl", "Beg", "Point", "TailUp", "Groom", "Knead", "Stalk", "ScratchPost"]

func _post_import(scene: Node) -> Object:
	_walk(scene, _has_outline(scene))
	return scene

func _has_outline(n: Node) -> bool:
	if n is MeshInstance3D and n.mesh:
		for i in n.mesh.get_surface_count():
			var m: Material = n.mesh.surface_get_material(i)
			if m and m.resource_name.contains("_Outline"):
				return true
	for c in n.get_children():
		if _has_outline(c):
			return true
	return false

func _walk(n: Node, cartoon: bool) -> void:
	if n is AnimationPlayer:
		for clip in n.get_animation_list():
			if String(clip).get_file() in LOOPS:
				n.get_animation(clip).loop_mode = Animation.LOOP_LINEAR
	if cartoon and n is MeshInstance3D and n.mesh:
		for i in n.mesh.get_surface_count():
			var old: Material = n.mesh.surface_get_material(i)
			if old is BaseMaterial3D:
				var m := ShaderMaterial.new()
				var line := old.resource_name.contains("_Outline")
				m.shader = load(HERE + ("pet_outline.gdshader" if line else "pet_cel.gdshader"))
				m.set_shader_parameter("line_color" if line else "base_map", old.emission if line else old.albedo_texture)
				if line:
					m.set_shader_parameter("push", n.mesh.get_aabb().size.y * 0.008)
				m.resource_name = old.resource_name
				n.mesh.surface_set_material(i, m)
	for c in n.get_children():
		_walk(c, cartoon)
