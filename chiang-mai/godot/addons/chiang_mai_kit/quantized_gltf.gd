@tool
extends GLTFDocumentExtension
## Reads glTF files with KHR_mesh_quantization. Godot decodes the whole numbers correctly but refuses the
## file, because it does not know the extension. Afterwards the size and place kept in the node are worked
## into the mesh, so that every model arrives in metres with scale 1 (physics needs that).

const NAME := "KHR_mesh_quantization"

func _get_supported_extensions() -> PackedStringArray:
	return [NAME]

func _import_post_parse(state: GLTFState) -> Error:
	if not NAME in state.json.get("extensionsUsed", []):
		return OK
	var nodes := state.get_nodes()
	var used := {}
	for n in nodes:
		if n.mesh >= 0:
			used[n.mesh] = used.get(n.mesh, 0) + 1
	for n in nodes:
		if n.mesh < 0 or n.skin >= 0 or used[n.mesh] > 1 or not n.children.is_empty():
			continue
		_bake(state.meshes[n.mesh].mesh, n.xform)
		n.xform = Transform3D.IDENTITY
	return OK

func _bake(mesh: ImporterMesh, t: Transform3D) -> void:
	var parts := []
	for i in mesh.get_surface_count():
		var a := mesh.get_surface_arrays(i)
		a[Mesh.ARRAY_VERTEX] = t * (a[Mesh.ARRAY_VERTEX] as PackedVector3Array)
		var m := mesh.get_surface_material(i)
		if m is BaseMaterial3D and a[Mesh.ARRAY_COLOR] != null:
			m.vertex_color_use_as_albedo = true # the vertex colours carry tint and baked shade
		parts.append([mesh.get_surface_primitive_type(i), a, m, mesh.get_surface_name(i), mesh.get_surface_format(i)])
	mesh.clear()
	for p in parts:
		mesh.add_surface(p[0], p[1], [], {}, p[2], p[3], p[4])
