@tool
extends EditorPlugin

var reader: GLTFDocumentExtension

func _enter_tree() -> void:
	reader = preload("quantized_gltf.gd").new()
	GLTFDocument.register_gltf_document_extension(reader, true)

func _exit_tree() -> void:
	GLTFDocument.unregister_gltf_document_extension(reader)
