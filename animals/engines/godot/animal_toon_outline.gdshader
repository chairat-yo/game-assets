// The drawn line round the cartoon animals: a plain colour on the outline geometry. Godot 4.
shader_type spatial;
render_mode unshaded, cull_back, shadows_disabled;
uniform vec3 line_color : source_color = vec3(0.102, 0.118, 0.212);
void fragment() { ALBEDO = line_color; }
