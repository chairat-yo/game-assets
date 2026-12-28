// The drawn line round the cartoon dogs and cats: a plain colour on the outline geometry. Godot 4.
shader_type spatial;
render_mode unshaded, cull_back, shadows_disabled;
uniform vec3 line_color : source_color = vec3(0.141, 0.118, 0.161);
// how much farther away than it is the line is drawn, in metres: folds of the skin then hide it, real edges do not. pet_import.gd sets it
uniform float push = 0.004;
void vertex() {
	vec4 p = PROJECTION_MATRIX * MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
	vec4 q = MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
	q.z -= push;
	q = PROJECTION_MATRIX * q;
	p.z = q.z / q.w * p.w;
	POSITION = p;
}
void fragment() { ALBEDO = line_color; }
