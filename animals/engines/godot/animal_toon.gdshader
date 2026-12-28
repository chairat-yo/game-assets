// Cel shading for the cartoon animals. Godot 4. Put it on the first surface (Body); the second surface (Outline) needs
// animal_toon_outline.gdshader, or any unshaded material: the outline is geometry inside the model.
shader_type spatial;
render_mode cull_back, ambient_light_disabled;

uniform sampler2D base_map : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D orm_map : hint_default_white, filter_linear_mipmap;
uniform vec3 shade_color : source_color = vec3(0.735, 0.735, 0.894);
uniform float edge : hint_range(-1.0, 1.0) = 0.06;
uniform float soft : hint_range(0.001, 0.3) = 0.035;
uniform float cast_shadows : hint_range(0.0, 1.0) = 0.0; // 0 keeps the two tones clean, 1 lets shadows fall on the body
uniform float rim : hint_range(0.0, 1.0) = 0.16;
uniform float gloss : hint_range(0.0, 1.0) = 0.75;

varying float shine;
varying float bend;

void fragment() {
	vec3 c = texture(base_map, UV).rgb;
	shine = smoothstep(0.45, 0.62, 1.0 - texture(orm_map, UV).g);
	bend = length(fwidth(NORMAL)); // how fast the surface turns per pixel, so that the border keeps its width
	ALBEDO = c;
	// the shadow tone does not depend on any light; light() adds what is missing to the lit tone
	EMISSION = c * shade_color;
}

void light() {
	if (LIGHT_IS_DIRECTIONAL) {
		float on = mix(1.0, smoothstep(0.30, 0.55, ATTENUATION), cast_shadows);
		float w = clamp(bend, 0.0015, soft);
		float lit = smoothstep(edge - w, edge + w, dot(NORMAL, LIGHT)) * on;
		float r = smoothstep(0.66, 0.74, 1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0));
		vec3 hue = LIGHT_COLOR / max(max(LIGHT_COLOR.r, max(LIGHT_COLOR.g, LIGHT_COLOR.b)), 0.001);
		DIFFUSE_LIGHT += max(hue - shade_color, vec3(0.0)) * lit + vec3(rim) * r * lit;
		float s = smoothstep(0.986, 0.991, dot(NORMAL, normalize(LIGHT + VIEW))) * shine * on * gloss;
		SPECULAR_LIGHT += vec3(s);
	}
}
