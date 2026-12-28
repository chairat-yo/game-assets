// Cel shading for the cartoon dogs and cats. Godot 4. For the surfaces "..._Coat" and "..._Eyes"; "..._Outline" needs pet_outline.gdshader.
// pet_import.gd puts both in place when the GLB is imported.
shader_type spatial;
render_mode cull_disabled, ambient_light_disabled;

uniform sampler2D base_map : source_color, filter_linear_mipmap_anisotropic;
uniform vec3 shade_color : source_color = vec3(0.735, 0.735, 0.894);
uniform vec3 warm_color : source_color = vec3(0.854, 0.749, 0.735); // shadow tone of warm coats: red and yellow fur does not turn grey
uniform float edge : hint_range(-1.0, 1.0) = 0.06;
uniform float soft : hint_range(0.001, 0.3) = 0.035;
uniform float cast_shadows : hint_range(0.0, 1.0) = 0.0; // 0 keeps the two tones clean, 1 lets shadows fall on the body
uniform float rim : hint_range(0.0, 1.0) = 0.16;

varying float bend;
varying vec3 tone;

void fragment() {
	vec3 c = texture(base_map, UV).rgb;
	bend = length(fwidth(NORMAL)); // how fast the surface turns per pixel, so that the border keeps its width
	ALBEDO = c;
	tone = mix(shade_color, warm_color, clamp((c.r - c.b) / max(c.r, 0.02) * 1.5 - 0.15, 0.0, 1.0));
	// the shadow tone does not depend on any light; light() adds what is missing to the lit tone
	EMISSION = c * tone;
}

void light() {
	if (LIGHT_IS_DIRECTIONAL) {
		float on = mix(1.0, smoothstep(0.30, 0.55, ATTENUATION), cast_shadows);
		float w = clamp(bend, 0.0015, soft);
		float lit = smoothstep(edge - w, edge + w, dot(NORMAL, LIGHT)) * on;
		float r = smoothstep(0.66, 0.74, 1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0));
		vec3 hue = LIGHT_COLOR / max(max(LIGHT_COLOR.r, max(LIGHT_COLOR.g, LIGHT_COLOR.b)), 0.001);
		DIFFUSE_LIGHT += max(hue - tone, vec3(0.0)) * lit + vec3(rim) * r * mix(1.6, 1.0, lit);
	}
}
