// Thai Games cel shading for Godot 4.x (Forward+, Mobile and Compatibility). Use on every surface except TG_outline.
shader_type spatial;
render_mode cull_back, specular_disabled, ambient_light_disabled;
uniform sampler2D albedo_tex : source_color, hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 shadow_tint = vec3(0.60, 0.53, 0.80);   // linear; see extras.toon.shadow in each GLB material
uniform float gloss : hint_range(0.0, 1.2) = 0.0;     // extras.toon.gloss
uniform vec3 lit_tint = vec3(1.0);                    // linear
uniform vec3 shade_tint = vec3(1.0);                  // linear
uniform bool sun_casts_shadows = true;                // Compatibility renderer only: it adds a shadowed sun in a second pass, in sRGB
varying vec3 paint;
vec3 enc(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
vec3 dec(vec3 c) { return mix(c / 12.92, pow((max(c, vec3(0.0)) + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
void fragment() {
	vec3 t = texture(albedo_tex, UV).rgb;
	paint = max((OUTPUT_IS_SRGB ? dec(t) : t) * COLOR.rgb, vec3(0.004));   // vertex paint is linear, as glTF asks
	vec3 shade = paint * shadow_tint * shade_tint;
	ALBEDO = OUTPUT_IS_SRGB ? enc(paint) : paint;
	EMISSION = OUTPUT_IS_SRGB ? enc(shade) : shade;
	ROUGHNESS = 1.0;
}
void light() {
	float l = clamp(dot(NORMAL, LIGHT), 0.0, 1.0) * ATTENUATION;
	float s1 = smoothstep(0.13, 0.19, l), s2 = smoothstep(0.52, 0.60, l);
	vec3 shade = paint * shadow_tint * shade_tint;
	vec3 lit = paint * mix(mix(vec3(1.0), shadow_tint, 0.22), vec3(1.0), s2) * lit_tint;
	float sp = smoothstep(0.55, 0.70, pow(clamp(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0, 1.0), 70.0)) * gloss * 0.62;
	lit = mix(lit, vec3(1.0, 1.0, 0.97), clamp(sp, 0.0, 1.0));
	vec3 add = (OUTPUT_IS_SRGB && sun_casts_shadows) ? dec(enc(lit) - enc(shade)) : lit - shade;
	DIFFUSE_LIGHT += s1 * add / paint;                 // the engine multiplies by the paint colour again
}
