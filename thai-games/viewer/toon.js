// Thai Games toon look for three.js (r150+). toonify(gltf.scene) swaps the plain glTF materials for cel shading.
// Every GLB material carries extras.toon = { shadow: [r,g,b] linear shadow tint, gloss: 0 | 0.6 | 1 | 2 }.
import * as THREE from 'three';
export const light = { lit: { value: new THREE.Color(1, 1, 1) }, shade: { value: new THREE.Color(1, 1, 1) }, time: { value: 0 } };
const cache = new Map();
const HEAD = /* glsl */`
uniform vec3 uLit, uShade, uShadow; uniform float uGloss, uRim, uTime; varying vec3 vWPos;
float toonLit = 0.0; float toonSpec = 0.0;
`;
const WATER = /* glsl */`
vec3 h33(vec3 p){ p = fract(p * vec3(.1031,.1030,.0973)); p += dot(p, p.yxz + 33.33); return fract((p.xxy + p.yxx) * p.zyx); }
float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); float a = h33(vec3(i,1.)).x, b = h33(vec3(i+vec2(1,0),1.)).x, c = h33(vec3(i+vec2(0,1),1.)).x, d = h33(vec3(i+1.,1.)).x; return mix(mix(a,b,f.x), mix(c,d,f.x), f.y); }
float web(vec2 p, float t){ vec2 g = floor(p), f = fract(p); vec2 mr; float md = 8.; vec2 mg;
  for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){ vec2 o = vec2(i,j); vec3 h = h33(vec3(g+o,7.)); vec2 r = o + .1 + .8*h.xy + .1*vec2(cos(6.2831*(t + h.z)), sin(6.2831*(t + h.z))) - f; float d = dot(r,r); if(d<md){ md=d; mr=r; mg=o; } }
  md = 8.; for(int j=-2;j<=2;j++) for(int i=-2;i<=2;i++){ vec2 o = mg + vec2(i,j); vec3 h = h33(vec3(g+o,7.)); vec2 r = o + .1 + .8*h.xy + .1*vec2(cos(6.2831*(t + h.z)), sin(6.2831*(t + h.z))) - f; if(dot(mr-r,mr-r)>1e-5) md = min(md, dot(.5*(mr+r), normalize(r-mr))); } return md; }
`;
function make(src) {
  const n = src.name.replace(/\.\d+$/, ''), t = src.userData.toon || { shadow: [.6, .53, .8], gloss: 0 };
  if (n === 'TG_outline') { const m = new THREE.MeshBasicMaterial({ color: src.color, side: THREE.FrontSide }); m.name = n; m.toneMapped = false; return m; }
  if (n === 'TG_glow') { const m = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.FrontSide }); m.name = n; m.toneMapped = false; return m; }
  const water = n === 'TG_water', m = new THREE.MeshLambertMaterial({ map: src.map || null, vertexColors: true, side: THREE.FrontSide }); m.name = n; m.toneMapped = false;
  if (m.map) m.map.anisotropy = 8;
  const flat = ['TG_face', 'TG_leafplain', 'TG_leafcore', 'TG_grass', 'TG_dirt', 'TG_decal', 'TG_cloud', 'TG_far', 'TG_water', 'TG_foam'].includes(n);
  if (n === 'TG_face' || n === 'TG_decal') { m.polygonOffset = true; m.polygonOffsetFactor = -1; }
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, { uLit: light.lit, uShade: light.shade, uTime: light.time, uShadow: { value: new THREE.Color(...t.shadow) }, uGloss: { value: n === 'TG_hair' ? 0 : Math.min(t.gloss, 1.2) }, uRim: { value: flat ? 0 : .22 } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vWPos;').replace('#include <project_vertex>', '#include <project_vertex>\nvec4 wp_ = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\nwp_ = instanceMatrix * wp_;\n#endif\nvWPos = (modelMatrix * wp_).xyz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\n' + HEAD + (water ? WATER : ''))
      .replace('#include <lights_lambert_pars_fragment>', /* glsl */`#include <lights_lambert_pars_fragment>
        void RE_Toon(const in IncidentLight dl, const in vec3 p, const in vec3 nrm, const in vec3 v, const in vec3 cc, const in LambertMaterial mt, inout ReflectedLight r) {
          toonLit += saturate(dot(nrm, dl.direction)) * dl.color.g; vec3 h = normalize(dl.direction + v); toonSpec += pow(saturate(dot(nrm, h)), 70.) * step(.01, dl.color.g); }
        #undef RE_Direct
        #define RE_Direct RE_Toon`)
      .replace('#include <opaque_fragment>', /* glsl */`
        vec3 base = diffuseColor.rgb;
        ${water ? `vec2 W = vWPos.xz, ck = vec2(cos(6.2831 * uTime), sin(6.2831 * uTime));                                   // every drift runs on a circle, so the loop has no jump
        vec2 q = W * vec2(1.95, 4.3) + .20 * ck; q += 1.25 * vec2(vn(q * .95 + .35 * ck), vn(q * .95 + 17. + .35 * ck.yx)) + .45 * vec2(vn(q * 2.1 + 31.), vn(q * 2.1 + 47.));
        float wd = web(q, uTime), px = fwidth(W.y) + fwidth(W.x), pt = smoothstep(.40, .74, vn(W * vec2(.62, 1.15) + 5. + .25 * ck)), bk = smoothstep(.36, .60, vn(W * vec2(2.6, 5.2) + 11.7 + .30 * ck));
        float sk = smoothstep(.72, .76 + px * 6., vn(vec2(W.x * .85, W.y * 15.) + 5.9 + .22 * ck)) * (1. - smoothstep(.03, .10, px));
        base = mix(base, vec3(.70, .93, .93), .22 * sk); base *= mix(vec3(1.), vec3(.62, .80, .90), .5 * smoothstep(.60, .66, vn(W * vec2(1.1, 2.6) + 20. + .20 * ck)));
        float th = .003 + .036 * pt; base = mix(base, vec3(.93, 1., .98), (1. - smoothstep(th, th + .014 + fwidth(wd), wd)) * pt * bk * .72);` : ''}
        float w1 = fwidth(toonLit) * .7, s1 = smoothstep(.16 - .03 - w1, .16 + .03 + w1, toonLit), s2 = smoothstep(.56 - .04 - w1, .56 + .04 + w1, toonLit);
        vec3 col = mix(base * uShadow, mix(base * mix(vec3(1.), uShadow, .22), base, s2), s1);
        float fr = 1. - saturate(dot(normal, normalize(vViewPosition))); col = mix(col, vec3(1., .97, .86), smoothstep(.70, .76, fr) * s1 * uRim * .8);
        col = mix(col, vec3(1., 1., .97), saturate(smoothstep(.55, .70, toonSpec) * uGloss * .62) * s1);
        col *= mix(uShade, uLit, s1); outgoingLight = col;
        #include <opaque_fragment>`);
  };
  m.customProgramCacheKey = () => 'tg' + (water ? 'w' : '') + (m.map ? 'm' : ''); return m;
}
export function toonify(root) {
  root.traverse(o => {
    if (!o.isMesh) return; const f = x => { const k = x.uuid; if (!cache.has(k)) cache.set(k, make(x)); return cache.get(k); };
    o.material = Array.isArray(o.material) ? o.material.map(f) : f(o.material); const n = o.material.name, leaf = /leaves/.test(o.name) || /leaves/.test(o.parent?.name || ''), line = n === 'TG_outline';
    o.castShadow = !line && !leaf && !['TG_water', 'TG_foam', 'TG_face', 'TG_far', 'TG_cloud', 'TG_decal'].includes(n); o.receiveShadow = !line && n !== 'TG_face'; if (line) { o.userData.outline = true; }
  }); return root;
}
