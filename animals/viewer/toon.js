// Cel shading for three.js. toonify(gltf.scene) swaps the materials of a cartoon GLB: two flat tones with a tinted shadow,
// a crisp highlight on glossy parts and a thin rim light. The outline is ordinary geometry inside the GLB (material "..._Outline").
import * as THREE from 'three';

// shared by all cartoon materials, so one change re-lights everything
export const toon = {
  sun: { value: new THREE.Color(1.06, 1.02, .96) },     // colour of the lit tone
  shade: { value: new THREE.Color(.50, .50, .78) },     // colour of the shadow tone (multiplies the texture)
  edge: { value: .06 },                                 // where the light turns to shadow: N·L
  soft: { value: .035 },                                // largest half width of that border
  rim: { value: .16 },
};

const PARS = /* glsl */`
#include <common>
uniform vec3 uSun, uShade; uniform float uEdge, uSoft, uRim;
float tLit = 0.0, tSpec = 0.0;`;

const LIGHT = /* glsl */`
varying vec3 vViewPosition;
struct ToonMaterial { vec3 diffuseColor; };
void RE_Direct_Toon( const in IncidentLight l, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in ToonMaterial m, inout ReflectedLight r ) {
  float nl = dot( n, l.direction ), on = smoothstep( .30, .55, l.color.g );            // l.color already holds the cast shadow
  float w = clamp( fwidth( nl ) * 1.2, .0015, uSoft );                                  // the border stays about two pixels wide on round and on flat forms
  tLit = max( tLit, smoothstep( uEdge - w, uEdge + w, nl ) * on );
  tSpec = max( tSpec, dot( n, normalize( l.direction + v ) ) * on );
}
void RE_IndirectDiffuse_Toon( const in vec3 i, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in ToonMaterial m, inout ReflectedLight r ) {}
#define RE_Direct RE_Direct_Toon
#define RE_IndirectDiffuse RE_IndirectDiffuse_Toon`;

const OUT = /* glsl */`
vec3 tV = normalize( vViewPosition ); float tR = 1.0 - max( dot( normal, tV ), 0.0 );
vec3 tC = diffuseColor.rgb * mix( uShade, uSun, tLit );
tC += diffuseColor.rgb * uRim * smoothstep( .66, .74, tR ) * tLit;
#ifdef USE_ROUGHNESSMAP
float tG = 1.0 - texture2D( roughnessMap, vRoughnessMapUv ).g;
tC = mix( tC, vec3( 1.0 ), smoothstep( .45, .62, tG ) * smoothstep( .986, .991, tSpec ) * .75 );
#endif
gl_FragColor = vec4( tC, diffuseColor.a );`;

export function toonMaterial(src) {
  if (/_Outline/.test(src.name)) {
    const m = new THREE.MeshBasicMaterial({ color: src.emissive.clone(), side: THREE.FrontSide });
    m.name = src.name; m.toneMapped = false; return m;
  }
  const m = new THREE.MeshToonMaterial({ map: src.map, side: THREE.FrontSide });
  m.name = src.name; m.toneMapped = false; m.roughnessMap = src.roughnessMap;   // only used as "how glossy"
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, { uSun: toon.sun, uShade: toon.shade, uEdge: toon.edge, uSoft: toon.soft, uRim: toon.rim, roughnessMap: { value: src.roughnessMap }, roughnessMapTransform: { value: new THREE.Matrix3() } });
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', PARS)
      .replace('#include <lights_toon_pars_fragment>', LIGHT)
      .replace('#include <opaque_fragment>', OUT)
      .replace('uniform vec3 diffuse;', 'uniform vec3 diffuse;\n#ifdef USE_ROUGHNESSMAP\nuniform sampler2D roughnessMap;\n#endif');
  };
  m.customProgramCacheKey = () => 'cel';
  return m;
}
export function toonify(root) {
  root.traverse(o => { if (o.isMesh) { const old = o.material; o.material = toonMaterial(old); o.castShadow = !/_Outline/.test(o.material.name); o.receiveShadow = false; } });   // no shadow of the horns or ears on the body: the two tones stay clean
}
