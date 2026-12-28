// The place the animals stand in: sky, ground and grass, all generated. One soft natural look and one flat cartoon look.
import * as THREE from 'three';

// the noise is worked out once and kept in a texture that repeats: red is five octaves over 16 cells, green one octave over 64 cells
const hash = (x, y) => { let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) | 0; h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967296; };
const noise = (() => {
  const n = 1024, a = new Uint16Array(n * n * 2), half = THREE.DataUtils.toHalfFloat, sum = new Float32Array(n * n);
  const octave = (cells, gain, seed, out) => { const h = new Float32Array(cells * cells); for (let i = 0; i < h.length; i++) h[i] = hash(i % cells + seed * 131, (i / cells | 0) + seed * 57); const k = cells / n; for (let y = 0; y < n; y++) { const v = y * k, j = v | 0, g = v - j, t = g * g * (3 - 2 * g), r0 = j * cells, r1 = (j + 1) % cells * cells; for (let x = 0; x < n; x++) { const u = x * k, i = u | 0, f = u - i, s = f * f * (3 - 2 * f), i1 = (i + 1) % cells; out[y * n + x] += gain * ((h[r0 + i] * (1 - s) + h[r0 + i1] * s) * (1 - t) + (h[r1 + i] * (1 - s) + h[r1 + i1] * s) * t); } } };
  for (let o = 0; o < 5; o++) octave(16 << o, .5 ** (o + 1), o + 1, sum); const one = new Float32Array(n * n); octave(64, 1, 9, one); for (let i = 0; i < n * n; i++) { a[i * 2] = half(sum[i]); a[i * 2 + 1] = half(one[i]); }
  const t = new THREE.DataTexture(a, n, n, THREE.RGFormat, THREE.HalfFloatType); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true; return { value: t }; })();
const NOISE = /* glsl */`
uniform sampler2D noiseT;
float h21( vec2 p ){ vec3 q = fract( vec3( p.xyx ) * .1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
float vn( vec2 p ){ return texture( noiseT, p / 64. ).g; }
float fbm( vec2 p ){ return texture( noiseT, p / 16. ).r; }`, NOISEV = NOISE.replace('p / 64. )', 'p / 64., 0. )').replace('p / 16. )', 'p / 16., 0. )').replaceAll('texture(', 'textureLod(');
export const wind = { value: 0 }, flat = { value: 0 }, centre = { value: new THREE.Vector2() }, sunDir = { value: new THREE.Vector3(0, 1, 0) };
// one sky for looking at, for the reflections and for the fog colour, so that they always agree
const SKY = /* glsl */`
vec3 sky( vec3 d, float flat_, vec3 sun ){ float h = max( d.y, 0. ), s = max( dot( d, sun ), 0. );
  vec3 n = mix( vec3( .30, .50, .80 ), vec3( .022, .095, .40 ), pow( smoothstep( 0., .80, h ), .55 ) ); n = mix( n, vec3( .56, .66, .76 ), .80 * exp( -h * 13. ) ); n += vec3( 1., .82, .56 ) * ( .10 * pow( s, 6. ) + .30 * pow( s, 60. ) );
  vec2 cp = d.xz / ( h + .20 ), sd = normalize( sun.xz + 1e-4 ) * .10; float big = fbm( cp * .62 + 4. ), k0 = big + .34 * ( fbm( cp * 2.9 + 1. ) - .5 ), k1 = fbm( ( cp + sd ) * .62 + 4. ) + .34 * ( fbm( ( cp + sd ) * 2.9 + 1. ) - .5 ), c = smoothstep( .545, .640, k0 ) * smoothstep( .045, .13, h ), dens = smoothstep( .56, .78, k0 );
  vec3 cl = mix( vec3( .90, .89, .87 ), vec3( .44, .50, .60 ), clamp( .75 * dens + 4.5 * ( k1 - k0 ), 0., 1. ) ); cl = mix( vec3( .56, .66, .76 ), cl, smoothstep( .03, .24, h ) ); n = mix( n, cl, c * .92 );
  vec3 t = mix( vec3( .80, .93, .95 ), vec3( .33, .66, .90 ), smoothstep( 0., .16, h ) ); t = mix( t, vec3( .22, .53, .84 ), smoothstep( .30, .34, h + .02 * sin( atan( d.z, d.x ) * 5. ) ) );
  return mix( n, t, flat_ ); }`;
// what stands on the horizon: photographed-looking trees lit by the same sun (strips made by source/horizon.py), or drawn hills, bushes and clouds
const HORIZON = /* glsl */`
uniform sampler2D trees, treesN, drawn; uniform float ready, wind;
float ang( float a ){ return a - 360. * floor( a / 360. + .5 ); }
vec3 horizon( vec3 c, vec3 n, float flat_, vec3 sun ){
  float lat = degrees( asin( clamp( n.y, -1., 1. ) ) + atan( cameraPosition.y / 140. ) ) - .61,   // the ground ends 140 m away, right at the foot of the trees
    az = degrees( atan( n.x, -n.z ) ), px = max( fwidth( lat ), 1e-4 ), ap = fwidth( ang( az ) ) < fwidth( az ) ? 1. : 0.; vec3 air = sky( normalize( vec3( n.x, .012, n.z ) ), flat_, sun );
  if( flat_ < .5 ){
    vec2 e = normalize( vec2( n.x, n.z ) ); float hill = .8 + 5.2 * smoothstep( .34, .74, fbm( e * 2.3 + 9. ) ) + .9 * fbm( e * 9. + 2. ) + .10 * vn( e * 260. );
    c = mix( c, mix( vec3( .10, .15, .13 ), air, .70 + .06 * clamp( lat / 4., 0., 1. ) ), smoothstep( -px, px, hill - lat ) );
    float hill2 = .5 + 2.3 * smoothstep( .40, .70, fbm( e * 3.1 + 31. ) ) + .8 * fbm( e * 14. + 5. ) + .16 * vn( e * 340. ); c = mix( c, mix( vec3( .07, .11, .07 ), air, .66 ), smoothstep( -px, px, hill2 - lat ) );
    float hedge = .16 + .30 * fbm( e * 60. ); c = mix( c, mix( vec3( .055, .085, .028 ) * ( .6 + .9 * vn( e * 900. + lat * 30. ) ), air, .22 ), smoothstep( -px, px, hedge - lat ) );
    vec2 uv = vec2( az / 360. + .5, ( lat + 1.2 ) / 12. ), dx = dFdx( uv ), dy = dFdy( uv ); dx.x -= floor( dx.x + .5 ); dy.x -= floor( dy.x + .5 ); float on = step( 0., uv.y ) * step( uv.y, .985 ) * ready;
    vec4 t = textureGrad( trees, uv, dx, dy ); vec3 b = textureGrad( treesN, uv, dx, dy ).xyz, r = normalize( cross( vec3( 0., 1., 0. ), -n ) ); vec2 f = b.xy * 2. - 1.; vec3 k = r * f.x + vec3( 0., 1., 0. ) * f.y - n * sqrt( max( 1. - dot( f, f ), 0. ) );
    float ds = 60. + 640. * b.z, back = pow( max( dot( n, sun ), 0. ), 3. ); vec3 l = t.rgb * 1.15 * ( mix( vec3( .42, .44, .40 ), vec3( .74, .86, 1.02 ), k.y * .5 + .5 ) + vec3( 1.75, 1.48, 1.05 ) * ( max( dot( k, sun ), 0. ) + .30 * back ) ); l = mix( l, air, 1. - exp( -ds / 760. ) ); c = mix( c, l, smoothstep( .06, .94, t.a ) * on );
  } else {
  // drawn clouds: flat undersides, round tops, one shade
  if( lat > 6. && lat < 58. ) for( float i = 0.; i < 9.; i++ ){ float a0 = i * 40. + 26. * h21( vec2( i, 2. ) ) + wind * .16, y0 = 13. + 22. * h21( vec2( i, 5. ) ), s = mix( 3.2, 6.4, h21( vec2( i, 9. ) ) ), dx = ang( az - a0 ) * cos( radians( lat ) ); if( abs( dx ) > s * 3.4 ) continue; float o = 9e3, o2 = 9e3;
    for( float j = 0.; j < 6.; j++ ){ float u = ( j - 2.5 ) / 2.5, r = s * ( .34 + .62 * ( 1. - u * u ) * mix( .65, 1.1, h21( vec2( i, j + 20. ) ) ) ); vec2 q = vec2( dx - u * s * 2.1, lat - y0 - r * .32 ); o = min( o, length( q ) - r ); o2 = min( o2, length( q - vec2( .10, .34 ) * r ) - r * .92 ); }
    float in_ = smoothstep( px, -px, max( o, y0 - lat ) ); c = mix( c, mix( vec3( .77, .87, .95 ), vec3( 1. ), smoothstep( px, -px, o2 ) ), in_ ); }
  if( lat < 18.7 ){ vec2 uv = vec2( az / 360. + .5, ( lat + 1.2 ) / 20. ), dx = dFdx( uv ), dy = dFdy( uv ); dx.x -= floor( dx.x + .5 ); dy.x -= floor( dy.x + .5 ); vec4 t = textureGrad( drawn, uv, dx, dy ); c = mix( c, t.rgb, t.a * step( 0., uv.y ) * ready ); } }
  return c; }`;
const strip = f => { const t = new THREE.TextureLoader().load(new URL(f, import.meta.url).href, () => { if (++got === 3) ready.value = 1; }); t.wrapS = THREE.RepeatWrapping; t.anisotropy = 4; return t; }, ready = { value: 0 }; let got = 0;
export function sky() {
  const trees = strip('horizon.webp'), treesN = strip('horizon_n.webp'), drawn = strip('horizon_toon.webp'); trees.colorSpace = drawn.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: true, uniforms: { noiseT: noise, trees: { value: trees }, treesN: { value: treesN }, drawn: { value: drawn }, ready, wind, flat_: flat, sun: sunDir, ground: { value: new THREE.Color(.20, .19, .12) }, forEnv: { value: 0 } },
    vertexShader: 'varying vec3 d; void main(){ d = position; vec4 p = projectionMatrix * mat4( mat3( modelViewMatrix ) ) * vec4( position, 1. ); gl_Position = p.xyww; }',
    fragmentShader: `${NOISE}${SKY}${HORIZON} varying vec3 d; uniform float flat_, forEnv; uniform vec3 sun, ground; void main(){ vec3 n = normalize( d ), c = sky( n, flat_, sun ); if( forEnv > .5 ){ c += vec3( 1., .9, .74 ) * 22. * smoothstep( .9962, .9985, dot( n, sun ) ); c = mix( c, ground, smoothstep( .01, -.06, n.y ) ); } else c = horizon( c, n, flat_, sun ); gl_FragColor = vec4( c, 1. );
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }` });
  const o = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), m); o.frustumCulled = false; o.renderOrder = -10; return o;
}
// grass colour as a function of the place, shared by the ground and the blades: the blades grow out of their own colour
const LAND = /* glsl */`
vec3 land( vec2 p, float flat_, out float bare ){ float a = fbm( p * mix( .11, .16, flat_ ) + 7. ), b = fbm( p * .75 ), c = fbm( p * 4.5 ); bare = smoothstep( .56, .68, a + .22 * ( b - .5 ) ) ;
  vec3 g = mix( vec3( .098, .142, .026 ), vec3( .232, .212, .062 ), smoothstep( .30, .68, b ) ); g *= mix( .62 + .30 * c, .82 + .36 * c, flat_ ); vec3 e = mix( vec3( .205, .150, .088 ), vec3( .315, .245, .150 ), c ); vec3 n = mix( g, e, bare );
  float sa = fbm( p * .16 + 7. ) + .035 * ( fbm( p * .9 + 3. ) - .5 ), ba = smoothstep( .5745, .5765, sa ), la = fbm( p * .42 + 13. ); vec3 t = mix( vec3( .215, .515, .150 ), vec3( .290, .600, .175 ), smoothstep( .500, .503, la ) ); t = mix( t, vec3( .150, .400, .125 ), smoothstep( .5625, .5645, sa ) ); t = mix( t, mix( vec3( .600, .430, .235 ), mix( vec3( .745, .585, .345 ), vec3( .800, .650, .410 ), smoothstep( .500, .503, la ) ), smoothstep( .5845, .5865, sa ) ), ba ); bare = mix( bare, step( .560, sa ), flat_ ); return mix( n, t, flat_ ); }`;
const FEET = /* glsl */`
float under( vec2 p ){ float a = 0.; for( int i = 0; i < 16; i++ ){ float d = length( p - feet[ i ].xy ) / max( feet[ i ].z, .05 ); a += feet[ i ].w * ( .62 * smoothstep( 1.55, .55, d ) + .20 * exp( -d * d * .085 ) ); } return 1. - .78 * ( 1. - exp( -a ) ); }`;
const HAZE = /* glsl */`float hz = flat_ > .5 ? .55 * smoothstep( 60., 700., vDist ) : 1. - exp( -vDist / 950. ); `;
export function ground() {
  const g = new THREE.RingGeometry(.01, 140, 96, 12).rotateX(-Math.PI / 2), m = new THREE.MeshStandardMaterial({ roughness: 1, metalness: 0 });
  m.onBeforeCompile = s => { Object.assign(s.uniforms, { noiseT: noise, flat_: flat, sunD: sunDir, feet: grassFeet });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vW; varying float vDist;').replace('#include <project_vertex>', '#include <project_vertex>\nvW = ( modelMatrix * vec4( transformed, 1. ) ).xyz; vDist = -mvPosition.z;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vW; varying float vDist; uniform float flat_; uniform vec3 sunD; uniform vec4 feet[ 16 ]; ${NOISE}${SKY}${LAND}${FEET}`)
      .replace('#include <map_fragment>', `float bare; vec3 la = land( vW.xz, flat_, bare ); float near = smoothstep( 30., 4., vDist ), grit = vn( vW.xz * 34. ), fine = vn( vW.xz * 110. ); la *= mix( 1., .80 + .28 * grit + .16 * fine, near * ( 1. - flat_ ) ); float tuft = smoothstep( .30, .68, .55 * vn( vW.xz * 2.3 ) + .45 * vn( vW.xz * 5.9 ) ), wide = smoothstep( 6., 26., vDist ) * ( 1. - bare ) * ( 1. - flat_ ); la *= mix( vec3( 1. ), mix( vec3( 1.18, 1.14, 1.05 ), mix( vec3( .80, .90, .84 ), vec3( 1.56, 1.38, 1.26 ), tuft ), smoothstep( 85., 28., vDist ) ), wide ); la *= mix( under( vW.xz ), 1., .55 * flat_ ); diffuseColor.rgb = la;`)
      .replace('#include <normal_fragment_maps>', `if( flat_ < .5 ){ float e = .012; vec2 q = vW.xz; float k0 = fbm( q * 9. ) + .4 * vn( q * 40. ), kx = fbm( ( q + vec2( e, 0. ) ) * 9. ) + .4 * vn( ( q + vec2( e, 0. ) ) * 40. ), kz = fbm( ( q + vec2( 0., e ) ) * 9. ) + .4 * vn( ( q + vec2( 0., e ) ) * 40. ); vec3 b = normalize( vec3( ( k0 - kx ) / e * .014 * near, 1., ( k0 - kz ) / e * .014 * near ) ); normal = normalize( ( viewMatrix * vec4( b, 0. ) ).xyz ); }`)
      .replace('#include <opaque_fragment>', `if( flat_ > .5 ){ float lit = smoothstep( .2, .6, reflectedLight.directDiffuse.g / max( diffuseColor.g, 1e-3 ) ); outgoingLight = diffuseColor.rgb * mix( vec3( .47, .52, .74 ), vec3( 1. ), lit ); } vec3 away = normalize( vW - cameraPosition ); away.y = .012; ${HAZE} outgoingLight = mix( outgoingLight, sky( normalize( away ), flat_, sunD ), hz );\n#include <opaque_fragment>`); };
  const o = new THREE.Mesh(g, m); o.receiveShadow = true; return o;
}
// grass: every blade is three triangles; it bends in the wind and stays short where the ground is bare
export function grass(count = 64000, size = 26, far = 0) {
  const v = [], e = [], ix = [], g = new THREE.InstancedBufferGeometry(); // a tuft of blades: x across, y up, z how far it leans; e: turn, length and offset of the root
  [[0, 1, .9, 0], [2.2, .78, 1.5, .55], [4.1, .66, 1.9, .8], [5.3, .88, .5, .45]].slice(0, far ? 3 : 4).forEach(([t, l, k, o], n) => { v.push(-.5, 0, 0, .5, 0, 0, -.38, .5, .22 * k, .38, .5, .22 * k, 0, 1, .80 * k); for (let i = 0; i < 5; i++) e.push(t, l, o); ix.push(...[0, 1, 3, 0, 3, 2, 2, 3, 4].map(i => i + n * 5)); });
  g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setAttribute('blade', new THREE.Float32BufferAttribute(e, 3)); g.setIndex(ix);
  const a = new Float32Array(count * 4), r = (s => () => ((s = Math.imul(s ^ s >>> 15, 1 | s), s ^= s + Math.imul(s ^ s >>> 7, 61 | s), (s ^ s >>> 14) >>> 0) / 4294967296))(7);
  let tx = 0, tz = 0, ta = 0; for (let i = 0; i < count; i++) { if (i % 9 === 0) { tx = (r() - .5) * size; tz = (r() - .5) * size; } ta = r() * 6.283; const d = Math.sqrt(r()) * (far ? .22 : .085); a.set([tx + Math.cos(ta) * d, tz + Math.sin(ta) * d, ta + (r() - .5), r()], i * 4); }
  g.setAttribute('at', new THREE.InstancedBufferAttribute(a, 4)); g.instanceCount = count; g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
  const m = new THREE.MeshStandardMaterial({ roughness: .9, side: THREE.DoubleSide });
  m.onBeforeCompile = s => { Object.assign(s.uniforms, { noiseT: noise, flat_: flat, wind, centre, sunD: sunDir, feet: grassFeet });
    s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\nattribute vec4 at; attribute vec3 blade; uniform float wind, flat_; uniform vec2 centre; uniform vec4 feet[ 16 ]; varying vec3 vC; varying float vT, vDist; ${NOISEV}${LAND}${FEET}`)
      .replace('#include <beginnormal_vertex>', 'vec3 objectNormal = vec3( 0., 1., 0. );')
      .replace('#include <begin_vertex>', `vec2 w = at.xy + ${size.toFixed(1)} * floor( ( centre - at.xy ) / ${size.toFixed(1)} + .5 ); float bare; vC = land( w, flat_, bare ); float fade = 1. - smoothstep( ${(size * .34).toFixed(1)}, ${(size * .5).toFixed(1)}, length( w - centre ) ), low = 1.;
        for( int i = 0; i < 16; i++ ) low = min( low, mix( 1., smoothstep( feet[ i ].z * .75, feet[ i ].z * 1.35, length( w - feet[ i ].xy ) ), feet[ i ].w ) );
        ${far ? 'fade *= smoothstep( 7., 13., length( w - centre ) );' : ''} float id = floor( float( gl_InstanceID ) / 9. ), big = h21( vec2( id, 3. ) ); if( flat_ > .5 ) fade *= step( big, ${far ? '.10' : '.115'} ) * step( mod( float( gl_InstanceID ), 9. ), 2.5 ); float hh = mix( .075 + .115 * at.w * at.w + .06 * vn( w * .9 ), .095 + .085 * at.w + .70 * big * .4, flat_ ) * ( 1. - .88 * bare ) * fade * ( .22 + .78 * low ), wd = mix( .0070, .046, flat_ ) * ( .6 + .7 * at.w ) * ${far ? 'mix( 1.8 + length( w - centre ) * .11, 2., flat_ )' : '1.'}; vC = mix( vC * mix( vec3( .78, .92, .70 ), vec3( 1.45, 1.22, .92 ), at.w * at.w ), vC, flat_ ); vC *= mix( mix( 1., under( w ), .85 ), 1., .55 * flat_ ); vT = position.y;
        hh *= blade.y; float c = cos( at.z + blade.x ), s = sin( at.z + blade.x ), g = ( vn( w * .35 - wind * vec2( .9, .5 ) ) - .35 ) * .55 + .10 * sin( wind * 3.1 + at.w * 40. ); vec3 q = vec3( position.x * wd, position.y * hh, position.z * hh * mix( .62, .42, flat_ ) ); q.y *= 1. - .22 * position.z * position.y; q.z += blade.z * .035; vec3 transformed = vec3( c * q.x + s * q.z + w.x, q.y, -s * q.x + c * q.z + w.y ); transformed.xz += vec2( .8, .45 ) * g * vT * vT * hh;`)
      .replace('#include <project_vertex>', '#include <project_vertex>\nvDist = -mvPosition.z;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vC; varying float vT, vDist; uniform float flat_;')
      .replace('#include <map_fragment>', 'diffuseColor.rgb = vC * mix( vec3( .55 + 1.55 * vT ), mix( vec3( .70, .80, .74 ), mix( vec3( 1. ), vec3( 1.32, 1.24, .95 ), step( .62, vT ) ), step( .16, vT ) ), flat_ );').replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\nnormal = normalize( ( viewMatrix * vec4( 0., 1., 0., 0. ) ).xyz );')
      .replace('#include <opaque_fragment>', 'if( flat_ > .5 ){ float lit = smoothstep( .2, .6, reflectedLight.directDiffuse.g / max( diffuseColor.g, 1e-3 ) ); outgoingLight = diffuseColor.rgb * mix( vec3( .47, .52, .74 ), vec3( 1. ), lit ); }\n#include <opaque_fragment>'); };
  m.customProgramCacheKey = () => 'grass' + size + far; const o = new THREE.Mesh(g, m); o.frustumCulled = false; o.receiveShadow = true; return o;
}
export const grassFeet = { value: Array.from({ length: 16 }, () => new THREE.Vector4(0, 0, .2, 0)) };
