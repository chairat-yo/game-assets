// Asset viewer: look at the four animals, play every clip, or take one for a walk. Nothing is loaded from the internet.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toonify, toon } from './toon.js';
import * as F from './field.js';
/* thin hair fades away in the smaller mip levels: raise its alpha there so a tuft keeps its body at a distance */
const keepHair = s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n{ vec2 q = vMapUv * vec2(textureSize(map, 0)); float l = max(0., .5 * log2(max(dot(dFdx(q), dFdx(q)), dot(dFdy(q), dFdy(q))))); diffuseColor.a = min(1., diffuseColor.a * (1. + .22 * l)); }'); };

const q = new URLSearchParams(location.search), $ = i => document.getElementById(i);
if (q.has('bare')) document.body.classList.add('bare');
const R = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: q.has('bare') });
R.setPixelRatio(Math.min(devicePixelRatio, 1.5)); R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap; document.body.prepend(R.domElement); R.domElement.tabIndex = 0;
const S = new THREE.Scene(), C = new THREE.PerspectiveCamera(32, 1, .1, 2500), O = new OrbitControls(C, R.domElement); O.enableDamping = true; O.minDistance = .5; O.maxDistance = 40; O.maxPolarAngle = 1.62;
const sun = new THREE.DirectionalLight(0xfff0da, 3.3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0003; sun.shadow.normalBias = .018; sun.shadow.radius = 3; S.add(sun, sun.target);
const bounce = new THREE.HemisphereLight(0x000000, 0x6b5a38, .55); S.add(bounce);
const sky = F.sky(), land = F.ground(), lawn = F.grass(120000, 24), lawn2 = F.grass(84000, 130, 1); S.add(sky, land, lawn, lawn2);
const pm = new THREE.PMREMGenerator(R); let env = null;
const M = await (await fetch('../manifest.json')).json(), L = new GLTFLoader();
const st = { key: '', lod: q.get('lod') || '0', clip: q.get('clip') || 'Idle', list: [], drive: false, slow: false, play: true, line: true, wire: false, bones: false, sun: +(q.get('sun') ?? 0), id: 0 };

// ---------------------------------------------------------------- light
function light() {
  const a = THREE.MathUtils.degToRad(st.sun), e = THREE.MathUtils.degToRad(st.flat ? 46 : 40); F.sunDir.value.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)); F.flat.value = st.flat ? 1 : 0;
  if (env) env.dispose(); const t = new THREE.Scene(), u = sky.material.uniforms; t.add(sky); u.forEnv.value = 1; env = pm.fromScene(t, .01, .1, 10); u.forEnv.value = 0; S.add(sky);
  S.environment = env.texture; S.environmentIntensity = st.flat ? .78 : 1.25; R.toneMapping = st.flat ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping; R.toneMappingExposure = .92; sun.intensity = st.flat ? Math.PI : 4.5; sun.color.set(st.flat ? 0xffffff : 0xfff0da); bounce.intensity = st.flat ? 0 : .65;
  S.traverse(o => { if (o.isMesh) o.material.needsUpdate = true; });
}
// ---------------------------------------------------------------- animals
const load = u => new Promise((a, b) => L.load(u, a, undefined, b));
function drop(o) { S.remove(o); o.traverse(x => { if (!x.isMesh) return; x.geometry.dispose(); x.skeleton?.dispose(); for (const v of Object.values(x.material)) if (v?.isTexture) v.dispose(); x.material.dispose(); }); }
async function animal(key) {
  const m = M.animals.find(a => a.key === key), g = await load(`../${key}/${key}_LOD${st.lod}.glb`), o = g.scene;
  if (m.style === 'cel-shaded') toonify(o);
  else o.traverse(x => { if (x.isMesh) { x.castShadow = x.receiveShadow = true; if (x.material.map) x.material.map.anisotropy = 8; if (x.material.normalMap) x.material.normalMap.anisotropy = 8; if (/_Hair/.test(x.material.name)) { x.material.alphaTest = .4; x.material.alphaToCoverage = true; x.material.onBeforeCompile = keepHair; x.material.transparent = false; x.material.depthWrite = true; } } });
  o.traverse(x => { if (x.isMesh) { x.frustumCulled = false; if (x.material.map) x.material.map.anisotropy = 8; } });
  const mx = new THREE.AnimationMixer(o), act = {}; for (const c of g.animations) act[c.name] = mx.clipAction(c);
  const feet = []; o.traverse(x => { if (x.isBone && /^(Front|Hind)Foot_/.test(x.name)) feet.push(x); });
  const a = { m, o, mx, act, feet, now: null, speed: 0, turn: 0, yaw: 0, helper: new THREE.SkeletonHelper(o), done: null }; a.helper.visible = st.bones; S.add(o, a.helper);
  mx.addEventListener('finished', e => { if (e.action === a.now && a.now !== act.Death) { if (st.drive) a.busy = false; else start(a, 'Idle', .3); if (!st.drive) mark('Idle'); } }); return a;
}
const LOOPS = new Set(['Idle', 'Walk', 'Run', 'Eat', 'Graze']);
function start(a, n, fade = .25) {
  const x = a.act[n] ?? a.act[n === 'Eat' ? 'Graze' : n === 'Trumpet' ? 'Bellow' : 'Idle']; if (!x) return; const old = a.now; if (old === x && LOOPS.has(n)) return;
  x.reset(); x.setLoop(LOOPS.has(x.getClip().name) ? THREE.LoopRepeat : THREE.LoopOnce); x.clampWhenFinished = true; x.enabled = true; x.setEffectiveWeight(1).setEffectiveTimeScale(1);
  for (const y of Object.values(a.act)) if (y !== x && y !== old && y.isRunning()) y.stop(); if (old && old !== x) x.crossFadeFrom(old, fade, false); x.play(); a.now = x;
}
const name = a => a.act.Eat ? ['Idle', 'Walk', 'Run', 'Eat', 'Trumpet', 'Attack', 'Hit', 'Death'] : ['Idle', 'Walk', 'Run', 'Graze', 'Bellow', 'Attack', 'Hit', 'Death'];
const mark = n => { st.clip = n; for (const b of $('clips').children) b.setAttribute('aria-pressed', String(!st.drive && b.dataset.n === n)); };
function look() { for (const a of st.list) { a.helper.visible = st.bones; a.o.traverse(x => { if (x.isMesh) { if (/_Outline/.test(x.material.name)) x.visible = st.line; x.material.wireframe = st.wire; } }); } }
async function show(key, keep) {
  const id = ++st.id; $('msg').textContent = 'Loading…'; const keys = key === 'pair' ? ['elephant', 'buffalo'] : key === 'toons' ? ['elephant_toon', 'buffalo_toon'] : [key];
  let list; try { list = await Promise.all(keys.map(animal)); } catch (e) { $('msg').textContent = 'Could not load that animal: ' + e.message; console.error(e); return; }
  if (id !== st.id) { list.forEach(a => { S.remove(a.helper); drop(a.o); }); return; }
  st.list.forEach(a => { S.remove(a.helper); a.helper.dispose(); drop(a.o); }); st.list = list; st.key = key; const fl = list[0].m.style === 'cel-shaded', re = fl !== st.flat; st.flat = fl; if (re) light();
  if (list.length > 1) { const w = (list[0].m.width + list[1].m.width) / 2 + .35; list[0].o.position.x = -w * .55; list[1].o.position.x = w * .55; }
  const h = Math.max(...list.map(a => a.m.height)), l = Math.max(...list.map(a => a.m.length)); st.h = h; st.l = l; const r = Math.max(h, l) * (list.length > 1 ? .85 : .62) + .35, z = fl ? 4096 : 2048; if (sun.shadow.mapSize.x !== z) { sun.shadow.mapSize.set(z, z); sun.shadow.map?.dispose(); sun.shadow.map = null; } Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 1, far: 40 }); sun.shadow.camera.updateProjectionMatrix();
  $('clips').replaceChildren(...name(list[0]).map(n => { const b = document.createElement('button'); b.textContent = n; b.dataset.n = n; b.onclick = () => { if (st.drive) mode(false); st.list.forEach(a => { a.now = LOOPS.has(n) ? a.now : null; start(a, n); }); mark(n); }; return b; }));
  if (!name(list[0]).includes(st.clip)) st.clip = 'Idle'; list.forEach(a => start(a, st.clip, 0)); mark(st.clip); look(); if (!keep) frame(); if (st.drive) mode(true);
  for (const b of $('who').children) b.setAttribute('aria-pressed', String(b.dataset.k === key)); info(); $('msg').textContent = ''; window.ready = true;
}
function frame() {
  const h = st.h, l = st.l, two = st.list.length > 1, cam = q.get('cam')?.split(',').map(Number); if (cam && !frame.done) { C.position.set(cam[0], cam[1], cam[2]); O.target.set(cam[3], cam[4], cam[5]); if (cam[6]) { C.fov = cam[6]; C.updateProjectionMatrix(); } frame.done = true; O.update(); return; }
  const d = Math.max(h, l * .8) * (two ? 2.9 : 2.35) * Math.max(1, 1.25 / C.aspect); O.target.set(0, h * .50, 0); C.position.set(d * .62, h * .72, d * .78); O.update();
}
const info = () => { const L_ = st.list; $('info').textContent = L_.map(a => `${a.m.name} · ${a.m.thai}\n${a.m.tris[+st.lod].toLocaleString()} triangles · ${a.m.bones} bones\n${a.m.height.toFixed(2)} m tall · ${a.m.length.toFixed(2)} m long`).join('\n\n') + (fps ? `\n${fps} frames per second` : ''); $('line').hidden = !st.flat; };
// ---------------------------------------------------------------- walk it yourself
const keys = new Set(), V = new THREE.Vector3(); let camYaw = 0;
function mode(on) {
  st.drive = on; $('drive').setAttribute('aria-pressed', String(on)); $('orbit').setAttribute('aria-pressed', String(!on)); $('help').hidden = !on; const a = st.list[0]; if (!a) return;
  const call = a.act.Trumpet ? 'trumpet' : 'bellow', eat = a.act.Eat ? 'eat' : 'graze'; $('help').textContent = `W A S D or arrows: move  ·  Shift: run  ·  Space: ${call}  ·  F: attack  ·  E: ${eat}  ·  drag: turn the camera`;
  if (on) { for (const n of ['Idle', 'Walk', 'Run']) { const x = a.act[n]; x.reset(); x.setLoop(THREE.LoopRepeat); x.enabled = true; x.setEffectiveWeight(n === 'Idle' ? 1 : 0); x.play(); } for (const [n, x] of Object.entries(a.act)) if (!['Idle', 'Walk', 'Run'].includes(n)) x.stop(); a.now = null; a.busy = false; a.w = [1, 0, 0]; a.one = 0; a.speed = 0; O.enablePan = false; const h = Math.max(st.h, st.l * .8); O.target.copy(a.o.position).setY(st.h * .70); C.position.copy(a.o.position).add(V.set(-Math.sin(a.yaw) * h * 3.3 + Math.cos(a.yaw) * h * 1.5, st.h * 1.16, -Math.cos(a.yaw) * h * 3.3 - Math.sin(a.yaw) * h * 1.5)); O.update(); for (const b of $('clips').children) b.setAttribute('aria-pressed', 'false'); R.domElement.focus(); }
  else { O.enablePan = true; const n = st.clip; st.list.forEach(b => { b.o.position.set(0, 0, 0); b.o.rotation.y = b.yaw = 0; Object.values(b.act).forEach(x => x.stop()); b.now = null; }); if (st.list.length > 1) { const w = (st.list[0].m.width + st.list[1].m.width) / 2 + .35; st.list[0].o.position.x = -w * .55; st.list[1].o.position.x = w * .55; } st.list.forEach(b => start(b, LOOPS.has(n) ? n : 'Idle', 0)); mark(LOOPS.has(n) ? n : 'Idle'); frame(); }
}
function once(n) { const a = st.list[0], x = a?.act[n] ?? a?.act[{ Trumpet: 'Bellow', Eat: 'Graze' }[n]]; if (!st.drive || !x || a.busy) return; x.reset(); x.setLoop(THREE.LoopOnce); x.clampWhenFinished = true; x.setEffectiveWeight(0); x.play(); a.busy = true; a.now = x; }
function drive(dt) {
  const a = st.list[0], c = a.m.clips, vw = c.Walk.speed, vr = c.Run.speed, dn = k => keys.has(k), f = (dn('KeyW') || dn('ArrowUp')) - (dn('KeyS') || dn('ArrowDown')), s = (dn('KeyA') || dn('ArrowLeft')) - (dn('KeyD') || dn('ArrowRight')), go = (f || s) && !a.busy, fast = keys.has('ShiftLeft') || keys.has('ShiftRight');
  const cy = Math.atan2(O.target.x - C.position.x, O.target.z - C.position.z); let want = go ? (fast ? vr : vw) : 0;
  if (go) { const t = cy + Math.atan2(s, f), d = Math.atan2(Math.sin(t - a.yaw), Math.cos(t - a.yaw)), rate = (fast ? 1.5 : 1.0) * Math.min(1, .35 + a.speed / vw); a.turn += (THREE.MathUtils.clamp(d * 2.4, -rate, rate) - a.turn) * (1 - Math.exp(-5 * dt)); want *= 1 - .45 * Math.min(1, Math.abs(d) / 1.6); } else a.turn *= Math.exp(-6 * dt);
  a.speed += THREE.MathUtils.clamp(want - a.speed, -vr * 1.1 * dt, vr * .75 * dt); if (Math.abs(a.speed) < .004 && !want) a.speed = 0; a.yaw += a.turn * dt; a.o.rotation.y = a.yaw; V.set(Math.sin(a.yaw), 0, Math.cos(a.yaw)).multiplyScalar(a.speed * dt); a.o.position.add(V); O.target.add(V); C.position.add(V);
  // blend standing, walking and running by speed; walking and running share one stride so that the feet stay in step
  const u = Math.min(1, a.speed / (vw * .55)), r = THREE.MathUtils.smoothstep(a.speed, vw * 1.15, vr * .92), x = a.now, dur = x ? x.getClip().duration : 1, left = x ? dur - x.time : 0; a.one += ((a.busy ? Math.min(1, left / .3) : 0) - a.one) * (1 - Math.exp(-14 * dt)); if (x && a.busy && left < .02) a.busy = false; if (x && !a.busy && a.one < .01) { x.stop(); a.now = null; a.one = 0; }
  const k = 1 - a.one, W = a.act.Walk, U = a.act.Run, I = a.act.Idle; I.setEffectiveWeight(k * (1 - u)); W.setEffectiveWeight(k * u * (1 - r)); U.setEffectiveWeight(k * u * r); if (x) x.setEffectiveWeight(a.one);
  const cyc = (1 - r) * vw * W.getClip().duration + r * vr * U.getClip().duration, ph = a.speed / Math.max(cyc, .01) * dt; a.phase = ((a.phase ?? 0) + ph) % 1; W.timeScale = U.timeScale = 0; W.time = a.phase * W.getClip().duration; U.time = a.phase * U.getClip().duration;
  O.target.y += (st.h * .70 - O.target.y) * (1 - Math.exp(-4 * dt)); if (go && !drag) { const b = Math.atan2(C.position.x - O.target.x, C.position.z - O.target.z), t = a.yaw + Math.PI, d = Math.atan2(Math.sin(t - b), Math.cos(t - b)) * (1 - Math.exp(-.55 * dt)) * (f < 0 ? 0 : 1), w = C.position.clone().sub(O.target).applyAxisAngle(THREE.Object3D.DEFAULT_UP, d); C.position.copy(O.target).add(w); }
}
let drag = false; R.domElement.addEventListener('pointerdown', () => drag = true); addEventListener('pointerup', () => drag = false);
addEventListener('keydown', e => { if (e.target.matches?.('select,input')) return; if (!st.drive) return; if (/^(Key[WASD]|Arrow|Space|Shift)/.test(e.code)) e.preventDefault(); if (e.repeat) return; keys.add(e.code); if (e.code === 'Space') once('Trumpet'); if (e.code === 'KeyF') once('Attack'); if (e.code === 'KeyE') once('Eat'); });
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
// ---------------------------------------------------------------- panel
for (const [k, t] of [['elephant', 'Elephant'], ['buffalo', 'Buffalo'], ['elephant_toon', 'Cartoon elephant'], ['buffalo_toon', 'Cartoon buffalo'], ['pair', 'Both real'], ['toons', 'Both cartoon']]) { const b = document.createElement('button'); b.textContent = t; b.dataset.k = k; b.onclick = () => { if (st.drive) mode(false); show(k); }; $('who').append(b); }
const flip = (id, k, f) => $(id).onclick = () => { st[k] = !st[k]; $(id).setAttribute('aria-pressed', String(st[k])); f?.(); };
flip('line', 'line', look); flip('wire', 'wire', look); flip('bones', 'bones', look); flip('slow', 'slow'); $('play').onclick = () => { st.play = !st.play; $('play').textContent = st.play ? 'Pause' : 'Play'; };
$('orbit').onclick = () => st.drive && mode(false); $('drive').onclick = () => { if (!st.drive) mode(true); }; $('sun').value = st.sun; $('sun').oninput = () => { st.sun = +$('sun').value; light(); }; $('lod').value = st.lod; $('lod').onchange = () => { st.lod = $('lod').value; show(st.key, true); };
// the middle of the picture is the middle of what the panel leaves free
const size = () => { const w = innerWidth, h = innerHeight, p = $('ui'), left = p && p.offsetWidth && w > 820 ? p.getBoundingClientRect().right : 0; R.setSize(w, h); C.aspect = w / h; if (left) C.setViewOffset(w, h, -left / 2, 0, w, h); else C.clearViewOffset(); C.updateProjectionMatrix(); }; addEventListener('resize', size); size();
let last = performance.now(), n = 0, t0 = last, fps = 0; const P = new THREE.Vector3();
function tick(dt) {
  F.wind.value += dt; const s = dt * (st.slow ? .2 : 1) * (st.play ? 1 : 0); if (st.drive && st.list[0]) drive(s); st.list.forEach(a => a.mx.update(s)); O.update();
  const p = st.list[0]?.o.position, c = st.drive && p ? p : S.position; F.centre.value.set(O.target.x, O.target.z); land.position.set(c.x, 0, c.z); sun.target.position.set(c.x, (st.h || 1) * .4, c.z); sun.position.copy(sun.target.position).addScaledVector(F.sunDir.value, 16);
  let i = 0; for (const a of st.list) for (const f of a.feet) { f.getWorldPosition(P); F.grassFeet.value[i++].set(P.x, P.z, (a.act.Eat ? .20 : .10) * a.m.height / (a.act.Eat ? 2.75 : 1.6) * 1.3, 1 - THREE.MathUtils.smoothstep(P.y, .12, .4)); } for (; i < 16; i++) F.grassFeet.value[i].w = 0; R.render(S, C);
}
window.step = (t, dt = 1 / 60) => { st.play = true; for (let k = 0; k < Math.round(t / dt); k++) { F.wind.value += dt; if (st.drive) drive(dt); st.list.forEach(a => a.mx.update(dt)); } tick(0); }; window.api = { st, show, mode, keys, C, O, S, R, once, toon, light };
if (!q.has('still')) R.setAnimationLoop(() => { const w = performance.now(), dt = Math.min(.05, (w - last) / 1000); last = w; tick(dt); if (++n && w - t0 > 1000) { fps = Math.round(n * 1000 / (w - t0)); if (!document.hidden && fps > 4 && fps < 27 && R.getPixelRatio() > 1) { R.setPixelRatio(Math.max(1, R.getPixelRatio() - .25)); size(); } n = 0; t0 = w; if (st.list.length) info(); } });
await show([...$('who').children].some(b => b.dataset.k === q.get('a')) ? q.get('a') : 'elephant'); if (q.has('still')) { step(+q.get('still') || 0); window.shot = true; }
