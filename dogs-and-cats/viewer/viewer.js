// Asset viewer: every breed in both styles, all behaviours, and one to walk yourself. Nothing is loaded from the internet.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toonify, toon } from './toon.js';
import * as F from './field.js';
/* thin hair fades away in the smaller mip levels: raise its alpha there so a coat keeps its body at a distance */
const keepHair = s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n{ vec2 q = vMapUv * vec2(textureSize(map, 0)); float l = max(0., .5 * log2(max(dot(dFdx(q), dFdx(q)), dot(dFdy(q), dFdy(q))))); diffuseColor.a = min(1., diffuseColor.a * (1. + .22 * l)); }'); };

const q = new URLSearchParams(location.search), $ = i => document.getElementById(i), TALL = 1.35;      // every animal is shown this tall, so that a chihuahua fills the picture too
if (q.has('bare')) document.body.classList.add('bare');
const R = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: q.has('bare') });
R.setPixelRatio(Math.min(devicePixelRatio, 1.5)); R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap; document.body.prepend(R.domElement); R.domElement.tabIndex = 0;
const S = new THREE.Scene(), C = new THREE.PerspectiveCamera(32, 1, .05, 2500), O = new OrbitControls(C, R.domElement); O.enableDamping = true; O.minDistance = .35; O.maxDistance = 40; O.maxPolarAngle = 1.62;
const sun = new THREE.DirectionalLight(0xfff0da, 3.3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0003; sun.shadow.normalBias = .012; sun.shadow.radius = 3; S.add(sun, sun.target);
const bounce = new THREE.HemisphereLight(0x000000, 0x6b5a38, .55); S.add(bounce);
const sky = F.sky(), land = F.ground(), lawn = F.grass(120000, 24), lawn2 = F.grass(84000, 130, 1); S.add(sky, land, lawn, lawn2);
const pm = new THREE.PMREMGenerator(R); let env = null;
const M = await (await fetch('../manifest.json')).json(), L = new GLTFLoader(), BY = Object.fromEntries(M.breeds.map(b => [b.key, b]));
M.breeds.sort((a, b) => a.title.localeCompare(b.title, 'en'));
const st = { key: '', kind: 'dogs', style: q.get('style') || 'realistic', lod: q.get('lod') || '0', clip: q.get('clip') || 'Idle', a: null, drive: false, slow: false, play: true, line: true, wire: false, bones: false, sun: +(q.get('sun') ?? 0), id: 0 };

// ---------------------------------------------------------------- light
function light() {
  const a = THREE.MathUtils.degToRad(st.sun + 35), e = THREE.MathUtils.degToRad(st.flat ? 46 : 42); F.sunDir.value.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)); F.flat.value = st.flat ? 1 : 0;
  if (env) env.dispose(); const t = new THREE.Scene(), u = sky.material.uniforms; t.add(sky); u.forEnv.value = 1; env = pm.fromScene(t, .01, .1, 10); u.forEnv.value = 0; S.add(sky);
  S.environment = env.texture; S.environmentIntensity = st.flat ? .78 : 1.15; R.toneMapping = st.flat ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping; R.toneMappingExposure = .90; sun.intensity = st.flat ? Math.PI : 4.2; sun.color.set(st.flat ? 0xffffff : 0xfff0da); bounce.intensity = st.flat ? 0 : .6;
  S.traverse(o => { if (o.isMesh) o.material.needsUpdate = true; });
}
// ---------------------------------------------------------------- animals
const load = u => new Promise((a, b) => L.load(u, a, undefined, b));
function drop(o) { S.remove(o); o.traverse(x => { if (!x.isMesh) return; x.geometry.dispose(); x.skeleton?.dispose(); for (const v of Object.values(x.material)) if (v?.isTexture) v.dispose(); x.material.dispose(); }); }
async function animal(key, style, lod) {
  const [kind, slug] = key.split('/'), m = BY[key], g = await load(`../models/${kind}/${style}/${slug}.glb`), o = g.scene, js = g.parser.json, far = [];
  // the file keeps the lighter mesh beside the scene (MSFT_lod); it shares the skeleton
  const i = js.nodes.findIndex(n => /_LOD1$/.test(n.name ?? '')); if (i >= 0) { const l = await g.parser.getDependency('node', i); (o.children[0] ?? o).add(l); l.traverse(x => x.isMesh && far.push(x)); } const near = []; o.traverse(x => x.isMesh && !far.includes(x) && near.push(x));
  if (style === 'cartoon') toonify(o);
  else o.traverse(x => { if (x.isMesh) { x.castShadow = x.receiveShadow = true; if (x.material.normalMap) x.material.normalMap.anisotropy = 8; if (/Hair$/.test(x.material.name)) { x.castShadow = false; x.material.alphaTest = .38; x.material.onBeforeCompile = keepHair; } } });
  o.traverse(x => { if (x.isMesh) { x.frustumCulled = false; if (x.material.map) x.material.map.anisotropy = 8; } });
  const k = TALL / m.height; o.scale.setScalar(k); const mx = new THREE.AnimationMixer(o), act = {}, ex = {}; g.animations.forEach((c, n) => { act[c.name] = mx.clipAction(c); ex[c.name] = js.animations[n].extras ?? {}; });
  const feet = []; o.traverse(x => { if (x.isBone && /^(Paw|HindPaw)_/.test(x.name)) feet.push(x); });
  const a = { key, style, m, k, o, mx, act, ex, feet, near, far, now: null, speed: 0, turn: 0, yaw: 0, helper: new THREE.SkeletonHelper(o) }; a.helper.visible = false;
  mx.addEventListener('finished', e => { if (e.action !== a.now || st.drive) return; const n = NEXT[e.action.getClip().name]; if (n === null) return; start(a, n ?? 'Idle', .35); mark(n ?? 'Idle'); }); return a;
}
// where a behaviour leads when it is over; null: it holds its last picture
const NEXT = { SitDown: 'Sit', LieDown: 'Lie', FallAsleep: 'Sleep', WakeUp: 'Lie', RollOver: 'Lie', Die: null };
const loops = (a, n) => a.ex[n]?.loop !== false;
function start(a, n, fade = .25) {
  const x = a.act[n] ?? a.act.Idle, old = a.now; if (old === x && loops(a, x.getClip().name)) return;
  x.reset(); x.setLoop(loops(a, x.getClip().name) ? THREE.LoopRepeat : THREE.LoopOnce); x.clampWhenFinished = true; x.enabled = true; x.setEffectiveWeight(1).setEffectiveTimeScale(1);
  for (const y of Object.values(a.act)) if (y !== x && y !== old && y.isRunning()) y.stop(); if (old && old !== x) x.crossFadeFrom(old, fade, false); x.play(); a.now = x;
}
const words = n => n.replace(/([a-z])([A-Z])/g, (_, a, b) => a + ' ' + b.toLowerCase());
const mark = n => { st.clip = n; for (const b of $('clips').children) b.setAttribute('aria-pressed', String(!st.drive && b.dataset.n === n)); };
function look() { const a = st.a; if (!a) return; a.helper.visible = st.bones; const one = st.lod === '1' && a.far.length; for (const [l, on] of [[a.near, !one], [a.far, one]]) for (const x of l) { x.visible = !!on && (st.line || !/_Outline/.test(x.material.name)); x.material.wireframe = st.wire; } }
function button(a, n) {
  const b = document.createElement('button'); b.textContent = words(n); b.dataset.n = n;
  b.onclick = () => { if (st.drive) { once(n); return; } if (!loops(a, n)) a.now = null, a.mx.stopAllAction(); start(a, n); mark(n); }; return b;
}
async function show(key, keep = false) {
  if (!BY[key]) key = M.breeds[0].key; const id = ++st.id, style = st.style; $('msg').textContent = 'Loading…'; let a;
  try { a = await animal(key, style, st.lod); } catch (e) { if (id === st.id) $('msg').textContent = 'Could not load that breed: ' + e.message; console.error(e); return; }
  if (id !== st.id) { drop(a.o); return; }
  if (st.a) { S.remove(st.a.helper); st.a.helper.dispose(); drop(st.a.o); } S.add(a.o, a.helper); const first = !st.a; st.a = a; st.key = key; const fl = style === 'cartoon'; if (fl !== st.flat) { st.flat = fl; light(); }
  const r = 1.9, z = fl ? 4096 : 2048; if (sun.shadow.mapSize.x !== z) { sun.shadow.mapSize.set(z, z); sun.shadow.map?.dispose(); sun.shadow.map = null; } Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 1, far: 40 }); sun.shadow.camera.updateProjectionMatrix();
  $('clips').replaceChildren(...Object.keys(a.act).map(n => button(a, n))); if (!a.act[st.clip]) st.clip = 'Idle'; start(a, st.clip, 0); mark(st.clip); look(); if (first || !keep) frame(); if (st.drive) mode(true);
  st.kind = key.split('/')[0]; for (const k of ['dogs', 'cats']) $(k).setAttribute('aria-pressed', String(k === st.kind)); for (const k of ['realistic', 'cartoon']) $(k).setAttribute('aria-pressed', String(k === st.style)); for (const li of $('list').children) li.setAttribute('aria-selected', String(li.dataset.k === key)); info(); $('msg').textContent = ''; window.ready = true;
}
function frame() {
  const cam = q.get('cam')?.split(',').map(Number); if (cam && !frame.done) { C.position.set(cam[0], cam[1], cam[2]); O.target.set(cam[3], cam[4], cam[5]); if (cam[6]) { C.fov = cam[6]; C.updateProjectionMatrix(); } frame.done = true; O.update(); return; }
  const d = 4.9 * Math.max(1, 1.05 / C.aspect); rise = 0; O.target.set(0, TALL * .56, 0); C.position.set(d * .70, TALL * .98, d * .70); O.update();
}
const info = () => { const a = st.a; if (!a) return; const f = a.m[a.style]; $('info').textContent = `${a.m.title}\n${Math.round(a.m.height * 100)} cm at the shoulder\n${f.tris[+st.lod].toLocaleString()} triangles · ${M.bones} bones\n${Object.keys(a.act).length} behaviours · ${(f.bytes / 1e6).toFixed(1)} MB` + (fps ? `\n${fps} frames per second` : ''); $('line').hidden = !st.flat; };
function list() {
  const w = $('find').value.trim().toLowerCase(), l = M.breeds.filter(b => w ? b.title.toLowerCase().includes(w) : b.key.startsWith(st.kind));
  $('list').replaceChildren(...l.map(b => { const li = document.createElement('li'), s = document.createElement('span'); li.role = 'option'; li.dataset.k = b.key; li.textContent = b.title; s.textContent = `${Math.round(b.height * 100)} cm`; li.append(s); li.setAttribute('aria-selected', String(b.key === st.key)); li.onclick = () => show(b.key, true); return li; }));
}
$('list').addEventListener('keydown', e => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.code]; if (!d) return; e.preventDefault(); e.stopPropagation(); const c = [...$('list').children], i = c.findIndex(x => x.dataset.k === st.key), n = c[Math.max(0, Math.min(c.length - 1, i + d))]; if (n) { n.scrollIntoView({ block: 'nearest' }); show(n.dataset.k, true); } });
// ---------------------------------------------------------------- walk it yourself
const keys = new Set(), V = new THREE.Vector3(), GAITS = ['Idle', 'Walk', 'Trot', 'Run'];
function mode(on) {
  st.drive = on; $('drive').setAttribute('aria-pressed', String(on)); $('orbit').setAttribute('aria-pressed', String(!on)); $('help').hidden = !on; const a = st.a; if (!a) return;
  $('help').textContent = `W A S D or arrows: move  ·  Shift: run  ·  Space: jump  ·  F: ${a.act.Bark ? 'bark' : 'meow'}  ·  E: eat  ·  any behaviour from the list`;
  rise = 0; if (on) { for (const [n, x] of Object.entries(a.act)) { x.stop(); if (GAITS.includes(n)) { x.reset(); x.setLoop(THREE.LoopRepeat); x.enabled = true; x.setEffectiveWeight(n === 'Idle' ? 1 : 0); x.play(); } } a.now = null; a.busy = false; a.one = 0; a.speed = 0; a.phase = 0; O.enablePan = false; O.target.copy(a.o.position).setY(TALL * .7); C.position.copy(a.o.position).add(V.set(-Math.sin(a.yaw) * 4.4 + Math.cos(a.yaw) * 2, 1.9, -Math.cos(a.yaw) * 4.4 - Math.sin(a.yaw) * 2)); O.update(); for (const b of $('clips').children) b.setAttribute('aria-pressed', 'false'); R.domElement.focus(); }
  else { O.enablePan = true; a.o.position.set(0, 0, 0); a.o.rotation.y = a.yaw = 0; Object.values(a.act).forEach(x => x.stop()); a.now = null; start(a, 'Idle', 0); mark('Idle'); frame(); }
}
function once(n) { const a = st.a, x = a?.act[n]; if (!st.drive || !x || a.busy || GAITS.includes(n)) return; if (a.now && a.now !== x) a.now.stop(); x.reset(); x.setLoop(loops(a, n) ? THREE.LoopRepeat : THREE.LoopOnce); x.clampWhenFinished = true; x.setEffectiveWeight(a.one); x.play(); a.busy = !loops(a, n); a.hold = !a.busy; a.air = n === 'Jump' || n === 'Pounce'; a.now = x; }
function drive(dt) {
  const a = st.a, sp = n => a.ex[n].speed * a.k, vw = sp('Walk'), vt = sp('Trot'), vr = sp('Run'), dn = k => keys.has(k), f = (dn('KeyW') || dn('ArrowUp')) - (dn('KeyS') || dn('ArrowDown')), s = (dn('KeyA') || dn('ArrowLeft')) - (dn('KeyD') || dn('ArrowRight')), go = (f || s) && (!a.busy || a.air), fast = keys.has('ShiftLeft') || keys.has('ShiftRight');
  if (go && a.hold) a.hold = false; const cy = Math.atan2(O.target.x - C.position.x, O.target.z - C.position.z); let want = go ? (fast ? vr : vw * 1.05) : 0;
  if (go) { const t = cy + Math.atan2(s, f), d = Math.atan2(Math.sin(t - a.yaw), Math.cos(t - a.yaw)), rate = (fast ? 2.4 : 1.8) * Math.min(1, .35 + a.speed / vw); a.turn += (THREE.MathUtils.clamp(d * 3, -rate, rate) - a.turn) * (1 - Math.exp(-6 * dt)); want *= 1 - .45 * Math.min(1, Math.abs(d) / 1.6); } else a.turn *= Math.exp(-8 * dt);
  a.speed += THREE.MathUtils.clamp(want - a.speed, -vr * 1.6 * dt, vr * 1.1 * dt); if (Math.abs(a.speed) < .01 && !want) a.speed = 0; a.yaw += a.turn * dt; a.o.rotation.y = a.yaw; V.set(Math.sin(a.yaw), 0, Math.cos(a.yaw)).multiplyScalar(a.speed * dt); a.o.position.add(V); O.target.add(V); C.position.add(V);
  // standing, walking, trotting and running are blended by speed; the gaits share one stride so that the feet stay in step
  const ss = THREE.MathUtils.smoothstep, u = Math.min(1, a.speed / (vw * .55)), t = ss(a.speed, vw * 1.12, vt * .92), r = ss(a.speed, vt * 1.05, vr * .92), x = a.now, dur = x ? x.getClip().duration : 1, left = x ? dur - x.time : 0; a.one += (((a.busy ? Math.min(1, left / .3) : a.hold ? 1 : 0)) - a.one) * (1 - Math.exp(-12 * dt)); if (x && a.busy && left < .02) a.busy = false; if (x && !a.busy && !a.hold && a.one < .01) { x.stop(); a.now = null; a.one = 0; }
  const k = 1 - a.one, w = { Idle: 1 - u, Walk: u * (1 - t), Trot: u * t * (1 - r), Run: u * t * r }; let cyc = 0, all = 0; for (const n of GAITS) { a.act[n].setEffectiveWeight(k * w[n]); if (n !== 'Idle') { cyc += w[n] * sp(n) * a.act[n].getClip().duration; all += w[n]; } } if (x) x.setEffectiveWeight(a.one);
  cyc = all > .001 ? cyc / all : vw * a.act.Walk.getClip().duration; a.phase = ((a.phase ?? 0) + a.speed / Math.max(cyc, .01) * dt) % 1; for (const n of GAITS.slice(1)) { a.act[n].timeScale = 0; a.act[n].time = a.phase * a.act[n].getClip().duration; }
  O.target.y += (TALL * .7 - O.target.y) * (1 - Math.exp(-4 * dt)); if (go && !drag) { const b = Math.atan2(C.position.x - O.target.x, C.position.z - O.target.z), t_ = a.yaw + Math.PI, d = Math.atan2(Math.sin(t_ - b), Math.cos(t_ - b)) * (1 - Math.exp(-.7 * dt)) * (f < 0 ? 0 : 1); C.position.sub(O.target).applyAxisAngle(THREE.Object3D.DEFAULT_UP, d).add(O.target); }
}
let drag = false; R.domElement.addEventListener('pointerdown', () => drag = true); addEventListener('pointerup', () => drag = false);
addEventListener('keydown', e => { if (e.target.matches?.('select,input')) return; if (!st.drive) return; if (/^(Key[WASD]|Arrow|Space|Shift)/.test(e.code)) e.preventDefault(); if (e.repeat) return; keys.add(e.code); if (e.code === 'Space') once('Jump'); if (e.code === 'KeyF') once(st.a.act.Bark ? 'Bark' : 'Meow'); if (e.code === 'KeyE') once('Eat'); });
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
// ---------------------------------------------------------------- panel
for (const k of ['dogs', 'cats']) $(k).onclick = () => { $('find').value = ''; if (st.kind !== k) { st.kind = k; list(); $('list').scrollTop = 0; show(M.breeds.find(b => b.key.startsWith(k)).key, true); } else list(); };
for (const k of ['realistic', 'cartoon']) $(k).onclick = () => { if (st.style !== k) { st.style = k; show(st.key, true); } };
$('find').oninput = list;
const flip = (id, k, f) => $(id).onclick = () => { st[k] = !st[k]; $(id).setAttribute('aria-pressed', String(st[k])); f?.(); };
flip('line', 'line', look); flip('wire', 'wire', look); flip('bones', 'bones', look); flip('slow', 'slow'); $('play').onclick = () => { st.play = !st.play; $('play').textContent = st.play ? 'Pause' : 'Play'; };
$('orbit').onclick = () => st.drive && mode(false); $('drive').onclick = () => { if (!st.drive) mode(true); }; $('sun').value = st.sun; $('sun').oninput = () => { st.sun = +$('sun').value; light(); }; $('lod').value = st.lod; $('lod').onchange = () => { st.lod = $('lod').value; look(); info(); };
// the middle of the picture is the middle of what the panel leaves free
const size = () => { const w = innerWidth, h = innerHeight, p = $('ui'), left = p && p.offsetWidth && w > 820 ? p.getBoundingClientRect().right : 0, low = p && p.offsetWidth && w <= 640 ? h - p.getBoundingClientRect().top : 0; R.setSize(w, h); C.aspect = w / h; if (left || low) C.setViewOffset(w, h, -left / 2, low / 2, w, h); else C.clearViewOffset(); C.updateProjectionMatrix(); }; addEventListener('resize', size); size();
let last = performance.now(), n = 0, t0 = last, fps = 0; const P = new THREE.Vector3();
let rise = 0;      // the picture moves up with an animal that stands on its hind legs
function follow(a, dt) {
  const b = a.head ||= a.o.getObjectByName('Head'); if (!b) return; const y = b.getWorldPosition(V).y, d = (Math.max(0, y - TALL * 1.04) * .85 - rise) * (1 - Math.exp(-5 * dt)); rise += d; O.target.y += d; C.position.y += d;
}
function tick(dt) {
  F.wind.value += dt; const s = dt * (st.slow ? .2 : 1) * (st.play ? 1 : 0), a = st.a; if (st.drive && a) drive(s); a?.mx.update(s); O.update();
  if (a && !st.drive) follow(a, dt); const c = st.drive && a ? a.o.position : S.position; F.centre.value.set(O.target.x, O.target.z); land.position.set(c.x, 0, c.z); sun.target.position.set(c.x, TALL * .5, c.z); sun.position.copy(sun.target.position).addScaledVector(F.sunDir.value, 16);
  let i = 0; if (a) for (const f of a.feet) { f.getWorldPosition(P); F.grassFeet.value[i++].set(P.x, P.z, .10, 1 - THREE.MathUtils.smoothstep(P.y, .10, .32)); } for (; i < 16; i++) F.grassFeet.value[i].w = 0; R.render(S, C);
}
window.step = (t, dt = 1 / 60) => { st.play = true; for (let k = 0; k < Math.round(t / dt); k++) { F.wind.value += dt; if (st.drive) drive(dt); st.a?.mx.update(dt); if (st.a && !st.drive) follow(st.a, dt); } tick(0); }; window.api = { st, show, mode, keys, C, O, S, R, once, toon, light, M };
if (!q.has('still')) R.setAnimationLoop(() => { const w = performance.now(), dt = Math.min(.05, (w - last) / 1000); last = w; tick(dt); if (++n && w - t0 > 1000) { fps = Math.round(n * 1000 / (w - t0)); if (!document.hidden && fps > 4 && fps < 27 && R.getPixelRatio() > 1) { R.setPixelRatio(Math.max(1, R.getPixelRatio() - .25)); size(); } n = 0; t0 = w; info(); } });
const want = q.get('a') || 'dogs/golden-retriever'; st.kind = want.split('/')[0]; list(); await show(want); document.querySelector('#list [aria-selected=true]')?.scrollIntoView({ block: 'center' }); if (q.has('still')) { step(+q.get('still') || 0); window.shot = true; }
