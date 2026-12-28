import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { toonify, light } from './toon.js';
const $ = s => document.querySelector(s), ROOT = new URL('../', import.meta.url).href;
const CAT = { chase: 'Chase', circle: 'Circle', sing: 'Singing', race: 'Race', jump: 'Jump', throw: 'Aim', ball: 'Ball', board: 'Board', toy: 'Toy', make: 'Make-believe', kite: 'Kites', contest: 'Contest', team: 'Team', dance: 'Dance', ground: 'Ground' };
const KIND = { props: 'Game pieces', bases: 'Bases', environment: 'Scenery' }, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const S = { tab: 'games', cat: '', q: '', id: '', t: 0, dur: 4, play: !still, speed: 1, tick: null, token: 0 };

// ---- stage -------------------------------------------------------------------------------------------------------
const R = new THREE.WebGLRenderer({ canvas: $('#c'), antialias: true, powerPreference: 'high-performance' }); R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap; R.toneMapping = THREE.NoToneMapping;
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(26, 1, .05, 200), orbit = new OrbitControls(cam, R.domElement); orbit.enableDamping = true; orbit.maxPolarAngle = 1.62; orbit.minDistance = .4; orbit.maxDistance = 40;
const sun = new THREE.DirectionalLight(0xffffff, 1); sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); sun.shadow.bias = -.0004; sun.shadow.normalBias = .012; sun.shadow.radius = 1.2; scene.add(sun, sun.target);
const LOOK = { day: ['#d3e9ee', '#f4f1dd', '#ffffff', '#ffffff', 46, -34], dusk: ['#c97f9c', '#ffd98e', '#ffdcae', '#cfa3c4', 62, -58], moon: ['#1c2a55', '#5b78a8', '#b4c8f2', '#7f8ccf', 40, 32] };
const sky = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, uniforms: { a: { value: new THREE.Color() }, b: { value: new THREE.Color() } }, vertexShader: 'varying vec2 v; void main(){ v = uv; gl_Position = vec4(position.xy, 1., 1.); }', fragmentShader: 'uniform vec3 a, b; varying vec2 v; void main(){ gl_FragColor = vec4(mix(b, a, v.y), 1.); }' })); sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);
let radius = 3;
function setLook(k) {
  const [a, b, l, s, tilt, head] = LOOK[k], c = h => new THREE.Color().setStyle(h, THREE.LinearSRGBColorSpace); sky.material.uniforms.a.value.copy(c(a)); sky.material.uniforms.b.value.copy(c(b)); light.lit.value.set(l); light.shade.value.set(s);
  const t = tilt * Math.PI / 180, h = head * Math.PI / 180; sun.userData.d = new THREE.Vector3(Math.sin(t) * Math.sin(h), Math.cos(t), Math.sin(t) * Math.cos(h)); aimSun();
}
function aimSun(c = sun.target.position) { sun.target.position.copy(c); sun.position.copy(c).addScaledVector(sun.userData.d, 20); const k = sun.shadow.camera; k.left = k.bottom = -radius; k.right = k.top = radius; k.near = 1; k.far = 40; k.updateProjectionMatrix(); }
const home = { p: new THREE.Vector3(), t: new THREE.Vector3(), fov: 26 };
function setHome(p, t, fov) { home.p.copy(p); home.t.copy(t); home.fov = fov; goHome(); }
function goHome() { const w = $('#view').clientWidth / Math.max($('#view').clientHeight, 1), k = Math.max(1, 1.25 / w); cam.fov = home.fov; orbit.target.copy(home.t); cam.position.copy(home.p).sub(home.t).multiplyScalar(k).add(home.t); cam.updateProjectionMatrix(); orbit.update(); }
function size() { const v = $('#view'), w = v.clientWidth, h = v.clientHeight; R.setSize(w, h, false); cam.aspect = w / Math.max(h, 1); cam.updateProjectionMatrix(); }
new ResizeObserver(size).observe($('#view'));

// ---- loading -----------------------------------------------------------------------------------------------------
const loader = new GLTFLoader(), files = new Map(); let DB, byId = {};
const load = url => { if (!files.has(url)) files.set(url, loader.loadAsync(ROOT + url).catch(() => new Promise(r => setTimeout(r, 400)).then(() => loader.loadAsync(ROOT + url))).then(g => { toonify(g.scene); return g; }, e => { files.delete(url); throw e; })); return files.get(url); };
const path = id => `glb/${byId[id].group}/${id}.glb`;
let world = new THREE.Group(); scene.add(world);
function clear() { world.traverse(o => { if (o.isInstancedMesh) o.dispose(); if (o.isSkinnedMesh) o.skeleton.dispose(); }); scene.remove(world); world = new THREE.Group(); scene.add(world); S.tick = null; }
const m4 = (a, o = 0) => new THREE.Matrix4().compose(new THREE.Vector3(a[o], a[o + 1], a[o + 2]), new THREE.Quaternion(a[o + 3], a[o + 4], a[o + 5], a[o + 6]), new THREE.Vector3(a[o + 7], a[o + 8], a[o + 9]));
async function openGame(id, tok) {
  const [d, bin] = await Promise.all([fetch(ROOT + `sets/${id}.json`).then(r => r.json()), fetch(ROOT + `sets/${id}.bin`).then(r => r.arrayBuffer())]);
  const names = [...new Set(d.items.map(i => i.k ? `glb/kids_lite/${i.k}.glb` : path(i.p)))]; const G = new Map(); await Promise.all(names.map(async n => G.set(n, await load(n)))); if (tok !== S.token) return;
  clear(); const n = d.frames, movers = [], stat = new Map();
  for (const it of d.items) {
    if (it.p) {
      const g = G.get(path(it.p)).scene;
      if (it.m) { if (!stat.has(it.p)) stat.set(it.p, []); stat.get(it.p).push(m4(it.m)); }
      else { const o = g.clone(true); o.matrixAutoUpdate = true; world.add(o); movers.push({ o, a: new Float32Array(bin, it.a, n * 10) }); }
    } else {
      const o = cloneSkinned(G.get(`glb/kids_lite/${it.k}.glb`).scene), rig = o.children.length === 1 ? o.children[0] : o, bones = d.bones.map(b => o.getObjectByName(b.replace('.', ''))), hips = o.getObjectByName('hips'); let face = null; o.traverse(x => { if (x.isMesh) { x.frustumCulled = false; if (x.morphTargetInfluences) { face = x; } } }); world.add(o);
      movers.push({ o, a: it.a !== undefined ? new Float32Array(bin, it.a, n * 10) : null, bones, hips, rest: hips.position.clone(), hip: new Float32Array(bin, it.hip, n * 3), rot: new Int16Array(bin, it.rot, n * bones.length * 4), fw: new Uint8Array(bin, it.face, n * 8), face }); if (it.arm) d.bones.forEach((b, i) => { if (b.startsWith('arm')) bones[i].scale.setScalar(it.arm); if (b.startsWith('hand')) bones[i].scale.setScalar(1 / it.arm); }); if (it.m) { m4(it.m).decompose(o.position, o.quaternion, o.scale); }
    }
  }
  for (const [id_, L] of stat) { G.get(path(id_)).scene.updateMatrixWorld(true); G.get(path(id_)).scene.traverse(x => { if (!x.isMesh) return; const im = new THREE.InstancedMesh(x.geometry, x.material, L.length); L.forEach((m, i) => im.setMatrixAt(i, new THREE.Matrix4().multiplyMatrices(m, x.matrixWorld))); im.castShadow = x.castShadow; im.receiveShadow = x.receiveShadow; im.userData.outline = x.userData.outline; im.computeBoundingSphere(); world.add(im); }); }
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), K = 1 / 32767, B = d.bones.length;
  S.dur = d.sec; S.tick = t => {
    const f = (t % 1) * n, i = Math.floor(f) % n, j = (i + 1) % n, w = f - Math.floor(f), mix = (a, s, k) => a[i * s + k] * (1 - w) + a[j * s + k] * w;
    for (const m of movers) {
      if (m.a) { const a = m.a, x = i * 10, y = j * 10, jump = Math.hypot(a[x] - a[y], a[x + 1] - a[y + 1], a[x + 2] - a[y + 2]) > .6 || Math.min(a[x + 7], a[y + 7]) < .02 && a[x + 7] !== a[y + 7]; const u = jump ? 0 : w; m.o.position.set(a[x] + (a[y] - a[x]) * u, a[x + 1] + (a[y + 1] - a[x + 1]) * u, a[x + 2] + (a[y + 2] - a[x + 2]) * u); qa.fromArray(a, x + 3); qb.fromArray(a, y + 3); m.o.quaternion.slerpQuaternions(qa, qb, u); m.o.scale.set(a[x + 7] + (a[y + 7] - a[x + 7]) * u, a[x + 8] + (a[y + 8] - a[x + 8]) * u, a[x + 9] + (a[y + 9] - a[x + 9]) * u); }
      if (m.bones) { m.hips.position.set(m.rest.x + mix(m.hip, 3, 0), m.rest.y + mix(m.hip, 3, 1), m.rest.z + mix(m.hip, 3, 2)); for (let b = 0; b < B; b++) { const p = (i * B + b) * 4, q = (j * B + b) * 4; qa.set(m.rot[p] * K, m.rot[p + 1] * K, m.rot[p + 2] * K, m.rot[p + 3] * K); qb.set(m.rot[q] * K, m.rot[q + 1] * K, m.rot[q + 2] * K, m.rot[q + 3] * K); m.bones[b].quaternion.slerpQuaternions(qa, qb, w); } if (m.face) for (let k = 0; k < 8; k++) m.face.morphTargetInfluences[k] = mix(m.fw, 8, k) / 255; }
    }
  };
  S.tick(S.t = S.play ? 0 : d.t); radius = 4.6; aimSun(new THREE.Vector3(0, .5, 0)); setHome(new THREE.Vector3(...d.cam.loc), new THREE.Vector3(...d.cam.at), d.cam.fov);
}
async function openAsset(id, tok) {
  const [g, b] = await Promise.all([load(path(id)), byId[id].group === 'bases' || ['sky', 'line', 'fx'].includes(byId[id].kind) ? null : load('glb/bases/base_grass_m.glb')]); if (tok !== S.token) return; clear(); const o = g.scene.clone(true); world.add(o); const bx = new THREE.Box3().setFromObject(o), c = bx.getCenter(new THREE.Vector3()), s = bx.getSize(new THREE.Vector3()), r = s.length() / 2;
  if (Math.hypot(c.x, c.z) > .3 * r) { o.position.x -= c.x; o.position.z -= c.z; }                                    // worn pieces keep the pivot of the body part: centre them for display
  const low = bx.min.y < -.12 * s.y - .02 ? bx.min.y : 0;                                                            // hanging pieces have the pivot on top: put the grass under them
  if (b) { const k = Math.max(Math.hypot(s.x, s.z) / 2 * .85, .05) / 1.25, q = b.scene.clone(true); q.scale.set(k, Math.min(k, 1), k); q.position.y = low; world.add(q); }
  S.dur = 9; S.tick = t => { world.rotation.y = t * Math.PI * 2; }; S.t = .06; S.tick(S.t); radius = Math.max(r * 1.7, .2); aimSun(new THREE.Vector3(0, c.y, 0)); c.x = c.z = 0; setHome(new THREE.Vector3(.0, .42, 1).normalize().multiplyScalar(r * 4.9).add(c), c, 28);
}
async function openKid(id, tok) {
  const [g, b] = await Promise.all([load(`glb/kids/${id}.glb`), load('glb/bases/base_grass_s.glb')]); if (tok !== S.token) return; clear(); const o = cloneSkinned(g.scene); o.traverse(x => { if (x.isMesh) x.frustumCulled = false; }); const f = b.scene.clone(true); f.scale.set(.62, .7, .62); world.add(o, f); const mx = new THREE.AnimationMixer(o); let act;
  S.setClip = n => { mx.stopAllAction(); const c = g.animations.find(a => a.name === n); act = mx.clipAction(c); act.play(); S.dur = c.duration; S.t = 0; }; S.setClip($('#clip').value || 'idle'); S.tick = t => { act.time = (t % 1) * S.dur; mx.update(0); }; radius = 1.3; aimSun(new THREE.Vector3(0, .5, 0)); setHome(new THREE.Vector3(.75, 1.05, 3.3), new THREE.Vector3(0, .47, 0), 26);
}

// ---- library -----------------------------------------------------------------------------------------------------
const rows = () => { const q = S.q.trim().toLowerCase(), k = S.tab; return DB[k].filter(x => (!S.cat || (k === 'games' ? x.cat : x.group) === S.cat) && (!q || `${x.id} ${x.th} ${x.en} ${x.how || ''} ${x.region || ''}`.toLowerCase().includes(q))); };
function draw() {
  document.querySelectorAll('nav button').forEach(b => { b.setAttribute('aria-selected', b.dataset.tab === S.tab); b.querySelector('b').textContent = DB[b.dataset.tab].length; });
  const C = S.tab === 'games' ? CAT : S.tab === 'assets' ? KIND : {}, have = new Set(DB[S.tab].map(x => x.cat || x.group)); $('#chips').replaceChildren(...Object.entries({ '': 'All', ...C }).filter(([k]) => !k ? Object.keys(C).length : have.has(k)).map(([k, v]) => { const b = document.createElement('button'); b.textContent = v; b.setAttribute('aria-pressed', S.cat === k); b.onclick = () => { S.cat = k; draw(); }; return b; }));
  const L = rows(); $('#list').replaceChildren(...L.map(x => { const b = document.createElement('button'), i = new Image(), n = document.createElement('span'), e = document.createElement('small'); b.className = S.tab === 'assets' ? 'a' : ''; b.setAttribute('role', 'option'); b.dataset.id = x.id; b.setAttribute('aria-selected', x.id === S.id); i.loading = 'lazy'; i.alt = ''; i.src = `${ROOT}renders/thumbs/${S.tab}/${x.id}.webp`; n.lang = 'th'; n.textContent = x.th; e.textContent = x.en; b.append(i, n, e); b.onclick = () => { open(S.tab, x.id); $('#side').classList.remove('open'); }; return b; }));
  if (!L.length) { const p = document.createElement('p'); p.textContent = 'Nothing matches. Try another word, or choose All.'; $('#list').append(p); }
}
async function open(tab, id) {
  const x = DB[tab].find(v => v.id === id); if (!x) return; const tok = ++S.token; S.id = id; if (tab !== S.tab) { S.tab = tab; S.cat = ''; S.q = $('#q').value = ''; draw(); }
  document.querySelectorAll('#list button').forEach(b => b.setAttribute('aria-selected', b.dataset.id === id)); $('#text h2').textContent = x.th; $('#text h3').textContent = x.en; $('#text p').textContent = x.how || (tab === 'kids' ? 'Rigged character with 28 bones, 8 face shapes and ' + DB.clips.length + ' looping moves.' : ''); const tg = tab === 'games' ? [CAT[x.cat], x.region, `${x.kids.length} ${x.kids.length === 1 ? 'player' : 'players'}`, `${x.sec} s loop`] : tab === 'assets' ? [KIND[x.group], `${x.tris.toLocaleString('en')} triangles`, x.size && x.size.map(v => v.toFixed(2)).join(' × ') + ' m', `${x.kb.toLocaleString('en')} KB`] : ['About 42,000 triangles', 'Light version: 8,000']; $('#tags').replaceChildren(...tg.filter(Boolean).map(t => Object.assign(document.createElement('span'), { textContent: t })));
  $('#cliprow').hidden = tab !== 'kids'; const u = tab === 'assets' ? path(id) : tab === 'kids' ? `glb/kids/${id}.glb` : ''; $('#dl').hidden = !u; if (u) $('#dl').href = ROOT + u; history.replaceState(null, '', `#${tab}/${id}`); document.title = `${x.th} · ${x.en}`; const wait = setTimeout(() => { if (tok === S.token) $('#load').hidden = false; }, 180); $('#err').hidden = true;
  try { await { games: openGame, assets: openAsset, kids: openKid }[tab](id, tok); } catch (e) { console.error(e); if (tok === S.token) { $('#err').textContent = `Could not load “${x.en}”. Check that the glb and sets folders sit next to the viewer folder, then reload.`; $('#err').hidden = false; } }
  clearTimeout(wait); if (tok === S.token) { $('#load').hidden = true; lines(); }
}
const lines = () => world.traverse(o => { if (o.userData.outline || o.material?.name === 'TG_outline') o.visible = $('#lines').checked; });
const step = d => { const L = rows(), i = L.findIndex(x => x.id === S.id); if (L.length) { open(S.tab, L[(i + d + L.length) % L.length].id); document.querySelector('#list [aria-selected=true]')?.scrollIntoView({ block: 'nearest' }); } };
const setPlay = p => { S.play = p; $('#play').textContent = p ? '❚❚' : '▶'; $('#play').setAttribute('aria-label', p ? 'Pause' : 'Play'); };
document.querySelectorAll('nav button').forEach(b => b.onclick = () => { S.tab = b.dataset.tab; S.cat = ''; S.q = $('#q').value = ''; draw(); $('#list').scrollTop = 0; });
$('#q').oninput = e => { S.q = e.target.value; draw(); }; $('#prev').onclick = () => step(-1); $('#next').onclick = () => step(1); $('#play').onclick = () => setPlay(!S.play); $('#home').onclick = goHome; $('#menu').onclick = () => $('#side').classList.add('open'); $('#close').onclick = () => $('#side').classList.remove('open');
$('#scrub').oninput = e => { setPlay(false); S.t = +e.target.value; S.tick?.(S.t); }; $('#speed').onchange = e => S.speed = +e.target.value; $('#sun').onchange = e => setLook(e.target.value); $('#lines').onchange = lines; $('#clip').onchange = e => S.setClip?.(e.target.value);
addEventListener('keydown', e => { if (/INPUT|SELECT|BUTTON/.test(e.target.tagName) && e.key !== 'Escape') return; if (e.key === ' ') { e.preventDefault(); setPlay(!S.play); } if (e.key === 'ArrowRight') step(1); if (e.key === 'ArrowLeft') step(-1); if (e.key === 'Escape') $('#side').classList.remove('open'); });
let last = performance.now();
R.setAnimationLoop(now => { const dt = Math.min((now - last) / 1000, .1); last = now; if (S.tick && S.play) { S.t = (S.t + dt * S.speed / S.dur) % 1; $('#scrub').value = S.t; S.tick(S.t); } if (S.play) light.time.value = (light.time.value + dt * S.speed / 6) % 1; orbit.update(); R.render(scene, cam); });
setPlay(S.play); setLook('day'); size();
DB = await fetch(ROOT + 'catalog.json').then(r => r.json()); DB.assets.forEach(a => byId[a.id] = a); $('#clip').append(...DB.clips.map(c => Object.assign(document.createElement('option'), { value: c.id, textContent: `${c.en} · ${c.th}` }))); draw();
const [t0, i0] = location.hash.slice(1).split('/'); open(DB[t0] ? t0 : 'games', DB[t0]?.some(x => x.id === i0) ? i0 : 'ngu_kin_hang'); addEventListener('hashchange', () => { const [t, i] = location.hash.slice(1).split('/'); if (DB[t] && i !== S.id) open(t, i); });
window.tg = { S, scene, cam, orbit, R, open, light };
