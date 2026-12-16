// QuadRL flight viewer: plays back trajectories exported by scripts/export_viewer.py.
//
// World frame is the simulator's: metres, Z up. Quaternions are (x, y, z, w) like PyBullet.
// Sections: data loading -> three.js scene (ground, drones, gates, trails) -> legend and
// readouts -> distance plot -> playback -> main loop -> UI wiring. No build step: this file is
// an ES module served as is, or inlined into viewer/standalone.html by export_viewer.py.
import * as THREE from './vendor/three.module.min.js';

const PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600'];
const SPEEDS = [0.25, 0.5, 1, 2, 4];
const TRAIL_SEC = 2.0;          // bright part of the trail; older path stays faint
const DRONE_SCALE = 3;          // default exaggeration so the ~10 cm Crazyflie is visible
const CF_ARM = 0.046, CF_ROTOR_R = 0.023;
const TARGET_COLOR = '#e5484d';

const $ = (id) => document.getElementById(id);
const state = {
  trajs: [], time: 0, duration: 0, playing: false, speed: 1, loop: true,
  scale: DRONE_SCALE, follow: false, dark: false,
};

// ------------------------------------------------------------------ data
function normalise(raw, i) {
  const n = raw.t.length;
  const flat = (rows, k) => Float32Array.from(rows.flat()).subarray(0, n * k);   // [[x,y,z],...] -> flat
  const tr = {
    label: raw.label || `${raw.controller ?? 'trajectory'} ${i + 1}`,
    controller: raw.controller ?? '?', seed: raw.seed, env: raw.env ?? '', crashed: !!raw.crashed,
    t: Float32Array.from(raw.t), pos: flat(raw.pos, 3), quat: flat(raw.quat, 4), target: flat(raw.target, 3),
    waypoints: raw.waypoints || [], gates: raw.gates || [], metrics: raw.metrics || {}, visible: true,
    perturbation: raw.perturbation || null, race: raw.race || null,
  };
  tr.dist = raw.dist ? Float32Array.from(raw.dist) : Float32Array.from({ length: n }, (_, k) => Math.hypot(
    tr.pos[3 * k] - tr.target[3 * k],
    tr.pos[3 * k + 1] - tr.target[3 * k + 1],
    tr.pos[3 * k + 2] - tr.target[3 * k + 2]));
  tr.tilt = raw.tilt ? Float32Array.from(raw.tilt) : Float32Array.from({ length: n }, (_, k) => {
    const [x, y] = [tr.quat[4 * k], tr.quat[4 * k + 1]];           // body z-axis vs world z
    return THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(1 - 2 * (x * x + y * y), -1, 1)));
  });
  tr.color = PALETTE[i % PALETTE.length];
  return tr;
}

function unpack(payload) {
  // Accepts a bundle {trajectories:[...]}, a single trajectory, or an array of either.
  if (Array.isArray(payload)) return payload.flatMap(unpack);
  if (payload && Array.isArray(payload.trajectories)) return payload.trajectories;
  if (payload && payload.t && payload.pos) return [payload];
  throw new Error('not a QuadRL trajectory JSON');
}

async function loadInitial() {
  const inline = document.getElementById('quadrl-data');
  if (inline) return JSON.parse(inline.textContent);
  const url = new URLSearchParams(location.search).get('data') || 'data/index.json';
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const manifest = await res.json();
  if (!manifest.files) return manifest;
  const base = url.replace(/[^/]*$/, '');
  const parts = await Promise.all(manifest.files.map((f) => fetch(base + f).then((r) => r.json())));
  return { title: manifest.title, trajectories: parts.flatMap(unpack) };
}

// Index of the last sample at or before t, plus fraction to the next one (for smooth playback).
function sampleAt(tr, t) {
  const ts = tr.t, n = ts.length;
  if (t <= ts[0]) return [0, 0];
  if (t >= ts[n - 1]) return [n - 1, 0];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid; else hi = mid; }
  return [lo, (t - ts[lo]) / (ts[hi] - ts[lo])];
}

// ------------------------------------------------------------------ three.js scene
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 200);
camera.up.set(0, 0, 1);
const controls = new THREE.OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;

scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(2, -3, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.5, far: 20 });
scene.add(sun, sun.target);

const world = new THREE.Group();   // everything that depends on the loaded data
scene.add(world);

function textSprite(text, color, px = 48) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = `600 ${px}px system-ui, sans-serif`;
  c.width = Math.ceil(ctx.measureText(text).width) + 16; c.height = px + 16;
  ctx.font = `600 ${px}px system-ui, sans-serif`;
  ctx.fillStyle = color; ctx.textBaseline = 'middle'; ctx.fillText(text, 8, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthWrite: false, transparent: true }));
  const h = 0.09;
  s.scale.set(h * c.width / c.height, h, 1);
  return s;
}

function buildGround(bounds) {
  const g = new THREE.Group();
  const half = Math.max(2, Math.ceil(Math.max(...bounds.min.toArray().slice(0, 2).map(Math.abs),
    ...bounds.max.toArray().slice(0, 2).map(Math.abs)) + 1));
  const dark = state.dark;
  const minor = new THREE.GridHelper(2 * half, 8 * half, dark ? 0x2c2c2c : 0xeceef1, dark ? 0x2c2c2c : 0xeceef1);
  const major = new THREE.GridHelper(2 * half, 2 * half, dark ? 0x4a4a4a : 0xc9ced6, dark ? 0x4a4a4a : 0xc9ced6);
  for (const grid of [minor, major]) { grid.rotation.x = Math.PI / 2; g.add(grid); }
  minor.position.z = -0.0015;
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(4 * half, 4 * half),
    new THREE.ShadowMaterial({ opacity: dark ? 0.35 : 0.14 }));
  shadow.receiveShadow = true;
  shadow.position.z = -0.002;
  g.add(shadow);
  const axes = new THREE.AxesHelper(0.25);
  axes.position.z = 0.001;
  g.add(axes);
  const labelColor = dark ? '#a0a0a0' : '#666666';
  for (let m = 1; m <= half; m++) {          // metre scale along +x and +y
    const sx = textSprite(`${m} m`, labelColor); sx.position.set(m, -0.1, 0.02); g.add(sx);
    const sy = textSprite(`${m} m`, labelColor); sy.position.set(-0.14, m, 0.02); g.add(sy);
  }
  return g;
}

function makeDrone(color) {
  const root = new THREE.Group();
  const model = new THREE.Group();
  root.add(model);
  const a = CF_ARM;
  const dark = new THREE.MeshStandardMaterial({ color: 0x2a2b30, roughness: 0.6, metalness: 0.1 });
  const paint = new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.05 });
  const rear = new THREE.MeshStandardMaterial({ color: 0xd8d9de, roughness: 0.5, transparent: true, opacity: 0.9 });
  const add = (geo, mat, x = 0, y = 0, z = 0, rz = 0) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, y, z); m.rotation.z = rz; m.castShadow = true; model.add(m); return m;
  };
  add(new THREE.BoxGeometry(0.7 * a, 0.5 * a, 0.24 * a), paint);                        // body
  add(new THREE.BoxGeometry(2 * a * 1.02, 0.12 * a, 0.08 * a), dark, 0, 0, 0, Math.PI / 4);  // arms (X layout)
  add(new THREE.BoxGeometry(2 * a * 1.02, 0.12 * a, 0.08 * a), dark, 0, 0, 0, -Math.PI / 4);
  const rotorGeo = new THREE.CylinderGeometry(CF_ROTOR_R, CF_ROTOR_R, 0.05 * a, 32);
  rotorGeo.rotateX(Math.PI / 2);
  [45, -45, 135, -135].forEach((deg, k) => {      // front pair painted, so heading is readable
    const r = THREE.MathUtils.degToRad(deg);
    add(rotorGeo, k < 2 ? paint : rear, a * Math.cos(r), a * Math.sin(r), 0.09 * a);
    add(new THREE.CylinderGeometry(0.1 * a, 0.1 * a, 0.18 * a, 12).rotateX(Math.PI / 2), dark,
      a * Math.cos(r), a * Math.sin(r), 0.02 * a);
  });
  model.scale.setScalar(state.scale);
  root.userData.model = model;
  return root;
}

function makeGate(g) {
  const grp = new THREE.Group();
  const s = g.size / 2, bar = 0.04;
  const mat = new THREE.MeshStandardMaterial({ color: 0x8a5cf6, roughness: 0.5 });
  const parts = [[0, 0, s + bar / 2, bar, 2 * s + 2 * bar, bar], [0, 0, -s - bar / 2, bar, 2 * s + 2 * bar, bar],
    [0, s + bar / 2, 0, bar, bar, 2 * s], [0, -s - bar / 2, 0, bar, bar, 2 * s]];
  for (const [x, y, z, w, d, h] of parts) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), mat);
    m.position.set(x, y, z); m.castShadow = true; grp.add(m);
  }
  grp.position.set(...g.pos);
  grp.rotation.z = g.yaw || 0;
  return grp;
}

function makeTargetMarker(p) {
  const grp = new THREE.Group();
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.025, 24, 16),
    new THREE.MeshStandardMaterial({ color: TARGET_COLOR, roughness: 0.4, transparent: true, opacity: 0.9 }));
  sphere.position.set(...p);
  const lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...p), new THREE.Vector3(p[0], p[1], 0)]);
  const drop = new THREE.Line(lineGeo, new THREE.LineDashedMaterial({
    color: TARGET_COLOR, dashSize: 0.04, gapSize: 0.03, transparent: true, opacity: 0.6,
  }));
  drop.computeLineDistances();
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.06, 40),
    new THREE.MeshBasicMaterial({ color: TARGET_COLOR, transparent: true, opacity: 0.55, side: THREE.DoubleSide }));
  ring.position.set(p[0], p[1], 0.002);
  grp.add(sphere, drop, ring);
  grp.userData.sphere = sphere;
  return grp;
}

function makeTrail(tr) {
  const n = tr.t.length;
  const geo = new THREE.LineGeometry();
  geo.setPositions(tr.pos);
  geo.setColors(new Float32Array(3 * n).fill(1));
  const mat = new THREE.LineMaterial({ vertexColors: true, linewidth: 3, worldUnits: false });
  const line = new THREE.Line2(geo, mat);
  line.frustumCulled = false;
  geo.instanceCount = 0;
  return line;
}

const tmpA = new THREE.Color(), tmpB = new THREE.Color(), tmpC = new THREE.Color();
function updateTrail(tr, i) {
  // Segments 0..i-1 are drawn; the last TRAIL_SEC fade from full colour to a faint tint.
  const geo = tr.trail.geometry;
  geo.instanceCount = i;
  const buf = geo.attributes.instanceColorStart.data;   // interleaved [start rgb, end rgb] per segment
  const arr = buf.array;
  tmpA.set(tr.color);
  tmpB.set(state.dark ? '#191919' : '#ffffff').lerp(tmpA, 0.3);
  const tNow = tr.t[i];
  for (let k = 0; k < i; k++) {
    for (let e = 0; e < 2; e++) {
      const f = THREE.MathUtils.clamp(1 - (tNow - tr.t[k + e]) / TRAIL_SEC, 0, 1);
      tmpC.copy(tmpB).lerp(tmpA, f);
      const o = 6 * k + 3 * e;
      arr[o] = tmpC.r; arr[o + 1] = tmpC.g; arr[o + 2] = tmpC.b;
    }
  }
  buf.needsUpdate = true;
}

let targetMarkers = [];
function buildWorld() {
  world.clear();
  const bounds = new THREE.Box3();
  const keys = new Set();
  targetMarkers = [];
  const addTarget = (p) => {
    const key = p.map((v) => v.toFixed(3)).join(',');
    if (keys.has(key)) return;
    keys.add(key);
    const m = makeTargetMarker(p);
    m.userData.pos = new THREE.Vector3(...p);
    targetMarkers.push(m); world.add(m);
    bounds.expandByPoint(m.userData.pos);
  };
  const gates = new Set();
  for (const tr of state.trajs) {
    for (let k = 0; k < tr.t.length; k++) {
      bounds.expandByPoint(new THREE.Vector3(tr.pos[3 * k], tr.pos[3 * k + 1], tr.pos[3 * k + 2]));
      addTarget([tr.target[3 * k], tr.target[3 * k + 1], tr.target[3 * k + 2]]);
    }
    tr.waypoints.forEach(addTarget);
    for (const g of tr.gates) {
      const key = JSON.stringify(g);
      if (gates.has(key)) continue;
      gates.add(key);
      world.add(makeGate(g));
      bounds.expandByPoint(new THREE.Vector3(...g.pos));
    }
    tr.drone = makeDrone(tr.color);
    tr.trail = makeTrail(tr);
    world.add(tr.drone, tr.trail);
  }
  if (bounds.isEmpty()) bounds.set(new THREE.Vector3(-1, -1, 0), new THREE.Vector3(1, 1, 1));
  addWindArrow(bounds);
  bounds.min.z = Math.min(bounds.min.z, 0);
  state.bounds = bounds;
  state.ground = buildGround(bounds);
  world.add(state.ground);
  state.duration = Math.max(0, ...state.trajs.map((tr) => tr.t[tr.t.length - 1]));
  $('timeline').max = state.duration || 1;
}

// Wind (from domain-randomisation metadata): one arrow upwind of the first target, pointing downwind.
function addWindArrow(bounds) {
  const p = state.trajs.map((tr) => tr.perturbation).find((q) => q && q.wind_force);
  if (!p) return;
  const f = p.wind_force, mag = Math.hypot(f[0], f[1]);
  if (mag < 1e-9) return;
  const dir = new THREE.Vector3(f[0] / mag, f[1] / mag, 0);
  const tr0 = state.trajs[0];
  const tgt = new THREE.Vector3(tr0.target[0], tr0.target[1], tr0.target[2]);
  const len = 0.5;
  const origin = tgt.clone().addScaledVector(dir, -(len + 0.35));
  const arrow = new THREE.ArrowHelper(dir, origin, len, 0x5b6b7f, 0.12, 0.07);
  arrow.line.material.linewidth = 2;
  world.add(arrow);
  const accel = p.wind_accel != null ? `${(+p.wind_accel).toFixed(1)} m/s²` : `${(mag * 1000).toFixed(0)} mN`;
  const mass = p.mass_scale != null && Math.abs(p.mass_scale - 1) > 1e-6
    ? ` · mass ${(+p.mass_scale).toFixed(2)}×` : '';
  const label = textSprite(`wind ${accel}${mass}`, state.dark ? '#c8c8c8' : '#4a5563', 40);
  label.position.copy(origin).add(new THREE.Vector3(0, 0, 0.12));
  world.add(label);
  bounds.expandByPoint(origin);
}

function resetCamera() {
  const b = state.bounds;
  const c = b.getCenter(new THREE.Vector3());
  const r = Math.max(0.6, b.getSize(new THREE.Vector3()).length() / 2);
  const d = 1.25 * r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2));
  controls.target.copy(c);
  camera.position.copy(c).add(new THREE.Vector3(0.55, -0.75, 0.42).normalize().multiplyScalar(d));
  controls.update();
}

// ------------------------------------------------------------------ UI: legend + readout
function buildLegend() {
  const root = $('legend');
  root.innerHTML = '';
  state.trajs.forEach((tr) => {
    const m = tr.metrics || {};
    const meta = (tr.race ? [tr.env, `${tr.race.track} · ${tr.race.laps} laps`] : [tr.env,
      m.mean_err_m != null ? `mean err ${(+m.mean_err_m).toFixed(3)} m` : null,
      m.settle_time_s != null ? `settles ${(+m.settle_time_s).toFixed(2)} s` : null]).filter(Boolean).join(' · ');
    const el = document.createElement('div');
    el.className = 'traj';
    el.innerHTML = `
      <div class="traj-head">
        <span class="swatch" style="background:${tr.color}"></span>
        <span class="traj-name" title="${escapeHtml(tr.label)}">${escapeHtml(tr.label)}</span>
        ${tr.crashed ? '<span class="badge">crashed</span>' : ''}
        <input type="checkbox" checked title="Show / hide" aria-label="Show ${escapeHtml(tr.label)}">
      </div>
      <div class="traj-meta muted">${escapeHtml(meta)}</div>
      <dl class="readout mono">
        <dt>position</dt><dd data-k="pos">–</dd>
        <dt>error to target</dt><dd data-k="err">–</dd>
        <dt>tilt</dt><dd data-k="tilt">–</dd>
        ${tr.race ? '<dt>gates · lap</dt><dd data-k="race">–</dd>' : ''}
      </dl>`;
    el.querySelector('input').addEventListener('change', (e) => {
      tr.visible = e.target.checked;
      tr.drone.visible = tr.trail.visible = tr.visible;
      el.classList.toggle('hidden-traj', !tr.visible);
      drawPlotBase();
    });
    tr.readout = Object.fromEntries([...el.querySelectorAll('dd')].map((d) => [d.dataset.k, d]));
    root.appendChild(el);
  });
}

function escapeHtml(s) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(s).replace(/[&<>"']/g, (c) => entities[c]);
}

// ------------------------------------------------------------------ plot (distance to target vs time)
const plot = $('plot');
const plotCtx = plot.getContext('2d');
let plotBase = null;    // offscreen canvas with the static part
const PAD = { l: 34, r: 8, t: 8, b: 20 };

function niceStep(range, target = 4) {
  const raw = range / target, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}

function drawPlotBase() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = plot.clientWidth || 300, h = plot.clientHeight || 160;
  plot.width = Math.round(w * dpr); plot.height = Math.round(h * dpr);
  plotBase = document.createElement('canvas');
  plotBase.width = plot.width; plotBase.height = plot.height;
  const ctx = plotBase.getContext('2d');
  ctx.scale(dpr, dpr);
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue('--muted').trim(), border = css.getPropertyValue('--border').trim();
  const T = state.duration || 1;
  const vis = state.trajs.filter((tr) => tr.visible);
  const dmax = Math.max(0.05, ...vis.map((tr) => Math.max(...tr.dist))) * 1.05;
  const X = (t) => PAD.l + (w - PAD.l - PAD.r) * t / T, Y = (d) => h - PAD.b - (h - PAD.t - PAD.b) * d / dmax;
  ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = muted; ctx.strokeStyle = border; ctx.lineWidth = 1;
  const ys = niceStep(dmax);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = 0; v <= dmax + 1e-9; v += ys) {
    ctx.beginPath(); ctx.moveTo(PAD.l, Y(v) + 0.5); ctx.lineTo(w - PAD.r, Y(v) + 0.5); ctx.stroke();
    ctx.fillText(v.toFixed(ys < 0.1 ? 2 : 1), PAD.l - 5, Y(v));
  }
  const xs = niceStep(T, 5);
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let v = 0; v <= T + 1e-9; v += xs) ctx.fillText(`${+v.toFixed(2)}s`, X(v), h - PAD.b + 5);
  ctx.lineJoin = 'round';
  for (const tr of vis) {
    ctx.strokeStyle = tr.color; ctx.lineWidth = 2; ctx.beginPath();
    tr.t.forEach((t, k) => (k ? ctx.lineTo(X(t), Y(tr.dist[k])) : ctx.moveTo(X(t), Y(tr.dist[k]))));
    ctx.stroke();
  }
  plotBase.geom = { w, h, X, Y, T, dpr };
}

function drawPlot() {
  if (!plotBase) return;
  const { h, X, Y, dpr } = plotBase.geom;
  plotCtx.setTransform(1, 0, 0, 1, 0, 0);
  plotCtx.clearRect(0, 0, plot.width, plot.height);
  plotCtx.drawImage(plotBase, 0, 0);
  plotCtx.scale(dpr, dpr);
  const x = X(Math.min(state.time, plotBase.geom.T));
  plotCtx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--text').trim();
  plotCtx.globalAlpha = 0.7; plotCtx.lineWidth = 1;
  plotCtx.beginPath(); plotCtx.moveTo(x + 0.5, PAD.t); plotCtx.lineTo(x + 0.5, h - PAD.b); plotCtx.stroke();
  plotCtx.globalAlpha = 1;
  for (const tr of state.trajs) {
    if (!tr.visible) continue;
    const [i] = sampleAt(tr, state.time);
    plotCtx.fillStyle = tr.color;
    plotCtx.beginPath(); plotCtx.arc(X(tr.t[i]), Y(tr.dist[i]), 3.5, 0, 2 * Math.PI); plotCtx.fill();
  }
}

function seekFromPlot(ev) {
  if (!plotBase) return;
  const r = plot.getBoundingClientRect();
  const { w, T } = plotBase.geom;
  setTime(THREE.MathUtils.clamp((ev.clientX - r.left - PAD.l) / (w - PAD.l - PAD.r), 0, 1) * T);
}
plot.addEventListener('pointerdown', (e) => { plot.setPointerCapture(e.pointerId); seekFromPlot(e); });
plot.addEventListener('pointermove', (e) => { if (plot.hasPointerCapture(e.pointerId)) seekFromPlot(e); });

// ------------------------------------------------------------------ playback
const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
let lastReadout = 0;

function applyTime(forceReadout = false) {
  const t = state.time;
  for (const tr of state.trajs) {
    const [i, f] = sampleAt(tr, t);
    const j = Math.min(i + 1, tr.t.length - 1);
    const P = tr.pos, Q = tr.quat;
    tr.drone.position.set(P[3 * i] + f * (P[3 * j] - P[3 * i]), P[3 * i + 1] + f * (P[3 * j + 1] - P[3 * i + 1]),
      P[3 * i + 2] + f * (P[3 * j + 2] - P[3 * i + 2]));
    qa.set(Q[4 * i], Q[4 * i + 1], Q[4 * i + 2], Q[4 * i + 3]);
    qb.set(Q[4 * j], Q[4 * j + 1], Q[4 * j + 2], Q[4 * j + 3]);
    tr.drone.quaternion.slerpQuaternions(qa, qb, f);
    updateTrail(tr, i);
    tr.idx = i;
  }
  // Highlight targets that are currently active for any drone.
  const near = (tr, axis, v) => Math.abs(tr.target[3 * tr.idx + axis] - v) < 1e-3;
  for (const m of targetMarkers) {
    const { x, y, z } = m.userData.pos;
    const active = state.trajs.some((tr) => tr.visible && near(tr, 0, x) && near(tr, 1, y) && near(tr, 2, z));
    m.userData.sphere.scale.setScalar(active ? 1.3 : 0.8);
    m.userData.sphere.material.opacity = active ? 0.95 : 0.45;
  }
  $('clock').textContent = `t = ${t.toFixed(2)} s`;
  $('time-label').textContent = `${t.toFixed(2)} / ${state.duration.toFixed(2)} s`;
  $('timeline').value = t;
  const now = performance.now();
  if (forceReadout || now - lastReadout > 60) {
    lastReadout = now;
    for (const tr of state.trajs) {
      const i = tr.idx, p = tr.drone.position;
      tr.readout.pos.textContent = `${fmt(p.x)} ${fmt(p.y)} ${fmt(p.z)} m`;
      tr.readout.err.textContent = `${tr.dist[i].toFixed(3)} m`;
      tr.readout.tilt.textContent = `${tr.tilt[i].toFixed(1)}°`;
      if (tr.race) tr.readout.race.textContent = raceText(tr.race, t);
    }
  }
  drawPlot();
}
// Gate racing: gates passed so far and the lap being flown (or the lap times once finished).
function raceText(race, t) {
  const passed = race.pass_times.filter((x) => x <= t + 1e-6).length;
  const total = race.n_gates * race.laps;
  if (passed >= total && race.finished) {
    return `${passed}/${total} · done ${race.lap_times.map((x) => x.toFixed(2)).join(' + ')} s`;
  }
  const lap = Math.min(race.laps, Math.floor(passed / race.n_gates) + 1);
  return `${passed}/${total} · lap ${lap}/${race.laps}`;
}
const fmt = (v) => (v >= 0 ? ' ' : '') + v.toFixed(2);

function setTime(t) {
  state.time = THREE.MathUtils.clamp(t, 0, state.duration);
  applyTime(true);
}

function setPlaying(on) {
  if (on && state.time >= state.duration) state.time = 0;
  state.playing = on;
  $('btn-play').classList.toggle('playing', on);
  $('btn-play').setAttribute('aria-label', on ? 'Pause' : 'Play');
}

function setSpeed(s) {
  state.speed = s;
  for (const b of $('speeds').children) b.classList.toggle('on', +b.dataset.speed === s);
}

function setScale(big) {
  state.scale = big ? DRONE_SCALE : 1;
  $('btn-scale').classList.toggle('on', big);
  $('btn-scale').textContent = big ? '3× size' : 'true size';
  for (const tr of state.trajs) tr.drone.userData.model.scale.setScalar(state.scale);
}

function setDark(on) {
  state.dark = on;
  document.documentElement.dataset.theme = on ? 'dark' : 'light';
  $('btn-theme').textContent = on ? 'Light' : 'Dark';
  scene.background = new THREE.Color(on ? '#191919' : '#ffffff');
  try { localStorage.setItem('quadrl-theme', on ? 'dark' : 'light'); } catch { /* file:// in some browsers */ }
  if (state.trajs.length) {
    world.remove(state.ground);
    state.ground = buildGround(state.bounds);
    world.add(state.ground);
    applyTime(true);
  }
  drawPlotBase(); drawPlot();
}

// ------------------------------------------------------------------ main loop
const prevTarget = new THREE.Vector3();
let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  if (state.playing && state.trajs.length) {
    state.time += dt * state.speed;
    if (state.time >= state.duration) {
      if (state.loop) state.time = 0; else { state.time = state.duration; setPlaying(false); }
    }
    applyTime();
  }
  if (state.follow && state.trajs.length) {
    const lead = state.trajs.find((tr) => tr.visible) || state.trajs[0];
    prevTarget.copy(controls.target);
    controls.target.lerp(lead.drone.position, 1 - Math.exp(-dt / 0.25));
    camera.position.add(controls.target.clone().sub(prevTarget));
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

function resize() {
  const stage = $('stage');
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
  for (const tr of state.trajs) tr.trail.material.resolution.set(w, h);
  drawPlotBase(); drawPlot();
}

function setData(payload, sourceName) {
  const raw = unpack(payload);
  state.trajs = raw.map(normalise);
  buildWorld();
  buildLegend();
  resetCamera();
  const envs = [...new Set(state.trajs.map((t) => t.env).filter(Boolean))].join(', ');
  $('subtitle').textContent = `${payload.title || sourceName || ''}${payload.title || sourceName ? ' · ' : ''}` +
    `${state.trajs.length} trajector${state.trajs.length === 1 ? 'y' : 'ies'}${envs ? ' · ' + envs : ''}`;
  $('empty').hidden = state.trajs.length > 0;
  resize();
  setTime(0);
  setPlaying(true);
}

// ------------------------------------------------------------------ wiring
$('btn-play').addEventListener('click', () => setPlaying(!state.playing));
$('timeline').addEventListener('input', (e) => setTime(+e.target.value));
for (const b of $('speeds').children) b.addEventListener('click', () => setSpeed(+b.dataset.speed));
$('btn-loop').addEventListener('click', () => {
  state.loop = !state.loop;
  $('btn-loop').classList.toggle('on', state.loop);
});
$('btn-scale').addEventListener('click', () => setScale(state.scale === 1));
$('btn-follow').addEventListener('click', () => {
  state.follow = !state.follow;
  $('btn-follow').classList.toggle('on', state.follow);
});
$('btn-reset').addEventListener('click', () => {
  state.follow = false;
  $('btn-follow').classList.remove('on');
  resetCamera();
});
$('btn-theme').addEventListener('click', () => setDark(!state.dark));
window.addEventListener('resize', resize);
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
  const step = 1 / 30;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!state.playing); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); setPlaying(false); setTime(state.time + step); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); setPlaying(false); setTime(state.time - step); }
  else if (e.key === 'Home') setTime(0);
  else if (e.key === 's' || e.key === 'S') $('btn-scale').click();
  else if (e.key === 'f' || e.key === 'F') $('btn-follow').click();
  else if (e.key === 'r' || e.key === 'R') $('btn-reset').click();
  else if (e.key === 'd' || e.key === 'D') $('btn-theme').click();
  else if (e.key === 'l' || e.key === 'L') $('btn-loop').click();
  else if (e.key === '+' || e.key === ']') {
    setSpeed(SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(state.speed) + 1)]);
  }
  else if (e.key === '-' || e.key === '[') setSpeed(SPEEDS[Math.max(0, SPEEDS.indexOf(state.speed) - 1)]);
});

async function readFiles(files) {
  const payloads = await Promise.all([...files].map((f) => f.text().then(JSON.parse)));
  setData({ trajectories: payloads.flatMap(unpack) }, files.length === 1 ? files[0].name : `${files.length} files`);
}
$('file-input').addEventListener('change', (e) => readFiles(e.target.files).catch(showError));
const stage = $('stage');
stage.addEventListener('dragover', (e) => { e.preventDefault(); stage.classList.add('dragover'); });
stage.addEventListener('dragleave', () => stage.classList.remove('dragover'));
stage.addEventListener('drop', (e) => {
  e.preventDefault(); stage.classList.remove('dragover');
  readFiles(e.dataTransfer.files).catch(showError);
});

function showError(err) {
  console.error(err);
  $('subtitle').textContent = `could not load data: ${err.message || err}`;
}

let initialDark = false;
try { initialDark = localStorage.getItem('quadrl-theme') === 'dark'; } catch { /* ignore */ }
if (new URLSearchParams(location.search).has('dark')) initialDark = true;
setDark(initialDark);
resize();
requestAnimationFrame(frame);
loadInitial()
  .then((payload) => setData(payload))
  .catch((err) => {
    console.warn('no initial data:', err.message || err);
    $('empty').hidden = false;
  });

// Small hook for automated tests / screenshots.
window.quadrlViewer = { state, setTime, setPlaying, setDark, setScale, resetCamera };
