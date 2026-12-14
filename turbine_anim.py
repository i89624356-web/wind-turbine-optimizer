"""3D turbine animation (Three.js) embedded as an HTML component."""

import json
import numpy as np


def induction_from_cp(cp):
    """Solve Cp = 4a(1-a)^2 for the axial induction factor a in [0, 1/3]."""
    cp = float(np.clip(cp, 0.0, 16 / 27))
    lo, hi = 0.0, 1 / 3
    for _ in range(50):
        mid = (lo + hi) / 2
        if 4 * mid * (1 - mid) ** 2 < cp:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def blade_sections(naca4_coords, radius, thickness, camber, twist_root,
                   twist_tip=2.0, camber_pos=0.4, n_sections=22, n_points=22):
    p = camber_pos if camber > 0 else 0
    xu, yu, xl, yl = naca4_coords(camber, p, thickness, n_points)
    cx = np.concatenate([xu, xl[-2:0:-1]])
    ct = np.concatenate([yu, yl[-2:0:-1]])

    sections = []
    for frac in np.linspace(0, 1, n_sections):
        r = radius * (0.1 + 0.9 * frac)
        tw = np.radians(twist_root + (twist_tip - twist_root) * frac)
        chord = (0.8 - 0.5 * frac) * radius / 5.0
        cc = (cx - 0.25) * chord
        tt = ct * chord
        x = cc * np.sin(tw) - tt * np.cos(tw)
        z = cc * np.cos(tw) + tt * np.sin(tw)
        y = np.full_like(x, r)
        sections.append(np.column_stack([x, y, z]).round(4).ravel().tolist())
    return sections


def turbine_animation_html(naca4_coords, wind_speed, radius, thickness, camber,
                           twist_root, cp, power_w, tsr):
    a = induction_from_cp(cp)
    omega = tsr * wind_speed / radius
    params = {
        "V": float(wind_speed),
        "R": float(radius),
        "a": a,
        "omega": omega,
        "rpm": omega * 60 / (2 * np.pi),
        "tsr": float(tsr),
        "cp": float(cp),
        "kw": float(power_w) / 1000,
        "swirl": 2 * a * (1 - a) / max(tsr, 1.0) ** 2 * omega,
        "sections": blade_sections(naca4_coords, radius, thickness, camber, twist_root),
    }
    return _TEMPLATE.replace("__PARAMS__", json.dumps(params))


_TEMPLATE = r"""
<div id="wrap">
  <canvas id="c"></canvas>
  <div id="hud"></div>
  <div class="tag" id="tagIn"></div>
  <div class="tag" id="tagOut"></div>
  <div id="legend">
    <div class="lt">바람 속도 (m/s)</div>
    <div id="bar"></div>
    <div class="ll"><span id="lmin"></span><span id="lmax"></span></div>
    <div class="ll sub"><span>느림</span><span>빠름</span></div>
  </div>
  <div id="ctrl">재생 속도 <input type="range" id="spd" min="0.05" max="1" step="0.05" value="0.3"> <span id="spdv"></span></div>
  <div id="note">BEM 운동량 이론 기반 개략 시각화 (CFD 아님) · 드래그: 회전 · 휠: 확대</div>
</div>
<style>
  html, body { margin: 0; background: transparent; }
  #wrap { position: relative; width: 100%; height: 600px; background: #0b1220; border-radius: 12px;
          overflow: hidden; font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; color: #dbe7ff; }
  #c { width: 100%; height: 100%; display: block; }
  #hud { position: absolute; left: 14px; top: 14px; display: flex; flex-wrap: wrap; gap: 8px; max-width: calc(100% - 28px); }
  .tile { background: rgba(16,26,46,0.85); border: 1px solid #2a3f66; border-radius: 10px; padding: 8px 14px; min-width: 96px; }
  .tile .k { font-size: 12px; color: #9fb4d9; }
  .tile .v { font-size: 26px; font-weight: 700; color: #fff; line-height: 1.2; }
  .tile .v small { font-size: 13px; font-weight: 500; color: #c3d2ee; margin-left: 3px; }
  .tile .s { font-size: 11px; color: #8fa3c8; }
  .tile.hl { border-color: #facc15; }
  .tile.hl .v { color: #fde047; }
  .tag { position: absolute; transform: translate(-50%, -50%); white-space: nowrap; font-size: 15px; font-weight: 700;
         color: #fff; background: rgba(11,18,32,0.82); border: 2px solid; border-radius: 999px; padding: 5px 14px; pointer-events: none; }
  .tag small { font-weight: 500; font-size: 12px; color: #c3d2ee; }
  #legend { position: absolute; right: 14px; bottom: 44px; width: 200px; font-size: 13px;
            background: rgba(16,26,46,0.85); border: 1px solid #2a3f66; padding: 8px 12px; border-radius: 10px; }
  #bar { height: 12px; border-radius: 6px; margin: 6px 0 3px;
         background: linear-gradient(90deg, #2b6cff, #22d3ee, #4ade80, #facc15, #ef4444); }
  .ll { display: flex; justify-content: space-between; font-weight: 700; color: #fff; }
  .ll.sub { font-weight: 400; font-size: 11px; color: #9fb4d9; }
  #ctrl { position: absolute; left: 16px; bottom: 12px; font-size: 13px; display: flex; align-items: center; gap: 8px; }
  #note { position: absolute; right: 16px; bottom: 14px; font-size: 11px; color: #8fa3c8; }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const P = __PARAMS__;
const R = P.R, V = P.V, A = P.a;
const WAKE = 1 - 2 * A;
const SMIN = Math.min(Math.max(WAKE, 0.15), 0.85);

function tile(k, v, unit, sub, hl) {
  return '<div class="tile' + (hl ? ' hl' : '') + '"><div class="k">' + k + '</div><div class="v">' + v +
         '<small>' + unit + '</small></div><div class="s">' + sub + '</div></div>';
}
document.getElementById('hud').innerHTML =
  tile('풍속', V.toFixed(1), 'm/s', '입력 조건', false) +
  tile('발전 효율', (P.cp * 100).toFixed(1), '%', 'Cp ' + P.cp.toFixed(3) + ' · 한계 59.3%', true) +
  tile('출력', P.kw.toFixed(1), 'kW', '날개 길이 ' + R.toFixed(1) + ' m', false) +
  tile('회전수', P.rpm.toFixed(0), 'rpm', 'TSR ' + P.tsr.toFixed(1), false);
document.getElementById('lmin').textContent = (SMIN * V).toFixed(1);
document.getElementById('lmax').textContent = V.toFixed(1);

const tagIn = document.getElementById('tagIn'), tagOut = document.getElementById('tagOut');
tagIn.style.borderColor = '#ef4444';
tagOut.style.borderColor = '#2b6cff';
tagIn.innerHTML = '불어오는 바람 ' + V.toFixed(1) + ' m/s';
tagOut.innerHTML = '터빈 뒤 바람 ' + (V * WAKE).toFixed(1) + ' m/s <small>(' + (2 * A * 100).toFixed(0) + '% 느려짐)</small>';

const wrap = document.getElementById('wrap');
const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('c'), antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1220);
scene.fog = new THREE.Fog(0x0b1220, 9 * R, 26 * R);

const camera = new THREE.PerspectiveCamera(40, 1, 0.05 * R, 200 * R);
camera.position.set(-3.0 * R, 0.9 * R, 4.3 * R);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.set(1.0 * R, -0.3 * R, 0);
controls.enableDamping = true;
controls.minDistance = 1.5 * R;
controls.maxDistance = 14 * R;
controls.maxPolarAngle = Math.PI * 0.55;

function resize() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a2233, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(-3 * R, 4 * R, 5 * R);
scene.add(sun);

const H = 2.0 * R;
const grid = new THREE.GridHelper(40 * R, 40, 0x2a4a7a, 0x16263f);
grid.position.y = -H;
scene.add(grid);

const white = new THREE.MeshStandardMaterial({ color: 0xeef3fb, roughness: 0.45, metalness: 0.1, side: THREE.DoubleSide });

const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.045 * R, 0.08 * R, H, 24), white);
tower.position.set(0.24 * R, -H / 2, 0);
scene.add(tower);
const nacelle = new THREE.Mesh(new THREE.CylinderGeometry(0.085 * R, 0.085 * R, 0.5 * R, 24), white);
nacelle.rotation.z = Math.PI / 2;
nacelle.position.set(0.22 * R, 0, 0);
scene.add(nacelle);

function bladeGeometry() {
  const S = P.sections, n = S.length, M = S[0].length / 3;
  const pos = [];
  for (const s of S) for (const v of s) pos.push(v);
  const idx = [];
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < M; j++) {
      const p0 = i * M + j, p1 = i * M + (j + 1) % M;
      const q0 = (i + 1) * M + j, q1 = (i + 1) * M + (j + 1) % M;
      idx.push(p0, q0, p1, p1, q0, q1);
    }
  }
  for (const i of [0, n - 1]) {
    let cx = 0, cy = 0, cz = 0;
    for (let j = 0; j < M; j++) { cx += S[i][3 * j]; cy += S[i][3 * j + 1]; cz += S[i][3 * j + 2]; }
    const ci = pos.length / 3;
    pos.push(cx / M, cy / M, cz / M);
    for (let j = 0; j < M; j++) idx.push(ci, i * M + j, i * M + (j + 1) % M);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

const rotor = new THREE.Group();
const bg = bladeGeometry();
for (let k = 0; k < 3; k++) {
  const blade = new THREE.Mesh(bg, white);
  blade.rotation.x = k * 2 * Math.PI / 3;
  rotor.add(blade);
}
const hub = new THREE.Mesh(new THREE.SphereGeometry(0.115 * R, 32, 24), white);
hub.scale.x = 1.4;
rotor.add(hub);
scene.add(rotor);

const swept = new THREE.Mesh(new THREE.TorusGeometry(R, 0.008 * R, 8, 120),
  new THREE.MeshBasicMaterial({ color: 0x7f9fd6, transparent: true, opacity: 0.55 }));
swept.rotation.y = Math.PI / 2;
scene.add(swept);

// ---- Flow particles (actuator-disc streamtube) ----
const N = 300, K = 12;
const X0 = -4.5 * R, X1 = 8 * R, RMAX = 1.4 * R;
const RU = R * Math.sqrt(1 - A);
const pr = new Float32Array(N), pth = new Float32Array(N), px = new Float32Array(N);

function seed(i, anywhere) {
  pr[i] = RMAX * Math.sqrt(Math.random());
  pth[i] = Math.random() * 2 * Math.PI;
  px[i] = anywhere ? X0 + Math.random() * (X1 - X0) : X0;
}
for (let i = 0; i < N; i++) seed(i, true);

function centerSpeed(x) { return 1 - A * (1 + x / Math.sqrt(x * x + R * R)); }
function insideWeight(r0) {
  const s = Math.min(Math.max((r0 / RU - 0.9) / 0.2, 0), 1);
  return 1 - s * s * (3 - 2 * s);
}
function radiusAt(r0, x) {
  const u = centerSpeed(x);
  if (r0 < RU) return r0 / Math.sqrt(u);
  return Math.sqrt(r0 * r0 + RU * RU * (1 / u - 1));
}
function speedAt(r0, x) { return 1 - insideWeight(r0) * (1 - centerSpeed(x)); }

const STOPS = [[0x2b, 0x6c, 0xff], [0x22, 0xd3, 0xee], [0x4a, 0xde, 0x80], [0xfa, 0xcc, 0x15], [0xef, 0x44, 0x44]];
function colorFor(s, out, o, fade) {
  let t = Math.min(Math.max((s - SMIN) / (1 - SMIN), 0), 1) * (STOPS.length - 1);
  const i = Math.min(Math.floor(t), STOPS.length - 2);
  t -= i;
  for (let c = 0; c < 3; c++) out[o + c] = (STOPS[i][c] + (STOPS[i + 1][c] - STOPS[i][c]) * t) / 255 * fade;
}

// Each streak is a camera-facing ribbon so it stays visibly thick at any zoom.
const HALF_W = 0.013 * R;
const lpos = new Float32Array(N * K * 2 * 3), lcol = new Float32Array(N * K * 2 * 3);
const lidx = [];
for (let i = 0; i < N; i++) {
  for (let k = 0; k < K - 1; k++) {
    const v = (i * K + k) * 2;
    lidx.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
  }
}
const lgeo = new THREE.BufferGeometry();
lgeo.setAttribute('position', new THREE.BufferAttribute(lpos, 3));
lgeo.setAttribute('color', new THREE.BufferAttribute(lcol, 3));
lgeo.setIndex(lidx);
const streaks = new THREE.Mesh(lgeo, new THREE.MeshBasicMaterial({
  vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
  side: THREE.DoubleSide, fog: false }));
streaks.frustumCulled = false;
scene.add(streaks);

const tp = new Float32Array(K * 3), tc = new Float32Array(3);
function updateFlow(dt) {
  const cam = camera.position;
  let o = 0;
  for (let i = 0; i < N; i++) {
    const s = speedAt(pr[i], px[i]);
    px[i] += V * s * dt;
    if (px[i] > 0) pth[i] += P.swirl * insideWeight(pr[i]) * dt;
    if (px[i] > X1) seed(i, false);

    const step = 0.06 * R * (0.4 + s);
    const cs = Math.cos(pth[i]), sn = Math.sin(pth[i]);
    for (let k = 0; k < K; k++) {
      const x = px[i] - k * step;
      const r = radiusAt(pr[i], x);
      tp[3 * k] = x; tp[3 * k + 1] = r * cs; tp[3 * k + 2] = r * sn;
    }
    for (let k = 0; k < K; k++) {
      const a = 3 * Math.max(k - 1, 0), b = 3 * Math.min(k + 1, K - 1), q = 3 * k;
      const tx = tp[a] - tp[b], ty = tp[a + 1] - tp[b + 1], tz = tp[a + 2] - tp[b + 2];
      const vx = cam.x - tp[q], vy = cam.y - tp[q + 1], vz = cam.z - tp[q + 2];
      let sx = ty * vz - tz * vy, sy = tz * vx - tx * vz, sz = tx * vy - ty * vx;
      const w = HALF_W * (1 - 0.6 * k / K) / (Math.hypot(sx, sy, sz) || 1);
      sx *= w; sy *= w; sz *= w;
      colorFor(speedAt(pr[i], tp[q]), tc, 0, 1 - k / K);
      for (let e = -1; e <= 1; e += 2) {
        lpos[o] = tp[q] + e * sx; lpos[o + 1] = tp[q + 1] + e * sy; lpos[o + 2] = tp[q + 2] + e * sz;
        lcol[o] = tc[0]; lcol[o + 1] = tc[1]; lcol[o + 2] = tc[2];
        o += 3;
      }
    }
  }
  lgeo.attributes.position.needsUpdate = true;
  lgeo.attributes.color.needsUpdate = true;
}

const TAGS = [
  { el: tagIn, p: new THREE.Vector3(-1.5 * R, -1.25 * R, 0) },
  { el: tagOut, p: new THREE.Vector3(3.2 * R, 0, 0) },
];
const tv = new THREE.Vector3();
function placeTags() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  for (const T of TAGS) {
    tv.copy(T.p).project(camera);
    const x = (tv.x + 1) / 2 * w, y = (1 - tv.y) / 2 * h;
    const hide = tv.z > 1 || x < 60 || x > w - 60 || y < 20 || y > h - 20;
    T.el.style.display = hide ? 'none' : 'block';
    T.el.style.left = x + 'px';
    T.el.style.top = y + 'px';
  }
}

const spd = document.getElementById('spd'), spdv = document.getElementById('spdv');
function showSpeed() { spdv.textContent = 'x' + parseFloat(spd.value).toFixed(2); }
spd.addEventListener('input', showSpeed);
showSpeed();

const clock = new THREE.Clock();
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05) * parseFloat(spd.value);
  rotor.rotation.x -= P.omega * dt;
  updateFlow(dt);
  controls.update();
  placeTags();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
frame();
</script>
"""
