"""3D turbine animation (Three.js) embedded as an HTML component."""

import json
import numpy as np

import blade_config as cfg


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

    c_root, c_tip = cfg.chords(radius)
    sections = []
    for frac in np.linspace(0, 1, n_sections):
        r = radius * (0.1 + 0.9 * frac)
        tw = np.radians(twist_root + (twist_tip - twist_root) * frac)
        chord = c_root + (c_tip - c_root) * frac
        cc = (cx - 0.25) * chord
        tt = ct * chord
        x = cc * np.sin(tw) - tt * np.cos(tw)
        z = cc * np.cos(tw) + tt * np.sin(tw)
        y = np.full_like(x, r)
        sections.append(np.column_stack([x, y, z]).round(4).ravel().tolist())
    return sections


def turbine_animation_html(naca4_coords, wind_speed, radius, thickness, camber,
                           twist_root, cp, power_w, tsr, induction=None,
                           height=600, compact=False):
    a = induction_from_cp(cp) if induction is None else float(induction)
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
    return (_TEMPLATE.replace("__PARAMS__", json.dumps(params))
            .replace("__HEIGHT__", str(int(height)))
            .replace("__CLASS__", "compact" if compact else ""))


_TEMPLATE = r"""
<div id="wrap" class="__CLASS__">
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
  <div id="note">BEM 운동량 이론 기반 개략 시각화 (CFD 아님) · 드래그: 회전 · 휠: 확대</div>
</div>
<style>
  html, body { margin: 0; background: transparent; }
  #wrap { position: relative; width: 100%; height: __HEIGHT__px; background: #0b1220; border-radius: 12px;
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
  .compact #note { display: none; }
  .compact .tag { font-size: 12px; padding: 3px 10px; border-width: 1.5px; }
  .compact .tag small { font-size: 10.5px; }
  .compact #legend { width: 150px; font-size: 11.5px; right: 10px; bottom: 10px; padding: 6px 10px; }
  .compact .tile { padding: 5px 10px; min-width: 70px; }
  .compact .tile .v { font-size: 19px; }
  .compact #ctrl { font-size: 11.5px; }
  .compact #ctrl input { width: 90px; }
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
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1220);
scene.fog = new THREE.Fog(0x0b1220, 9 * R, 26 * R);

const camera = new THREE.PerspectiveCamera(40, 1, 0.05 * R, 200 * R);
camera.position.set(-4.6 * R, 1.5 * R, 6.4 * R);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.set(1.3 * R, -0.2 * R, 0);
controls.enableDamping = true;
controls.minDistance = 0.45 * R;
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

// Drawn after the wind volume so the turbine stays visible inside it.
const white = new THREE.MeshStandardMaterial({ color: 0xeef3fb, roughness: 0.45, metalness: 0.1, side: THREE.DoubleSide, transparent: true });

const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.05 * R, 0.08 * R, H - 0.15 * R, 24), white);
tower.position.set(0.4 * R, -(H + 0.15 * R) / 2, 0);
scene.add(tower);

// ---- Generator housing: solid from afar; zooming in close makes it see-through and reveals
//      a squirrel running in a wheel inside ----
const HX = 0.4 * R, RW = 0.12 * R, SQ = 0.031 * R, WZ = 0.035 * R;
const inner = [];   // materials that only appear once the housing opens up
const mat = (color) => {
  const m = new THREE.MeshStandardMaterial({ color, roughness: 0.7, transparent: true, opacity: 0 });
  inner.push(m);
  return m;
};
const housingGeo = new THREE.CylinderGeometry(0.16 * R, 0.16 * R, 0.6 * R, 32);
const housing = new THREE.Mesh(housingGeo, new THREE.MeshStandardMaterial({
  color: 0xeef3fb, transparent: true, opacity: 1, depthWrite: false, roughness: 0.45, metalness: 0.1 }));
housing.rotation.z = Math.PI / 2;
housing.position.set(HX, 0, 0);
housing.renderOrder = 3;
scene.add(housing);
const edgeMat = new THREE.LineBasicMaterial({ color: 0xeef3fb, transparent: true, opacity: 0 });
inner.push(edgeMat);
const housingEdges = new THREE.LineSegments(new THREE.EdgesGeometry(housingGeo, 30), edgeMat);
housingEdges.rotation.copy(housing.rotation);
housingEdges.position.copy(housing.position);
scene.add(housingEdges);
const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.012 * R, 0.012 * R, 0.265 * R, 12), mat(0x9aa7bd));
shaft.rotation.z = Math.PI / 2;
shaft.position.set(0.2325 * R, 0, 0);
scene.add(shaft);

const wheel = new THREE.Group();
const metal = mat(0xb8c4d8);
for (const z of [-WZ, WZ]) {
  const rim = new THREE.Mesh(new THREE.TorusGeometry(RW, 0.005 * R, 8, 48), metal);
  rim.position.z = z;
  wheel.add(rim);
}
for (let k = 0; k < 20; k++) {
  const rung = new THREE.Mesh(new THREE.CylinderGeometry(0.003 * R, 0.003 * R, 2 * WZ, 6), metal);
  const th = k / 20 * 2 * Math.PI;
  rung.rotation.x = Math.PI / 2;
  rung.position.set(RW * Math.cos(th), RW * Math.sin(th), 0);
  wheel.add(rung);
}
for (let k = 0; k < 3; k++) {
  const spoke = new THREE.Mesh(new THREE.CylinderGeometry(0.0025 * R, 0.0025 * R, 2 * RW, 6), metal);
  spoke.rotation.z = k * Math.PI / 3;
  spoke.position.z = -WZ;
  wheel.add(spoke);
}
const wheelMount = new THREE.Group();   // turns the wheel's axis onto the rotor axis (x)
wheelMount.rotation.y = Math.PI / 2;
wheelMount.position.set(HX, 0, 0);
wheelMount.add(wheel);
scene.add(wheelMount);

const squirrel = new THREE.Group();   // faces -x (towards the rotor), feet on the bottom of the wheel
const fur = mat(0xb5651d), furDark = mat(0x8a4513), cream = mat(0xf3dfc1), black = mat(0x111111);
const ball = (m, sx, sy, sz, x, y, z) => {
  const o = new THREE.Mesh(new THREE.SphereGeometry(SQ, 20, 14), m);
  o.scale.set(sx, sy, sz);
  o.position.set(x * SQ, y * SQ, z * SQ);
  return o;
};
const body = ball(fur, 1.5, 0.95, 0.85, 0, 0, 0);
const belly = ball(cream, 1.2, 0.6, 0.7, -0.15, -0.38, 0);
const head = ball(fur, 0.72, 0.68, 0.66, -1.65, 0.55, 0);
const snout = ball(cream, 0.34, 0.3, 0.36, -2.2, 0.4, 0);
const nose = ball(black, 0.1, 0.1, 0.1, -2.52, 0.45, 0);
squirrel.add(body, belly, head, snout, nose);
for (const z of [-0.36, 0.36]) {
  squirrel.add(ball(black, 0.1, 0.12, 0.08, -1.95, 0.75, z * 1.35));
  const ear = new THREE.Mesh(new THREE.ConeGeometry(0.22 * SQ, 0.5 * SQ, 10), furDark);
  ear.position.set(-1.45 * SQ, 1.3 * SQ, z * SQ);
  squirrel.add(ear);
}
const tail = new THREE.Group();
tail.add(ball(furDark, 0.6, 1.25, 0.55, 0.25, 1.0, 0), ball(fur, 0.7, 0.95, 0.62, -0.25, 2.1, 0));
tail.position.set(1.35 * SQ, 0.1 * SQ, 0);
squirrel.add(tail);
const legs = [];
for (const [x, z, phase] of [[-0.9, -0.42, 0], [-0.9, 0.42, Math.PI], [0.85, -0.45, Math.PI], [0.85, 0.45, 0]]) {
  const pivot = new THREE.Group();
  const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.16 * SQ, 0.13 * SQ, 1.0 * SQ, 8), furDark);
  leg.position.y = -0.5 * SQ;
  pivot.add(leg);
  pivot.position.set(x * SQ, -0.55 * SQ, z * SQ);
  squirrel.add(pivot);
  legs.push({ pivot, phase });
}
const SQ_Y = -RW + 1.6 * SQ;
squirrel.position.set(0.2 * SQ, SQ_Y, 0);
const squirrelMount = new THREE.Group();   // turns the squirrel to run against the wheel's motion
squirrelMount.rotation.y = -Math.PI / 2;
squirrelMount.position.set(HX, 0, 0);
squirrelMount.add(squirrel);
scene.add(squirrelMount);

const WHEEL_SPEED = Math.min(Math.max(P.omega, 4), 12);
let runT = 0;
const housingCentre = new THREE.Vector3(HX, 0, 0);
const farTarget = new THREE.Vector3(1.3 * R, -0.2 * R, 0);
function updateSquirrel(dt) {
  // Zooming in steers the view onto the housing so the camera can get right up to it.
  const steer = Math.min(Math.max((6.0 - camera.position.distanceTo(housingCentre) / R) / 3.5, 0), 1);
  controls.target.lerpVectors(farTarget, housingCentre, steer);
  // 0 = far away (solid housing), 1 = zoomed in (see-through, squirrel visible)
  const d = camera.position.distanceTo(housingCentre) / R;
  let open = Math.min(Math.max((1.35 - d) / 0.6, 0), 1);
  open = open * open * (3 - 2 * open);
  housing.material.opacity = 1 - 0.88 * open;
  for (const m of inner) m.opacity = open;
  wheel.visible = squirrel.visible = shaft.visible = housingEdges.visible = open > 0.01;
  runT += dt * WHEEL_SPEED * 2.2;
  wheel.rotation.z -= WHEEL_SPEED * dt;   // same sense as rotor.rotation.x -= ...
  for (const L of legs) L.pivot.rotation.z = 0.75 * Math.sin(runT + L.phase);
  squirrel.position.y = SQ_Y + 0.12 * SQ * Math.abs(Math.sin(runT));
  squirrel.rotation.z = 0.06 * Math.sin(runT);
  tail.rotation.z = -0.25 + 0.18 * Math.sin(runT * 0.5);
}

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

// ---- Wind-speed volume: the heat colours fill the whole space around the rotor (ray-marched) ----
const BMIN = new THREE.Vector3(-3.2, -1.9, -1.9), BMAX = new THREE.Vector3(6.5, 1.9, 1.9);
const heatMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, depthTest: false, side: THREE.BackSide,
  uniforms: {
    uA: { value: A }, uR: { value: R }, uT: { value: 0 }, uSmin: { value: SMIN },
    uMin: { value: BMIN }, uMax: { value: BMAX },
  },
  vertexShader: `
    varying vec3 vP;
    void main() {
      vP = (modelMatrix * vec4(position, 1.0)).xyz;
      gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0);
    }`,
  fragmentShader: `
    precision highp float;
    varying vec3 vP;
    uniform float uA, uR, uT, uSmin;
    uniform vec3 uMin, uMax;

    float uc(float x) { return 1.0 - uA * (1.0 + x / sqrt(x * x + 1.0)); }
    float tubeR(float x) { return sqrt(1.0 - uA) / sqrt(uc(x)); }
    float spd(float x, float r) {
      float w = 1.0 - smoothstep(0.86, 1.14, r / tubeR(x));
      return 1.0 - w * (1.0 - uc(x));
    }
    float hash(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
    float noise(vec3 p) {
      vec3 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x),
                     mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
                 mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
                     mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
    }
    vec3 cmap(float t) {
      float q = t * 4.0;
      vec3 c = mix(vec3(0.169, 0.424, 1.0), vec3(0.133, 0.827, 0.933), clamp(q, 0.0, 1.0));
      c = mix(c, vec3(0.290, 0.871, 0.502), clamp(q - 1.0, 0.0, 1.0));
      c = mix(c, vec3(0.980, 0.800, 0.082), clamp(q - 2.0, 0.0, 1.0));
      c = mix(c, vec3(0.937, 0.267, 0.267), clamp(q - 3.0, 0.0, 1.0));
      return c;
    }
    void main() {
      vec3 ro = cameraPosition / uR;
      vec3 rd = normalize(vP - cameraPosition);
      vec3 inv = 1.0 / rd;
      vec3 ta = (uMin - ro) * inv, tb = (uMax - ro) * inv;
      vec3 tlo = min(ta, tb), thi = max(ta, tb);
      float tn = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
      float tf = min(thi.x, min(thi.y, thi.z));
      if (tf <= tn) discard;

      const int N = 40;
      float dt = (tf - tn) / float(N);
      float jit = hash(vec3(gl_FragCoord.xy, 1.0));
      float T = 1.4;
      float ph1 = fract(uT / T), ph2 = fract(uT / T + 0.5);
      float wgt = abs(2.0 * ph1 - 1.0);

      vec3 col = vec3(0.0);
      float alpha = 0.0;
      for (int i = 0; i < N; i++) {
        vec3 p = ro + rd * (tn + (float(i) + jit) * dt);
        float r = length(p.yz);
        float s = spd(p.x, r);
        float t = clamp((s - uSmin) / (1.0 - uSmin), 0.0, 1.0);

        // Puffs of air drifting downstream at the local wind speed.
        vec3 sc = vec3(0.9, 4.6, 4.6);
        float n1 = noise(vec3(p.x - s * ph1 * T, p.y, p.z) * sc);
        float n2 = noise(vec3(p.x - s * ph2 * T, p.y, p.z) * sc + 7.3);
        float n = mix(n1, n2, wgt);

        float fade = smoothstep(uMin.x, uMin.x + 0.8, p.x) * (1.0 - smoothstep(uMax.x - 0.9, uMax.x, p.x))
                   * (1.0 - smoothstep(1.45, 1.9, max(abs(p.y), abs(p.z))));
        float dens = mix(0.30, 1.2, 1.0 - t) * (0.12 + 2.4 * n * n) * fade;
        float a = 1.0 - exp(-dens * dt);
        col += (1.0 - alpha) * a * cmap(t) * (0.75 + 0.5 * n);
        alpha += (1.0 - alpha) * a;
        if (alpha > 0.97) break;
      }
      gl_FragColor = vec4(col / max(alpha, 1e-4), alpha);
    }`,
});
const heat = new THREE.Mesh(
  new THREE.BoxGeometry((BMAX.x - BMIN.x) * R, (BMAX.y - BMIN.y) * R, (BMAX.z - BMIN.z) * R), heatMat);
heat.position.set((BMIN.x + BMAX.x) / 2 * R, (BMIN.y + BMAX.y) / 2 * R, 0);
heat.renderOrder = -1;
heat.frustumCulled = false;
scene.add(heat);

function updateFlow(dt) { heatMat.uniforms.uT.value += dt * V / R; }

const TAGS = [
  { el: tagIn, p: new THREE.Vector3(-1.9 * R, 0.9 * R, 1.2 * R) },
  { el: tagOut, p: new THREE.Vector3(3.9 * R, 0, 0) },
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

const clock = new THREE.Clock();
function frame() {
  const dt = Math.min(clock.getDelta(), 0.05);  // real-time playback (x1)
  rotor.rotation.x -= P.omega * dt;
  updateFlow(dt);
  updateSquirrel(dt);
  controls.update();
  placeTags();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
frame();
</script>
"""
