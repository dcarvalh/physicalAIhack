// 3D digital twin of the SO-101 station for the dashboard. three.js only, offline.
// Joints come from the sort loop (dashboard.emit.joints, LeRobot normalized units) or, without a feed,
// from the state machine + src/vla/poses.json (marked "pose from state").
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const BASE = new URL('.', import.meta.url);             // .../assets/
const JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const BODY = 0xf2f2ef, SERVO = 0x1d1f22, BLUE = 0x0068b5;

const el = document.createElement('div');
el.className = 'twin3d';
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.setClearColor(0xeef1f5);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
el.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 10);
camera.position.set(0.72, 0.5, 0.62);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0.2, 0.07, 0.08);
controls.enableDamping = true; controls.minDistance = 0.25; controls.maxDistance = 1.6;
controls.maxPolarAngle = Math.PI * 0.49;
controls.autoRotate = true; controls.autoRotateSpeed = 0.35;
renderer.domElement.addEventListener('pointerdown', () => { controls.autoRotate = false; });

scene.add(new THREE.HemisphereLight(0xffffff, 0xc9d3de, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(0.4, 0.9, 0.5); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.003;
Object.assign(sun.shadow.camera, { left: -0.5, right: 0.5, top: 0.5, bottom: -0.5, near: 0.1, far: 2 });
scene.add(sun);

// table, taped work area, grid
const table = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 1.0), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95 }));
table.rotation.x = -Math.PI / 2; table.receiveShadow = true; scene.add(table);
const grid = new THREE.GridHelper(1.4, 28, 0xd5dce5, 0xe6ebf1); grid.position.y = 0.0005; scene.add(grid);

const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);   // MuJoCo z-up -> three y-up
const joints = {};       // name -> {obj, axis, range, base quaternion}
let gripperBody = null, ready = false;
const quat = q => new THREE.Quaternion(q[1], q[2], q[3], q[0]);   // MuJoCo w,x,y,z

async function load() {
  const [meta, bin] = await Promise.all([
    fetch(new URL('so101/twin.json', BASE)).then(r => r.json()),
    fetch(new URL('so101/twin.bin', BASE)).then(r => r.arrayBuffer())]);
  const geos = {};
  for (const [name, m] of Object.entries(meta.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(bin, m.v_off, m.v_n * 3), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(bin, m.i_off, m.i_n), 1));
    g.computeVertexNormals();
    geos[name] = g;
  }
  const mats = {
    body: new THREE.MeshStandardMaterial({ color: BODY, roughness: 0.55, metalness: 0.0 }),
    servo: new THREE.MeshStandardMaterial({ color: SERVO, roughness: 0.45, metalness: 0.2 }),
  };
  const build = (b, parent) => {
    const o = new THREE.Group(); o.name = b.name;
    o.position.fromArray(b.pos); o.quaternion.copy(quat(b.quat));
    parent.add(o);
    let holder = o;
    if (b.joint) {
      holder = new THREE.Group(); o.add(holder);
      joints[b.joint.name] = { obj: holder, axis: new THREE.Vector3().fromArray(b.joint.axis).normalize(), range: b.joint.range };
    }
    for (const g of b.geoms) {
      const dark = g.rgba[0] < 0.3;
      const m = new THREE.Mesh(geos[g.mesh], dark ? mats.servo : mats.body);
      m.position.fromArray(g.pos); m.quaternion.copy(quat(g.quat));
      m.castShadow = true; m.receiveShadow = true;
      holder.add(m);
    }
    if (b.name === 'gripper') gripperBody = holder;
    for (const c of b.children) build(c, holder);
  };
  build(meta.root, world);
  ready = true;
}

// LeRobot normalized units (-100..100, gripper 0..100) -> radians over the model's joint range
function toRad(name, v) {
  const [lo, hi] = joints[name].range;
  const u = name === 'gripper' ? v / 100 : (v + 100) / 200;
  return lo + Math.min(1, Math.max(0, u)) * (hi - lo);
}
const cur = Object.fromEntries(JOINTS.map(j => [j, 0]));
let primed = false;
function apply(q) {
  for (const j of JOINTS) {
    if (!joints[j]) continue;
    joints[j].obj.quaternion.setFromAxisAngle(joints[j].axis, toRad(j, q[j]));
  }
}

// station props placed with forward kinematics of the real poses
let poses = null, brick = null;
const props = new THREE.Group(); scene.add(props);
function tipWorld(q) {
  apply(q); world.updateMatrixWorld(true);
  const p = new THREE.Vector3(0, 0, -0.09);   // roughly between the jaw tips, in the gripper frame
  return gripperBody.localToWorld(p);
}
function plate(color, at) {
  const pts = [[0, 0], [0.06, 0], [0.068, 0.004], [0.08, 0.016], [0.084, 0.018], [0.083, 0.02], [0.078, 0.018], [0.066, 0.006], [0, 0.006]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  const m = new THREE.Mesh(new THREE.LatheGeometry(pts, 64), new THREE.MeshStandardMaterial({ color, roughness: 0.3, side: THREE.DoubleSide }));
  m.castShadow = m.receiveShadow = true;
  m.position.set(at.x, 0.0005, at.z); props.add(m);
}
async function stage() {
  try { poses = await fetch(new URL('so101/poses.json', BASE)).then(r => r.json()); } catch { poses = null; }
  if (!poses || !gripperBody) return;
  plate(0x2e9e5b, tipWorld(poses.place_good));
  plate(0x2a8fd0, tipWorld(poses.place_defect));
  const insp = tipWorld(poses.inspect);
  const camGeo = new THREE.BoxGeometry(0.09, 0.025, 0.025);
  const cam = new THREE.Mesh(camGeo, new THREE.MeshStandardMaterial({ color: 0x2b2f36, roughness: 0.4 }));
  const away = new THREE.Vector3(insp.x, 0, insp.z).normalize().multiplyScalar(0.15);
  cam.position.set(insp.x + away.x, insp.y, insp.z + away.z); cam.lookAt(insp.x, insp.y, insp.z); cam.rotateY(Math.PI / 2);
  cam.castShadow = true; props.add(cam);
  const lens = new THREE.Mesh(new THREE.SphereGeometry(0.004, 16, 8), new THREE.MeshBasicMaterial({ color: BLUE }));
  lens.position.copy(cam.position).lerp(insp, 0.12); props.add(lens);
  brick = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.032, 0.019), new THREE.MeshStandardMaterial({ color: 0xe5482b, roughness: 0.5 }));
  brick.castShadow = true; brick.visible = false; gripperBody.add(brick);
  brick.position.set(0, 0, -0.085);
  // bricks waiting where the policy picks
  const pk = tipWorld(pickPose(poses));
  for (const [dx, dz, c] of [[0.0, 0.0, 0xe5482b], [0.05, -0.035, 0xf1c232], [-0.04, 0.045, 0x2a8fd0]]) {
    const x = pk.x + dx, z = pk.z + dz;
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.019, 0.032), new THREE.MeshStandardMaterial({ color: c, roughness: 0.5 }));
    b.position.set(x, 0.0095, z); b.rotation.y = x * 9; b.castShadow = true; props.add(b);
  }
  apply(cur);
}

const pickPose = P => ({ ...P.start, shoulder_lift: P.start.shoulder_lift + 34, elbow_flex: P.start.elbow_flex - 18, wrist_flex: P.start.wrist_flex - 4, shoulder_pan: 14 });

// target pose for a state when no joint feed is running
const CARRY = new Set(['FREEZE', 'INSPECT', 'UNROTATE', 'PLACE']);
function stateTarget(s, t) {
  const P = poses; if (!P) return null;
  const st = s.state.current, since = s.state.since || t, el = t - since, dur = s.state.duration || 4;
  const mix = (a, b, u) => Object.fromEntries(JOINTS.map(j => [j, a[j] + (b[j] - a[j]) * u]));
  const pick = pickPose(P);
  const good = !s.inspection || s.inspection.route === 'good';
  switch (st) {
    case 'HOME': case 'RETURN': return P.home;
    case 'PRESENT': case 'PICK': {
      const u = el / dur;
      if (u < 0.45) return { ...pick, gripper: 55 };
      if (u < 0.6) return { ...pick, gripper: 8 };
      return { ...P.inspect, gripper: 8 };
    }
    case 'FREEZE': case 'GLIDE': case 'SETTLE': case 'UNROTATE': return { ...P.inspect, gripper: 8 };
    case 'INSPECT': {
      const [a, b] = P.inspect_roll_sweep || [-98, 98];
      return { ...P.inspect, gripper: 8, wrist_roll: a + (b - a) * (0.5 - 0.5 * Math.cos(el * 1.6)) };
    }
    case 'PLACE': {
      const tgt = good ? P.place_good : P.place_defect, u = el / dur;
      return { ...tgt, gripper: u < 0.65 ? 8 : 45 };
    }
    default: return P.home;
  }
}

let target = null, carrying = false, srcLabel = '';
function update(s) {
  if (!ready) return;
  const t = s.now || Date.now() / 1000;
  const live = s.joints && s.joints.values && (t - (s.joints.t || 0)) < 3;
  if (live) { target = s.joints.values; srcLabel = 'joints from the arm'; }
  else { target = stateTarget(s, t); srcLabel = s.source === 'mock' ? 'mock poses' : 'pose from state'; }
  carrying = CARRY.has(s.state.current) && !(s.state.current === 'PLACE' && (t - (s.state.since || t)) / (s.state.duration || 4) > 0.7);
  const lbl = document.getElementById('twinSrc'); if (lbl) lbl.textContent = srcLabel;
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (ready && target) {
    const k = primed ? 1 - Math.exp(-dt * 5) : 1; primed = true;
    for (const j of JOINTS) if (target[j] != null) cur[j] += (target[j] - cur[j]) * k;
    apply(cur);
    if (brick) brick.visible = carrying;
  }
  const w = el.clientWidth, h = el.clientHeight;
  if (w && h) {
    const c = renderer.domElement;
    if (c.width !== Math.round(w * renderer.getPixelRatio()) || c.height !== Math.round(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    controls.update(); renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
}

load().then(stage).catch(e => console.error('twin', e));
requestAnimationFrame(frame);
window.twin = { el, update, reset: () => { controls.autoRotate = true; } };
window.dispatchEvent(new Event('twin-ready'));
