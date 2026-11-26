// G-Figure viewer: loads a photo, runs the networks, shows the figure in the studio or in Bryce, renders only when something moves.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { figure, preload, BONES } from './figura.js';
import { studio, bryce } from './scena.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const $ = (id) => document.getElementById(id);
const view = $('view');
const renderer = new THREE.WebGLRenderer({ canvas: view, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 400);
camera.position.set(0.9, 1.35, 4.4);
const controls = new OrbitControls(camera, view);
controls.target.set(0, 0.88, 0);
controls.enableDamping = true;
controls.maxPolarAngle = 1.62;
controls.minDistance = 1.2;
controls.maxDistance = 10;
const looks = { studio: studio(), bryce: bryce(renderer) };
for (const l of Object.values(looks)) { l.group.visible = false; scene.add(l.group); }
let fig = null, spin = false, raf = 0;

function request() { if (!raf) raf = requestAnimationFrame(frame); }
function frame() {
  raf = 0;
  const moving = controls.update();
  if (spin && fig) fig.rotation.y += 0.012;
  renderer.render(scene, camera);
  if (moving || spin) request();
}
controls.addEventListener('change', request);

function setLook(name) {
  for (const [k, l] of Object.entries(looks)) l.group.visible = k === name;
  looks[name].apply(scene, renderer);
  document.body.classList.toggle('dark', name === 'bryce');
  for (const b of $('looks').querySelectorAll('button')) b.classList.toggle('on', b.dataset.look === name);
  request();
}
setLook('studio');

new ResizeObserver(() => {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  request();
}).observe(view);

function status(text, mode = '') {
  $('msg').textContent = text;
  $('status').className = mode;
}

function debugView(r) {
  const c = $('dbg').getContext('2d');
  c.drawImage(r.crop, 0, 0, 256, 256);
  const img = c.getImageData(0, 0, 256, 256);
  for (let i = 0; i < 256 * 256; i++) if (r.mask[i]) {
    img.data[4 * i] = img.data[4 * i] * 0.6 + 60 * 0.4;
    img.data[4 * i + 1] = img.data[4 * i + 1] * 0.6 + 230 * 0.4;
    img.data[4 * i + 2] = img.data[4 * i + 2] * 0.6 + 120 * 0.4;
  }
  c.putImageData(img, 0, 0);
  const p = (k) => [(r.kp[k].x + 1) / 2 * 256, (r.kp[k].y + 1) / 2 * 256];
  c.strokeStyle = '#ffd728';
  c.lineWidth = 2;
  for (const [a, b] of BONES) { c.beginPath(); c.moveTo(...p(a)); c.lineTo(...p(b)); c.stroke(); }
  c.fillStyle = '#ffffff';
  for (let k = 0; k < 17; k++) { c.beginPath(); c.arc(...p(k), 3, 0, Math.PI * 2); c.fill(); }
  const b = $('backv').getContext('2d');
  b.clearRect(0, 0, 256, 256);
  const bi = r.backTex.getContext('2d').getImageData(0, 0, 256, 256);
  for (let i = 0; i < 256 * 256; i++) if (!r.mask[i]) bi.data[4 * i + 3] = 0;
  b.putImageData(bi, 0, 0);
  $('side').classList.add('on');
}

async function load(src) {
  try {
    $('drop').classList.add('hidden');
    status('Wczytuję zdjęcie', 'busy');
    const img = new Image();
    img.src = src;
    await img.decode();
    const t0 = performance.now();
    const r = await figure(img, (s) => status(s, 'busy'));
    if (fig) { scene.remove(fig); fig.geometry.dispose(); for (const m of fig.material) { m.map.dispose(); m.dispose(); } }
    fig = r.mesh;
    scene.add(fig);
    debugView(r);
    $('bar').classList.remove('hidden');
    status(`Gotowe w ${((performance.now() - t0) / 1000).toFixed(1)} s${r.hasBack ? '' : ' · plecy na razie zgadywane'}`);
    request();
  } catch (e) {
    console.error(e);
    status(e.message || String(e), 'err');
    $('drop').classList.remove('hidden');
  }
}

function pick(input) {
  input.addEventListener('change', () => { if (input.files[0]) load(URL.createObjectURL(input.files[0])); input.value = ''; });
}
pick($('file'));
pick($('file2'));
const drop = $('drop');
for (const ev of ['dragenter', 'dragover']) window.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); });
for (const ev of ['dragleave', 'drop']) window.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); });
window.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f && f.type.startsWith('image/')) load(URL.createObjectURL(f)); });

$('looks').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setLook(b.dataset.look); });
$('spin').addEventListener('click', () => { spin = !spin; $('spin').classList.toggle('primary', spin); request(); });
$('glb').addEventListener('click', () => {
  if (!fig) return;
  new GLTFExporter().parse(fig, (buf) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([buf], { type: 'model/gltf-binary' }));
    a.download = 'g-figure.glb';
    a.click();
  }, (err) => status(String(err), 'err'), { binary: true });
});

preload().then(([cut, shape, back]) => {
  status(cut && shape ? (back ? 'Sieci gotowe' : 'Sieci gotowe · sieć pleców jeszcze się uczy') : 'Brak modeli', cut && shape ? '' : 'err');
  const test = new URLSearchParams(location.search).get('img');
  if (test) load(test);
}).catch((e) => status(String(e), 'err'));
request();
