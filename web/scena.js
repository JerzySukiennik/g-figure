// G-Figure scenes: a quiet studio and the Bryce 2 world (sky dome, checkerboard to the horizon, pyramids, chrome and an eyeball).
import * as THREE from 'three';

const TAU = Math.PI * 2;

function canvasTex(w, h, paint) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  paint(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function sky(stops, sun, glow) {
  return new THREE.Mesh(new THREE.SphereGeometry(150, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: { a: { value: new THREE.Color(stops[0]) }, b: { value: new THREE.Color(stops[1]) }, c: { value: new THREE.Color(stops[2]) }, sun: { value: sun }, glow: { value: new THREE.Color(glow) } },
    vertexShader: 'varying vec3 vd; void main(){ vd = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform vec3 a, b, c, sun, glow; varying vec3 vd;
      void main(){ float h = clamp(vd.y, 0.0, 1.0); vec3 col = mix(a, b, smoothstep(0.0, 0.22, h)); col = mix(col, c, smoothstep(0.22, 0.95, h));
      float s = max(dot(normalize(vd), sun), 0.0); col += glow * (pow(s, 700.0) * 3.0 + pow(s, 14.0) * 0.3); gl_FragColor = vec4(col, 1.0); }`
  }));
}

export function studio() {
  const g = new THREE.Group();
  const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 64), new THREE.ShadowMaterial({ opacity: 0.18 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  const key = new THREE.DirectionalLight('#ffffff', 1.3);
  key.position.set(1.5, 5, 4);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.radius = 6;
  Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3 });
  g.add(floor, key, new THREE.HemisphereLight('#ffffff', '#d8d8d4', 2.2));
  return {
    group: g,
    apply(scene, renderer) {
      scene.background = new THREE.Color('#f2f2ef');
      scene.fog = null;
      renderer.toneMapping = THREE.NeutralToneMapping;
    }
  };
}

export function bryce(renderer) {
  const g = new THREE.Group();
  const sun = new THREE.Vector3(-0.45, 0.3, -0.84).normalize();
  g.add(sky(['#ecc597', '#3f7ed0', '#06184d'], sun, '#ffd9a0'));
  const checker = canvasTex(64, 64, (c, w, h) => { c.fillStyle = '#f3ead8'; c.fillRect(0, 0, w, h); c.fillStyle = '#16181f'; c.fillRect(0, 0, w / 2, h / 2); c.fillRect(w / 2, h / 2, w / 2, h / 2); });
  checker.wrapS = checker.wrapT = THREE.RepeatWrapping;
  checker.repeat.set(120, 120);
  checker.magFilter = THREE.NearestFilter;
  checker.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ map: checker, roughness: 0.3 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  g.add(floor);
  const sand = new THREE.MeshStandardMaterial({ color: '#c99a62', roughness: 0.9, flatShading: true });
  for (const [x, z, s] of [[-16, -34, 6], [9, -46, 8], [22, -30, 4]]) {
    const p = new THREE.Mesh(new THREE.ConeGeometry(s, s * 1.1, 4), sand);
    p.position.set(x, s * 0.55, z);
    p.rotation.y = 0.6;
    g.add(p);
  }
  const light = new THREE.DirectionalLight('#fff0d4', 2.4);
  light.position.set(6, 7, 5);
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  Object.assign(light.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4 });
  g.add(light, new THREE.HemisphereLight('#9ab8ee', '#9b7a55', 1.6));
  const scratch = new THREE.Scene();
  scratch.add(g.clone(true));
  const rt = new THREE.WebGLCubeRenderTarget(256);
  const cam = new THREE.CubeCamera(0.1, 300, rt);
  cam.position.set(0, 1.2, 0);
  scratch.add(cam);
  cam.update(renderer, scratch);
  const chrome = new THREE.Mesh(new THREE.SphereGeometry(0.38, 64, 32), new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 1, roughness: 0.03, envMap: rt.texture }));
  chrome.position.set(1.25, 0.38, -0.6);
  chrome.castShadow = true;
  const iris = canvasTex(512, 256, (c, w, h) => {
    c.fillStyle = '#f4f1ea';
    c.fillRect(0, 0, w, h);
    const cx = w * 0.25, cy = h * 0.5;
    const grd = c.createRadialGradient(cx, cy, 6, cx, cy, 44);
    grd.addColorStop(0, '#0d3b7a'); grd.addColorStop(0.7, '#2f86d6'); grd.addColorStop(1, '#0b2246');
    c.fillStyle = grd; c.beginPath(); c.ellipse(cx, cy, 44, 44, 0, 0, TAU); c.fill();
    c.fillStyle = '#000'; c.beginPath(); c.ellipse(cx, cy, 18, 18, 0, 0, TAU); c.fill();
  });
  const eye = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 24), new THREE.MeshStandardMaterial({ map: iris, roughness: 0.12, envMap: rt.texture, envMapIntensity: 0.5 }));
  eye.position.set(-1.5, 2.1, -1.3);
  eye.lookAt(1.5, 1.4, 4.5);
  eye.castShadow = true;
  g.add(chrome, eye);
  return {
    group: g,
    apply(scene, r) {
      scene.background = null;
      scene.fog = new THREE.Fog('#e6c49b', 12, 80);
      r.toneMapping = THREE.NoToneMapping;
    }
  };
}
