// G-Figure pipeline: photo -> person crop, mask and skeleton (net A) -> depth, thickness and parts (net C) -> back photo (net D) -> textured mesh.
import * as THREE from 'three';
import { joints, skin, rig, Motion } from './ruch.js';

const MODELS = new URL('../models/', import.meta.url).href;
const VERSION = '2';
const A = 256, C = 128, H = 64, FRAC = 0.86, NKP = 17;
export const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]];

const sessions = {};
async function net(name) {
  if (!(name in sessions)) {
    sessions[name] = (async () => {
      const url = `${MODELS}${name}?v=${VERSION}`;
      const r = await fetch(url, { method: 'HEAD' }).catch(() => null);
      if (!r || !r.ok) return null;
      return ort.InferenceSession.create(url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    })();
  }
  return sessions[name];
}

export function preload() {
  return Promise.all(['g-figure-cut.onnx', 'g-figure-shape.onnx', 'g-figure-back.onnx'].map(net));
}

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

function toInput(ctx, s, mask) {
  const d = ctx.getImageData(0, 0, s, s).data;
  const n = s * s;
  const ch = mask ? 4 : 3;
  const x = new Float32Array(ch * n);
  for (let i = 0; i < n; i++) {
    const m = mask ? mask[i] : 1;
    x[i] = (d[4 * i] / 127.5 - 1) * m;
    x[n + i] = (d[4 * i + 1] / 127.5 - 1) * m;
    x[2 * n + i] = (d[4 * i + 2] / 127.5 - 1) * m;
    if (mask) x[3 * n + i] = m * 2 - 1;
  }
  return new ort.Tensor('float32', x, [1, ch, s, s]);
}

function largest(bin, s) {
  const lab = new Int32Array(s * s);
  const stack = new Int32Array(s * s);
  let best = 0, bestId = 0, id = 0;
  for (let i = 0; i < s * s; i++) {
    if (!bin[i] || lab[i]) continue;
    id++;
    let top = 0, size = 0;
    stack[top++] = i;
    lab[i] = id;
    while (top) {
      const p = stack[--top];
      size++;
      const x = p % s, y = (p / s) | 0;
      const nb = [x > 0 ? p - 1 : -1, x < s - 1 ? p + 1 : -1, y > 0 ? p - s : -1, y < s - 1 ? p + s : -1];
      for (const q of nb) if (q >= 0 && bin[q] && !lab[q]) { lab[q] = id; stack[top++] = q; }
    }
    if (size > best) { best = size; bestId = id; }
  }
  const out = new Uint8Array(s * s);
  for (let i = 0; i < s * s; i++) out[i] = lab[i] === bestId && bestId ? 1 : 0;
  return out;
}

function bbox(m, s) {
  let x0 = s, y0 = s, x1 = -1, y1 = -1;
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) if (m[y * s + x]) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  return x1 < 0 ? null : [x0, y0, x1 + 1, y1 + 1];
}

function keypoints(heat) {
  const kp = [];
  for (let k = 0; k < NKP; k++) {
    const o = k * H * H;
    let bi = 0, bv = -1e9;
    for (let i = 0; i < H * H; i++) if (heat[o + i] > bv) { bv = heat[o + i]; bi = i; }
    let x = bi % H, y = (bi / H) | 0;
    const at = (xx, yy) => heat[o + Math.min(H - 1, Math.max(0, yy)) * H + Math.min(H - 1, Math.max(0, xx))];
    const dx = 0.25 * Math.sign(at(x + 1, y) - at(x - 1, y));
    const dy = 0.25 * Math.sign(at(x, y + 1) - at(x, y - 1));
    kp.push({ x: (x + dx + 0.5) / H * 2 - 1, y: (y + dy + 0.5) / H * 2 - 1, score: bv });
  }
  return kp;
}

function chamfer(m, s) {
  const d = new Float32Array(s * s);
  for (let i = 0; i < s * s; i++) d[i] = m[i] ? 1e6 : 0;
  const a = 1, b = Math.SQRT2;
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const i = y * s + x;
    if (!d[i]) continue;
    let v = d[i];
    if (x > 0) v = Math.min(v, d[i - 1] + a); else v = Math.min(v, a);
    if (y > 0) v = Math.min(v, d[i - s] + a); else v = Math.min(v, a);
    if (x > 0 && y > 0) v = Math.min(v, d[i - s - 1] + b);
    if (x < s - 1 && y > 0) v = Math.min(v, d[i - s + 1] + b);
    d[i] = v;
  }
  for (let y = s - 1; y >= 0; y--) for (let x = s - 1; x >= 0; x--) {
    const i = y * s + x;
    if (!d[i]) continue;
    let v = d[i];
    if (x < s - 1) v = Math.min(v, d[i + 1] + a); else v = Math.min(v, a);
    if (y < s - 1) v = Math.min(v, d[i + s] + a); else v = Math.min(v, a);
    if (x < s - 1 && y < s - 1) v = Math.min(v, d[i + s + 1] + b);
    if (x > 0 && y < s - 1) v = Math.min(v, d[i + s - 1] + b);
    d[i] = v;
  }
  return d;
}

function blurMasked(v, m, s, r, iters) {
  let cur = Float32Array.from(v);
  for (let it = 0; it < iters; it++) {
    for (const horiz of [true, false]) {
      const out = new Float32Array(s * s);
      for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
        const i = y * s + x;
        if (!m[i]) continue;
        let sum = 0, w = 0;
        for (let k = -r; k <= r; k++) {
          const xx = horiz ? x + k : x, yy = horiz ? y : y + k;
          if (xx < 0 || yy < 0 || xx >= s || yy >= s) continue;
          const j = yy * s + xx;
          if (m[j]) { sum += cur[j]; w++; }
        }
        out[i] = sum / w;
      }
      cur = out;
    }
  }
  return cur;
}

function upsample(src, n, s) {
  const out = new Float32Array(s * s);
  const k = n / s;
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const fx = Math.min(n - 1, Math.max(0, (x + 0.5) * k - 0.5)), fy = Math.min(n - 1, Math.max(0, (y + 0.5) * k - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(n - 1, x0 + 1), y1 = Math.min(n - 1, y0 + 1);
    const tx = fx - x0, ty = fy - y0;
    out[y * s + x] = (src[y0 * n + x0] * (1 - tx) + src[y0 * n + x1] * tx) * (1 - ty) + (src[y1 * n + x0] * (1 - tx) + src[y1 * n + x1] * tx) * ty;
  }
  return out;
}

function fallbackBack(crop, mask, partF) {
  const d = crop.getContext('2d').getImageData(0, 0, A, A).data;
  const rgb = [0, 1, 2].map(c => { const a = new Float32Array(A * A); for (let i = 0; i < A * A; i++) a[i] = d[4 * i + c]; return blurMasked(a, mask, A, 10, 2); });
  let hr = 0, hg = 0, hb = 0, hn = 0, top = A;
  for (let i = 0; i < A * A; i++) if (mask[i] && partF[i] === 1) top = Math.min(top, (i / A) | 0);
  for (let i = 0; i < A * A; i++) if (mask[i] && partF[i] === 1 && ((i / A) | 0) < top + 10) { hr += d[4 * i]; hg += d[4 * i + 1]; hb += d[4 * i + 2]; hn++; }
  const out = canvas(A, A);
  const ctx = out.getContext('2d');
  const img = ctx.createImageData(A, A);
  for (let i = 0; i < A * A; i++) {
    const head = partF[i] === 1 && hn;
    img.data[4 * i] = head ? hr / hn : rgb[0][i];
    img.data[4 * i + 1] = head ? hg / hn : rgb[1][i];
    img.data[4 * i + 2] = head ? hb / hn : rgb[2][i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return out;
}

export async function figure(img, onStep) {
  const [cut, shape, back] = await preload();
  if (!cut || !shape) throw new Error('Brak modeli w folderze models/');
  onStep('Szukam człowieka');
  const W = img.naturalWidth || img.width, Hh = img.naturalHeight || img.height;
  const lb = canvas(A, A), lctx = lb.getContext('2d', { willReadFrequently: true });
  const sc = A / Math.max(W, Hh), nw = W * sc, nh = Hh * sc, ox = (A - nw) / 2, oy = (A - nh) / 2;
  lctx.fillStyle = '#7f7f7f';
  lctx.fillRect(0, 0, A, A);
  lctx.drawImage(img, ox, oy, nw, nh);
  let out = await cut.run({ x: toInput(lctx, A) });
  const m1 = out.mask.data, bin1 = new Uint8Array(A * A);
  for (let i = 0; i < A * A; i++) bin1[i] = m1[i] > 0 ? 1 : 0;
  const b1 = bbox(largest(bin1, A), A);
  if (!b1) throw new Error('Nie widzę na zdjęciu człowieka');
  const bx0 = (b1[0] - ox) / sc, by0 = (b1[1] - oy) / sc, bx1 = (b1[2] - ox) / sc, by1 = (b1[3] - oy) / sc;
  const side = Math.max(bx1 - bx0, by1 - by0) / FRAC, cx = (bx0 + bx1) / 2, cy = (by0 + by1) / 2;
  const sx = cx - side / 2, sy = cy - side / 2;
  const draw = (s) => {
    const c = canvas(s, s), x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = '#7f7f7f';
    x.fillRect(0, 0, s, s);
    x.drawImage(img, sx, sy, side, side, 0, 0, s, s);
    return c;
  };
  const crop = draw(A), tex = draw(1024);

  onStep('Wycinam i szukam szkieletu');
  out = await cut.run({ x: toInput(crop.getContext('2d', { willReadFrequently: true }), A) });
  const bin2 = new Uint8Array(A * A);
  for (let i = 0; i < A * A; i++) bin2[i] = out.mask.data[i] > 0 ? 1 : 0;
  const mask = largest(bin2, A);
  const kp = keypoints(out.heat.data);

  onStep('Liczę bryłę');
  const x = new Float32Array((1 + NKP) * C * C);
  for (let y = 0; y < C; y++) for (let xx = 0; xx < C; xx++) {
    const i = 2 * y * A + 2 * xx;
    x[y * C + xx] = (mask[i] + mask[i + 1] + mask[i + A] + mask[i + A + 1]) >= 2 ? 1 : 0;
  }
  const sig = 1.5 * 2 / C;
  for (let k = 0; k < NKP; k++) for (let y = 0; y < C; y++) for (let xx = 0; xx < C; xx++) {
    const gx = (xx + 0.5) / C * 2 - 1, gy = (y + 0.5) / C * 2 - 1;
    x[(1 + k) * C * C + y * C + xx] = Math.exp(-((gx - kp[k].x) ** 2 + (gy - kp[k].y) ** 2) / (2 * sig * sig));
  }
  const so = await shape.run({ x: new ort.Tensor('float32', x, [1, 1 + NKP, C, C]) });
  const parts = (pf) => {
    const out = new Uint8Array(A * A);
    for (let y = 0; y < A; y++) for (let xx = 0; xx < A; xx++) {
      const j = (y >> 1) * C + (xx >> 1);
      let bk = 0, bv = -1e9;
      for (let p = 0; p < 17; p++) if (pf[p * C * C + j] > bv) { bv = pf[p * C * C + j]; bk = p; }
      out[y * A + xx] = bk;
    }
    return out;
  };
  const partF = parts(so.part_f.data), partB = parts(so.part_b.data);
  const kpz = kp.map((p, k) => {
    const ix = Math.min(C - 1, Math.max(0, Math.floor((p.x + 1) / 2 * C))), iy = Math.min(C - 1, Math.max(0, Math.floor((p.y + 1) / 2 * C)));
    return so.kpz.data[k * C * C + iy * C + ix];
  });

  onStep(back ? 'Zmyślam plecy' : 'Zgaduję plecy (sieć tyłu jeszcze się uczy)');
  let backTex;
  if (back) {
    const mf = new Float32Array(A * A);
    for (let i = 0; i < A * A; i++) mf[i] = mask[i];
    const bo = await back.run({ x: toInput(crop.getContext('2d', { willReadFrequently: true }), A, mf) });
    backTex = canvas(A, A);
    const bctx = backTex.getContext('2d');
    const im = bctx.createImageData(A, A);
    const d = bo.back.data, n = A * A;
    for (let i = 0; i < n; i++) {
      im.data[4 * i] = (d[i] + 1) * 127.5;
      im.data[4 * i + 1] = (d[n + i] + 1) * 127.5;
      im.data[4 * i + 2] = (d[2 * n + i] + 1) * 127.5;
      im.data[4 * i + 3] = 255;
    }
    bctx.putImageData(im, 0, 0);
  } else {
    backTex = fallbackBack(crop, mask, partF);
  }

  onStep('Składam figurkę');
  const zf = blurMasked(upsample(so.zf.data, C, A), mask, A, 3, 2);
  const th = blurMasked(upsample(so.thick.data, C, A), mask, A, 3, 2);
  const dist = chamfer(mask, A);
  const b = build(mask, zf, th, dist, tex, backTex);
  const { J, head } = joints(kp, kpz, b.T);
  skin(b.geo, b.pix, b.n, mask, partF, partB, A, ((kp[11].y + kp[12].y) / 2 + 1) / 2 * A, J);
  const { mesh, bones } = rig(b.geo, b.mats, J);
  return { mesh, motion: new Motion(mesh, bones, J, head), crop, mask, kp, kpz, partF, backTex, hasBack: !!back };
}

function build(mask, zf, th, dist, frontTex, backTex) {
  const s = A, R = 7;
  const idx = new Int32Array(s * s).fill(-1);
  const pos = [], uv = [], halves = [], pix = [];
  let n = 0;
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const i = y * s + x;
    if (!mask[i]) continue;
    idx[i] = n++;
    const t = Math.min(1, Math.max(0, dist[i] - 1) / R), round = Math.sqrt(1 - (1 - t) * (1 - t));
    const thick = Math.max(th[i], 0.01);
    const half = thick * round / 2;
    pos.push((x + 0.5) / s * 2 - 1, -((y + 0.5) / s * 2 - 1), zf[i] - thick / 2 + half);
    uv.push((x + 0.5) / s, 1 - (y + 0.5) / s);
    halves.push(half);
    pix.push(i);
  }
  const front = [], back = [];
  for (let y = 0; y < s - 1; y++) for (let x = 0; x < s - 1; x++) {
    const a = idx[y * s + x], b = idx[y * s + x + 1], c = idx[(y + 1) * s + x], d = idx[(y + 1) * s + x + 1];
    const tri = (p, q, r) => { front.push(p, q, r); back.push(p + n, r + n, q + n); };
    if (a >= 0 && b >= 0 && c >= 0 && d >= 0) { tri(a, c, b); tri(b, c, d); }
    else if (a >= 0 && b >= 0 && c >= 0) tri(a, c, b);
    else if (a >= 0 && b >= 0 && d >= 0) tri(a, d, b);
    else if (a >= 0 && c >= 0 && d >= 0) tri(a, c, d);
    else if (b >= 0 && c >= 0 && d >= 0) tri(b, c, d);
  }
  const P = new Float32Array(pos.length * 2), U = new Float32Array(uv.length * 2);
  P.set(pos);
  U.set(uv);
  U.set(uv, uv.length);
  for (let i = 0; i < n; i++) {
    P[3 * (n + i)] = pos[3 * i];
    P[3 * (n + i) + 1] = pos[3 * i + 1];
    P[3 * (n + i) + 2] = pos[3 * i + 2] - 2 * halves[i];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(U, 2));
  geo.setIndex([...front, ...back]);
  geo.addGroup(0, front.length, 0);
  geo.addGroup(front.length, back.length, 1);
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  const bb = geo.boundingBox;
  const k = 1.7 / (bb.max.y - bb.min.y);
  const T = { cx: (bb.min.x + bb.max.x) / 2, minY: bb.min.y, cz: (bb.min.z + bb.max.z) / 2, k };
  geo.translate(-T.cx, -T.minY, -T.cz);
  geo.scale(k, k, k);
  const mat = (c) => {
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return new THREE.MeshStandardMaterial({ map: t, roughness: 0.85, metalness: 0 });
  };
  return { geo, mats: [mat(frontTex), mat(backTex)], pix, n, T };
}
