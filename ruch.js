// G-Figure motion: a skeleton from the photo's keypoints, skin weights from the predicted body parts, three procedural dances and a Rapier ragdoll.
import * as THREE from 'three';

const RAPIER_URL = 'https://cdn.jsdelivr.net/npm/@dimforge/rapier3d-compat@0.14.0/rapier.es.js';
const PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15];
const PART_BONE = [-1, 4, 3, 2, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const NB = PARENT.length;
export const DANCES = ['bujanie', 'pajacyki', 'wariat'];
export const DANCE_NAMES = { bujanie: 'Bujanie', pajacyki: 'Pajacyki', wariat: 'Wariat' };

export function joints(kp, kpz, T) {
  const P = kp.map((p, k) => new THREE.Vector3((p.x - T.cx) * T.k, (-p.y - T.minY) * T.k, (kpz[k] - T.cz) * T.k));
  const mid = (a, b) => P[a].clone().add(P[b]).multiplyScalar(0.5);
  const hips = mid(11, 12), neck = mid(5, 6);
  const head = [0, 1, 2, 3, 4].reduce((s, k) => s.add(P[k]), new THREE.Vector3()).multiplyScalar(0.2);
  const J = [hips, hips.clone().lerp(neck, 0.35), hips.clone().lerp(neck, 0.7), neck, neck.clone().lerp(head, 0.5),
    P[5], P[7], P[9], P[6], P[8], P[10], P[11], P[13], P[15], P[12], P[14], P[16]];
  return { J, head };
}

function oneHot(mask, part, s, hipsRow) {
  const ch = Array.from({ length: NB }, () => new Float32Array(s * s));
  for (let i = 0; i < s * s; i++) {
    if (!mask[i]) continue;
    let b = PART_BONE[part[i]];
    if (part[i] === 4) b = ((i / s) | 0) > hipsRow ? 0 : 1;
    if (b >= 0) ch[b][i] = 1;
  }
  return ch;
}

function boxBlur(v, mask, s, r) {
  const tmp = new Float32Array(s * s), out = new Float32Array(s * s);
  for (let y = 0; y < s; y++) {
    let acc = 0;
    for (let x = -r; x < s; x++) {
      if (x + r < s) acc += v[y * s + x + r];
      if (x - r - 1 >= 0) acc -= v[y * s + x - r - 1];
      if (x >= 0) tmp[y * s + x] = acc;
    }
  }
  for (let x = 0; x < s; x++) {
    let acc = 0;
    for (let y = -r; y < s; y++) {
      if (y + r < s) acc += tmp[(y + r) * s + x];
      if (y - r - 1 >= 0) acc -= tmp[(y - r - 1) * s + x];
      if (y >= 0) out[y * s + x] = mask[y * s + x] ? acc : 0;
    }
  }
  return out;
}

export function skin(geo, pix, n, mask, partF, partB, s, hipsRow, J) {
  const sides = [partF, partB].map((p) => oneHot(mask, p, s, hipsRow).map((c) => boxBlur(c, mask, s, 5)));
  const idx = new Uint16Array(4 * 2 * n), wts = new Float32Array(4 * 2 * n);
  const pos = geo.attributes.position;
  const v = new THREE.Vector3();
  for (let vi = 0; vi < 2 * n; vi++) {
    const maps = sides[vi < n ? 0 : 1], p = pix[vi % n];
    const top = [];
    for (let b = 0; b < NB; b++) if (maps[b][p] > 0) top.push([maps[b][p], b]);
    top.sort((a, c) => c[0] - a[0]);
    if (!top.length) {
      v.fromBufferAttribute(pos, vi);
      let best = 0, bd = Infinity;
      J.forEach((j, b) => { const d = j.distanceToSquared(v); if (d < bd) { bd = d; best = b; } });
      top.push([1, best]);
    }
    const k = Math.min(4, top.length);
    let sum = 0;
    for (let j = 0; j < k; j++) sum += top[j][0];
    for (let j = 0; j < k; j++) { idx[4 * vi + j] = top[j][1]; wts[4 * vi + j] = top[j][0] / sum; }
  }
  geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4));
  geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wts, 4));
}

export function rig(geo, mats, J) {
  const bones = J.map((_, i) => { const b = new THREE.Bone(); b.name = `b${i}`; return b; });
  J.forEach((p, i) => {
    const par = PARENT[i];
    if (par < 0) bones[i].position.copy(p);
    else { bones[i].position.copy(p).sub(J[par]); bones[par].add(bones[i]); }
  });
  const mesh = new THREE.SkinnedMesh(geo, mats);
  mesh.add(bones[0]);
  mesh.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton(bones));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return { mesh, bones };
}

export class Motion {
  constructor(mesh, bones, J, head) {
    this.mesh = mesh;
    this.bones = bones;
    this.J = J;
    this.head = head;
    this.rest = bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone() }));
    this.mode = 'stand';
    this.dance = null;
    this.t = 0;
    this.world = null;
  }

  reset() {
    this.bones.forEach((b, i) => { b.position.copy(this.rest[i].p); b.quaternion.copy(this.rest[i].q); });
  }

  stand() {
    this.mode = 'stand';
    this.dance = null;
    this.world = null;
    this.reset();
  }

  play(name) {
    this.stand();
    this.mode = 'dance';
    this.dance = name;
    this.t = 0;
  }

  rot(i, x, y, z) {
    this.bones[i].quaternion.copy(this.rest[i].q).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z)));
  }

  pose(t) {
    const S = Math.sin, C = Math.cos, PI = Math.PI;
    const lift = (dy, dx = 0) => this.bones[0].position.set(this.rest[0].p.x + dx, this.rest[0].p.y + dy, this.rest[0].p.z);
    if (this.dance === 'bujanie') {
      const b = t * PI * 2;
      lift(-0.03 * (1 - Math.abs(C(b))), 0.03 * S(b));
      this.rot(0, 0, 0, 0.1 * S(b));
      this.rot(1, 0, 0.15 * S(b), -0.06 * S(b));
      this.rot(2, 0, 0, -0.06 * S(b));
      this.rot(4, 0.1 * S(2 * b), 0.25 * S(b), 0.15 * S(b + 0.6));
      this.rot(5, 0, 0, 0.6 + 0.4 * S(b));
      this.rot(6, -0.5 - 0.3 * S(2 * b), 0, 0);
      this.rot(8, 0, 0, -(0.6 + 0.4 * S(b + PI)));
      this.rot(9, -0.5 - 0.3 * S(2 * b + 1), 0, 0);
      this.rot(11, -0.1 * Math.max(0, S(b)), 0, 0.05 * S(b));
      this.rot(12, 0.25 * (1 - Math.abs(C(b))), 0, 0);
      this.rot(14, -0.1 * Math.max(0, -S(b)), 0, 0.05 * S(b));
      this.rot(15, 0.25 * (1 - Math.abs(C(b))), 0, 0);
    } else if (this.dance === 'pajacyki') {
      const ph = t * PI * 2 * 1.25, p = (1 - C(ph)) / 2;
      lift(0.09 * Math.abs(S(ph)));
      this.rot(5, 0, 0, 2.6 * p);
      this.rot(8, 0, 0, -2.6 * p);
      this.rot(6, 0, 0, 0.3 * p);
      this.rot(9, 0, 0, -0.3 * p);
      this.rot(11, 0, 0, 0.35 * p);
      this.rot(14, 0, 0, -0.35 * p);
      this.rot(12, 0.15 * Math.abs(S(ph)), 0, -0.2 * p);
      this.rot(15, 0.15 * Math.abs(S(ph)), 0, 0.2 * p);
      this.rot(4, 0.08 * S(2 * ph), 0, 0.1 * S(ph));
    } else if (this.dance === 'wariat') {
      const amp = [0.15, 0.2, 0.2, 0.3, 0.6, 1.0, 1.0, 0.6, 1.0, 1.0, 0.6, 0.45, 0.7, 0.3, 0.45, 0.7, 0.3];
      for (let i = 0; i < NB; i++) {
        const f = 3 + (i * 1.7) % 4, g = 2.5 + (i * 2.3) % 3.5, h = 4 + (i * 0.9) % 3;
        this.rot(i, amp[i] * S(t * f + i), 0.6 * amp[i] * S(t * g + 2 * i), amp[i] * S(t * h + 3 * i));
      }
      lift(0.05 * Math.abs(S(t * 6)), 0.04 * S(t * 3));
    }
  }

  async ragdoll() {
    if (!Motion.RAPIER) {
      const mod = await import(RAPIER_URL);
      Motion.RAPIER = mod.default;
      await Motion.RAPIER.init();
    }
    const R = Motion.RAPIER;
    this.stand();
    this.mesh.updateMatrixWorld(true);
    const inv = this.mesh.matrixWorld.clone().invert();
    const restWorld = this.bones.map((b) => inv.clone().multiply(b.matrixWorld));
    this.restLocal = this.bones.map((b) => b.matrix.clone());
    const J = this.J;
    const ext = (a, b, k) => J[b].clone().add(J[b].clone().sub(J[a]).multiplyScalar(k));
    const segs = [
      { bone: 0, a: J[0], b: J[3], r: 0.12 },
      { bone: 4, ball: this.head, r: 0.11, parent: 0, at: J[4] },
      { bone: 5, a: J[5], b: J[6], r: 0.045, parent: 0, at: J[5] },
      { bone: 6, a: J[6], b: ext(6, 7, 0.3), r: 0.04, parent: 2, at: J[6] },
      { bone: 8, a: J[8], b: J[9], r: 0.045, parent: 0, at: J[8] },
      { bone: 9, a: J[9], b: ext(9, 10, 0.3), r: 0.04, parent: 4, at: J[9] },
      { bone: 11, a: J[11], b: J[12], r: 0.065, parent: 0, at: J[11] },
      { bone: 12, a: J[12], b: J[13], r: 0.05, parent: 6, at: J[12] },
      { bone: 14, a: J[14], b: J[15], r: 0.065, parent: 0, at: J[14] },
      { bone: 15, a: J[15], b: J[16], r: 0.05, parent: 8, at: J[15] },
    ];
    const world = new R.World({ x: 0, y: -9.81, z: 0 });
    world.createCollider(R.ColliderDesc.cuboid(60, 0.1, 60).setTranslation(0, -0.1, 0).setFriction(0.9).setCollisionGroups((0x0001 << 16) | 0xffff));
    const up = new THREE.Vector3(0, 1, 0);
    for (const s of segs) {
      let pos, q = new THREE.Quaternion(), col;
      if (s.ball) {
        pos = s.ball.clone();
        col = R.ColliderDesc.ball(s.r);
      } else {
        const d = s.b.clone().sub(s.a);
        pos = s.a.clone().add(s.b).multiplyScalar(0.5);
        q.setFromUnitVectors(up, d.clone().normalize());
        col = R.ColliderDesc.capsule(Math.max(0.01, d.length() / 2 - s.r * 0.5), s.r);
      }
      const body = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(pos.x, pos.y, pos.z)
        .setRotation({ x: q.x, y: q.y, z: q.z, w: q.w }).setLinearDamping(0.15).setAngularDamping(0.9));
      world.createCollider(col.setDensity(900).setFriction(0.8).setRestitution(0.15).setCollisionGroups((0x0002 << 16) | 0x0001), body);
      s.body = body;
      s.pos0 = pos;
      s.q0 = q;
      s.offset = new THREE.Matrix4().compose(pos, q, new THREE.Vector3(1, 1, 1)).invert().multiply(restWorld[s.bone]);
    }
    for (const s of segs) {
      if (s.parent === undefined) continue;
      const p = segs[s.parent];
      const local = (seg) => s.at.clone().sub(seg.pos0).applyQuaternion(seg.q0.clone().invert());
      const a1 = local(p), a2 = local(s);
      world.createImpulseJoint(R.JointData.spherical({ x: a1.x, y: a1.y, z: a1.z }, { x: a2.x, y: a2.y, z: a2.z }), p.body, s.body, true);
    }
    const ang = Math.random() * Math.PI * 2;
    const v = { x: Math.cos(ang) * 1.3, y: 2.8, z: Math.sin(ang) * 0.5 };
    for (const s of segs) s.body.setLinvel(v, true);
    segs[0].body.setAngvel({ x: (Math.random() - 0.5) * 6, y: (Math.random() - 0.5) * 6, z: (Math.random() - 0.5) * 6 }, true);
    this.segs = segs;
    this.world = world;
    this.acc = 0;
    this.mode = 'ragdoll';
  }

  follow() {
    const W = new Array(NB);
    const driven = new Map(this.segs.map((s) => [s.bone, s]));
    const m = new THREE.Matrix4(), inv = new THREE.Matrix4();
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), sc = new THREE.Vector3();
    for (let i = 0; i < NB; i++) {
      const par = PARENT[i];
      const s = driven.get(i);
      if (s) {
        const t = s.body.translation(), r = s.body.rotation();
        W[i] = new THREE.Matrix4().compose(p.set(t.x, t.y, t.z), q.set(r.x, r.y, r.z, r.w), sc.set(1, 1, 1)).multiply(s.offset);
        m.copy(par < 0 ? W[i] : inv.copy(W[par]).invert().multiply(W[i]));
      } else {
        m.copy(this.restLocal[i]);
        W[i] = par < 0 ? m.clone() : W[par].clone().multiply(m);
      }
      m.decompose(this.bones[i].position, this.bones[i].quaternion, this.bones[i].scale);
    }
  }

  center() {
    if (this.mode !== 'ragdoll' || !this.segs) return null;
    const t = this.segs[0].body.translation();
    return new THREE.Vector3(t.x, t.y, t.z);
  }

  step(dt) {
    if (this.mode === 'dance') {
      this.t += dt;
      this.pose(this.t);
      return true;
    }
    if (this.mode === 'ragdoll' && this.world) {
      this.acc += Math.min(dt, 0.1);
      while (this.acc >= 1 / 60) { this.world.step(); this.acc -= 1 / 60; }
      this.follow();
      return true;
    }
    return false;
  }
}
