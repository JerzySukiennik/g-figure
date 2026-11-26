"""Numba kernels for Ludki: per-ray culling, signed distance evaluation and front/back sphere tracing."""

import math

import numpy as np
from numba import njit, prange

NC, NE = 16, 15
NP = NC + NE + 1
KS, KH = 0.018, 0.005
EPS = 4e-4
MARGIN = 0.08
SAFE = 0.07
SOFT = np.array([1] * 13 + [0] * 3 + [1] * 12 + [0] * 3 + [0], dtype=np.int64)


@njit(fastmath=True, cache=True)
def _sig(x):
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


@njit(fastmath=True, cache=True)
def _cap(px, py, pz, c):
    ax, ay, az = c[0], c[1], c[2]
    bx, by, bz = c[3] - ax, c[4] - ay, c[5] - az
    qx, qy, qz = px - ax, py - ay, pz - az
    bb = bx * bx + by * by + bz * bz + 1e-12
    t = (qx * bx + qy * by + qz * bz) / bb
    h = max(0.0, min(1.0, t))
    dx, dy, dz = qx - bx * h, qy - by * h, qz - bz * h
    d = math.sqrt(dx * dx + dy * dy + dz * dz) - (c[6] + (c[7] - c[6]) * h)
    s1 = _sig((h - c[8]) * 50.0) * _sig((c[9] - h) * 50.0)
    s2 = _sig((h - c[11]) * 50.0) * _sig((c[12] - h) * 50.0)
    d -= c[10] * s1 + c[13] * s2
    if c[17] > 0.5:
        lb = math.sqrt(bb)
        d = max(d, t * lb - lb)
    return d, h


@njit(fastmath=True, cache=True)
def _ell(px, py, pz, e):
    dx, dy, dz = px - e[0], py - e[1], pz - e[2]
    qx = e[3] * dx + e[6] * dy + e[9] * dz
    qy = e[4] * dx + e[7] * dy + e[10] * dz
    qz = e[5] * dx + e[8] * dy + e[11] * dz
    ux, uy, uz = qx / e[12], qy / e[13], qz / e[14]
    vx, vy, vz = ux / e[12], uy / e[13], uz / e[14]
    k0 = math.sqrt(ux * ux + uy * uy + uz * uz)
    k1 = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12
    d = k0 * (k0 - 1.0) / k1
    return max(d, qx * e[15] + qy * e[16] + qz * e[17] - e[18])


@njit(fastmath=True, cache=True)
def _box(px, py, pz, x):
    dx, dy, dz = px - x[0], py - x[1], pz - x[2]
    qx = abs(x[3] * dx + x[6] * dy + x[9] * dz) - x[12] + x[15]
    qy = abs(x[4] * dx + x[7] * dy + x[10] * dz) - x[13] + x[15]
    qz = abs(x[5] * dx + x[8] * dy + x[11] * dz) - x[14] + x[15]
    mx, my, mz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
    return math.sqrt(mx * mx + my * my + mz * mz) + min(max(qx, max(qy, qz)), 0.0) - x[15]


@njit(fastmath=True, cache=True)
def _sdf(px, py, pz, b, caps, ells, box, cand, n, dist):
    best = 1e9
    lab = -1
    hl = 0.0
    smin = 1e9
    hmin = 1e9
    for j in range(n):
        i = cand[j]
        h = 0.0
        if i < NC:
            d, h = _cap(px, py, pz, caps[b, i])
        elif i < NC + NE:
            d = _ell(px, py, pz, ells[b, i - NC])
        else:
            d = _box(px, py, pz, box[b, 0])
        dist[j] = d
        if d < best:
            best = d
            lab = i
            hl = h
        if SOFT[i] == 1:
            if d < smin:
                smin = d
        elif d < hmin:
            hmin = d
    ds = 1e9
    if smin < 1e8:
        s = 0.0
        for j in range(n):
            if SOFT[cand[j]] == 1:
                s += math.exp(-(dist[j] - smin) / KS)
        ds = smin - KS * math.log(s)
    w = max(0.0, min(1.0, 0.5 + 0.5 * (hmin - ds) / KH))
    return hmin * (1.0 - w) + ds * w - KH * w * (1.0 - w), lab, hl


@njit(fastmath=True, cache=True)
def _cull(px, py, bb, cand):
    n = 0
    for i in range(bb.shape[0]):
        if bb[i, 5] < 0.5:
            continue
        ax, ay = bb[i, 0], bb[i, 1]
        sx, sy = bb[i, 2] - ax, bb[i, 3] - ay
        qx, qy = px - ax, py - ay
        l2 = sx * sx + sy * sy
        t = 0.0
        if l2 > 1e-12:
            t = max(0.0, min(1.0, (qx * sx + qy * sy) / l2))
        dx, dy = qx - sx * t, qy - sy * t
        if math.sqrt(dx * dx + dy * dy) - bb[i, 4] < MARGIN:
            cand[n] = i
            n += 1
    return n


@njit(fastmath=True, cache=True)
def _normal(px, py, pz, b, caps, ells, box, cand, n, dist):
    e = 0.0012
    d1 = _sdf(px + e, py - e, pz - e, b, caps, ells, box, cand, n, dist)[0]
    d2 = _sdf(px - e, py - e, pz + e, b, caps, ells, box, cand, n, dist)[0]
    d3 = _sdf(px - e, py + e, pz - e, b, caps, ells, box, cand, n, dist)[0]
    d4 = _sdf(px + e, py + e, pz + e, b, caps, ells, box, cand, n, dist)[0]
    nx = d1 - d2 - d3 + d4
    ny = -d1 - d2 + d3 + d4
    nz = -d1 + d2 - d3 + d4
    ln = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    return nx / ln, ny / ln, nz / ln


@njit(fastmath=True, cache=True)
def _ao(px, py, pz, nx, ny, nz, b, caps, ells, box, cand, n, dist):
    occ = 0.0
    sca = 1.0
    for k in range(4):
        hh = 0.01 + 0.025 * k
        d = _sdf(px + nx * hh, py + ny * hh, pz + nz * hh, b, caps, ells, box, cand, n, dist)[0]
        occ += max(0.0, hh - d) * sca
        sca *= 0.8
    return max(0.0, min(1.0, 1.0 - 4.0 * occ))


@njit(parallel=True, fastmath=True, cache=True)
def trace(caps, ells, box, bnd, frame, res, steps, oz, ohit, olab, oh, onrm, oao):
    nb = caps.shape[0]
    for r in prange(nb * res):
        b = r // res
        iy = r - b * res
        cand = np.empty(NP, np.int64)
        dist = np.empty(NP)
        cx, cy, half, z0, z1 = frame[b, 0], frame[b, 1], frame[b, 2], frame[b, 3], frame[b, 4]
        py = cy - ((iy + 0.5) / res * 2.0 - 1.0) * half
        for ix in range(res):
            px = cx + ((ix + 0.5) / res * 2.0 - 1.0) * half
            n = _cull(px, py, bnd[b], cand)
            if n == 0:
                continue
            for side in range(2):
                sg = -1.0 if side == 0 else 1.0
                z = z1 if side == 0 else z0
                zend = z0 if side == 0 else z1
                hit = False
                lab = -1
                hl = 0.0
                for _ in range(steps):
                    d, lab, hl = _sdf(px, py, z, b, caps, ells, box, cand, n, dist)
                    if d < EPS:
                        hit = True
                        break
                    z += sg * min(d, SAFE)
                    if (z - zend) * sg > 0.0:
                        break
                if hit:
                    nx, ny, nz = _normal(px, py, z, b, caps, ells, box, cand, n, dist)
                    ohit[b, side, iy, ix] = 1
                    oz[b, side, iy, ix] = z
                    olab[b, side, iy, ix] = lab
                    oh[b, side, iy, ix] = hl
                    onrm[b, side, iy, ix, 0] = nx
                    onrm[b, side, iy, ix, 1] = ny
                    onrm[b, side, iy, ix, 2] = nz
                    oao[b, side, iy, ix] = _ao(px, py, z, nx, ny, nz, b, caps, ells, box, cand, n, dist)
