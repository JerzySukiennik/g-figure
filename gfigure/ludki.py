"""Ludki: procedural people as signed distance fields for G-Figure, sampled in NumPy and ray-marched front and back with Numba."""

import numpy as np

from . import kernels as K

JOINTS = ["pelvis", "spine", "chest", "neck", "head",
          "l_shoulder", "l_elbow", "l_wrist", "l_hand",
          "r_shoulder", "r_elbow", "r_wrist", "r_hand",
          "l_hip", "l_knee", "l_ankle", "l_toe",
          "r_hip", "r_knee", "r_ankle", "r_toe"]
PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
J = {n: i for i, n in enumerate(JOINTS)}
COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

CAPS = ["neck", "l_uarm", "l_farm", "l_hand", "r_uarm", "r_farm", "r_hand",
        "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot", "skirt", "longhair", "ponytail"]
ELLS = ["pelvis", "belly", "chest", "l_cap", "r_cap", "head", "jaw", "nose", "l_ear", "r_ear",
        "l_breast", "r_breast", "hair", "hat", "brim"]
NC, NE = len(CAPS), len(ELLS)
C = {n: i for i, n in enumerate(CAPS)}
E = {n: NC + i for i, n in enumerate(ELLS)}
LABELS = CAPS + ELLS + ["bag"]
PARTS = ["bg", "head", "neck", "chest", "belly", "l_uarm", "l_farm", "l_hand", "r_uarm", "r_farm", "r_hand",
         "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot"]
PART_FLIP = [0, 1, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
LABEL_PART = np.array([2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 4, 1, 1,
                       4, 4, 3, 3, 3, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 3], dtype=np.uint8)

SKIN, TOP, TOP2, BOTTOM, BOTTOM2, SHOES, SOLE, HAIR, HAT, BAG, LIPS, IRIS = range(12)
BASE = np.array([SKIN] * 13 + [BOTTOM, HAIR, HAIR]
                + [BOTTOM, TOP, TOP, TOP, TOP, SKIN, SKIN, SKIN, SKIN, SKIN, TOP, TOP, HAIR, HAT, HAT] + [BAG])
TEE, LONG, HOODIE, TANK, JACKET = range(5)
BALD, SHORT, MEDIUM, LONGHAIR, PONY, AFRO = range(6)

POSES = {
    "stand": (((0, 0, 9), (-12, 0, 0)), ((0, 0, 9), (-12, 0, 0)), ((0, 0, 3), (3, 0, 0)), ((0, 0, 3), (3, 0, 0))),
    "a_pose": (((0, 0, 40), (-6, 0, 0)), ((0, 0, 40), (-6, 0, 0)), ((0, 0, 6), (2, 0, 0)), ((0, 0, 6), (2, 0, 0))),
    "t_pose": (((0, 0, 88), (-4, 0, 0)), ((0, 0, 88), (-4, 0, 0)), ((0, 0, 5), (2, 0, 0)), ((0, 0, 5), (2, 0, 0))),
    "hands_up": (((0, 0, 160), (-15, 0, 0)), ((0, 0, 160), (-15, 0, 0)), ((0, 0, 5), (3, 0, 0)), ((0, 0, 5), (3, 0, 0))),
    "hips": (((0, -90, 45), (-100, 0, 0)), ((0, -90, 45), (-100, 0, 0)), ((0, 0, 7), (3, 0, 0)), ((0, 0, 7), (3, 0, 0))),
    "wave": (((0, 90, 95), (-95, 0, 0)), ((0, 0, 8), (-10, 0, 0)), ((0, 0, 4), (3, 0, 0)), ((0, 0, 4), (3, 0, 0))),
    "flex": (((0, 90, 90), (-115, 0, 0)), ((0, 90, 90), (-115, 0, 0)), ((0, 0, 10), (5, 0, 0)), ((0, 0, 10), (5, 0, 0))),
    "walk": (((25, 0, 7), (-25, 0, 0)), ((-25, 0, 7), (-15, 0, 0)), ((-24, 0, 2), (12, 0, 0)), ((18, 0, 2), (28, 0, 0))),
    "star": (((0, 0, 135), (-8, 0, 0)), ((0, 0, 135), (-8, 0, 0)), ((0, 0, 24), (4, 0, 0)), ((0, 0, 24), (4, 0, 0))),
    "point": (((-88, 0, 6), (-6, 0, 0)), ((0, 0, 8), (-12, 0, 0)), ((0, 0, 4), (3, 0, 0)), ((0, 0, 4), (3, 0, 0))),
    "squat": (((-60, 0, 12), (-30, 0, 0)), ((-60, 0, 12), (-30, 0, 0)), ((-55, 0, 12), (85, 0, 0)), ((-55, 0, 12), (85, 0, 0)), (18, 0, 0)),
    "head_hands": (((0, 90, 150), (-140, 0, 0)), ((0, 90, 150), (-140, 0, 0)), ((0, 0, 6), (3, 0, 0)), ((0, 0, 6), (3, 0, 0))),
    "lean": (((0, 0, 6), (-8, 0, 0)), ((0, -90, 45), (-100, 0, 0)), ((0, 0, 12), (2, 0, 0)), ((0, 0, -2), (10, 0, 0))),
}
NOISE = {"shoulder": (10, 10, 10), "elbow": (8, 0, 0), "wrist": (15, 5, 15), "hip": (5, 5, 5), "knee": (4, 0, 0)}
TORSO = [("spine", (-8, -10, -6), (12, 10, 6)), ("chest", (-4, -8, -4), (6, 8, 4)),
         ("neck", (-8, -15, -8), (10, 15, 8)), ("head", (-8, -30, -8), (8, 30, 8))]

SKINS = np.array([(0.97, 0.82, 0.71), (0.93, 0.74, 0.6), (0.83, 0.6, 0.45), (0.66, 0.45, 0.31), (0.46, 0.3, 0.2), (0.3, 0.19, 0.13)])
HAIRS = np.array([(0.05, 0.04, 0.035), (0.14, 0.09, 0.055), (0.3, 0.19, 0.1), (0.55, 0.38, 0.2), (0.8, 0.66, 0.42),
                  (0.52, 0.2, 0.08), (0.62, 0.62, 0.62), (0.9, 0.9, 0.88)])
HAIR_P = np.array([0.3, 0.25, 0.17, 0.1, 0.08, 0.04, 0.04, 0.02])
NEUTRAL = np.array([(0.06, 0.06, 0.07), (0.92, 0.92, 0.9), (0.5, 0.5, 0.52), (0.12, 0.15, 0.3), (0.78, 0.7, 0.55),
                    (0.32, 0.35, 0.22), (0.25, 0.2, 0.18), (0.7, 0.72, 0.75)])
JEANS = np.array([(0.16, 0.24, 0.42), (0.25, 0.36, 0.55), (0.38, 0.5, 0.66), (0.1, 0.1, 0.12), (0.12, 0.17, 0.3)])
IRISES = np.array([(0.2, 0.12, 0.06), (0.1, 0.06, 0.03), (0.25, 0.4, 0.55), (0.3, 0.4, 0.2)])
SCLERA = np.array([0.9, 0.88, 0.85])
PUPIL = np.array([0.02, 0.02, 0.02])
FRAME = np.array([0.03, 0.03, 0.035])


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    m = ([o, z, z, z, c, -s, z, s, c], [c, z, s, z, o, z, -s, z, c], [c, -s, z, s, c, z, z, z, o])[axis]
    return np.stack(m, -1).reshape(a.shape + (3, 3))


def euler(ang):
    return _rot(2, ang[..., 2]) @ _rot(0, ang[..., 0]) @ _rot(1, ang[..., 1])


def _hsv(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def _sigm(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _expand(p):
    a = np.zeros((21, 3))
    (shl, ell), (shr, elr), (hl, kl), (hr, kr) = p[:4]

    def m(v):
        return (v[0], -v[1], -v[2])

    a[J["l_shoulder"]], a[J["l_elbow"]] = shl, ell
    a[J["r_shoulder"]], a[J["r_elbow"]] = m(shr), m(elr)
    a[J["l_hip"]], a[J["l_knee"]] = hl, kl
    a[J["r_hip"]], a[J["r_knee"]] = m(hr), m(kr)
    if len(p) > 4:
        a[J["spine"]] = p[4]
    return a


def _random_pose(n, rng):
    a = np.zeros((n, 21, 3))
    for side, sg in (("l", 1), ("r", -1)):
        a[:, J[f"{side}_shoulder"]] = np.stack([rng.uniform(-100, 50, n), sg * rng.uniform(-90, 90, n), sg * rng.uniform(0, 170, n)], -1)
        a[:, J[f"{side}_elbow"], 0] = rng.uniform(-140, 0, n)
        hip = rng.uniform(-60, 25, n)
        a[:, J[f"{side}_hip"]] = np.stack([hip, sg * rng.uniform(-10, 10, n), sg * rng.uniform(-4, 32, n)], -1)
        a[:, J[f"{side}_knee"], 0] = rng.uniform(0, 1, n) * np.maximum(-hip, 0) * 1.4 + rng.uniform(0, 25, n)
    return a * np.pi / 180


def sample(B, seed=0, yaw=None):
    rng = np.random.default_rng(seed)
    rad = np.pi / 180

    def U(lo=0.0, hi=1.0):
        return rng.uniform(lo, hi, B)

    def coin(p):
        return rng.random(B) < p

    def pick(w):
        w = np.asarray(w, float)
        return rng.choice(len(w), B, p=w / w.sum())

    def vec(x, y, z):
        arrs = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        return np.broadcast_to(np.stack(arrs, -1), (B, 3)).copy()

    child = coin(0.12)
    cf = child.astype(float)
    ff = (coin(0.5) & ~child).astype(float)
    s = np.where(child, U(0.55, 0.8), np.clip(1 + rng.normal(0, 0.045, B), 0.88, 1.12))
    hs = np.where(child, s ** -0.55, U(0.94, 1.06))
    k = s * hs
    leg = U(0.93, 1.07) * (1 - 0.07 * cf)
    arm = U(0.95, 1.05)
    torso = U(0.94, 1.06)
    sw = U(0.86, 1.14) * (1 - 0.07 * ff)
    hw = U(0.88, 1.16) * (1 + 0.07 * ff)
    fat = U() ** 2 * (1 - 0.5 * cf)
    thick = U(0.86, 1.14) * (1 - 0.05 * ff)
    breast = (ff > 0) & coin(0.85)
    bsz = U(0.7, 1.3)
    nw = U(0.9, 1.1)

    off = np.zeros((B, 21, 3))

    def put(j, x, y, z):
        off[:, J[j]] = vec(x, y, z)

    put("spine", 0, 0.11 * torso, -0.005)
    put("chest", 0, 0.15 * torso, 0)
    put("neck", 0, 0.20 * torso, -0.015)
    for side, sg in (("l", 1), ("r", -1)):
        put(f"{side}_shoulder", sg * 0.17 * sw, 0.125 * torso, -0.015)
        put(f"{side}_elbow", 0, -0.285 * arm, 0)
        put(f"{side}_wrist", 0, -0.255 * arm, 0)
        put(f"{side}_hand", 0, -0.11 * arm, 0)
        put(f"{side}_hip", sg * 0.088 * hw, -0.065, 0)
        put(f"{side}_knee", 0, -0.43 * leg, 0)
        put(f"{side}_ankle", 0, -0.41 * leg, 0)
        put(f"{side}_toe", 0, -0.055, 0.135)
    off *= s[:, None, None]
    off[:, J["head"]] = vec(0, 0.165 * k, 0.012 * k)

    names = list(POSES)
    table = np.array([_expand(POSES[nm]) for nm in names]) * rad
    pose_id = rng.integers(len(names), size=B)
    ang = table[pose_id]
    rnd = coin(0.3)
    if rnd.any():
        ang[rnd] = _random_pose(int(rnd.sum()), rng)
    std = np.zeros((21, 3))
    for nm, v in NOISE.items():
        std[J[f"l_{nm}"]] = v
        std[J[f"r_{nm}"]] = v
    ang += rng.normal(0, 1, (B, 21, 3)) * std[None] * rad
    for nm, lo, hi in TORSO:
        ang[:, J[nm]] += rng.uniform(lo, hi, (B, 3)) * rad
    for side in "lr":
        ang[:, J[f"{side}_knee"], 0] = np.maximum(ang[:, J[f"{side}_knee"], 0], 0)
        ang[:, J[f"{side}_elbow"], 0] = np.minimum(ang[:, J[f"{side}_elbow"], 0], 0)
        ang[:, J[f"{side}_ankle"], 0] = -(ang[:, J[f"{side}_hip"], 0] + ang[:, J[f"{side}_knee"], 0]) + rng.normal(0, 6 * rad, B)

    if yaw is None:
        yaw = np.where(coin(0.07), 180 + rng.normal(0, 25, B), np.clip(rng.normal(0, 22, B), -75, 75))
    yaw = np.broadcast_to(np.asarray(yaw, float), (B,)) * rad
    root = _rot(1, yaw) @ _rot(0, U(-4, 4) * rad) @ _rot(2, U(-4, 4) * rad)

    rl = euler(ang)
    Rw = np.zeros((B, 21, 3, 3))
    Pj = np.zeros((B, 21, 3))
    for j in range(21):
        p = PARENT[j]
        if p < 0:
            Rw[:, j] = root @ rl[:, j]
        else:
            Pj[:, j] = Pj[:, p] + np.einsum("bik,bk->bi", Rw[:, p], off[:, j])
            Rw[:, j] = Rw[:, p] @ rl[:, j]

    def at(j, v):
        return Pj[:, J[j]] + np.einsum("bik,bk->bi", Rw[:, J[j]], v)

    top = pick([0.38, 0.25, 0.15, 0.08, 0.14])
    sleeve = np.choose(top, [U(0.16, 0.32), U(0.9, 1.0), U(0.96, 1.0), U(0.0, 0.04), U(0.95, 1.0)])
    top_t = np.array([0.005, 0.01, 0.022, 0.004, 0.02])[top] * U(0.8, 1.2)
    skirt = (ff > 0) & coin(0.22)
    dress = skirt & coin(0.4)
    bot = pick([0.65, 0.25, 0.1])
    plen = np.choose(bot, [U(0.94, 1.0), U(0.18, 0.42), U(0.62, 0.78)])
    bot_t = U(0.005, 0.014)
    shoe = pick([0.6, 0.2, 0.15, 0.05])
    shoe_h = np.array([0.14, 0.42, 0.07, 0.0])[shoe]
    shoe_t = np.array([0.015, 0.016, 0.009, 0.0])[shoe]
    barefoot = shoe == 3
    style = np.where(ff > 0, pick([0.01, 0.12, 0.2, 0.45, 0.15, 0.07]), pick([0.1, 0.62, 0.12, 0.06, 0.02, 0.08]))
    style = np.where(child & (style == BALD), SHORT, style)

    caps = np.zeros((B, NC, 18))
    caps[..., [8, 11]] = 5.0
    caps[..., [9, 12]] = -5.0

    def cap(nm, a, b, ra, rb, on=True, cut=False):
        i = C[nm]
        caps[:, i, 0:3], caps[:, i, 3:6] = a, b
        caps[:, i, 6], caps[:, i, 7], caps[:, i, 14], caps[:, i, 17] = ra, rb, on, cut

    def slot(nm, kk, lo, hi, t, m):
        i, o = C[nm], (8 if kk == 1 else 11)
        caps[:, i, o], caps[:, i, o + 1], caps[:, i, o + 2] = lo, hi, t
        caps[:, i, 15 if kk == 1 else 16] = m

    tk = s * thick * (1 + 0.22 * fat)
    tl = s * thick * (1 + 0.3 * fat) * (1 + 0.05 * ff)
    pants = ~skirt
    for side in "lr":
        def pj(nm):
            return Pj[:, J[f"{side}_{nm}"]]

        cap(f"{side}_uarm", pj("shoulder"), pj("elbow"), 0.05 * tk, 0.04 * tk)
        cap(f"{side}_farm", pj("elbow"), pj("wrist"), 0.039 * tk, 0.029 * tk)
        cap(f"{side}_hand", pj("wrist"), pj("hand"), 0.029 * s * thick, 0.026 * s * thick)
        slot(f"{side}_uarm", 1, -1.0, sleeve / 0.5, top_t, TOP)
        slot(f"{side}_farm", 1, -1.0, (sleeve - 0.5) / 0.5, top_t, TOP)
        cap(f"{side}_thigh", pj("hip"), pj("knee"), 0.088 * tl, 0.058 * tl)
        cap(f"{side}_shin", pj("knee"), pj("ankle"), 0.056 * tl, 0.037 * tl)
        cap(f"{side}_foot", at(f"{side}_ankle", vec(0, -0.035 * s, -0.025 * s)), pj("toe"), 0.038 * s, 0.032 * s)
        slot(f"{side}_thigh", 1, -1.0, np.where(pants, plen / 0.5, -5.0), bot_t, BOTTOM)
        slot(f"{side}_shin", 1, -1.0, np.where(pants, (plen - 0.5) / 0.5, -5.0), bot_t, BOTTOM)
        slot(f"{side}_shin", 2, np.where(barefoot, 5.0, 1 - shoe_h), 5.0, shoe_t, SHOES)
        slot(f"{side}_foot", 2, np.where(barefoot, 5.0, -5.0), 5.0, shoe_t, SHOES)

    collar = (top == HOODIE) | (top == JACKET)
    cap("neck", Pj[:, J["neck"]], at("head", vec(0, -0.07 * k, -0.015 * k)), 0.056 * s * nw, 0.049 * s * nw)
    slot("neck", 1, -1.0, np.where(collar, 0.3, -5.0), top_t * 0.9, TOP)

    km = (Pj[:, J["l_knee"]] + Pj[:, J["r_knee"]]) / 2
    pm = Pj[:, J["pelvis"]]
    slen = U(0.55, 1.35)
    sra = 0.168 * s * hw * (1 + 0.15 * fat) + bot_t
    spread = np.linalg.norm(Pj[:, J["l_knee"]] - Pj[:, J["r_knee"]], axis=-1) * 0.5 * slen
    cap("skirt", at("pelvis", vec(0, 0.03 * s, -0.005 * s)), pm + (km - pm) * slen[:, None], sra,
        np.maximum(spread + 0.1 * s, sra + 0.03 * s), skirt, True)
    lhl = U()
    cap("longhair", at("head", vec(0, 0.0, -0.05 * k)), at("chest", vec(0, (0.17 - 0.12 * lhl) * s, -0.085 * s)),
        0.072 * k, 0.062 * k, style == LONGHAIR)
    cap("ponytail", at("head", vec(0, 0.02 * k, -0.085 * k)), at("head", vec(0, -0.10 * k, -0.13 * k)),
        0.026 * k, 0.018 * k, style == PONY)

    ells = np.zeros((B, NE, 20))
    ells[..., 18] = 1.0

    def ell(nm, c, R, r, on=True, n=None, o=None):
        i = E[nm] - NC
        ells[:, i, 0:3], ells[:, i, 3:12], ells[:, i, 12:15], ells[:, i, 19] = c, R.reshape(B, 9), r, on
        if n is not None:
            ells[:, i, 15:18], ells[:, i, 18] = n, o

    Rp, Rs, Rc, Rh = (Rw[:, J[x]] for x in ("pelvis", "spine", "chest", "head"))
    S, KK = s[:, None], k[:, None]
    ell("pelvis", at("pelvis", vec(0, -0.015 * s, -0.01 * s)), Rp,
        vec(0.165 * hw * (1 + 0.12 * fat), 0.115, 0.115 * (1 + 0.15 * fat)) * S + bot_t[:, None])
    ell("belly", at("spine", vec(0, 0.01 * s, (0.005 + 0.025 * fat) * s)), Rs,
        vec(0.148 * (sw + hw) / 2 * (1 + 0.2 * fat), 0.12, 0.098 * (1 + 0.45 * fat)) * S + top_t[:, None])
    cc = at("chest", vec(0, 0.05 * s, 0))
    ell("chest", cc, Rc, vec(0.162 * sw, 0.145 * torso, 0.103 * (1 + 0.15 * fat)) * S + top_t[:, None])
    for side, sg in (("l", 1), ("r", -1)):
        ell(f"{side}_cap", Pj[:, J[f"{side}_shoulder"]], Rc, vec(0.052, 0.05, 0.05) * tk[:, None] + top_t[:, None])
        ell(f"{side}_breast", at("chest", vec(sg * 0.062 * sw * s, 0.045 * s, 0.082 * (1 + 0.15 * fat) * s)), Rc,
            vec(0.06, 0.058, 0.05) * (s * bsz)[:, None] + top_t[:, None], breast)
        ell(f"{side}_ear", at("head", vec(sg * 0.073 * k, -0.005 * k, -0.005 * k)), Rh, vec(0.01, 0.026, 0.017) * KK)
    hr = vec(0.074, 0.098, 0.09) * KK
    ell("head", Pj[:, J["head"]], Rh, hr)
    ell("jaw", at("head", vec(0, -0.045 * k, 0.018 * k)), Rh, vec(0.058, 0.052, 0.066) * KK)
    ell("nose", at("head", vec(0, -0.008 * k, 0.088 * k)), Rh, vec(0.011, 0.02, 0.017) * KK)

    ht = np.stack([np.zeros(B), U(0.006, 0.014), U(0.01, 0.018), U(0.01, 0.016), U(0.008, 0.012), U(0.035, 0.05)], 1)[np.arange(B), style]
    y0 = np.choose(style, [np.zeros(B), U(-0.02, 0.005), U(-0.035, -0.015), U(-0.045, -0.025), U(-0.02, 0.0), U(-0.02, 0.0)])
    sl = np.choose(style, [np.full(B, 0.8), U(0.6, 1.0), U(0.9, 1.3), U(1.0, 1.4), U(0.6, 1.0), U(0.4, 0.7)])
    nr = np.sqrt(1 + sl ** 2)
    ell("hair", at("head", vec(0, 0.008 * k, -0.006 * k)), Rh, hr + vec(ht, ht * np.where(style == AFRO, 0.85, 1.0), ht) * KK,
        style != BALD, vec(0, -1 / nr, sl / nr), -y0 * k / nr)
    hat = coin(0.08) & (style != AFRO)
    hn = np.sqrt(1 + 0.3 ** 2)
    ell("hat", at("head", vec(0, 0.012 * k, -0.004 * k)), Rh, hr + 0.014 * KK, hat, vec(0, -1 / hn, 0.3 / hn), -0.03 * k / hn)
    ell("brim", at("head", vec(0, 0.04 * k, 0.078 * k)), Rh @ _rot(0, np.full(B, 0.12)), vec(0.078, 0.008, 0.06) * KK, hat & coin(0.85))

    box = np.zeros((B, 1, 17))
    box[:, 0, 0:3] = at("chest", vec(0, 0.03 * s, -(0.103 * (1 + 0.15 * fat) + 0.07) * s))
    box[:, 0, 3:12] = Rc.reshape(B, 9)
    box[:, 0, 12:15] = vec(0.13, 0.18, 0.06) * S
    box[:, 0, 15] = 0.03 * s
    box[:, 0, 16] = coin(0.08)

    pal = np.zeros((B, 12, 3))
    t = U(0, len(SKINS) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(SKINS) - 1)
    f = (t - i0)[:, None]
    pal[:, SKIN] = (SKINS[i0] * (1 - f) + SKINS[i1] * f) * (1 + rng.normal(0, 0.03, (B, 3)))

    def cloth():
        c = _hsv(U(), U(0.35, 0.9), U(0.3, 0.92))
        return np.where(coin(0.4)[:, None], NEUTRAL[rng.integers(len(NEUTRAL), size=B)], c)

    jeans = coin(0.5) & ~skirt
    pal[:, TOP], pal[:, TOP2], pal[:, BOTTOM2] = cloth(), cloth(), cloth()
    pal[:, BOTTOM] = np.where(jeans[:, None], JEANS[rng.integers(len(JEANS), size=B)], cloth())
    pal[:, BOTTOM] = np.where(dress[:, None], pal[:, TOP], pal[:, BOTTOM])
    sneaker = np.where(coin(0.4)[:, None], np.array([0.9, 0.9, 0.88]), cloth())
    boot = np.array([(0.25, 0.15, 0.08), (0.05, 0.05, 0.05), (0.45, 0.3, 0.15)])[rng.integers(3, size=B)]
    formal = np.array([(0.04, 0.04, 0.04), (0.22, 0.12, 0.06)])[rng.integers(2, size=B)]
    sh = shoe[:, None]
    pal[:, SHOES] = np.select([sh == 0, sh == 1, sh == 2], [sneaker, boot, formal], pal[:, SKIN])
    pal[:, SOLE] = np.where((sh == 0) & coin(0.7)[:, None], 0.92, pal[:, SHOES] * 0.6)
    hc = rng.choice(len(HAIRS), B, p=HAIR_P)
    hc = np.where(child & (hc >= 6), 1, hc)
    pal[:, HAIR] = HAIRS[hc] * (1 + rng.normal(0, 0.06, (B, 3)))
    pal[:, HAIR] = np.where(coin(0.04)[:, None], _hsv(U(), U(0.5, 0.9), U(0.4, 0.9)), pal[:, HAIR])
    pal[:, HAT], pal[:, BAG] = cloth(), cloth()
    pal[:, LIPS] = pal[:, SKIN] * 0.75 + np.array([0.1, 0.0, 0.0])
    pal[:, IRIS] = IRISES[rng.integers(len(IRISES), size=B)]
    pal = np.clip(pal, 0, 1)

    el, az = U(10, 65) * rad, U(-75, 75) * rad
    warm = U(-0.5, 1.0)
    sky = np.stack([1 - 0.1 * warm, np.ones(B), 1 + 0.1 * warm], 1) * U(0.25, 0.65)[:, None]

    kp = np.zeros((B, 17, 3))
    kp[:, 0] = at("head", vec(0, -0.008 * k, 0.105 * k))
    for i, sg in ((1, 1), (2, -1)):
        kp[:, i] = at("head", vec(sg * 0.031 * k, 0.012 * k, 0.08 * k))
        kp[:, i + 2] = at("head", vec(sg * 0.08 * k, -0.005 * k, -0.005 * k))
    for i, nm in enumerate(COCO[5:], 5):
        kp[:, i] = Pj[:, J[nm]]

    bnd = np.zeros((B, NC + NE + 1, 6))
    zr = np.zeros((B, NC + NE + 1, 2))
    rc = np.maximum(caps[..., 6], caps[..., 7]) + caps[..., 10] + caps[..., 13]
    bnd[:, :NC, 0:2], bnd[:, :NC, 2:4], bnd[:, :NC, 4], bnd[:, :NC, 5] = caps[..., 0:2], caps[..., 3:5], rc, caps[..., 14]
    zr[:, :NC, 0] = np.minimum(caps[..., 2], caps[..., 5]) - rc
    zr[:, :NC, 1] = np.maximum(caps[..., 2], caps[..., 5]) + rc
    re = ells[..., 12:15].max(-1)
    bnd[:, NC:NC + NE, 0:2], bnd[:, NC:NC + NE, 2:4], bnd[:, NC:NC + NE, 4], bnd[:, NC:NC + NE, 5] = ells[..., 0:2], ells[..., 0:2], re, ells[..., 19]
    zr[:, NC:NC + NE, 0], zr[:, NC:NC + NE, 1] = ells[..., 2] - re, ells[..., 2] + re
    rb = np.linalg.norm(box[:, 0, 12:15], axis=-1)
    bnd[:, -1, 0:2], bnd[:, -1, 2:4], bnd[:, -1, 4], bnd[:, -1, 5] = box[:, 0, 0:2], box[:, 0, 0:2], rb, box[:, 0, 16]
    zr[:, -1, 0], zr[:, -1, 1] = box[:, 0, 2] - rb, box[:, 0, 2] + rb
    on = bnd[..., 5] > 0.5
    x0 = np.where(on, np.minimum(bnd[..., 0], bnd[..., 2]) - bnd[..., 4], 1e9).min(1)
    x1 = np.where(on, np.maximum(bnd[..., 0], bnd[..., 2]) + bnd[..., 4], -1e9).max(1)
    y0b = np.where(on, np.minimum(bnd[..., 1], bnd[..., 3]) - bnd[..., 4], 1e9).min(1)
    y1b = np.where(on, np.maximum(bnd[..., 1], bnd[..., 3]) + bnd[..., 4], -1e9).max(1)
    z0 = np.where(on, zr[..., 0], 1e9).min(1) - 0.02
    z1 = np.where(on, zr[..., 1], -1e9).max(1) + 0.02
    side_len = np.maximum(y1b - y0b, x1 - x0) / U(0.8, 0.93)
    jit = rng.normal(0, 1, (B, 2)) * 0.03 * side_len[:, None]
    frame = np.stack([(x0 + x1) / 2 + jit[:, 0], (y0b + y1b) / 2 + jit[:, 1], side_len / 2, z0, z1], 1)

    return dict(
        caps=caps, ells=ells, box=box, bnd=bnd, frame=frame, pal=pal, Pj=Pj, Rw=Rw, kp=kp,
        top_pat=pick([0.45, 0.18, 0.17, 0.1, 0.1]), stripe_f=U(60, 160),
        logo=np.stack([U(-0.04, 0.04) * s, U(0.0, 0.07) * s, U(0.03, 0.07) * s, U(0.02, 0.05) * s], 1),
        jeans=jeans, beard=coin(0.15) & (ff == 0) & ~child, glasses=coin(0.15),
        Rc=Rc, cc=cc, Rh=Rh, ch=Pj[:, J["head"]], k=k,
        L=np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 1),
        key=np.stack([np.ones(B), 1 - 0.08 * warm, 1 - 0.18 * warm], 1) * U(0.9, 1.7)[:, None],
        sky=sky, gnd=sky * U(0.3, 0.7)[:, None] * np.array([1.0, 0.95, 0.85]), expo=U(0.85, 1.2),
        pose_id=pose_id, child=child, fem=ff > 0, style=style,
    )


def _shade(P, side, mask, z, lab, hh, nrm, ao, res):
    B = mask.shape[0]
    bi, iy, ix = np.nonzero(mask)
    fr = P["frame"][bi]
    p = np.stack([fr[:, 0] + ((ix + 0.5) / res * 2 - 1) * fr[:, 2],
                  fr[:, 1] - ((iy + 0.5) / res * 2 - 1) * fr[:, 2], z[bi, iy, ix]], 1)
    lb, h, n, a = lab[bi, iy, ix], hh[bi, iy, ix], nrm[bi, iy, ix], ao[bi, iy, ix]
    is_cap = lb < NC
    cr = P["caps"][bi, np.minimum(lb, NC - 1)]
    s1 = _sigm((h - cr[:, 8]) * 50) * _sigm((cr[:, 9] - h) * 50)
    s2 = _sigm((h - cr[:, 11]) * 50) * _sigm((cr[:, 12] - h) * 50)
    mat = np.where(is_cap & (s2 > 0.5), cr[:, 16], np.where(is_cap & (s1 > 0.5), cr[:, 15], BASE[lb])).astype(int)

    tp, f = P["top_pat"][bi], P["stripe_f"][bi]
    arms = (lb >= C["l_uarm"]) & (lb <= C["r_hand"])
    torso = np.isin(lb, [E["chest"], E["belly"], E["l_breast"], E["r_breast"]])
    q = np.einsum("nij,ni->nj", P["Rc"][bi], p - P["cc"][bi])
    lg = P["logo"][bi]
    alt = (((tp == 1) & (np.sin(p[:, 1] * f) > 0))
           | ((tp == 4) & ((np.sin(p[:, 1] * f) > 0.55) | (np.sin(p[:, 0] * f) > 0.55)))
           | ((tp == 3) & arms)
           | ((tp == 2) & torso & (q[:, 2] > 0) & (np.abs(q[:, 0] - lg[:, 0]) < lg[:, 2]) & (np.abs(q[:, 1] - lg[:, 1]) < lg[:, 3])))
    mat = np.where((mat == TOP) & alt, TOP2, mat)
    foot = (lb == C["l_foot"]) | (lb == C["r_foot"])
    axis = cr[:, 0:3] + (cr[:, 3:6] - cr[:, 0:3]) * h[:, None]
    rr = cr[:, 6] + (cr[:, 7] - cr[:, 6]) * h
    mat = np.where((mat == SHOES) & foot & (p[:, 1] - axis[:, 1] < -0.5 * rr), SOLE, mat)
    pal = P["pal"][bi]
    alb = pal[np.arange(len(bi)), mat]

    face = (lb == E["head"]) | (lb == E["jaw"])
    qh = np.einsum("nij,ni->nj", P["Rh"][bi], p - P["ch"][bi]) / P["k"][bi][:, None]
    fx, fy, fz = qh[:, 0], qh[:, 1], qh[:, 2]
    front = face & (fz > 0.02)
    ax = np.abs(fx)
    ed = np.hypot(ax - 0.031, fy - 0.012)
    beard, gl = P["beard"][bi], P["glasses"][bi]
    layers = [
        (face & beard & (fy < -0.03) & (fz > -0.02), pal[:, HAIR]),
        (face & beard & ((fx / 0.026) ** 2 + ((fy + 0.039) / 0.007) ** 2 < 1), pal[:, HAIR]),
        (front & ((fx / 0.021) ** 2 + ((fy + 0.052) / 0.0065) ** 2 < 1), pal[:, LIPS]),
        (front & (np.abs(ax - 0.032) < 0.017) & (np.abs(fy - 0.034 + 0.15 * (ax - 0.032)) < 0.0045), pal[:, HAIR] * 0.8),
        (front & (ed < 0.0115), SCLERA),
        (front & (ed < 0.0065), pal[:, IRIS]),
        (front & (ed < 0.0028), PUPIL),
        (front & gl & ((np.abs(ed - 0.0185) < 0.0022) | ((ax < 0.013) & (np.abs(fy - 0.014) < 0.002))), FRAME),
    ]
    for m, c in layers:
        alb = np.where(m[:, None], c, alb)

    nz = np.sin(p[:, 0] * 61 + p[:, 1] * 17) * np.sin(p[:, 1] * 53 - p[:, 2] * 29) + 0.5 * np.sin(p[:, 2] * 97 + p[:, 0] * 41)
    alb = alb * (1 + 0.05 * nz[:, None])
    jn = (mat == BOTTOM) & P["jeans"][bi]
    alb = np.where(jn[:, None], alb * (1 + 0.1 * (np.sin(p[:, 1] * 700 + p[:, 0] * 300) * np.sin(p[:, 0] * 500))[:, None]), alb)
    alb = np.where((mat == HAIR)[:, None], alb * (1 + 0.15 * np.sin(p[:, 0] * 400 + p[:, 2] * 300 + p[:, 1] * 80))[:, None], alb)

    L = P["L"][bi].copy()
    v = np.array([0.0, 0.0, 1.0])
    if side == 1:
        L[:, 2] *= -1
        v = -v
    ndl = np.clip((n * L).sum(1), 0, None)
    hemi = 0.5 + 0.5 * n[:, 1]
    amb = P["sky"][bi] * hemi[:, None] + P["gnd"][bi] * (1 - hemi[:, None])
    hv = L + v
    hv /= np.linalg.norm(hv, axis=1, keepdims=True)
    ks = np.select([mat == SKIN, mat == HAIR, mat == SHOES], [0.06, 0.12, 0.1], 0.03)
    spec = np.clip((n * hv).sum(1), 0, None) ** 24 * ks
    key = P["key"][bi]
    lin = np.clip(alb, 0, 1) ** 2.2 * (amb * a[:, None] + key * ndl[:, None] * (0.35 + 0.65 * a[:, None])) + key * spec[:, None]
    col = np.clip(lin * P["expo"][bi][:, None], 0, 1) ** (1 / 2.2)
    out = np.zeros((B, res, res, 3), np.float32)
    out[bi, iy, ix] = col
    return out


def _project(P, x):
    fr = P["frame"]
    zp = P["Pj"][:, J["pelvis"], 2]
    h = fr[:, 2][:, None]
    return np.stack([(x[..., 0] - fr[:, 0][:, None]) / h, -(x[..., 1] - fr[:, 1][:, None]) / h, (x[..., 2] - zp[:, None]) / h], -1)


def render(P, res=256, steps=96, shade=True):
    B = P["caps"].shape[0]
    oz = np.zeros((B, 2, res, res))
    ohit = np.zeros((B, 2, res, res), np.uint8)
    olab = np.zeros((B, 2, res, res), np.int64)
    oh = np.zeros((B, 2, res, res))
    onrm = np.zeros((B, 2, res, res, 3))
    oao = np.zeros((B, 2, res, res))
    K.trace(P["caps"], P["ells"], P["box"], P["bnd"], P["frame"], res, steps, oz, ohit, olab, oh, onrm, oao)
    mask = (ohit[:, 0] & ohit[:, 1]).astype(bool)
    front = _shade(P, 0, mask, oz[:, 0], olab[:, 0], oh[:, 0], onrm[:, 0], oao[:, 0], res) if shade else None
    back = _shade(P, 1, mask, oz[:, 1], olab[:, 1], oh[:, 1], onrm[:, 1], oao[:, 1], res) if shade else None
    half = P["frame"][:, 2][:, None, None]
    zp = P["Pj"][:, J["pelvis"], 2][:, None, None]
    zf = np.where(mask, (oz[:, 0] - zp) / half, 0).astype(np.float32)
    zb = np.where(mask, (oz[:, 1] - zp) / half, 0).astype(np.float32)
    part_f = np.where(mask, LABEL_PART[np.clip(olab[:, 0], 0, len(LABELS) - 1)], 0).astype(np.uint8)
    part_b = np.where(mask, LABEL_PART[np.clip(olab[:, 1], 0, len(LABELS) - 1)], 0).astype(np.uint8)
    return dict(rgb=front, back=back, mask=mask, zf=zf, zb=zb, label=np.where(mask, olab[:, 0], -1), part_f=part_f, part_b=part_b,
                kp=_project(P, P["kp"]).astype(np.float32), skel=_project(P, P["Pj"]).astype(np.float32))
