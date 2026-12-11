#!/usr/bin/env python3
"""
make_bank.py - build the kNN reference bank from the synthetic animations.

Every animation variant is varied, projected to 2D and turned into one phase-normalised signature per rep:

  per set (5 reps share one body and one camera)       per rep (small jitter around the set value)
  - body height          x0.90 .. 1.10                 - tempo (log-normal around the set tempo)
  - limb-length ratios   +-5 % per segment group       - non-uniform tempo (slow bottom / fast top)
  - range of motion      x0.88 .. 1.08                 - ROM  +-2 %
  - tempo                x0.75 .. 1.30                 - keypoint noise (white + smooth), % of torso length
  - camera azimuth       nominal azimuth +-10 deg      - random phase offset (as if the segmenter cut the rep anywhere)
  - elevation -8..15 deg, distance 3.2..6 m, noise 0.8..1.8 % of torso

Signature of a rep (all from the 2D angles of elbow, shoulder, hip, knee, as the real pipeline computes them):
  shape   (4,64)  per-joint min-max curve over one rep, rotated so the dominant joint's top is at phase 0 (soft-gated
                  by range of motion, so a joint that barely moves does not contribute noise)
  raw     (4,64)  the same curves min-max normalised without the gate (used by halves_knn.py)
  part    (4)     share of the total range of motion per joint
  harm    (4,2)   2nd and 3rd harmonic / 1st harmonic of each curve
  lag     (4,2)   cos/sin of each joint's phase lag behind the dominant joint, weighted by its ROM share
  rom_abs (4)     range / 180 deg         (absolute values; kept to test whether they help)
  level   (4)     mean angle / 180 deg    (absolute values)
  ctx     (5)     image-plane context the four angles cannot give: trunk verticality (mean, range; +1 = shoulders straight
                  above hips, -1 = inverted, 0 = horizontal), hand height above the shoulders (mean, range, in torso lengths)
                  and ankle height above the hips (mean)
In a side-on view (2D shoulder width < 0.5 torso) only the limb nearer the camera is used, like compare_3d.py does;
otherwise the left/right mean.

Output (--out, default ./bank):  bank.npz (blocks + labels), meta.json (counts and parameter ranges).
Deterministic for a given --seed.

    python make_bank.py                 # 15 variants x 8 azimuths x 10 sets x 5 reps = 6000 reps
    python make_bank.py --sets 20
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import project_views as pv

ORDER = pv.ORDER
NP = 64                     # phase samples per rep
M_HIP, M_SH = 17, 18        # virtual joints: mid-hip, mid-shoulder
# (parent, child) in a forward-kinematics order; COCO-17 indices
TREE = [(M_HIP, 11), (M_HIP, 12), (M_HIP, M_SH), (M_SH, 5), (M_SH, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (11, 13), (13, 15), (12, 14), (14, 16), (M_SH, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
GROUP = {(M_HIP, 11): "hipw", (M_HIP, 12): "hipw", (M_HIP, M_SH): "torso", (M_SH, 5): "shw", (M_SH, 6): "shw",
         (5, 7): "uarm", (6, 8): "uarm", (7, 9): "farm", (8, 10): "farm", (11, 13): "thigh", (12, 14): "thigh",
         (13, 15): "shank", (14, 16): "shank"}
GROUPS = ("hipw", "torso", "shw", "uarm", "farm", "thigh", "shank")
MIN_ROM, SOFT_ROM = 3.0, 15.0


# ------------------------------------------------------------------------------------------------ body and motion
def extend(J):
    """(T,17,3) -> (T,19,3) with mid-hip and mid-shoulder appended"""
    return np.concatenate([J, ((J[:, 11] + J[:, 12]) / 2)[:, None], ((J[:, 5] + J[:, 6]) / 2)[:, None]], 1)


def bone_tables(E):
    """median length of every bone in the template"""
    return {(p, c): float(np.median(np.linalg.norm(E[:, c] - E[:, p], axis=-1))) for p, c in TREE}


def rot_scale(d, d0, a):
    """rotate the reference direction d0 towards d by `a` times the angle between them (a=1 returns d)"""
    cs = np.clip((d * d0).sum(-1), -1, 1)
    th = np.arccos(cs)
    ax = np.cross(d0, d)
    n = np.linalg.norm(ax, axis=-1)
    ok = n > 1e-9
    k = np.where(ok[:, None], ax / np.where(ok, n, 1)[:, None], 0.0)
    th2 = a * th
    out = d0 * np.cos(th2)[:, None] + np.cross(k, d0) * np.sin(th2)[:, None]
    return np.where(ok[:, None], out, d)


def retarget(E, tables, scale, amp=1.0):
    """Rebuild the skeleton from bone directions with new bone lengths. scale: group -> factor (head bones use 'head')."""
    len0 = tables
    new = np.zeros_like(E)
    new[:, M_HIP] = E[:, M_HIP]
    for p, c in TREE:
        v = E[:, c] - E[:, p]
        d = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
        if amp != 1.0:
            d = rot_scale(d, d[0:1], amp)
        new[:, c] = new[:, p] + d * len0[(p, c)] * scale[GROUP.get((p, c), "head")]
    return new


def warp(E, tempo, b):
    """Resample one periodic rep (L,K,3) to length round(L/tempo) with a non-uniform phase map
    phi(u) = u + b*sin(2 pi u)/(2 pi)  (monotone for |b|<1, phi(0)=0, phi(1)=1)."""
    L = len(E)
    L2 = max(8, int(round(L / tempo)))
    u = np.arange(L2) / L2
    s = (u + b * np.sin(2 * np.pi * u) / (2 * np.pi)) * L
    i0 = np.floor(s).astype(int) % L
    i1 = (i0 + 1) % L
    f = (s - np.floor(s))[:, None, None]
    return E[i0] * (1 - f) + E[i1] * f


def smooth_periodic(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.concatenate([x[-pad:], x, x[:pad]]) if pad else x
    return np.convolve(xp, k, mode="valid")[:len(x)]


def keypoint_noise(rng, T, torso_px, frac):
    white = rng.standard_normal((T, 17, 2))
    k = np.hanning(9); k /= k.sum()
    corr = np.stack([np.stack([np.convolve(white[:, j, c], k, mode="same") for c in range(2)], -1) for j in range(17)], 1)
    corr /= corr.std() + 1e-9
    mult = np.ones(17); mult[[9, 10, 15, 16]] = 1.4          # wrists and ankles are the noisiest
    return frac * torso_px * (0.6 * white + 0.9 * corr) * mult[None, :, None]


# ------------------------------------------------------------------------------------------------ signature
def signature(ang):
    """ang: (4,L) 2D angles (deg) over one rep in ORDER. -> dict of blocks (float32)."""
    L = ang.shape[1]
    x = np.linspace(0, L, NP, endpoint=False)
    r = np.stack([np.interp(x, np.arange(L + 1), np.append(a, a[0])) for a in ang])
    rom = r.max(1) - r.min(1)
    dom = int(np.argmax(rom))
    s = (r[dom] - r[dom].min()) / max(rom[dom], 1e-6)
    w = np.clip((s - 0.75) / 0.25, 0, 1)
    z = (w * np.exp(2j * np.pi * np.arange(NP) / NP)).sum()
    shift = np.angle(z) / (2 * np.pi) * NP if abs(z) > 0.25 * max(w.sum(), 1e-9) else float(np.argmax(s))
    pos = (np.arange(NP) + shift) % NP
    ra = np.stack([np.interp(pos, np.arange(NP + 1), np.append(c, c[0])) for c in r])
    mn, mx = ra.min(1, keepdims=True), ra.max(1, keepdims=True)
    gate = np.clip(rom / SOFT_ROM, 0, 1)[:, None]
    shape = 0.5 + ((ra - mn) / np.maximum(mx - mn, 1e-6) - 0.5) * gate
    part = rom / max(rom.sum(), 1e-6)
    F = np.fft.rfft(shape - shape.mean(1, keepdims=True), axis=1)
    m1 = np.abs(F[:, 1]) + 1e-6
    harm = np.stack([np.minimum(np.abs(F[:, 2]) / m1, 3), np.minimum(np.abs(F[:, 3]) / m1, 3)], 1) * gate
    rel = np.angle(F[:, 1]) - np.angle(F[dom, 1])
    lag = np.stack([np.cos(rel), np.sin(rel)], 1) * part[:, None]
    raw = (ra - mn) / np.maximum(mx - mn, 1e-6)                  # plain per-joint min-max curve, no range-of-motion gate
    return {"shape": shape.astype(np.float32), "raw": raw.astype(np.float32), "part": part.astype(np.float32), "harm": harm.astype(np.float32),
            "lag": lag.astype(np.float32), "rom_abs": (rom / 180).astype(np.float32),
            "level": (r.mean(1) / 180).astype(np.float32)}


# ------------------------------------------------------------------------------------------------ one rep
def context(K):
    """K: (T,17,2) pixel keypoints (y down) -> 5 image-plane context values, see the module docstring"""
    msh, mhp = (K[:, 5] + K[:, 6]) / 2, (K[:, 11] + K[:, 12]) / 2
    tor = np.linalg.norm(msh - mhp, axis=-1) + 1e-6
    trunk = (mhp[:, 1] - msh[:, 1]) / tor
    hand = (msh[:, 1] - (K[:, 9, 1] + K[:, 10, 1]) / 2) / tor
    ank = (mhp[:, 1] - (K[:, 15, 1] + K[:, 16, 1]) / 2) / tor
    return np.array([trunk.mean(), np.ptp(trunk), hand.mean(), np.ptp(hand), ank.mean()], np.float32)


def make_rep(E_rep, tables, centre, p, rng, args):
    """One augmented rep -> (signature dict, info dict). p holds the set-level parameters."""
    tempo = p["tempo"] * np.exp(rng.normal(0, 0.04))
    b = float(np.clip(p["b"] + rng.normal(0, 0.03), -0.4, 0.4))
    amp = p["amp"] * (1 + rng.normal(0, 0.02))
    Ew = warp(E_rep, tempo, b)
    Er = retarget(Ew, tables, p["scale"], amp)
    J = Er[:, :17]
    K, dep = pv.project(J, p["az"], p["el"], p["dist"], args.focal, args.size, centre)
    torso = float(np.median(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=-1)))
    Kn = K + keypoint_noise(rng, len(K), torso, p["noise"])
    A = pv.angles(np.concatenate([Kn, np.zeros((len(K), 17, 1))], 2))
    sw = float(np.median(pv.sw_ratio(Kn)))
    if sw < 0.5:
        side = "L" if dep[:, 5].mean() < dep[:, 6].mean() else "R"
        ang = np.stack([A[j + "_" + side] for j in ORDER])
    else:
        side = "B"
        ang = np.stack([A[j] for j in ORDER])
    ang = np.stack([smooth_periodic(a, 5) for a in ang])
    if args.random_phase:
        ang = np.roll(ang, int(rng.integers(0, ang.shape[1])), axis=1)
    sig = signature(ang)
    sig["ctx"] = context(Kn)
    return sig, {"tempo": tempo, "amp": amp, "sw": sw, "side": side, "frames": ang.shape[1]}


def set_params(rng, az0):
    g = rng.uniform(0.90, 1.10)
    scale = {k: g * rng.uniform(0.95, 1.05) for k in GROUPS}
    scale["head"] = g
    return {"scale": scale, "g": g, "amp": rng.uniform(0.88, 1.08), "tempo": float(np.exp(rng.uniform(np.log(0.75), np.log(1.30)))),
            "b": rng.uniform(-0.12, 0.12), "az": az0 + rng.uniform(-10, 10), "el": rng.uniform(-8, 15),
            "dist": rng.uniform(3.2, 6.0), "noise": rng.uniform(0.008, 0.018)}


def build(args):
    files = sorted(Path(args.anim).glob("*/joints_*_3reps.npy"))
    if args.only:
        files = [f for f in files if f.parent.name in args.only]
    if not files:
        sys.exit(f"no animations under {args.anim}")
    blocks = {k: [] for k in ("shape", "raw", "part", "harm", "lag", "rom_abs", "level", "ctx")}
    lab = {k: [] for k in ("exercise", "variant", "az_nominal", "az", "el", "dist", "set", "rep", "tempo", "amp", "g", "noise", "sw", "side", "frames")}
    t0 = time.time()
    for vi, f in enumerate(files):
        meta = json.load(open(f.with_suffix(".json")))
        seq, st, en, _ = pv.build_sequence(np.load(f).astype(float), meta, 1)
        rep = seq[st[0]:en[0]]
        centre = (seq.reshape(-1, 3).min(0) + seq.reshape(-1, 3).max(0)) / 2
        E = extend(rep)
        tables = bone_tables(E)
        variant = meta.get("variant") or f.stem.split("_")[1]
        for ai, az0 in enumerate(args.azimuths):
            for si in range(args.sets):
                rng = np.random.default_rng([args.seed, vi, ai, si])
                p = set_params(rng, az0)
                for ri in range(args.reps):
                    sig, info = make_rep(E, tables, centre, p, rng, args)
                    for k in blocks:
                        blocks[k].append(sig[k])
                    for k, v in (("exercise", f.parent.name), ("variant", variant), ("az_nominal", az0), ("az", p["az"] % 360),
                                 ("el", p["el"]), ("dist", p["dist"]), ("set", f"{f.parent.name}/{variant}/{az0:g}/{si}"),
                                 ("rep", ri), ("tempo", info["tempo"]), ("amp", info["amp"]), ("g", p["g"]),
                                 ("noise", p["noise"]), ("sw", info["sw"]), ("side", info["side"]), ("frames", info["frames"])):
                        lab[k].append(v)
        print(f"  {f.parent.name}/{variant:<12} done  ({time.time() - t0:.0f} s)", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    arrs = {k: np.stack(v) for k, v in blocks.items()}
    arrs.update({k: np.array(v) for k, v in lab.items()})
    np.savez_compressed(out / "bank.npz", **arrs)
    n = len(arrs["exercise"])
    cls = {e: int((arrs["exercise"] == e).sum()) for e in sorted(set(arrs["exercise"]))}
    json.dump({"reps_total": n, "distinct_sets": len(set(arrs["set"])), "variants": len(files), "azimuths": args.azimuths,
               "sets_per_variant_and_azimuth": args.sets, "reps_per_set": args.reps, "per_class": cls, "seed": args.seed,
               "phase_samples": NP, "random_phase": args.random_phase, "blocks": {k: list(v.shape[1:]) for k, v in arrs.items() if k in blocks},
               "params": {"height": [0.9, 1.1], "limb_ratio": 0.05, "rom": [0.88, 1.08], "tempo": [0.75, 1.30], "azimuth_jitter_deg": 10,
                          "elevation_deg": [-8, 15], "distance_m": [3.2, 6.0], "noise_frac_of_torso": [0.008, 0.018]}},
              open(out / "meta.json", "w"), indent=1)
    print(f"\n{n} reps ({len(set(arrs['set']))} sets) -> {out / 'bank.npz'}   per class: { {str(k): v for k, v in cls.items()} }")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anim", default=str(HERE / "animations"))
    ap.add_argument("--out", default=str(HERE / "bank"))
    ap.add_argument("--azimuths", default="0,45,90,135,180,225,270,315")
    ap.add_argument("--sets", type=int, default=10, help="augmented sets per variant and azimuth")
    ap.add_argument("--reps", type=int, default=5, help="reps per set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--focal", type=float, default=1500.0)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--no-random-phase", dest="random_phase", action="store_false",
                    help="keep every rep cut at the animation's own start (default: random cut point per rep)")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    args.azimuths = [float(a) for a in args.azimuths.split(",")]
    args.size = tuple(int(v) for v in args.size.lower().split("x"))
    build(args)


if __name__ == "__main__":
    main()
