"""
Joint-torque demand from ONE 2D camera  ->  which muscle groups work, how hard, and for how long.

What this is (and is not)
-------------------------
A planar, quasi-static estimate. For every frame it asks: "to hold the body in THIS pose, what net torque must each joint
produce?"  A torque has a direction, and the direction names the muscle group (elbow closing = elbow flexors, ...).
It is NOT a measurement of muscle tension: no EMG, no 3D, no co-contraction, no scapula/spine/grip, no accelerations.
The spine is one rigid trunk, so core work (anti-sag in a plank, hollow body) appears under the hip flexors.
Treat the numbers as relative demand within a session, best from a side-on camera.

Model (all in torso units: shoulder-mid -> hip-mid = 1, force in body weights, so torque is in BW x torso-length)
  - body = head, trunk, upper arms, forearms+hands, thighs, shanks+feet; segment mass fractions / COM positions from
    standard anthropometric tables (de Leva / Zatsiorsky style, rounded). Left and right are merged into one planar chain.
  - external forces: gravity on each segment + vertical contact forces at the hands (bar / floor) and feet (floor).
    Both contacts present -> the split comes from moment balance about the COM (push-up ~ 60% on the hands);
    one contact -> it carries the whole body weight.
  - per joint, cut the body there and take the side that contains no contact (else the limb side); the net moment of the
    weights (and contact) on that side about the joint is the torque the muscles must supply.
Contacts are inferred: feet = lowest ankle near the session's ground level; hands = wrists stationary AND (feet airborne or
wrists near the ground).  Ground level is the session's 90th percentile of the lowest foot, so a clip in which the athlete
hangs the whole time has no airborne reference.

Units: --mass (kg) and --height (m) are optional; they only convert torque to N*m (torso length ~ 0.288 x height).
"""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.ndimage import uniform_filter1d

# mass fractions of body weight (L+R merged)
M = dict(head=0.0694, trunk=0.4346, ua=2 * 0.0271, fa=2 * 0.0223, th=2 * 0.1416, sh=2 * 0.0570)
assert abs(sum(M.values()) - 1.0) < 1e-3
COM_UA, COM_FA, COM_TH, COM_SH = 0.5772, 0.55, 0.4095, 0.47      # fraction along the segment from its proximal end

JOINTS = ("shoulder", "elbow", "hip", "knee")
# (joint, kind) -> muscle group. "opening" = torque that increases the interior joint angle.
GROUPS = [
    ("shoulder", "flexion", "shoulder flexors (ant. delts, upper pecs)"),
    ("shoulder", "extension", "shoulder extensors (lats, teres major, lower pecs)"),
    ("elbow", "flexion", "elbow flexors (biceps, brachialis)"),
    ("elbow", "extension", "elbow extensors (triceps)"),
    ("hip", "flexion", "hip flexors (iliopsoas, rectus femoris)"),
    ("hip", "extension", "hip extensors (glutes, hamstrings)"),
    ("knee", "flexion", "knee flexors (hamstrings, calves)"),
    ("knee", "extension", "knee extensors (quadriceps)"),
]


@dataclass
class TCfg:
    hand_fixed: float = 0.20        # wrist wander (80th-percentile distance from its median over +-1 s, torso units) below this = hands planted
    near_ground: float = 0.25       # lowest ankle within this of ground = foot contact
    hand_ground: float = 0.50       # wrists this near the ground count as floor contact
    locked_deg: float = 170.0       # elbow / knee / hip beyond this are held by bone / ligament, not muscle
    floor: float = 0.05             # torques below this (BW x torso) are ignored as noise
    zone_edges: tuple = (0.15, 0.40, 0.70)    # fractions of the set's peak torque: [low, medium, high] start  (guesses)
    smooth_s: float = 0.3
    torso_per_height: float = 0.288


def _mid(Pf, a, b):
    return np.nanmean(Pf[:, [a, b], :], axis=1)


def contacts(Pf, valid, fps, cfg=TCfg()):
    """Per frame: is a hand / a foot loaded against something?  Returns (hand, foot, ground_y).
    - ground = the highest level the lowest ankle holds for 2 s anywhere in the clip (a median over 2 s removes spikes, so a
      few seconds of standing are enough; the old 90th percentile needed >10% of the clip).
    - hands planted = EITHER wrist stays near its own median position (80th-percentile distance over +-1 s < hand_fixed):
      a wrist keypoint that wobbles during a grip change or muscle-up transition no longer breaks it.
    - fallback: feet clearly airborne for >= 1 s (and not a jump) means something else carries the body: hands."""
    from scipy.ndimage import median_filter, percentile_filter
    T = len(Pf)
    ank = np.nanmax(Pf[:, 15:17, 1], axis=1)                            # image y grows downward: lowest foot = max y
    idx = np.flatnonzero(valid & np.isfinite(ank))
    if len(idx) < 3:
        return np.zeros(T, bool), np.zeros(T, bool), 0.0
    ank_f = np.interp(np.arange(T), idx, ank[idx])
    k2 = max(3, int(round(2 * fps)) | 1)
    ground = float(np.max(median_filter(ank_f, size=k2, mode="nearest")[valid]))
    foot = valid & ((ground - ank_f) < cfg.near_ground)
    k = max(3, int(round(2 * fps)) | 1)
    wand = []
    for w in (9, 10):
        P = Pf[:, w, :]
        okw = np.isfinite(P).all(1)
        P = np.stack([np.interp(np.arange(T), np.flatnonzero(okw), P[okw, c]) for c in (0, 1)], 1) if okw.sum() > 3 else np.zeros((T, 2))
        med = np.stack([median_filter(P[:, c], size=k, mode="nearest") for c in (0, 1)], 1)
        wand.append(percentile_filter(np.linalg.norm(P - med, axis=1), 80, size=k, mode="nearest"))
    wander = np.minimum(wand[0], wand[1])
    W = _mid(Pf, 9, 10)
    near = (ground - W[:, 1]) < cfg.hand_ground
    hand = valid & (wander < cfg.hand_fixed) & (~foot | near)
    air = valid & ~foot
    air_run = uniform_filter1d(air.astype(float), k, mode="nearest") > 0.99          # airborne for the whole +-1 s window
    hand = hand | (air_run & valid)                                                  # nothing else can be holding the body up
    return hand, foot, ground


def joint_torques(Pf, valid, fps, cfg=TCfg()):
    """Net muscle torque per frame at shoulder, elbow, hip, knee, in BW x torso-length, signed: + = OPENING the interior
    joint angle, - = closing. Returns dict(tau[T,4], hand, foot, Fh, Fa, angle[T,4])."""
    T = len(Pf)
    S, E, W = _mid(Pf, 5, 6), _mid(Pf, 7, 8), _mid(Pf, 9, 10)
    H, K, A = _mid(Pf, 11, 12), _mid(Pf, 13, 14), _mid(Pf, 15, 16)
    C = np.where(np.isfinite(_mid(Pf, 3, 4)), _mid(Pf, 3, 4), Pf[:, 0])
    hand, foot, ground = contacts(Pf, valid, fps, cfg)

    x = dict(head=C[:, 0], trunk=0.5 * (S[:, 0] + H[:, 0]),
             ua=S[:, 0] + COM_UA * (E[:, 0] - S[:, 0]), fa=E[:, 0] + COM_FA * (W[:, 0] - E[:, 0]),
             th=H[:, 0] + COM_TH * (K[:, 0] - H[:, 0]), sh=K[:, 0] + COM_SH * (A[:, 0] - K[:, 0]))
    xc = sum(M[n] * x[n] for n in M)
    xW, xA = W[:, 0], A[:, 0]
    both = hand & foot
    Fh, Fa = np.zeros(T), np.zeros(T)
    with np.errstate(all="ignore"):
        split = np.clip((xc - xA) / (xW - xA), 0, 1)
    split = np.where(np.abs(xW - xA) < 0.05, 0.5, split)
    Fh = np.where(both, split, np.where(hand, 1.0, 0.0))
    Fa = np.where(both, 1.0 - split, np.where(foot, 1.0, 0.0))

    def moment(xj, items):                                              # sum of (x_i - x_j) * F_i ; F down = +
        return sum((xi - xj) * f for xi, f in items)

    items = {n: (x[n], M[n]) for n in M}
    hc, fc = (xW, -Fh), (xA, -Fa)
    # (joint, distal weight items, distal contact is hand?/foot?, proximal point, joint point, distal point)
    spec = {
        "shoulder": (S, H, E, ["ua", "fa"], "hand", ["head", "trunk", "th", "sh"], "foot"),
        "elbow": (E, S, W, ["fa"], "hand", ["head", "trunk", "ua", "th", "sh"], "foot"),
        "hip": (H, S, K, ["th", "sh"], "foot", ["head", "trunk", "ua", "fa"], "hand"),
        "knee": (K, H, A, ["sh"], "foot", ["head", "trunk", "ua", "fa", "th"], "hand"),
    }
    tau = np.zeros((T, 4)); ang = np.zeros((T, 4))
    for j, name in enumerate(JOINTS):
        J, P, D, dnames, dcontact, pnames, pcontact = spec[name]
        xj = J[:, 0]
        dist_c = hand if dcontact == "hand" else foot
        prox_c = foot if dcontact == "hand" else hand
        dist_items = [items[n] for n in dnames]
        prox_items = [items[n] for n in pnames]
        cdist = hc if dcontact == "hand" else fc
        cprox = fc if dcontact == "hand" else hc
        Md = moment(xj, dist_items) + np.where(dist_c, (cdist[0] - xj) * cdist[1], 0.0)
        Mp = moment(xj, prox_items) + np.where(prox_c, (cprox[0] - xj) * cprox[1], 0.0)
        tau_d = np.where(~prox_c, Mp, -Md)                              # torque the muscles exert on the DISTAL segment
        p, d = P - J, D - J
        cross = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]
        a = np.degrees(np.arctan2(np.abs(cross), (p * d).sum(1)))
        opening = np.sign(tau_d * cross)
        t = opening * np.abs(tau_d)
        if name != "shoulder":                                          # straight limb: bone / ligament take it, not muscle
            t = np.where((a > cfg.locked_deg) & (t > 0), 0.0, t)
        tau[:, j], ang[:, j] = t, a
    tau[~valid] = 0.0
    k = max(1, int(round(cfg.smooth_s * fps)) | 1)
    tau = uniform_filter1d(tau, k, axis=0, mode="nearest")
    return dict(tau=tau, hand=hand, foot=foot, Fh=Fh, Fa=Fa, angle=ang, ground=ground)


def group_series(tau, cfg=TCfg()):
    """Split the signed joint torques into per-muscle-group demand (always >= 0). Shape (T, 8) in GROUPS order."""
    out = np.zeros((len(tau), len(GROUPS)))
    for g, (joint, kind, _) in enumerate(GROUPS):
        t = tau[:, JOINTS.index(joint)]
        opening = joint == "shoulder"                                   # shoulder: opening = flexion; others: opening = extension
        use = t if (kind == "flexion") == opening else -t
        out[:, g] = np.clip(use, 0, None)
    out[out < cfg.floor] = 0.0
    return out


def analyse(res, s, mass=None, height=None, cfg=TCfg()):
    """Tension summary for one detected set. res = segment() result, s = one entry of res['sets']."""
    Pf, valid, fps = res["Pf"], res["valid"], res["fps"]
    tq = res.get("_torque")
    if tq is None:
        tq = res["_torque"] = joint_torques(Pf, valid, fps, cfg)
    G = group_series(tq["tau"], cfg)
    i0, i1 = int(s["summary"]["start_s"] * fps), int(s["summary"]["end_s"] * fps) + 1
    g = G[i0:i1]
    n = max(len(g), 1)
    peak = float(g.max()) if g.size else 0.0
    nm = (mass * 9.81 * cfg.torso_per_height * height) if (mass and height) else None
    out = dict(set_peak_bw_torso=round(peak, 3), hands_loaded_pct=round(100 * float(tq["hand"][i0:i1].mean()), 0),
               feet_loaded_pct=round(100 * float(tq["foot"][i0:i1].mean()), 0), groups={}, notes=[])
    if nm:
        out["set_peak_Nm"] = round(peak * nm, 1)
    lo, me, hi = cfg.zone_edges
    imp = g.sum(0)
    for gi, (joint, kind, label) in enumerate(GROUPS):
        col = g[:, gi]
        if col.size == 0 or col.max() <= 0:
            continue
        rel = col / max(peak, 1e-9)
        d = dict(muscles=label, peak_bw_torso=round(float(col.max()), 3), mean_bw_torso=round(float(col[col > 0].mean()), 3),
                 tension_s=round(float((rel >= lo).sum() / fps), 1),
                 low_s=round(float(((rel >= lo) & (rel < me)).sum() / fps), 1),
                 medium_s=round(float(((rel >= me) & (rel < hi)).sum() / fps), 1),
                 high_s=round(float((rel >= hi).sum() / fps), 1),
                 load_share_pct=round(float(100 * imp[gi] / max(imp.sum(), 1e-9)), 1))
        if nm:
            d["peak_Nm"] = round(float(col.max()) * nm, 1)
        out["groups"][f"{joint}_{kind}"] = d
    sw = np.linalg.norm(Pf[i0:i1, 5] - Pf[i0:i1, 6], axis=1)         # Pf is torso-normalised: shoulder width in torso lengths
    sw = sw[valid[i0:i1]] if valid[i0:i1].any() else sw
    r = float(np.nanmedian(sw)) if sw.size else float("nan")
    out["view_shoulder_ratio"] = round(r, 2)
    out["view"] = "frontal/rear" if r > 0.65 else ("oblique" if r > 0.4 else "side-on")
    out["raw_peak_bw_torso"] = round(float(np.abs(tq["tau"][i0:i1]).max()), 3) if i1 > i0 else 0.0
    if r > 0.65:
        out["notes"].append(
            f"camera looks frontal/rear (shoulder width {r:.2f} torso lengths): this planar model sees lever arms only in the image plane, "
            "so elbow / shoulder torques are strongly under-estimated. Film side-on for torque numbers (tempo and reps are unaffected)")
    if out["hands_loaded_pct"] < 5 and out["feet_loaded_pct"] < 5:
        out["notes"].append("no contact detected in this set: only free-limb weights are loaded; check the ground estimate")
    if not out["groups"]:
        out["notes"].append(f"all joint torques below the {cfg.floor} BW x torso noise floor")
    out["notes"].append("planar quasi-static estimate: ignores acceleration (kips, explosive reps), core / scapula / grip, co-contraction")
    return out, G[i0:i1]


def plot_set(G_set, fps, tension, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [i for i, (j, k, _) in enumerate(GROUPS) if f"{j}_{k}" in tension["groups"]]
    if not keys:
        return
    peak = max(tension["set_peak_bw_torso"], 1e-9)
    fig, ax = plt.subplots(2, 1, figsize=(12, 1.2 + 0.55 * len(keys) + 3.2), gridspec_kw={"height_ratios": [len(keys) + 1, 3]})
    t = np.arange(len(G_set)) / fps
    ax[0].imshow((G_set[:, keys].T / peak).clip(0, 1), aspect="auto", cmap="magma", vmin=0, vmax=1,
                 extent=[0, t[-1] if len(t) else 1, len(keys), 0])
    ax[0].set_yticks(np.arange(len(keys)) + 0.5)
    ax[0].set_yticklabels([GROUPS[i][2].split(" (")[0] for i in keys])
    ax[0].set_xlabel("time in set (s)")
    ax[0].set_title(title or "estimated demand per muscle group (relative to the set's peak torque; dark = low, light = high)")
    names = [GROUPS[i][2].split(" (")[0] for i in keys]
    lows = [tension["groups"][f"{GROUPS[i][0]}_{GROUPS[i][1]}"][k] for i in keys for k in ("low_s",)]
    meds = [tension["groups"][f"{GROUPS[i][0]}_{GROUPS[i][1]}"]["medium_s"] for i in keys]
    highs = [tension["groups"][f"{GROUPS[i][0]}_{GROUPS[i][1]}"]["high_s"] for i in keys]
    y = np.arange(len(keys))
    ax[1].barh(y, lows, color="#9ecae1", label="low")
    ax[1].barh(y, meds, left=lows, color="#3182bd", label="medium")
    ax[1].barh(y, highs, left=np.add(lows, meds), color="#08306b", label="high")
    ax[1].set_yticks(y); ax[1].set_yticklabels(names); ax[1].invert_yaxis()
    ax[1].set_xlabel("seconds under tension"); ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =====================================================================================================================
# Per-muscle estimate: planar static optimisation ("which muscles share the joint torques, and how hard do they work")
# =====================================================================================================================
# Several muscles cross each joint, so the joint torques alone do not say who produces them (the redundancy problem).
# Standard answer (the one OpenSim's static optimisation uses): pick the muscle forces that reproduce ALL joint torques at
# once while minimising total effort, sum((F_i / Fmax_i)^2).  Muscles then share the load in proportion to strength x leverage,
# and two-joint muscles (biceps, triceps long head, rectus femoris, hamstrings) couple the joints.
#
# Parameters (both limbs merged, so strengths are doubled). Peak isometric forces, N, per side:
#   biceps long 392.9 + short 461.8, brachialis 853, brachioradialis 101.6, triceps long 629.2, lateral 1268.9, medial 619.7,
#   anterior deltoid 277.5, posterior deltoid 567.2   : Garner & Pandy 2001 upper-limb model
#   lats 201.6+315+270.2, teres major 851.2, pectoralis clavicular 408.8, pectoralis sternal/costal 683.2+571.2
#                                                        : a second published shoulder model (not harmonised with the above)
#   gluteus maximus 1852.6, biceps femoris long 705.2 + semimembranosus 1162.7 + semitendinosus 301.9, rectus femoris 848.8,
#   vasti 2255.4+1443.7+1024.2, iliacus 621.9 + psoas 479.7 : Arnold et al. 2010 lower-limb model
# Moment arms (m): elbow biceps ~4.7 cm / triceps ~2.3 cm (Murray et al. 2000), knee quadriceps ~4.7 cm / biceps femoris ~3.0 cm
# (Arnold 2010); everything else is a ROUNDED, UNVERIFIED typical value. They are assumptions; the Monte-Carlo spread
# (+-30% on every strength and lever arm) shows how much the answer depends on them.
# Not modelled: core, scapular muscles, grip / forearm, calves (no ankle joint). Arms are CONSTANT (real ones change with angle).
SIDES = 2
#            name, label, Fmax per side (N), {joint: arm (m); + = OPENING torque (shoulder: flexion; others: extension)}
MUSCLES = [
    ("biceps", "biceps brachii", 392.9 + 461.8, dict(elbow=-0.047, shoulder=+0.020)),
    ("brachialis", "brachialis", 853.0, dict(elbow=-0.035)),
    ("brachioradialis", "brachioradialis", 101.6, dict(elbow=-0.050)),
    ("triceps_long", "triceps (long head)", 629.2, dict(elbow=+0.023, shoulder=-0.020)),
    ("triceps_short", "triceps (lateral + medial)", 1268.9 + 619.7, dict(elbow=+0.023)),
    ("ant_deltoid", "anterior deltoid", 277.5, dict(shoulder=+0.025)),
    ("post_deltoid", "posterior deltoid", 567.2, dict(shoulder=-0.025)),
    ("pec_clav", "pectoralis major (clavicular)", 408.8, dict(shoulder=+0.030)),
    ("pec_sternal", "pectoralis major (sternal / costal)", 683.2 + 571.2, dict(shoulder=-0.035)),
    ("lats", "latissimus dorsi", 201.6 + 315.0 + 270.2, dict(shoulder=-0.040)),
    ("teres_major", "teres major", 851.2, dict(shoulder=-0.030)),
    ("glute_max", "gluteus maximus", 1852.6, dict(hip=+0.050)),
    ("hamstrings", "hamstrings", 705.2 + 1162.7 + 301.9, dict(hip=+0.055, knee=-0.030)),
    ("iliopsoas", "iliopsoas (hip flexor)", 621.9 + 479.7, dict(hip=-0.040)),
    ("rectus_femoris", "rectus femoris", 848.8, dict(hip=-0.040, knee=+0.045)),
    ("vasti", "vasti (quadriceps)", 2255.4 + 1443.7 + 1024.2, dict(knee=+0.047)),
]
MN = [m[0] for m in MUSCLES]


def _matrices(rng=None, spread=0.3):
    A = np.zeros((len(JOINTS), len(MUSCLES)))
    F = np.zeros(len(MUSCLES))
    for i, (_, _, fm, arms) in enumerate(MUSCLES):
        fs = float(np.exp(rng.normal(0, spread))) if rng is not None else 1.0
        F[i] = SIDES * fm * fs
        for j, jn in enumerate(JOINTS):
            if jn in arms:
                A[j, i] = arms[jn] * (float(np.exp(rng.normal(0, spread))) if rng is not None else 1.0)
    return A, F


def muscle_activations(tau_nm, rng=None, spread=0.3, eps=1.0, scale=50.0, w=100.0):
    """tau_nm: (T, 4) joint torques in N*m (opening +). Returns activations a (T, n) = F/Fmax >= 0 and forces (T, n) in N.
    Minimum-effort solution via non-negative least squares: min ||w*(B a - tau)||^2 + eps*||a||^2, a >= 0, B = A diag(Fmax)."""
    from scipy.optimize import nnls
    A, F = _matrices(rng, spread)
    B = (A * F[None, :]) / scale
    n = B.shape[1]
    top = w * B
    big = np.vstack([top, np.sqrt(eps) * np.eye(n)])
    act = np.zeros((len(tau_nm), n))
    for t in range(len(tau_nm)):
        if np.abs(tau_nm[t]).max() < 1e-6:
            continue
        y = np.r_[w * tau_nm[t] / scale, np.zeros(n)]
        act[t], _ = nnls(big, y, maxiter=200)
    return act, act * F[None, :]


def analyse_muscles(res, s, mass=None, height=None, cfg=TCfg(), mc_runs=12):
    """Per-muscle demand for one detected set. Needs mass / height for N*m (defaults 75 kg / 1.75 m, flagged in `notes`)."""
    assumed = not (mass and height)
    mass, height = mass or 75.0, height or 1.75
    nm = mass * 9.81 * cfg.torso_per_height * height
    Pf, valid, fps = res["Pf"], res["valid"], res["fps"]
    tq = res.get("_torque") or res.setdefault("_torque", joint_torques(Pf, valid, fps, cfg))
    i0, i1 = int(s["summary"]["start_s"] * fps), int(s["summary"]["end_s"] * fps) + 1
    tau = tq["tau"][i0:i1] * nm
    tau[np.abs(tq["tau"][i0:i1]) < cfg.floor] = 0.0
    act, force = muscle_activations(tau)
    lo, me, hi = cfg.zone_edges
    peak_a = float(act.max()) if act.size else 0.0
    impulse = force.sum(0)
    shares = 100 * impulse / max(impulse.sum(), 1e-9)
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(mc_runs):
        _, f_ = muscle_activations(tau, rng)
        im = f_.sum(0)
        runs.append(100 * im / max(im.sum(), 1e-9))
    runs = np.array(runs) if runs else np.zeros((1, len(MUSCLES)))
    out = dict(assumed_mass_height=assumed, mass_kg=mass, height_m=height, peak_activation_model_pct=round(100 * peak_a, 0),
               muscles={}, notes=[])
    for i, (key, label, _, _) in enumerate(MUSCLES):
        col = act[:, i]
        if col.max() <= 0:
            continue
        rel = col / max(peak_a, 1e-9)
        out["muscles"][key] = dict(
            name=label, peak_activation_pct_of_model=round(100 * float(col.max()), 0),
            load_share_pct=round(float(shares[i]), 1),
            load_share_p10_p90=[round(float(np.percentile(runs[:, i], 10)), 1), round(float(np.percentile(runs[:, i], 90)), 1)],
            tension_s=round(float((rel >= lo).sum() / fps), 1),
            low_s=round(float(((rel >= lo) & (rel < me)).sum() / fps), 1),
            medium_s=round(float(((rel >= me) & (rel < hi)).sum() / fps), 1),
            high_s=round(float((rel >= hi).sum() / fps), 1))
    if assumed:
        out["notes"].append("mass 75 kg / height 1.75 m assumed (pass --mass --height): shares are fairly robust, the 'of model capacity' % is not")
    if peak_a > 1.0:
        out["notes"].append("demand exceeds the model's capacity at some point: the athlete is stronger than the generic model (or the pose is off)")
    out["notes"].append("minimum-effort split among muscles: an estimate, not EMG; lever arms constant; core, scapula, grip, calves not modelled")
    return out, act


def plot_muscles(act, fps, mres, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = sorted(mres["muscles"].items(), key=lambda kv: -kv[1]["load_share_pct"])
    ms = [kv for kv in ms if kv[1]["load_share_pct"] >= 0.5]
    if not ms:
        return
    idx = [MN.index(k) for k, _ in ms]
    peak = max(float(act.max()), 1e-9)
    n = len(ms)
    fig, ax = plt.subplots(2, 1, figsize=(12, 1.4 + 0.5 * n + 3.4), gridspec_kw={"height_ratios": [n + 1, n * 0.8 + 1]})
    t = np.arange(len(act)) / fps
    ax[0].imshow((act[:, idx].T / peak).clip(0, 1), aspect="auto", cmap="magma", vmin=0, vmax=1,
                 extent=[0, t[-1] if len(t) else 1, n, 0])
    ax[0].set_yticks(np.arange(n) + 0.5); ax[0].set_yticklabels([d["name"] for _, d in ms])
    ax[0].set_xlabel("time in set (s)")
    ax[0].set_title(title or "estimated muscle activation (model estimate, relative to the set's peak; light = high)")
    y = np.arange(n)
    low = [d["low_s"] for _, d in ms]; med = [d["medium_s"] for _, d in ms]; hi = [d["high_s"] for _, d in ms]
    ax[1].barh(y, low, color="#9ecae1", label="low")
    ax[1].barh(y, med, left=low, color="#3182bd", label="medium")
    ax[1].barh(y, hi, left=np.add(low, med), color="#08306b", label="high")
    for k, (_, d) in enumerate(ms):
        a, b = d["load_share_p10_p90"]
        ax[1].text(max(low[k] + med[k] + hi[k], 0.1) + 0.2, k, f"{d['load_share_pct']:.0f}% of load  (range {a:.0f}-{b:.0f}%)",
                   va="center", fontsize=8)
    ax[1].set_yticks(y); ax[1].set_yticklabels([d["name"] for _, d in ms]); ax[1].invert_yaxis()
    ax[1].set_xlabel("seconds under tension"); ax[1].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
