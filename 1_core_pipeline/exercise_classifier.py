#!/usr/bin/env python3
"""
exercise_classifier.py - name the exercise of each detected set (used by session_segmenter.py).

Every rep of a set is turned into a signature from 9 2D angle channels:
  * 4 hinge angles (elbow, shoulder, hip, knee): the angle BETWEEN two body parts
  * 5 segment orientations (trunk, body line, thigh, shank, upper arm): the angle of ONE body part against the world's vertical
    (0 = pointing up towards the head, 90 = horizontal, 180 = pointing down). They see what hinges cannot: a straight body that
    swings about the shoulders (dragon flag, front lever) keeps its hinge angles near 180 but its body line sweeps through 90.
    The phone is assumed level (landscape/portrait, no roll). The angle is unsigned, so a mirrored video gives the same numbers.
  * the rep's curves, phase-normalised to 64 samples and min-max scaled per channel (the PATTERN, not the absolute angles)
  * a context vector from the keypoints: trunk verticality, hand height, ankle height (what the curves cannot tell, e.g. a
    pull-up from a handstand push-up) and the left/right elbow asymmetry (pull-up vs archer pull-up)
and compared with a reference bank of synthetic reps (4_synthetic/make_bank.py: parametric 3D templates, projected from many
camera angles, with tempo / body-size / noise variation).

Similarity of a query rep to a bank rep:
    pattern = max( sim(upper: elbow, shoulder, upper arm),  sim(lower: hip, knee, thigh, shank),  sim(body: trunk, body line) )
              (time shift +-8/64 allowed)
    score   = 0.5 * pattern + 0.5 * sim(context)
Each rep votes with its 5 nearest bank reps (weighted by score); the set takes the summed votes.

Limits (read before trusting a label)
  * A set of n reps gives n-1 peak-to-peak cycles to compare; the segmenter's own rep windows are not used (they omit the rest ends).
  * Only the exercises in the bank can be named: squat, pistol squat, pull-up, archer pull-up, muscle-up, push-up, dragon flag, handstand
    push-up. Anything else is forced onto the nearest one; a low confidence is the only sign.
  * The bank is synthetic and has not been validated on real recordings. Thresholds for `confidence` are provisional.
  * Held-out tests on the synthetic bank: ~0.9 when a form variant is unseen, ~0.75 when variant AND camera angle are unseen.
  * Several exercises differ mainly in grip, hand width or what the legs do; those are not separable from four angles.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NP = 64                         # phase samples per rep
ORDER = ("elbow", "shoulder", "hip", "knee")                 # hinge angles
SEG_ORDER = ("trunk", "body", "thigh", "shank", "uparm")      # segment orientations against the vertical
CHANNELS = ORDER + SEG_ORDER
# (distal, proximal) keypoints; -1 = mid-ankles, -2 = mid-shoulders, -3 = mid-hips. The vector points UP the body (distal -> proximal).
SEGMENTS = {"trunk": ((-3, -2), None), "body": ((-1, -2), None),
            "thigh": ((13, 11), (14, 12)), "shank": ((15, 13), (16, 14)), "uparm": ((7, 5), (8, 6))}
JOINTS = {"elbow": ((5, 7, 9), (6, 8, 10)), "shoulder": ((11, 5, 7), (12, 6, 8)),
          "hip": ((5, 11, 13), (6, 12, 14)), "knee": ((11, 13, 15), (12, 14, 16))}
MIN_ROM, SOFT_ROM = 3.0, 15.0   # degrees: below MIN_ROM a joint is "static"; the gate fades in up to SOFT_ROM
SHIFT = 8                       # time-shift tolerance, samples of 64
D_PATTERN, D_CTX = 0.5, 1.5     # distances at which the pattern / context similarity reaches 0
HALVES_9 = {"up": (0, 1, 8), "lo": (2, 3, 6, 7), "body": (4, 5)}   # channel indices per half
HALVES_4 = {"up": (0, 1), "lo": (2, 3)}                            # banks built before the segment channels existed
DISPLAY = {"pullup": "pull-up", "archer_pullup": "archer pull-up", "muscleup": "muscle-up", "pushup": "push-up",
           "handstand_pushup": "handstand push-up", "squat": "squat", "pistol": "pistol squat",
           "dragon_flag": "dragon flag"}
BANK_CANDIDATES = (HERE / "reference_bank.npz", HERE.parent / "4_synthetic" / "bank" / "reference_bank.npz")


# ------------------------------------------------------------------------------------------------ signature
def angle3(P, trip):
    """angle (deg) at trip[1]; P (T,K,2)"""
    a, b, c = trip
    u, v = P[:, a] - P[:, b], P[:, c] - P[:, b]
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def _pt(P, k):
    return {-1: (P[:, 15] + P[:, 16]) / 2, -2: (P[:, 5] + P[:, 6]) / 2, -3: (P[:, 11] + P[:, 12]) / 2}[k] if k < 0 else P[:, k]


def segment_angles(P):
    """P (T,17,2) keypoints, image y pointing DOWN -> {segment: (left_deg, right_deg)}, each (T,).
    Angle of the segment (pointing up the body) against the world's up direction: 0 up, 90 horizontal, 180 down, unsigned.
    Assumes a level camera. trunk and body have no left/right, so both entries are the same array."""
    out = {}
    for name, (l, r) in SEGMENTS.items():
        pair = []
        for ab in ((l,) if r is None else (l, r)):
            d = _pt(P, ab[1]) - _pt(P, ab[0])
            pair.append(np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1])))
        out[name] = (pair[0], pair[-1])
    return out


def signature(ang):
    """ang: (C,L) angles (deg) over one rep in CHANNELS order (C = 9; 4 also works) -> dict of float32 blocks
    shape (C,64) gated min-max curves, raw (C,64) ungated min-max curves, part (C), harm (C,2), lag (C,2), rom_abs (C), level (C).
    The curves are rotated so the dominant channel's top is at phase 0, so it does not matter where the rep was cut."""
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
    raw = (ra - mn) / np.maximum(mx - mn, 1e-6)
    part = rom / max(rom.sum(), 1e-6)
    F = np.fft.rfft(shape - shape.mean(1, keepdims=True), axis=1)
    m1 = np.abs(F[:, 1]) + 1e-6
    harm = np.stack([np.minimum(np.abs(F[:, 2]) / m1, 3), np.minimum(np.abs(F[:, 3]) / m1, 3)], 1) * gate
    rel = np.angle(F[:, 1]) - np.angle(F[dom, 1])
    lag = np.stack([np.cos(rel), np.sin(rel)], 1) * part[:, None]
    return {"shape": shape.astype(np.float32), "raw": raw.astype(np.float32), "part": part.astype(np.float32),
            "harm": harm.astype(np.float32), "lag": lag.astype(np.float32), "rom_abs": (rom / 180).astype(np.float32),
            "level": (r.mean(1) / 180).astype(np.float32)}


def context(K):
    """K: (T,17,2) keypoints, y down (pixels or torso units) -> 7 image-plane values:
    trunk verticality mean and range (+1 shoulders straight above hips, -1 inverted, 0 horizontal), hand height above the
    shoulders mean and range (torso lengths), ankle height above the hips mean,
    left/right arm asymmetry: range difference (0 = both arms move equally, 1 = one arm static) and left-right correlation
    (1 = in step, <= 0 = taking turns or one arm static). The two arms are indistinguishable from the side, so side-on views give
    the neutral values (0, 1)."""
    msh, mhp = (K[:, 5] + K[:, 6]) / 2, (K[:, 11] + K[:, 12]) / 2
    tor = np.linalg.norm(msh - mhp, axis=-1) + 1e-6
    trunk = (mhp[:, 1] - msh[:, 1]) / tor
    hand = (msh[:, 1] - (K[:, 9, 1] + K[:, 10, 1]) / 2) / tor
    ank = (mhp[:, 1] - (K[:, 15, 1] + K[:, 16, 1]) / 2) / tor
    sw = float(np.median(np.linalg.norm(K[:, 5] - K[:, 6], axis=-1)) / np.median(tor))
    rd, cc = 0.0, 1.0
    if sw >= 0.5:
        # elbow angle of each arm. A 2D elbow angle is only meaningful while both arm segments are seen at some length: an arm pointing
        # at the camera (squat, front view) gives a wildly unstable angle, so such arms stay neutral.
        seen = [float(np.median(np.minimum(np.linalg.norm(K[:, s_] - K[:, e_], axis=-1), np.linalg.norm(K[:, e_] - K[:, w_], axis=-1))) / np.median(tor))
                for s_, e_, w_ in ((5, 7, 9), (6, 8, 10))]
        eL, eR = angle3(K, JOINTS["elbow"][0]), angle3(K, JOINTS["elbow"][1])
        pL, pR = float(np.ptp(eL)), float(np.ptp(eR))
        if min(seen) >= 0.3 and max(pL, pR) >= 15:             # both arms seen at length and one of them moves
            rd = abs(pL - pR) / max(pL, pR)
            cc = float(np.corrcoef(eL, eR)[0, 1]) if min(pL, pR) >= 10 and len(eL) > 3 else 0.0
    return np.array([trunk.mean(), np.ptp(trunk), hand.mean(), np.ptp(hand), ank.mean(), rd, cc], np.float32)


# ------------------------------------------------------------------------------------------------ bank
class Bank:
    def __init__(self, raw, ctx, cls, var, az, ctx_mean, ctx_std, path=""):
        self.raw = raw.astype(np.float32)                    # (N,C,64), C = 9 (4 hinges + 5 segments) or 4 (old banks)
        self.halves = HALVES_9 if raw.shape[1] == len(CHANNELS) else HALVES_4
        self.ctx = ((ctx - ctx_mean) / ctx_std).astype(np.float32)
        self.cls, self.var, self.az = cls, var, az
        self.ctx_mean, self.ctx_std, self.path = ctx_mean, ctx_std, str(path)
        self.flat = {h: self.raw[:, list(ix), :].reshape(len(cls), -1) for h, ix in self.halves.items()}
        self.norm = {h: (f ** 2).sum(1) for h, f in self.flat.items()}
        self.classes = sorted(set(cls))

    def __len__(self):
        return len(self.cls)


def load_bank(path=None, exclude=()):
    """Load the reference bank. exclude: iterable of 'exercise' or 'exercise/variant' to leave out (for held-out experiments).
    Returns None (and prints why) when no bank file is found."""
    cands = [Path(path)] if path else list(BANK_CANDIDATES)
    for p in cands:
        if p.is_file():
            d = np.load(p, allow_pickle=False)
            keep = np.ones(len(d["exercise"]), bool)
            for e in exclude:
                ex, _, v = str(e).partition("/")
                keep &= ~((d["exercise"] == ex) & ((d["variant"] == v) if v else True))
            return Bank(d["raw"][keep], d["ctx"][keep], d["exercise"][keep].astype(str), d["variant"][keep].astype(str),
                        d["az_nominal"][keep], d["ctx_mean"], d["ctx_std"], p)
    print("exercise classifier: no reference bank found (looked for " + ", ".join(str(c) for c in cands)
          + "); build it with 4_synthetic/make_bank.py or pass --bank. Skipping the classification.", file=sys.stderr)
    return None


# ------------------------------------------------------------------------------------------------ similarity
def _half_sim(q, bank_flat, bank_n):
    """q (J,64) normalised curves of one half; bank_flat (N,J*64). Time-shift tolerant similarity to every bank rep."""
    J = q.shape[0]
    Q = np.stack([np.roll(q, s, axis=1).reshape(-1) for s in range(-SHIFT, SHIFT + 1)]).astype(np.float32)
    best = (Q @ bank_flat.T).max(0)
    d2 = np.maximum((q ** 2).sum() + bank_n - 2 * best, 0)
    return np.clip(1 - np.sqrt(d2 / (J * NP)) / D_PATTERN, 0, 1)


def score_rep(sig_raw, ctx, bank):
    """-> (N,) score of one query rep against every bank rep"""
    pat = np.max([_half_sim(sig_raw[list(ix)], bank.flat[h], bank.norm[h]) for h, ix in bank.halves.items()], axis=0)
    c = (ctx[:bank.ctx.shape[1]] - bank.ctx_mean) / bank.ctx_std        # an older bank has fewer context values
    sc = np.clip(1 - np.sqrt(((bank.ctx - c) ** 2).mean(1)) / D_CTX, 0, 1)
    return 0.5 * pat + 0.5 * sc


def vote(score, bank, k=5):
    idx = np.argpartition(-score, k - 1)[:k]
    idx = idx[np.argsort(-score[idx])]
    cls_votes, var_votes = {}, {}
    for r, i in enumerate(idx):
        w = float(score[i]) + 1e-3 * (k - r)
        cls_votes[bank.cls[i]] = cls_votes.get(bank.cls[i], 0.0) + w
        key = (bank.cls[i], bank.var[i])
        var_votes[key] = var_votes.get(key, 0.0) + w
    return cls_votes, var_votes, float(score[idx[0]])


# ------------------------------------------------------------------------------------------------ one rep, one set
def rep_features(Pf, sc, i0, i1):
    """9 angle curves (4 hinges + 5 segment orientations) and the context for frames [i0, i1) of the torso-normalised keypoints
    Pf (T,17,2). Side-on views use the limb with the better keypoint confidence (a hidden limb is a guess), others the left/right mean."""
    seg = Pf[i0:i1]
    sh = float(np.median(np.linalg.norm(seg[:, 5] - seg[:, 6], axis=-1)))
    tor = float(np.median(np.linalg.norm((seg[:, 5] + seg[:, 6]) / 2 - (seg[:, 11] + seg[:, 12]) / 2, axis=-1))) + 1e-9
    ratio = sh / tor
    side = "both"
    A = {j: (angle3(seg, JOINTS[j][0]), angle3(seg, JOINTS[j][1])) for j in ORDER}
    A.update(segment_angles(seg))
    if ratio < 0.5 and sc is not None:
        cl = float(np.nanmean(sc[i0:i1][:, [5, 7, 9, 11, 13, 15]])); cr = float(np.nanmean(sc[i0:i1][:, [6, 8, 10, 12, 14, 16]]))
        side = "left" if cl >= cr else "right"
        ang = np.stack([A[j][0 if side == "left" else 1] for j in CHANNELS])
    else:
        ang = np.stack([(A[j][0] + A[j][1]) / 2 for j in CHANNELS])
    return ang, context(seg), ratio, side


def arm_counts(res, s, min_prom=30.0):
    """Single-arm pulls of a set, for exercises where the two arms work in turn (archer pull-up): count the elbow dips of each arm
    on its own. The segmenter's rep count is one per left+right cycle, so n cycles = about 2n single-arm pulls when alternating.
    -> dict(left, right, single_arm_pulls, alternating) or None when the set has too few reps to tell."""
    from scipy.signal import find_peaks
    reps, fps, Pf = s["reps"], res["fps"], res["Pf"]
    if len(reps) < 2:
        return None
    T = float(np.median(np.diff([r["peak_s"] for r in reps])))
    i0 = max(0, int(round((reps[0]["peak_s"] - T) * fps)))             # the first arm of the first cycle comes before the first peak
    i1 = min(len(Pf), int(round((reps[-1]["peak_s"] + 0.25 * T) * fps)) + 1)
    out, times = {}, {}
    for side, trip in (("left", JOINTS["elbow"][0]), ("right", JOINTS["elbow"][1])):
        a = angle3(Pf[i0:i1], trip)
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
        pk, _ = find_peaks(-a, prominence=min_prom, distance=max(1, int(0.5 * T * fps)))
        out[side], times[side] = len(pk), (pk + i0) / fps
    lt, rt = times["left"], times["right"]
    alt = bool(len(lt) >= 2 and len(rt) >= 2 and abs(len(lt) - len(rt)) <= 1
               and np.median([np.min(np.abs(lt - r)) for r in rt]) > 0.2 * T)        # the arms peak at different moments
    return dict(left=out["left"], right=out["right"], single_arm_pulls=out["left"] + out["right"], alternating=alt)


def classify_set(res, s, bank, k=5, sc=None, min_frames=6):
    """-> dict describing the exercise of set `s` (an entry of res['sets']). Never raises on odd input; says why it cannot decide."""
    fps, Pf = res["fps"], res["Pf"]
    sc = sc if sc is not None else res.get("sc")
    n_cls, n_var, tops, labels, ratios, sides, used = {}, {}, [], [], [], [], 0
    # A rep from the segmenter spans only the active part (its rest ends are cut off), but the bank holds FULL cycles, so
    # compare peak-to-peak cycles instead: one cycle = rest, peak, rest, a complete period of the movement.
    pk = [r["peak_s"] for r in s["reps"]]
    spans = list(zip(pk[:-1], pk[1:]))
    med = float(np.median([b - a for a, b in spans])) if spans else 0.0
    for a_s, b_s in spans:
        if b_s - a_s > 2.5 * med:                   # a long pause between two reps is not one cycle of the movement
            continue
        i0, i1 = max(0, int(round(a_s * fps))), min(len(Pf), int(round(b_s * fps)))
        if i1 - i0 < min_frames:
            continue
        ang, ctx, ratio, side = rep_features(Pf, sc, i0, i1)
        if not np.isfinite(ang).all():
            continue
        sig = signature(ang)
        cv, vv, top = vote(score_rep(sig["raw"], ctx, bank), bank, k)
        for c, w in cv.items():
            n_cls[c] = n_cls.get(c, 0.0) + w
        for key, w in vv.items():
            n_var[key] = n_var.get(key, 0.0) + w
        tops.append(top); labels.append(max(cv, key=cv.get)); ratios.append(ratio); sides.append(side); used += 1
    if used < 2:
        return dict(exercise=None, note=f"only {used} rep(s) long enough to classify")
    tot = sum(n_cls.values())
    ranked = sorted(n_cls.items(), key=lambda kv: -kv[1])
    best, second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, 0.0))
    share, sim = best[1] / tot, float(np.mean(tops))
    variants = sorted(((v, w) for (c, v), w in n_var.items() if c == best[0]), key=lambda kv: -kv[1])
    ratio = float(np.median(ratios))
    conf = "high" if share >= 0.7 and sim >= 0.65 else ("medium" if share >= 0.5 and sim >= 0.5 else "low")
    note = []
    if sim < 0.5:
        note.append("the set matches no template well (mean best score %.2f): it may be an exercise that is not in the bank" % sim)
    if share < 0.5:
        note.append("the reps disagree: %s" % ", ".join(f"{DISPLAY.get(c, c)} {w / tot:.0%}" for c, w in ranked[:3]))
    return dict(exercise=best[0], name=DISPLAY.get(best[0], best[0]), confidence=conf, vote_share=round(share, 2),
                mean_match_score=round(sim, 2), closest_variant=variants[0][0] if variants else None,
                runner_up=dict(exercise=second[0], vote_share=round(second[1] / tot, 2)) if second[0] else None,
                rep_labels=[DISPLAY.get(l, l) for l in labels], reps_used=used,
                view=dict(shoulder_to_torso=round(ratio, 2), type="frontal/rear" if ratio > 0.65 else ("oblique" if ratio >= 0.4 else "side-on"),
                          side_used=max(set(sides), key=sides.count)),
                bank=dict(reps=len(bank), classes=len(bank.classes)),
                note="; ".join(note) if note else "provisional: the bank is synthetic and not validated on real recordings")
