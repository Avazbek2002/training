#!/usr/bin/env python3
"""
session_segmenter.py - exercise-agnostic set detection and rep analytics for repetitive exercises.

It never asks "is this a pull-up?". It asks four generic questions of a pose stream (COCO-17 keypoints):
  1. Is someone there?                                  (presence)
  2. Is the body doing a periodic, in-place movement?   (PCA main motion axis + autocorrelation)
  3. Is it loaded?  hands fixed while the body moves, OR feet off the ground   (rejects walking, arm swings)
     ... or, unloaded but with the LEGS moving periodically in place and a cleaner rhythm (squats, lunges)
  4. Debounce with hysteresis (enter strict, leave lenient, bridge pauses) -> set start / end.
Then inside each set: count reps, and report ROM, tempo and fatigue without any exercise rules.
Finally each set is named (exercise_classifier.py: kNN on the 4-angle rep patterns + posture context against a synthetic reference
bank; --no-classify to skip, --bank to point at another bank). The segmentation itself never uses the exercise name.

Usage
  python session_segmenter.py session.mov --out sess_out              # runs pose at 10 fps, then segments
  python session_segmenter.py --keypoints sess_out/keypoints.npz --out sess_out2   # reuse a pose run
  python session_segmenter.py session.mov --out o --no-support-gate    # count ANY periodic in-place motion, arm swings too
  python session_segmenter.py --keypoints o/keypoints.npz --athlete 2 --out o2   # several people in frame: pick person 2 of the printed table
                                                                      (--athlete-at x,y,t points at the athlete; --reid-weights adds an OSNet ReID model)
  (squats and lunges are counted by default; --no-free-legs switches that off)

Outputs (in --out): sets.json, timeline.png (detection diagnostics), angles_timeline.png + angles_set<N>.png (4 hinge angles and
5 segment orientations vs the vertical)
(joint-angle line charts: left/right/mean, sets shaded, reps marked), angles.csv, overlay.mp4 (skeleton + set/rep
counter + live angles; --overlay sets|all|none), keypoints.npz (cache).

Assumptions: one fixed camera, one athlete (the pipeline's person tracker picks one), rep period 0.8-3 s
with the default 6 s window (use --window 8 --max-period 4 for slow tempo). Streaming-friendly: every
decision uses a causal-looking sliding window, so the same logic can later run on a phone.
"""
import argparse
import json
import sys
import warnings
from dataclasses import replace, dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.stats import skew

BODY = list(range(5, 17))      # shoulders..ankles (COCO-17); the face carries no motion information here
GROUPS_SPLIT = {"upper": list(range(5, 11)),     # shoulders, elbows, wrists
                "lower": list(range(11, 17))}    # hips, knees, ankles
GROUPS_ALL = {"body": BODY}                      # legacy: one PCA over everything (split_groups=False)


@dataclass
class Cfg:
    analysis_fps: float = 10.0
    conf: float = 0.3
    min_joints: int = 8            # body joints needed for a frame to count as "athlete present"
    max_gap_s: float = 0.5         # interpolate keypoint dropouts up to this long
    window_s: float = 6.0
    stride_s: float = 0.5
    min_period_s: float = 0.8
    max_period_s: float = 3.0
    ac_hi: float = 0.55            # autocorrelation peak to ENTER a set
    ac_lo: float = 0.40            # ...and to STAY in one (hysteresis)
    var_hi: float = 0.50           # share of motion explained by one axis
    var_lo: float = 0.40
    amp_hi: float = 0.06           # RMS displacement PER JOINT along that axis, torso units
    amp_lo: float = 0.045
    split_groups: bool = True      # analyse upper and lower body separately (False = one PCA over all joints)
    per_arm: bool = True           # when the two arms pooled are not periodic, try each arm alone (asymmetric moves: archer pull-ups)
    max_drift: float = 1.0         # horizontal travel inside a window, torso units (walking is ~4)
    max_drift_fixed: float = 2.5   # ... but with the hands fixed on a bar the body may swing sideways further (archer pull-ups travel ~1)
    hand_fixed: float = 0.20       # a wrist wanders < this (torso units) => "hands fixed"
    feet_off: float = 0.50         # lowest foot this far above the ground estimate => "feet off the ground"
    require_support: bool = True
    free_lower: bool = True        # unloaded (hands free, feet down) LOWER-body periodic motion counts as a set (squats, lunges, ...) ...
    free_ac_hi: float = 0.65       # ... but needs cleaner periodicity than loaded movement, to enter
    free_ac_lo: float = 0.50       # ... and to stay
    ground_window_s: float = 300.0
    enter_s: float = 1.5           # strict evidence needed to open a set
    exit_s: float = 3.5            # a gap shorter than this does not end a set (hang-over)
    min_reps: int = 3
    extend_s: float = 30.0         # a set may grow this far past its periodic core while the athlete stays loaded
    gap_factor: float = 2.5        # reps further apart than this x the typical rep interval start a new set
    min_gap_s: float = 6.0         # ...but never closer than this (so a short pause never splits a set)
    schmitt: float = 0.20          # rep flip band, as a fraction of the set's range of motion
    short_rep: float = 0.60        # a rep with < 60% of the median range of motion is flagged short
    slow_scale: bool = True        # second pass for slow tempos (3-9 s per rep, 18 s window)
    slow_window_s: float = 18.0
    slow_stride_s: float = 1.0
    slow_min_period_s: float = 3.0
    slow_max_period_s: float = 9.0
    slow_exit_s: float = 8.0
    slow_min_gap_s: float = 15.0
    slow_rep_factor: float = 2.5   # a rep whose ACTIVE time (holds removed) exceeds this x the median is flagged `slow`


# ----------------------------------------------------------------------------- preprocessing
def _fill_short(P, maxgap):
    out = P.copy()
    flat = out.reshape(len(P), -1)
    for c in range(flat.shape[1]):
        y = flat[:, c]
        idx = np.flatnonzero(np.isfinite(y))
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= maxgap + 1:
                y[a + 1:b] = np.interp(np.arange(a + 1, b), [a, b], [y[a], y[b]])
    return out


def _fill_all(P):
    out = P.copy()
    flat = out.reshape(len(P), -1)
    for c in range(flat.shape[1]):
        y = flat[:, c]
        ok = np.isfinite(y)
        y[:] = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok]) if ok.any() else 0.0
    return out


def prepare(kp, sc, fps, cfg):
    """-> Pf (T,17,2) torso-normalised, smoothed, gap-free; valid (T,) athlete-present mask; fps_a; torso px."""
    step = max(1, int(round(fps / cfg.analysis_fps)))
    kp, sc, fps = kp[::step].astype(float), sc[::step], fps / step
    P = kp.copy()
    P[sc < cfg.conf] = np.nan
    P = _fill_short(P, int(round(cfg.max_gap_s * fps)))
    valid = np.isfinite(P[:, BODY, 0]).sum(1) >= cfg.min_joints
    t = np.linalg.norm(P[:, 5:7].mean(1) - P[:, 11:13].mean(1), axis=1)
    t = t[valid & np.isfinite(t)]
    torso = float(np.median(t)) if len(t) else 1.0
    Pf = _fill_all(P) / torso
    size = max(1, int(round(0.3 * fps)) | 1)
    Pf = uniform_filter1d(Pf, size=size, axis=0, mode="nearest")
    return Pf, valid, fps, torso


# ----------------------------------------------------------------------------- window features
def _autocorr_peak(x, kmin, kmax):
    n = len(x)
    var = float(np.dot(x, x)) / n
    if var < 1e-12:
        return 0.0, 0
    r = np.array([np.dot(x[:n - k], x[k:]) / (n - k) for k in range(kmax + 2)]) / var
    best, lag = 0.0, 0
    for k in range(max(kmin, 1), min(kmax, len(r) - 2) + 1):
        if r[k] >= r[k - 1] and r[k] >= r[k + 1] and r[k] > best:
            best, lag = float(r[k]), k
    return best, lag


def window_features(Pf, valid, fps, cfg):
    groups = GROUPS_SPLIT if cfg.split_groups else GROUPS_ALL
    T, W, S = len(Pf), int(round(cfg.window_s * fps)), max(1, int(round(cfg.stride_s * fps)))
    kmin, kmax = int(round(cfg.min_period_s * fps)), min(int(round(cfg.max_period_s * fps)), W // 2)
    foot = np.where(valid, np.maximum(Pf[:, 15, 1], Pf[:, 16, 1]), np.nan)      # y grows downward: larger = lower
    hip_x = Pf[:, 11:13, 0].mean(1)
    G = int(round(cfg.ground_window_s * fps / 2))
    tt = np.linspace(-1, 1, W)[:, None]
    rows = []
    for s0 in range(0, T - W + 1, S):
        seg = slice(s0, s0 + W)
        r = dict(i=s0, t=(s0 + W / 2) / fps, vfrac=float(valid[seg].mean()), ac=0.0, period=0.0, var=0.0, amp=0.0,
                 drift=0.0, hand=9.0, feet=-9.0, v=None, group=next(iter(groups)), g={})
        if r["vfrac"] >= 0.8:
            def stats(idx):                                                         # periodicity of the motion of these keypoints
                X = Pf[seg][:, idx, :].reshape(W, -1)
                X = X - X.mean(0)
                X = X - tt * (X * tt).sum(0) / (tt ** 2).sum()                    # remove linear trend
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                x = U[:, 0] * sv[0]
                ac, lag = _autocorr_peak(x, kmin, kmax)
                return dict(ac=ac, period=lag / fps, var=float(sv[0] ** 2 / max((sv ** 2).sum(), 1e-12)),
                            amp=float(x.std() / np.sqrt(len(idx))), v=Vt[0])
            for name, idx in groups.items():                                      # one analysis per body group
                r["g"][name] = stats(idx)
            if cfg.per_arm and "upper" in groups:
                gu, up = r["g"]["upper"], groups["upper"]
                if not (gu["ac"] >= cfg.ac_lo and gu["var"] >= cfg.var_lo and gu["amp"] >= cfg.amp_lo):
                    # the two arms pooled are not periodic: an asymmetric movement (archer pull-up) can still be periodic ONE arm at a time
                    for arm in ((5, 7, 9), (6, 8, 10)):
                        st = stats(list(arm))
                        if st["ac"] >= cfg.ac_hi and st["var"] >= cfg.var_hi and st["amp"] >= cfg.amp_hi and st["ac"] > gu["ac"]:
                            v = np.zeros(2 * len(up))                               # embed the arm's axis in the full upper-body vector
                            for k, kp in enumerate(arm):
                                v[2 * up.index(kp):2 * up.index(kp) + 2] = st["v"][2 * k:2 * k + 2]
                            st["v"], gu = v, st
                    r["g"]["upper"] = gu
            # the group with the cleanest periodicity represents the window (amplitude must be real, not noise)
            best = max(r["g"], key=lambda n: r["g"][n]["ac"] * r["g"][n]["var"] * (r["g"][n]["amp"] >= cfg.amp_lo))
            r.update(group=best, **{k: r["g"][best][k] for k in ("ac", "period", "var", "amp", "v")})
            hx = hip_x[seg]
            r["drift"] = float(np.percentile(hx, 95) - np.percentile(hx, 5))
            sp = []
            for j in (9, 10):
                w = Pf[seg][:, j, :]
                sp.append(float(np.percentile(np.linalg.norm(w - np.median(w, 0), axis=1), 90)))
            r["hand"] = min(sp)
            c = s0 + W // 2
            g = foot[max(0, c - G):c + G]
            g = g[np.isfinite(g)]
            if len(g) > 10:
                r["feet"] = float(np.nanmedian(np.percentile(g, 90) - foot[seg]))
            r["free"] = False
            if cfg.free_lower and "lower" in r["g"] and r["feet"] <= cfg.feet_off:
                gl = r["g"]["lower"]                  # feet on the floor and the LEGS moving periodically: squat / lunge-like.
                if gl["ac"] >= cfg.free_ac_lo and gl["var"] >= cfg.var_lo and gl["amp"] >= cfg.amp_lo and gl["amp"] >= 0.5 * r["amp"]:
                    # judge the legs: arms held in front swing along with the body and would blur the rep signal
                    unloaded = not (r["hand"] < cfg.hand_fixed)
                    r.update(group="lower", free=bool(unloaded and cfg.require_support), **{k: gl[k] for k in ("ac", "period", "var", "amp", "v")})
        r["support"] = bool(r["vfrac"] >= 0.8 and r["drift"] <= _drift_limit(r, cfg)
                            and (not cfg.require_support or r["hand"] < cfg.hand_fixed or r["feet"] > cfg.feet_off or r.get("free", False)))
        # a free (squat-like) set may grow while the legs still move a little: the last rep is only half inside the last periodic window
        r["support_free"] = bool(cfg.free_lower and r["vfrac"] >= 0.8 and r["drift"] <= cfg.max_drift and "lower" in r["g"]
                                 and r["g"]["lower"]["amp"] >= 0.5 * cfg.amp_lo)
        rows.append(r)
    return rows


def _drift_limit(r, cfg):
    """sideways travel allowed in a window: more when the hands stay fixed on a bar (an archer pull-up shifts the body ~1 torso length)"""
    return cfg.max_drift_fixed if r["hand"] < cfg.hand_fixed else cfg.max_drift


def _flags(rows, cfg, hi):
    ac, va, am = (cfg.ac_hi, cfg.var_hi, cfg.amp_hi) if hi else (cfg.ac_lo, cfg.var_lo, cfg.amp_lo)
    out = []
    for r in rows:
        ok = r["vfrac"] >= 0.8 and r["ac"] >= ac and r["var"] >= va and r["amp"] >= am and r["drift"] <= _drift_limit(r, cfg)
        if ok and cfg.require_support:
            if r["hand"] < cfg.hand_fixed or r["feet"] > cfg.feet_off:
                pass                                                   # loaded: the normal thresholds
            else:
                ok = bool(r.get("free")) and r["ac"] >= (cfg.free_ac_hi if hi else cfg.free_ac_lo)
        out.append(bool(ok))
    return np.array(out, bool)


def hysteresis_segments(rows, cfg):
    """Strict thresholds open a set, lenient ones keep it open, short gaps are bridged."""
    if not rows:
        return []
    hi, lo = _flags(rows, cfg, True), _flags(rows, cfg, False)
    lo = lo | hi
    stride = rows[1]["t"] - rows[0]["t"] if len(rows) > 1 else cfg.stride_s
    # a window is 'periodic' when most of ITS span is, so centres are ~window/2 further apart than the evidence is
    gap = int(round((cfg.exit_s + cfg.window_s / 2) / stride))
    idx = np.flatnonzero(lo)
    runs, start = [], None
    for a, b in zip(np.r_[-10 ** 9, idx], np.r_[idx, 10 ** 9]):
        if b - a > gap + 1:
            if start is not None and a >= 0:
                runs.append((start, a))
            start = b if b < 10 ** 9 else None
    segs = []
    for a, b in runs:
        if hi[a:b + 1].sum() * stride >= cfg.enter_s:
            segs.append((a, b))
    out = []
    for a, b in segs:
        ks = [k for k in range(a, b + 1) if hi[k] and rows[k]["v"] is not None]
        grp = max({rows[k]["group"] for k in ks}, key=lambda n: sum(rows[k]["group"] == n for k in ks))
        e0, e1, n_ext = a, b, int(round(cfg.extend_s / stride))
        on_floor = float(np.median([rows[k]["feet"] for k in ks])) <= cfg.feet_off
        legs = cfg.free_lower and (grp == "lower" or on_floor)   # feet down (squat, lunge) or leg-driven: the set may grow while the legs still move
        sup = (lambda i: rows[i]["support"] or rows[i].get("support_free", False)) if legs else (lambda i: rows[i]["support"])
        while a - e0 < n_ext and e0 > 0 and sup(e0 - 1):
            e0 -= 1
        while e1 - b < n_ext and e1 < len(rows) - 1 and sup(e1 + 1):
            e1 += 1
        out.append(dict(w0=a, w1=b, e0=e0, e1=e1, group=grp,
                        v=_main_axis([rows[k]["v"] for k in ks if rows[k]["group"] == grp])))
    return out


def _main_axis(vs):
    M = np.zeros((len(vs[0]), len(vs[0])))
    for v in vs:
        M += np.outer(v, v)
    return np.linalg.eigh(M)[1][:, -1]


# ----------------------------------------------------------------------------- reps inside a set
def angle3(a, b, c):
    u, v = a - b, c - b
    cosv = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))


JOINTS = {"elbow": ((5, 7, 9), (6, 8, 10)), "shoulder": ((11, 5, 7), (12, 6, 8)),
          "hip": ((5, 11, 13), (6, 12, 14)), "knee": ((11, 13, 15), (12, 14, 16))}


def _rest_is_high(x, c, ref, rom_ref, fps):
    """Which side of the signal is the rest pose? 1) a range end that is STATIONARY (the athlete holding still before the
    first / after the last rep) votes for its side; 2) else the side the signal dwells on at its extremes; 3) else skewness.
    A range end in the middle of movement (e.g. inside a neighbouring set) is never trusted."""
    k_b = max(2, int(round(0.5 * fps)))
    cands = [float(seg.mean()) - c for seg in (x[:k_b], x[-k_b:]) if seg.std() < 0.08 * rom_ref]
    if cands:
        lead = cands[int(np.argmax(np.abs(cands)))]
        if abs(lead) > 0.15 * rom_ref:
            return lead > 0
    band = 0.15 * rom_ref
    d_hi = float(np.mean(x > np.percentile(ref, 95) - band))
    d_lo = float(np.mean(x < np.percentile(ref, 5) + band))
    if abs(d_hi - d_lo) > 0.10:
        return d_hi > d_lo
    return float(skew(x)) < 0


def coupling(Pf, a, cov, x, group, groups, fps):
    """How does the OTHER body half move relative to the one that defines the reps?
    amp_ratio: its motion size relative to the dominant group (per joint); corr: how well it follows the same cycle;
    lag_s: >0 = it moves later than the dominant group, <0 = it leads. analyse_set re-expresses this as
    'lower body relative to upper body' (lag_s < 0 = legs lead the arms: the kip / leg-drive signature)."""
    other = [n for n in groups if n != group]
    if not other or cov.sum() < 10:
        return None
    n1, n2 = len(groups[group]), len(groups[other[0]])
    X2 = Pf[a:a + len(x)][:, groups[other[0]], :].reshape(len(x), -1)
    Xc = X2[cov] - X2[cov].mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    x2 = uniform_filter1d((X2 - np.median(X2[cov], 0)) @ Vt[0], max(1, int(round(0.3 * fps)) | 1), mode="nearest")
    if np.corrcoef(x[cov], x2[cov])[0, 1] < 0:
        x2 = -x2
    L = int(round(0.8 * fps))
    best = (-2.0, 0)
    idx = np.flatnonzero(cov)
    for lag in range(-L, L + 1):
        j = idx + lag
        ok = (j >= 0) & (j < len(x))
        if ok.sum() < 10:
            continue
        cc = float(np.corrcoef(x[idx[ok]], x2[j[ok]])[0, 1])
        if cc > best[0]:
            best = (cc, lag)
    return dict(group=other[0], amp_ratio=round(float((x2[cov].std() / np.sqrt(n2)) / max(x[cov].std() / np.sqrt(n1), 1e-9)), 2),
                corr=round(best[0], 2), lag_s=round(best[1] / fps, 2))


def analyse_set(Pf, seg, rows, fps, cfg, log=None):
    """seg: dict(w0, w1, v, group). Returns a set dict or None if it is not a proper set.
    `log` (list) collects WHY candidate sets / peaks were rejected: dict(t_s, what, why)."""
    t_seg = rows[seg.get("e0", seg["w0"])]["i"] / fps

    def rej(t, what, why):
        if log is not None:
            log.append(dict(t_s=round(float(t), 1), what=what, why=why))
    groups = GROUPS_SPLIT if cfg.split_groups else GROUPS_ALL
    gname = seg.get("group", next(iter(groups)))
    W = int(round(cfg.window_s * fps))
    a = max(0, rows[seg.get("e0", seg["w0"])]["i"] - int(1.0 * fps))
    b = min(len(Pf), rows[seg.get("e1", seg["w1"])]["i"] + W + int(1.0 * fps))
    X = Pf[a:b][:, groups[gname], :].reshape(b - a, -1)
    hi_idx = np.array([k for k in range(seg["w0"], seg["w1"] + 1)
                       if rows[k]["v"] is not None and rows[k]["group"] == gname and rows[k]["ac"] >= cfg.ac_hi])
    cov = np.zeros(len(Pf), bool)
    for k in hi_idx:
        cov[rows[k]["i"]:rows[k]["i"] + W] = True
    cov = cov[a:b]
    mu = np.median(X[cov], 0) if cov.any() else np.median(X, 0)
    v = seg["v"]
    x = uniform_filter1d((X - mu) @ v, max(1, int(round(0.3 * fps)) | 1), mode="nearest")
    ref = x[cov] if cov.any() else x
    rom_ref = float(np.percentile(ref, 95) - np.percentile(ref, 5))
    if rom_ref <= 1e-6:
        rej(t_seg, "set", "no range of motion")
        return None
    c = float(np.median(ref))
    # trim mounting / dismounting: frames far outside the set's own range of motion are not part of the set
    lo_env, hi_env = np.percentile(ref, 5) - 0.35 * rom_ref, np.percentile(ref, 95) + 0.35 * rom_ref
    inside = (x >= lo_env) & (x <= hi_env)
    gap = max(1, int(round(0.4 * fps)))
    out_idx = np.flatnonzero(~inside)
    edges = np.r_[-1, out_idx, len(x)]
    spans = [(u + 1, v - 1) for u, v in zip(edges[:-1], edges[1:]) if v - u > 1]
    merged_sp = []
    for sp in spans:
        if merged_sp and sp[0] - merged_sp[-1][1] <= gap + 1:
            merged_sp[-1] = (merged_sp[-1][0], sp[1])
        else:
            merged_sp.append(sp)
    if not merged_sp:
        rej(t_seg, "set", "everything outside the set's own range (mount / dismount only)")
        return None
    s0, s1 = max(merged_sp, key=lambda sp: cov[sp[0]:sp[1] + 1].sum())
    k_sm = max(1, int(round(0.3 * fps)) | 1)                    # drop the smoothing ramp next to a mount / dismount
    s0 = s0 + k_sm if s0 > 0 else s0
    s1 = s1 - k_sm if s1 < len(x) - 1 else s1
    if s1 - s0 < 3 * k_sm:
        rej(t_seg, "set", "too short after trimming mount/dismount")
        return None
    a, x, cov = a + s0, x[s0:s1 + 1], cov[s0:s1 + 1]
    b = a + len(x)
    # which side of the signal is the REST pose? the athlete starts and ends the set there (after trimming)
    rest_high = _rest_is_high(x, c, ref, rom_ref, fps)
    sig = -x if rest_high else x                        # reps = peaks of sig: excursions AWAY from the rest pose
    per = float(np.median([rows[k]["period"] for k in hi_idx if rows[k]["period"] > 0])) if len(hi_idx) else 2.0
    pk, props = find_peaks(sig, prominence=0.2 * rom_ref, distance=max(1, int(0.5 * per * fps)))
    if len(pk) < cfg.min_reps:
        rej(t_seg, "set", f"only {len(pk)} peak(s) of >= 0.2 x ROM (need {cfg.min_reps})")
        return None
    tol = 0.12 * rom_ref

    def depart(i, ref_val):                             # walk back from the peak to where it left the rest plateau
        while i > 0 and abs(sig[i] - ref_val) > tol:
            i -= 1
        return i

    def arrive(i, ref_val):
        while i < len(sig) - 1 and abs(sig[i] - ref_val) > tol:
            i += 1
        return i

    rest_level = float(np.median(np.r_[sig[props["left_bases"]], sig[props["right_bases"]]]))   # robust to ramps
    # peaks inside the periodic core define this athlete's reps; outside it (growing the set while they tire) a peak
    # must still look like one of them: at least 30% of the core's median range of motion
    is_core = np.array([bool(cov[p]) for p in pk])
    if is_core.sum() >= 2:
        core_rom = float(np.median(sig[pk[is_core]] - rest_level))
        first_c, last_c = pk[is_core][0], pk[is_core][-1]
        inside = (pk >= first_c) & (pk <= last_c)           # between core reps: keep, shallow ones get flagged `short`
        keep = is_core | inside | ((sig[pk] - rest_level) >= 0.3 * core_rom)
        for p_i in pk[~keep]:
            rej((a + p_i) / fps, "peak", f"outside the periodic core and only {(sig[p_i] - rest_level) / core_rom:.2f} x core ROM (< 0.3)")
        pk = pk[keep]
        is_core = is_core[keep]
        iv = float(np.median(np.diff(pk[is_core])))
        gap_lim = max(cfg.gap_factor * iv, cfg.min_gap_s * fps)
        clusters = [[0]]
        for n in range(1, len(pk)):                      # a long silence between peaks starts a different set
            if pk[n] - pk[clusters[-1][-1]] <= gap_lim:
                clusters[-1].append(n)
            else:
                clusters.append([n])
        best_c = max(clusters, key=lambda cl: int(is_core[cl].sum()))
        for cl in clusters:
            if cl is not best_c:
                for n in cl:
                    rej((a + pk[n]) / fps, "peak", f"separated from the set by a gap > {gap_lim / fps:.1f} s (another set)")
        pk = pk[best_c]
    reps = []
    for p_i in pk:
        s_i, e_i = depart(int(p_i), rest_level), arrive(int(p_i), rest_level)
        reps.append(dict(s=s_i, p=int(p_i), e=e_i, rom=float(sig[p_i] - rest_level)))
    ends_open = bool(sig[-1] > rest_level + 0.5 * rom_ref)
    for r in reps:                                      # hold = time spent within 10% ROM of this rep's own peak
        seg_ = sig[r["s"]:r["e"] + 1]
        r["hold"] = int(np.sum(seg_ >= sig[r["p"]] - 0.1 * rom_ref))
        r["active"] = max((r["e"] - r["s"]) - r["hold"], 1)
    # mounting / dismounting shows up as an OVERSIZED first or last "rep", or one that does not form a closed loop
    # (rest -> peak -> the same rest level). A rep that is merely SLOW but closed is a real rep: it is kept and flagged.
    def closed(r):
        return r["s"] > 0 and r["e"] < len(sig) - 1
    while len(reps) > 3:
        mid = reps[1:-1] if len(reps) >= 5 else reps
        mr, md = np.median([r["rom"] for r in mid]), np.median([r["active"] for r in mid])
        slow_ = lambda r: r["active"] > cfg.slow_rep_factor * md
        bad = lambda r: r["rom"] > 1.4 * mr or (slow_(r) and not closed(r))
        if bad(reps[0]):
            rej((a + reps[0]["p"]) / fps, "rep", "oversized ROM" if reps[0]["rom"] > 1.4 * mr else "slow and not a closed rest-peak-rest loop (mount/dismount)")
            reps = reps[1:]
        elif bad(reps[-1]):
            rej((a + reps[-1]["p"]) / fps, "rep", "oversized ROM" if reps[-1]["rom"] > 1.4 * mr else "slow and not a closed rest-peak-rest loop (mount/dismount)")
            reps = reps[:-1]
        else:
            break
    if len(reps) < cfg.min_reps:
        rej(t_seg, "set", f"only {len(reps)} rep(s) left after pruning mount/dismount")
        return None
    rom = np.array([r["rom"] for r in reps])
    medrom = float(np.median(rom))

    # primary joint: the angle that follows the main motion axis best
    best, series = None, None
    for name, (L, R) in JOINTS.items():
        sa = []
        for tri in (L, R):
            sa.append(angle3(Pf[a:b, tri[0]], Pf[a:b, tri[1]], Pf[a:b, tri[2]]))
        ang = np.nanmean(sa, 0)
        if cov.sum() > 5:                                   # one arm / leg doing the work (one-sided archer pull-up): follow the moving side
            pr = [float(np.nanpercentile(q[cov], 95) - np.nanpercentile(q[cov], 5)) for q in sa]
            if min(pr) < 0.6 * max(pr):
                ang = sa[int(np.argmax(pr))]
        corr = abs(np.corrcoef(ang[cov], x[cov])[0, 1]) if cov.sum() > 5 and np.std(ang[cov]) > 1e-6 else 0
        score = corr * float(np.ptp(ang[cov])) if cov.any() else 0
        if corr >= 0.5 and (best is None or score > best[0]):
            best, series = (score, name), ang

    med_act = float(np.median([r["active"] for r in reps]))
    out_reps = []
    for n, r in enumerate(reps, 1):
        d = dict(rep=n, start_s=(a + r["s"]) / fps, peak_s=(a + r["p"]) / fps, end_s=(a + r["e"]) / fps,
                 duration_s=(r["e"] - r["s"]) / fps, out_s=(r["p"] - r["s"]) / fps, back_s=(r["e"] - r["p"]) / fps,
                 hold_s=round(r["hold"] / fps, 2), active_s=round(r["active"] / fps, 2),
                 slow=bool(r["active"] > cfg.slow_rep_factor * med_act),
                 rom=round(r["rom"], 3), short=bool(r["rom"] < cfg.short_rep * medrom))
        if series is not None:
            sl = series[r["s"]:r["e"] + 1]
            d.update(joint_min_deg=round(float(sl.min()), 1), joint_max_deg=round(float(sl.max()), 1))
        d["out_speed"] = round(r["rom"] / max(d["out_s"], 1e-3), 3)
        m_ = int(round(2.0 * fps))
        lo_, hi_ = max(0, r["s"] - m_), min(len(sig), r["e"] + m_ + 1)
        d["_u"] = (sig[lo_:hi_] - rest_level) / max(r["rom"], 1e-9)        # 0 = rest pose, 1 = this rep's peak (kept out of the JSON)
        d["_i0"] = int(a + lo_)
        if series is not None:                          # same curve from the primary joint's angle (0 = rest, 1 = peak): better phase timing
            fa = np.asarray(series, float)
            if np.isnan(fa).any():
                ok_ = np.isfinite(fa)
                fa = np.interp(np.arange(len(fa)), np.flatnonzero(ok_), fa[ok_]) if ok_.sum() > 3 else fa
            seg_a = fa[lo_:hi_]
            a_peak = fa[r["p"]]
            if np.isfinite(seg_a).all() and np.isfinite(a_peak):
                a_rest = seg_a.max() if a_peak < np.median(seg_a) else seg_a.min()     # the true rest extreme of the angle
                if abs(a_peak - a_rest) >= 15.0:
                    d["_ua"] = (seg_a - a_rest) / (a_peak - a_rest)
        out_reps.append(d)
    dur = np.array([r["duration_s"] for r in out_reps])
    core = dur[dur <= 2.0 * np.median(dur)]                      # rep durations without mid-set pauses
    pauses = [round(float(d - np.median(dur)), 1) for d in dur if d > 2.0 * np.median(dur)]
    third = max(1, len(out_reps) // 3)
    spd = np.array([r["out_speed"] for r in out_reps])
    cp = coupling(Pf, a, cov, x, gname, groups, fps) if cfg.split_groups else None
    if cp and gname == "lower":                         # always report the lower body relative to the upper body
        cp = dict(amp_ratio=round(1.0 / max(cp["amp_ratio"], 1e-6), 2), corr=cp["corr"], lag_s=round(-cp["lag_s"], 2))
    elif cp:
        cp = dict(amp_ratio=cp["amp_ratio"], corr=cp["corr"], lag_s=cp["lag_s"])
    summary = dict(
        dominant_group=gname, lower_vs_upper=cp,
        start_s=out_reps[0]["start_s"], end_s=out_reps[-1]["end_s"], reps=len(out_reps),
        short_reps=int(sum(r["short"] for r in out_reps)), last_rep_incomplete=bool(ends_open),
        median_rep_s=round(float(np.median(dur)), 2), tempo_cv=round(float(core.std() / core.mean()), 2),
        pauses_s=pauses,
        primary_joint=best[1] if best else None,
        rom_fade_pct=round(float(100 * (rom[:third].mean() - rom[-third:].mean()) / rom[:third].mean()), 1),
        speed_loss_pct=round(float(100 * (max(spd[:third].mean(), np.median(spd)) - spd[-third:].mean()) / max(spd[:third].mean(), np.median(spd))), 1))
    if len(out_reps) >= 4 and dur[0] > 1.6 * np.median(dur[1:]):
        summary["first_rep_slow"] = dict(first_s=round(float(dur[0]), 1), others_median_s=round(float(np.median(dur[1:])), 1))
    summary["periodicity"] = round(float(np.mean([rows[k]["ac"] for k in hi_idx])), 2) if len(hi_idx) else 0.0
    summary["slow_reps"] = int(sum(r["slow"] for r in out_reps))
    if summary["tempo_cv"] > 0.5:
        rej(t_seg, "set", f"tempo too irregular (CV {summary['tempo_cv']} > 0.5)")
        return None
    return dict(summary=summary, reps=out_reps)


# ----------------------------------------------------------------------------- driver
def _one_scale(Pf, valid, fps_a, cfg, scale, log):
    rows = window_features(Pf, valid, fps_a, cfg)
    segs = hysteresis_segments(rows, cfg)
    sets = []
    for sg in segs:
        r = analyse_set(Pf, sg, rows, fps_a, cfg, log)
        if r:
            r["summary"]["scale"] = scale
            sets.append(r)
    sets.sort(key=lambda s: s["summary"]["start_s"])
    merged = []                                         # sets that touch / overlap (grown cores) are one set
    for s in sets:
        if merged and s["summary"]["start_s"] - merged[-1]["summary"]["end_s"] < cfg.exit_s:
            m0 = merged[-1]
            seen = {round(r["peak_s"] / 0.4) for r in m0["reps"]}
            m0["reps"] += [r for r in s["reps"] if round(r["peak_s"] / 0.4) not in seen]     # no double counting
            m0["reps"].sort(key=lambda r: r["peak_s"])
            m0["summary"]["end_s"] = max(m0["summary"]["end_s"], s["summary"]["end_s"])
            m0["summary"]["reps"] = len(m0["reps"])
            med = float(np.median([r["rom"] for r in m0["reps"]]))
            for r in m0["reps"]:
                r["short"] = bool(r["rom"] < cfg.short_rep * med)
            m0["summary"]["short_reps"] = int(sum(r["short"] for r in m0["reps"]))
        else:
            merged.append(s)
    return merged, rows


def _overlap(a, b):
    return min(a["summary"]["end_s"], b["summary"]["end_s"]) - max(a["summary"]["start_s"], b["summary"]["start_s"])


def segment(kp, sc, fps, cfg=None):
    cfg = cfg or Cfg()
    Pf, valid, fps_a, torso = prepare(kp, sc, fps, cfg)
    log = []
    fast, rows = _one_scale(Pf, valid, fps_a, cfg, "fast", log)
    rows_slow, final = None, fast
    if cfg.slow_scale:
        scfg = replace(cfg, window_s=cfg.slow_window_s, stride_s=cfg.slow_stride_s, min_period_s=cfg.slow_min_period_s,
                       max_period_s=cfg.slow_max_period_s, exit_s=cfg.slow_exit_s, min_gap_s=cfg.slow_min_gap_s, slow_scale=False)
        slow, rows_slow = _one_scale(Pf, valid, fps_a, scfg, "slow", log)
        # a slow-scale set that overlaps a fast-scale one is the same movement seen at a harmonic: keep the more periodic
        # reading (the fast one wins ties, it has the finer time resolution)
        final = list(fast)
        for sl in slow:
            hit = [f for f in final if _overlap(f, sl) > 0]
            if not hit:
                final.append(sl)
            elif sl["summary"]["periodicity"] > max(f["summary"]["periodicity"] for f in hit) + 0.05:
                for f in hit:
                    log.append(dict(t_s=round(f["summary"]["start_s"], 1), what="set",
                                    why=f"fast-scale reading replaced by the slow-scale one (periodicity "
                                        f"{sl['summary']['periodicity']} vs {f['summary']['periodicity']})"))
                    final.remove(f)
                final.append(sl)
            else:
                log.append(dict(t_s=round(sl["summary"]["start_s"], 1), what="set",
                                why="slow-scale reading of a movement the fast scale already counted"))
    final.sort(key=lambda s: s["summary"]["start_s"])
    for i, s in enumerate(final, 1):
        s["summary"]["set"] = i
        for n, r in enumerate(s["reps"], 1):
            r["rep"] = n
    health = track_health(kp, sc, fps, fps_a, torso, cfg)
    step_a = max(1, int(round(fps / cfg.analysis_fps)))
    return dict(sets=final, rows=rows, rows_slow=rows_slow, Pf=Pf, valid=valid, fps=fps_a, torso_px=torso, cfg=asdict(cfg),
                health=health, rejected=log, sc=np.asarray(sc)[::step_a])


def track_health(kp, sc, fps, fps_a, torso, cfg):
    """Is the pose track following ONE person? Mean confidence, hip position, and 'jumps': the hip centre moving more than
    1.2 torso lengths between two analysis frames is not a human movement, it is the tracker switching person / figure."""
    step = max(1, int(round(fps / cfg.analysis_fps)))
    K, S = kp[::step].astype(float), sc[::step]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hip = np.nanmean(K[:, 11:13], axis=1) / torso                   # (T, 2) torso units
        conf = np.nanmean(np.where(S[:, BODY] >= 0, S[:, BODY], np.nan), axis=1)
    d = np.linalg.norm(np.diff(hip, axis=0), axis=1)
    jumps = [float((i + 1) / fps_a) for i in np.flatnonzero(np.isfinite(d) & (d > 1.2))]
    # collapse jumps closer than 1 s into one event
    ev = []
    for j in jumps:
        if not ev or j - ev[-1] > 1.0:
            ev.append(j)
    return dict(hip=hip, conf=conf, jumps=ev)


def _ex_label(s, sep=" - "):
    """exercise name for captions ('' if not classified); a trailing ? marks a medium or low confidence"""
    X = s.get("exercise") or {}
    if not X.get("exercise"):
        return ""
    return sep + X["name"] + ("" if X["confidence"] == "high" else " ?" if X["confidence"] == "medium" else " ??")


def plot(res, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, fps, Pf = res["rows"], res["fps"], res["Pf"]
    cfg = res["cfg"]
    t = np.arange(len(Pf)) / fps
    fig, ax = plt.subplots(5, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.2, 1.6, 1.2, 0.8]})
    rt = [r["t"] for r in rows]
    names = list(rows[0]["g"]) if rows and rows[0]["g"] else []
    for nme in names:
        ax[0].plot(rt, [r["g"][nme]["ac"] if r["g"] else 0 for r in rows], label=f"periodicity: {nme} body")
    if not names:
        ax[0].plot(rt, [r["ac"] for r in rows], label="periodicity (autocorr peak)")
    rs = res.get("rows_slow")
    if rs:                                              # slow-scale detector (18 s window, 3-9 s periods)
        ax[0].plot([r["t"] for r in rs], [r["ac"] for r in rs], c="purple", lw=1, ls="--", label="periodicity: slow scale (any body half)")
    ax[0].axhline(cfg["ac_hi"], ls="--", c="gray", lw=.8)
    ax[0].axhline(cfg["ac_lo"], ls=":", c="gray", lw=.8)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_ylim(0, 1.05)
    ax[1].plot(rt, [min(r["hand"], 2) for r in rows], label="wrist wander (torso units)")
    ax[1].plot(rt, [max(min(r["feet"], 3), -1) for r in rows], label="feet above ground")
    ax[1].plot(rt, [min(r["drift"], 4) for r in rows], label="horizontal drift")
    ax[1].legend(loc="upper right", fontsize=8)
    sh = -Pf[:, 5:7, 1].mean(1)
    ax[2].plot(t, sh, c="k", lw=.8, label="shoulder height (image)")
    for s in res["sets"]:
        m = s["summary"]
        ax[2].axvspan(m["start_s"], m["end_s"], color="tab:green", alpha=.2)
        ax[2].text((m["start_s"] + m["end_s"]) / 2, ax[2].get_ylim()[1], f"set {m['set']}: {m['reps']} reps" + _ex_label(s),
                   ha="center", va="top", fontsize=9)
        for r in s["reps"]:
            ax[2].axvline(r["peak_s"], c="tab:red", lw=.8, alpha=.7)
    h = res.get("health")
    if h is not None:
        th = np.arange(len(h["hip"])) / fps
        med = np.nanmedian(h["hip"], axis=0)
        ax[3].plot(th, h["hip"][:, 0] - med[0], label="hip x (torso units, vs median)", lw=1)
        ax[3].plot(th, -(h["hip"][:, 1] - med[1]), label="hip height", lw=1)
        for j in h["jumps"]:
            ax[3].axvline(j, c="red", lw=1.5)
        ax[3].legend(loc="upper right", fontsize=8)
        ax[3].set_ylabel("tracked person\n(red = identity jump)")
        ax[4].plot(th, h["conf"], c="k", lw=1)
        ax[4].axhline(res["cfg"]["conf"], ls=":", c="gray")
        ax[4].set_ylabel("mean keypoint\nconfidence")
        ax[4].set_ylim(0, 1)
    ax[4].set_xlabel("time (s)")
    fig.suptitle(title or "session timeline: detected sets and reps")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def joint_angle_series(res, segments=False):
    """-> t (s), {joint: (left_deg, right_deg)} over the whole session; NaN where the athlete is not detected.
    segments=True adds the segment orientations against the vertical (trunk, body line, thigh, shank, upper arm; 0 = up, 90 =
    horizontal, 180 = down; level camera assumed; trunk and body line have one value, given as both sides)."""
    Pf, valid, fps = res["Pf"], res["valid"], res["fps"]
    t = np.arange(len(Pf)) / fps
    out = {}
    for name, (L, R) in JOINTS.items():
        pair = []
        for tri in (L, R):
            a = angle3(Pf[:, tri[0]], Pf[:, tri[1]], Pf[:, tri[2]])
            a = np.where(valid, a, np.nan)
            pair.append(a)
        out[name] = tuple(pair)
    if segments:
        import exercise_classifier as xc
        for name, (l, r) in xc.segment_angles(Pf).items():
            out[name] = (np.where(valid, l, np.nan), np.where(valid, r, np.nan))
    return t, out


def plot_angles(res, path_prefix):
    """angles_timeline.png (whole session) + angles_set<N>.png (each set, reps marked) + angles.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, ang = joint_angle_series(res, segments=True)
    cols = {"elbow": "tab:orange", "shoulder": "tab:blue", "hip": "tab:green", "knee": "tab:purple",
            "trunk": "tab:brown", "body": "tab:red", "thigh": "tab:olive", "shank": "tab:cyan", "uparm": "tab:pink"}
    seg_names = {"trunk", "body", "thigh", "shank", "uparm"}
    names = list(ang)
    prefix = str(path_prefix)

    def panel(ax, name, lo, hi, reps=None, primary=None):
        L, R = ang[name]
        m = (t >= lo) & (t <= hi)
        ax.plot(t[m], L[m], c=cols[name], lw=1.1, alpha=.55, label="left")
        ax.plot(t[m], R[m], c=cols[name], lw=1.1, ls="--", alpha=.55, label="right")
        mean = np.nanmean(np.vstack([L, R]), 0)
        ax.plot(t[m], mean[m], c=cols[name], lw=2.0, label="mean")
        ax.set_ylabel((f"{name} vs vertical" if name in seg_names else f"{name} (deg)") + ("  *" if name == primary else ""), fontsize=8 if name in seg_names else 10)
        ax.set_ylim(0, 190)
        if name in seg_names:
            ax.set_yticks([0, 90, 180])
        ax.grid(alpha=.25)

    def shade(ax, lo, hi):
        for s_ in res["sets"]:
            m = s_["summary"]
            if m["end_s"] >= lo and m["start_s"] <= hi:
                ax.axvspan(m["start_s"], m["end_s"], color="tab:green", alpha=.12)
                for r in s_["reps"]:
                    ax.axvline(r["peak_s"], c="tab:red", lw=.7, alpha=.5)

    # whole session
    fig, axs = plt.subplots(len(names), 1, figsize=(14, 2.1 * len(names) + 1), sharex=True)
    for ax, n in zip(axs, names):
        panel(ax, n, t[0], t[-1])
        shade(ax, t[0], t[-1])
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    for s_ in res["sets"]:
        m = s_["summary"]
        axs[0].text((m["start_s"] + m["end_s"]) / 2, 185, f"set {m['set']}: {m['reps']} reps" + _ex_label(s_), ha="center", va="top", fontsize=9)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("joint angles and segment orientations over the session (shaded = detected sets, red lines = rep peaks; "
                 "vs vertical: 0 = up, 90 = horizontal, 180 = down)")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(prefix + "angles_timeline.png", dpi=110)
    plt.close(fig)

    # one figure per set
    for s_ in res["sets"]:
        m = s_["summary"]
        lo, hi = max(t[0], m["start_s"] - 2), min(t[-1], m["end_s"] + 2)
        fig, axs = plt.subplots(len(names), 1, figsize=(12, 2.0 * len(names) + 1), sharex=True)
        for ax, n in zip(axs, names):
            panel(ax, n, lo, hi, primary=m.get("primary_joint"))
            for i, r in enumerate(s_["reps"]):
                ax.axvspan(r["start_s"], r["end_s"], color="tab:red" if r["short"] else "tab:green",
                           alpha=.10 if i % 2 == 0 else .18)
            for r in s_["reps"]:
                ax.axvline(r["peak_s"], c="k", lw=.6, alpha=.4)
        for r in s_["reps"]:
            axs[0].text(r["peak_s"], 186, str(r["rep"]) + ("s" if r["short"] else ""), ha="center", va="top", fontsize=8)
        axs[0].legend(loc="lower right", ncol=3, fontsize=8)
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(f"set {m['set']}: {m['reps']} reps" + _ex_label(s_, ", ")
                     + (f"   (* = primary joint: {m['primary_joint']};  red = short rep)" if m.get("primary_joint") else ""))
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(f"{prefix}angles_set{m['set']}.png", dpi=110)
        plt.close(fig)

    # csv for downstream use
    hdr = ["time_s"] + [f"{n}_{side}_deg" for n in names for side in ("L", "R")]
    M = np.column_stack([t] + [ang[n][k] for n in names for k in (0, 1)])
    np.savetxt(prefix + "angles.csv", M, delimiter=",", header=",".join(hdr), comments="", fmt="%.2f")


def render_overlay(video, crop, stride, kp, sc, fps, res, out_path, conf=0.3, mode="sets", pad=2.0):
    """Video with the body skeleton (no face), a set / rep counter and live joint angles.
    mode: 'sets' = only the detected sets (+/- pad s), 'all' = the whole session."""
    import subprocess
    import cv2
    import hspu_pipeline as hp
    t_a, ang = joint_angle_series(res)
    fps_a = res["fps"]
    sets = res["sets"]
    windows = [(m["summary"]["start_s"] - pad, m["summary"]["end_s"] + pad) for m in sets]
    if mode == "sets" and not windows:
        print("overlay: no sets detected, nothing to render (use --overlay all for the whole session)")
        return None
    out_path = Path(out_path)
    tmp = out_path.with_suffix(".tmp.mp4")
    writer, n = None, 0
    L_IDX, R_IDX = {5, 7, 9, 11, 13, 15}, {6, 8, 10, 12, 14, 16}
    for t, fr in hp.iter_frames(video, crop, stride, 0, prefetch=6):
        if t >= len(kp):
            break
        now = t / fps
        if mode == "sets" and not any(a <= now <= b for a, b in windows):
            continue
        img = fr.copy()
        h, w = img.shape[:2]
        lw = max(2, h // 320)
        for a_, b_ in hp.BONES:
            if a_ < 5 or b_ < 5:                              # body only: the face carries no angle
                continue
            if sc[t, a_] < conf or sc[t, b_] < conf or not np.isfinite(kp[t, [a_, b_]]).all():
                continue
            col = (255, 190, 60) if (a_ in L_IDX and b_ in L_IDX) else (60, 140, 255) if (a_ in R_IDX and b_ in R_IDX) else (235, 235, 235)
            pa, pb = tuple(int(v) for v in kp[t, a_]), tuple(int(v) for v in kp[t, b_])
            cv2.line(img, pa, pb, (0, 0, 0), lw + 2, cv2.LINE_AA)
            cv2.line(img, pa, pb, col, lw, cv2.LINE_AA)
        for j in range(5, 17):
            if sc[t, j] >= conf and np.isfinite(kp[t, j]).all():
                pt = tuple(int(v) for v in kp[t, j])
                cv2.circle(img, pt, lw + 2, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, pt, max(1, lw), (255, 255, 255), -1, cv2.LINE_AA)
        okj = [j for j in range(5, 17) if sc[t, j] >= conf and np.isfinite(kp[t, j]).all()]
        if len(okj) >= 4:                                     # thin box + label: WHO is being tracked
            pts = kp[t, okj]
            x0, y0 = pts.min(0).astype(int) - 12
            x1, y1 = pts.max(0).astype(int) + 12
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 215, 255), 1)
            cv2.putText(img, "tracked", (max(x0, 2), max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
        cur = next((m for m in sets if m["summary"]["start_s"] - 0.3 <= now <= m["summary"]["end_s"] + 0.3), None)
        k = min(len(t_a) - 1, int(round(now * fps_a)))
        lines = []
        if cur:
            done = sum(r["end_s"] <= now for r in cur["reps"])
            lines.append((f"SET {cur['summary']['set']}   REP {done}/{cur['summary']['reps']}" + _ex_label(cur, "   "), (120, 230, 120)))
        else:
            lines.append(("REST", (200, 200, 200)))
        vals = []
        for name in ("elbow", "shoulder", "hip", "knee"):
            v = np.nanmean([ang[name][0][k], ang[name][1][k]]) if np.isfinite([ang[name][0][k], ang[name][1][k]]).any() else np.nan
            vals.append(f"{name} {v:.0f}" if np.isfinite(v) else f"{name} --")
        lines.append(("   ".join(vals[:2]), (255, 255, 255)))
        lines.append(("   ".join(vals[2:]), (255, 255, 255)))
        fs = max(0.6, h / 900)
        ov = img.copy()
        tw = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs * (1.0 if i == 0 else 0.8), 2)[0][0] for i, (txt, _) in enumerate(lines))
        cv2.rectangle(ov, (8, 8), (int(min(w - 8, tw + 32)), int(14 + len(lines) * 40 * fs)), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
        for i, (txt, col) in enumerate(lines):
            cv2.putText(img, txt, (16, int(14 + (i + 1) * 36 * fs)), cv2.FONT_HERSHEY_DUPLEX, fs * (1.0 if i == 0 else 0.8),
                        col, 2, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
        n += 1
    if writer is None:
        print("overlay: no frames read; is --video the same file the pose was computed on?")
        return None
    writer.release()
    try:
        ff = hp.find_ffmpeg()
    except SystemExit:
        ff = None
    if ff:
        r = subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-preset",
                            "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(out_path)
            print("overlay: ffmpeg re-encode failed, kept the mp4v file")
    else:
        tmp.replace(out_path)
        print("overlay: ffmpeg not found, wrote an mp4v file")
    print(f"overlay: {out_path}  ({n} frames, {n / fps:.0f}s)")
    return out_path


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def select_athlete(cands, fps, conf=0.3, win_s=2.0, switch_ratio=1.5, hold_s=1.5):
    """cands[f] = list of (kp[17,2], sc[17]) for EVERY person detected in frame f.
    1) link detections into tracks (nearest centre, size-normalised); 2) score each track per frame by ACTIVITY = how much its
    joints move relative to its own torso inside a +-win_s/2 window (a bystander stands/walks, the athlete works);
    3) follow the most active track, switching only when another is clearly more active (hysteresis).
    Returns kp[T,17,2], sc[T,17], info(dict: tracks, switches_s)."""
    T = len(cands)
    tracks = []                                              # dict(c, size, f, idx{f: (j, centre, size)})
    max_gap = int(round(1.5 * fps))
    for f, cs in enumerate(cands):
        infos = []
        for j, (k, s_) in enumerate(cs):
            vis = (s_ > conf) & np.isfinite(k).all(1)
            if vis.sum() < 5:
                continue
            pts = k[vis]
            infos.append((j, pts.mean(0), float(np.hypot(*(pts.max(0) - pts.min(0))))))
        pairs = []
        for ti, tr in enumerate(tracks):
            if f - tr["f"] > max_gap:
                continue
            for ii, (j, c, size) in enumerate(infos):
                d = np.linalg.norm(c - tr["c"]) / max(tr["size"], size, 1.0)
                if d < 1.5 + (f - tr["f"]) / fps:
                    pairs.append((d, ti, ii))
        pairs.sort()
        ut, ui = set(), set()
        for d, ti, ii in pairs:
            if ti in ut or ii in ui:
                continue
            ut.add(ti); ui.add(ii)
            j, c, size = infos[ii]
            tr = tracks[ti]; tr.update(c=c, size=size, f=f); tr["idx"][f] = j
        for ii, (j, c, size) in enumerate(infos):
            if ii not in ui:
                tracks.append(dict(c=c, size=size, f=f, idx={f: j}))
    # per-track relative joint trajectories
    for tr in tracks:
        fr = np.array(sorted(tr["idx"]))
        P = np.full((len(fr), 12, 2), np.nan)
        for n, f in enumerate(fr):
            k, s_ = cands[f][tr["idx"][f]]
            tor = [i for i in (5, 6, 11, 12) if s_[i] > conf]
            cen = k[tor].mean(0) if tor else k[s_ > conf].mean(0)
            sz = max(np.hypot(*(k[s_ > conf].max(0) - k[s_ > conf].min(0))), 1.0)
            m = s_[5:17] > conf
            P[n][m] = (k[5:17][m] - cen) / sz
        tr["fr"], tr["P"] = fr, P
    w = max(2, int(round(win_s * fps / 2)))
    def activity(tr, f):
        a, b = np.searchsorted(tr["fr"], [f - w, f + w + 1])
        if b - a < 4:
            return 0.0
        with np.errstate(all="ignore"):
            v = np.nanstd(tr["P"][a:b], axis=0)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) >= 6 else 0.0
    KP = np.full((T, 17, 2), np.nan, np.float32); SC = np.zeros((T, 17), np.float32)
    cur, missing, switches, tid = None, 0, [], np.full(T, -1)
    for f in range(T):
        here = [ti for ti, tr in enumerate(tracks) if f in tr["idx"]]
        if not here:
            continue
        act = {ti: activity(tracks[ti], f) for ti in here}
        best = max(here, key=lambda ti: (act[ti], tracks[ti]["size"]))
        if cur is not None and cur in act:
            missing = 0
            if best != cur and act[best] > switch_ratio * act[cur] + 0.02:
                cur = best; switches.append(f / fps)
        else:
            missing += 1
            if cur is None or missing > hold_s * fps:
                if cur is not None:
                    switches.append(f / fps)
                cur = best; missing = 0
            else:
                continue                                        # athlete briefly lost: leave a gap, don't grab a bystander
        k, s_ = cands[f][tracks[cur]["idx"][f]]
        KP[f], SC[f], tid[f] = k, s_, cur
    return KP, SC, dict(n_tracks=len(tracks), switches_s=switches, track_id=tid)


_TRACK_INFO = dict(people_max=-1, switches_s=[])          # filled by pose_from_video, saved in keypoints.npz


def cfg_from_args(a):
    return Cfg(conf=a.conf, window_s=a.window, max_period_s=a.max_period, exit_s=a.exit_s, min_reps=a.min_reps,
               require_support=not a.no_support_gate, free_lower=not a.no_free_legs, slow_scale=not a.no_slow_scale)


def pick_athlete(a, out, cands, meta, frame_source, desc_cache=None):
    """Identities over the whole recording -> the athlete's keypoints. Prints the person table (who was there, for how long, how many sets
    each one did) and saves thumbnails, so a wrong default is fixed with --athlete N (no new pose run) instead of guessed per frame."""
    import athlete_identity as ai
    emb = ai.make_embedder(a.reid, a.reid_weights, preproc=a.reid_input) if frame_source is not None else None
    at = tuple(float(v) for v in a.athlete_at.split(",")) if a.athlete_at else None
    if at is not None and len(at) != 3:
        sys.exit("--athlete-at needs x,y,t (fractions of the frame width and height, then seconds), e.g. 0.15,0.6,5")
    ident = ai.identify(cands, meta["fps"], meta["W"], meta["H"], frame_source=frame_source, embedder=emb,
                        cfg=ai.IdCfg(thr_override=getattr(a, "identity_threshold", None)), cache=desc_cache or (out / "descriptors.npz"))
    ids = ident.choose(a.athlete, at)
    kp, sc, tid = ident.stream(ids)
    extra = {}
    qcfg = replace(cfg_from_args(a), slow_scale=False)
    for c in ident.clusters[:8]:
        if c["present_s"] < 20 and c["id"] not in ids:
            continue
        try:
            k_, s_, _ = ident.stream([c["id"]])
            r_ = segment(k_, s_, meta["fps"], qcfg)
            extra[c["id"]] = f"sets {len(r_['sets'])}, reps {sum(x['summary']['reps'] for x in r_['sets'])}"
        except Exception as e:                                   # the table is a convenience, never a reason to stop
            extra[c["id"]] = f"(sets: n/a, {type(e).__name__})"
    print("people found (> = the athlete being analysed):")
    print(ident.table(extra, ids))
    print(ident.similarity_report())
    try:
        th = ident.save_thumbs(out / "persons")
        ident.plot_similarity(out / "identity_similarity.png")
        json.dump(ident.to_json(ids), open(out / "identities.json", "w"), indent=1)
        if th:
            print(f"thumbnails of every person in {out / 'persons'}; to follow someone else: --keypoints {out / 'keypoints.npz'} --athlete N")
    except Exception as e:
        print(f"(identity thumbnails/plot skipped: {e})")
    return kp, sc, ident, ids


def pick_by_reference(a, out, cands, meta, frame_source, locate=None, cache_dir=None):
    """The athlete = whoever keeps matching the reference screenshots. The screenshots are embedded once (needs the pose model: `locate`),
    every tracklet is then checked against them about once a second; a swap inside a tracklet becomes a gap, never a guess."""
    import athlete_identity as ai
    cache_dir = cache_dir or out
    emb = ai.make_embedder(a.reid, a.reid_weights, preproc=a.reid_input) if (frame_source is not None or locate is not None) else None
    if a.reid_weights and "imagenet" in Path(a.reid_weights).name.lower():
        print("note: the weights file is named 'imagenet'. An ImageNet-only backbone is not trained to tell people apart; the reference check below "
              "shows whether it separates people in your footage. A ReID-trained OSNet (multi-source / msmt17 / market1501) is the safe choice.")
    if emb is None and (frame_source is not None or locate is not None):
        print("no --reid-weights: the reference check uses colour histograms only (clothes colour), which cannot separate similar outfits")
    if locate is not None:
        gallery = ai.build_gallery(a.athlete_ref, locate, emb)
        ai.save_gallery(out / "reference_gallery.npz", gallery)
    elif (cache_dir / "reference_gallery.npz").exists():
        gallery = ai.load_gallery(cache_dir / "reference_gallery.npz")
    else:
        sys.exit(f"no reference_gallery.npz next to the keypoints: run once on the video with --athlete-ref {a.athlete_ref or 'FOLDER'} "
                 f"(the screenshots are embedded when the pose model is loaded)")
    cache = (out if frame_source is not None else cache_dir) / "descriptors_ref.npz"
    rm = ai.match_reference(cands, meta["fps"], gallery, frame_source=frame_source, embedder=emb,
                            cfg=ai.IdCfg(ref_thr_override=a.ref_threshold), cache=cache)
    kp, sc = rm.stream()
    print(rm.report())
    try:
        rm.plot(out / "athlete_verification.png")
        json.dump(rm.to_json(), open(out / "athlete_verification.json", "w"), indent=1)
        print(f"score timeline: {out / 'athlete_verification.png'}")
    except Exception as e:
        print(f"(verification plot skipped: {e})")
    return kp, sc


def pose_from_video(a, out):
    from types import SimpleNamespace
    import hspu_pipeline as hp
    dev = hp.resolve_device(a.device)
    hp.setup_threads()
    hp.describe_hardware(dev)
    video = a.video if a.no_prepare else hp.prepare_video(a.video, out, None, hw=True)
    vfps = hp.video_fps(video)
    stride = max(1, int(round(vfps / a.pose_fps)))
    crop = hp.detect_crop(video)
    body, name = hp.make_backend(SimpleNamespace(backend=a.backend, vitpose_model="usyd-community/vitpose-base-simple",
                                                 mode=a.mode, device=dev))
    print(f"pose: {name} every {stride}th frame (~{vfps / stride:.1f} fps), crop {crop}")
    fps = vfps / stride
    if a.single_person:
        kp, sc, used, ref, unc = hp.run_pose(video, crop, stride, 0, body, a.orientation, a.conf, a.orientation == "both", ())
    else:                                                      # multi-person: keep everyone, choose the athlete afterwards
        cands, ref = [], None
        for t, frame in hp.iter_frames(video, crop, stride, 0, prefetch=6):
            ref = frame.copy() if ref is None else ref
            r = hp.predict_views(frame, body, a.orientation, a.conf, a.orientation == "both", (), None, max_people=a.max_people)
            if r is not None and "All" not in r:
                sys.exit("hspu_pipeline.py is the OLD version (predict_views has no multi-person output). Replace it with the latest "
                         "hspu_pipeline.py from this chat, in the same folder as session_segmenter.py - or run with --single-person.")
            cands.append([] if r is None else [(np.asarray(k, np.float32), np.asarray(s_, np.float32)) for k, s_ in r["All"]])
            if t % 50 == 0:
                print(f"  pose: frame {t} ({len(cands[-1])} people)", flush=True)
        npeople = np.array([len(c) for c in cands])
        import athlete_identity as ai
        ai.save_candidates(out / "candidates.npz", cands, fps, ref.shape[1], ref.shape[0], crop, stride)    # everybody, for re-choosing later
        if a.athlete_mode == "identity" and a.athlete_ref:
            meta = dict(fps=fps, W=ref.shape[1], H=ref.shape[0], crop=crop, stride=stride)

            def locate(img):
                r_ = hp.predict_views(img, body, "both", a.conf, True, (), None, max_people=a.max_people)
                return None if r_ is None else (r_["Ks"][0], r_["Ss"][0])
            kp, sc = pick_by_reference(a, out, cands, meta, lambda need: ai.video_frames(video, crop, stride, need), locate=locate)
            _TRACK_INFO.update(people_max=int(npeople.max()) if len(npeople) else 0, switches_s=[])
        elif a.athlete_mode == "identity":
            meta = dict(fps=fps, W=ref.shape[1], H=ref.shape[0], crop=crop, stride=stride)
            kp, sc, ident_, ids_ = pick_athlete(a, out, cands, meta, lambda need: ai.video_frames(video, crop, stride, need))
            _TRACK_INFO.update(people_max=int(npeople.max()) if len(npeople) else 0, switches_s=[])
        else:
            kp, sc, info = select_athlete(cands, fps, a.conf)
            _TRACK_INFO.update(people_max=int(npeople.max()) if len(npeople) else 0, switches_s=[float(x) for x in info["switches_s"]])
            print(f"athlete tracking: {info['n_tracks']} tracks, max {npeople.max()} people in a frame, "
                  f"{len(info['switches_s'])} switches" + (f" at {', '.join(f'{x:.1f}s' for x in info['switches_s'][:8])}" if info["switches_s"] else ""))
    np.savez(out / "keypoints.npz", kp=kp, sc=sc, fps=fps, W=ref.shape[1], H=ref.shape[0], crop=np.array(crop),
             people_max=_TRACK_INFO["people_max"], switches_s=np.array(_TRACK_INFO["switches_s"], float),
             tilt=0.0, backend=name)
    return kp, sc, fps, video, crop, stride


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", default="session_out")
    ap.add_argument("--keypoints", help="reuse keypoints.npz instead of running pose")
    ap.add_argument("--pose-fps", type=float, default=10.0)
    ap.add_argument("--backend", default="rtmpose", choices=["rtmpose", "vitpose"])
    ap.add_argument("--mode", default="balanced", choices=["lightweight", "balanced", "performance"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--orientation", default="orig", choices=["orig", "both"])
    ap.add_argument("--no-prepare", action="store_true")
    ap.add_argument("--single-person", action="store_true", help="old behaviour: one person per frame by size/confidence (no bystander handling)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--window", type=float, default=6.0)
    ap.add_argument("--max-period", type=float, default=3.0)
    ap.add_argument("--exit-s", type=float, default=3.5)
    ap.add_argument("--min-reps", type=int, default=3)
    ap.add_argument("--overlay", default="sets", choices=["sets", "all", "none"],
                    help="write overlay.mp4 with skeleton, set/rep counter and live angles (sets = only the detected sets)")
    ap.add_argument("--overlay-video", help="video to draw on when using --keypoints (the SAME prepared video the pose came from; "
                                            "default <out>/prepared.mp4 or the positional video)")
    ap.add_argument("--no-tempo", action="store_true", help="skip the per-rep tempo / phase analysis")
    ap.add_argument("--tension", action="store_true", help="(experimental, needs a side-on camera) estimate joint-torque / muscle-group demand")
    ap.add_argument("--muscles", action="store_true", help="also run the per-muscle estimate (model-dependent, off by default)")
    ap.add_argument("--mass", type=float, help="athlete mass in kg (optional: only to express torques in N*m)")
    ap.add_argument("--height", type=float, help="athlete height in m (optional: only to express torques in N*m)")
    ap.add_argument("--no-slow-scale", action="store_true", help="skip the second pass that finds slow tempos (3-9 s per rep)")
    ap.add_argument("--no-support-gate", action="store_true", help="count in-place periodic motion even if unloaded (arm swings too)")
    ap.add_argument("--no-classify", action="store_true", help="skip naming the exercise of each set")
    ap.add_argument("--bank", help="reference bank for the exercise classifier (default: reference_bank.npz next to this script, "
                                   "or ../4_synthetic/bank/reference_bank.npz)")
    ap.add_argument("--no-free-legs", action="store_true", help="do not count unloaded leg movement (squats, lunges) as sets")
    ap.add_argument("--athlete-mode", default="identity", choices=["identity", "activity"],
                    help="identity: find every person's identity over the whole recording and follow ONE of them (default); "
                         "activity: old behaviour, follow whoever moves most at each moment")
    ap.add_argument("--athlete", default="auto",
                    help="which person is the athlete: auto = present longest, or a number from the printed person table, or a list 1,3 "
                         "(with --keypoints: re-choose from the cached candidates, no new pose run)")
    ap.add_argument("--athlete-at", help="x,y,t = the athlete is the person at this point of the frame (x, y as fractions 0-1 of width and "
                                         "height) at t seconds, e.g. 0.15,0.6,5")
    ap.add_argument("--identity-threshold", type=float, help="appearance similarity above which two stretches of footage count as the same person "
                                                              "(default: calibrated on the footage, ~0.65; lower merges more, e.g. 0.55)")
    ap.add_argument("--athlete-ref", help="folder of screenshots of the athlete (see athlete_shots/): the person who keeps matching them is analysed; "
                                          "checked about once a second with a ReID model (--reid-weights), swaps become gaps")
    ap.add_argument("--ref-threshold", type=float, help="similarity to the screenshots above which a person counts as the athlete (default: calibrated)")
    ap.add_argument("--reid-input", default="imagenet", choices=["imagenet", "raw"],
                    help="how crops are fed to an ONNX ReID model: imagenet = RGB normalised (torchreid exports), raw = BGR 0-255 (exports that normalise inside)")
    ap.add_argument("--max-people", type=int, default=6, help="people kept per frame by the pose pass, largest first (was 4)")
    ap.add_argument("--reid", default="auto", choices=["auto", "off", "osnet"],
                    help="appearance model for the identities: auto = OSNet if --reid-weights is given, else colour histograms only")
    ap.add_argument("--reid-weights", help="OSNet weights (.pt/.pth with torchreid installed, or .onnx), e.g. osnet_x1_0 trained on MSMT17")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vinfo = None
    if a.keypoints:
        d = np.load(a.keypoints, allow_pickle=True)
        kp, sc, fps = d["kp"], d["sc"], float(d["fps"])
        if "people_max" in d.files:
            _TRACK_INFO.update(people_max=int(d["people_max"]), switches_s=[float(x) for x in d["switches_s"]])
        cache_dir = Path(a.keypoints).resolve().parent
        if a.athlete != "auto" or a.athlete_at or a.identity_threshold is not None or a.athlete_ref or a.ref_threshold is not None:                       # choose another person from the cached candidates, no pose run
            if not (cache_dir / "candidates.npz").exists():
                sys.exit(f"no candidates.npz next to {a.keypoints}: the pose run did not keep every person. Re-run pose on the video "
                         f"(default --athlete-mode identity saves them).")
            import athlete_identity as ai
            cands_, meta_ = ai.load_candidates(cache_dir / "candidates.npz")
            if a.athlete_ref or a.ref_threshold is not None:
                kp, sc = pick_by_reference(a, out, cands_, meta_, None, cache_dir=cache_dir)
            else:
                kp, sc, ident_, ids_ = pick_athlete(a, out, cands_, meta_, None, desc_cache=cache_dir / "descriptors.npz")
            fps = meta_["fps"]
            _TRACK_INFO.update(people_max=max((len(c) for c in cands_), default=0), switches_s=[])
            np.savez(out / "keypoints.npz", kp=kp, sc=sc, fps=fps, W=meta_["W"], H=meta_["H"], crop=np.array(meta_["crop"]),
                     people_max=_TRACK_INFO["people_max"], switches_s=np.array([], float), tilt=0.0, backend=str(d["backend"]) if "backend" in d.files else "")
        ov = a.overlay_video or (a.video if a.video else None)
        if ov is None:
            for cand in (Path(a.keypoints).parent / "prepared.mp4", out / "prepared.mp4"):
                if cand.exists():
                    ov = str(cand)
                    break
        if ov and "crop" in d.files:
            import hspu_pipeline as hp
            vinfo = (ov, tuple(int(v) for v in d["crop"]), max(1, int(round(hp.video_fps(ov) / fps))))
    elif a.video:
        kp, sc, fps, v_, crop_, stride_ = pose_from_video(a, out)
        vinfo = (v_, crop_, stride_)
    else:
        sys.exit("give a video or --keypoints")
    cfg = cfg_from_args(a)
    res = segment(kp, sc, fps, cfg)
    jumps = res["health"]["jumps"]
    pm, sw = _TRACK_INFO["people_max"], _TRACK_INFO["switches_s"]
    if pm >= 0:                                    # we know how many people the detector saw and when the tracker switched
        swaps = [j for j in jumps if pm >= 2 and any(abs(j - x) <= 1.5 for x in sw)]
        fast = [j for j in jumps if j not in swaps]
    else:
        swaps, fast = jumps, []                    # old keypoints.npz: no way to tell, keep the cautious warning
    res["health"]["swaps"], res["health"]["fast"] = swaps, fast
    if not a.no_tempo and res["sets"]:
        try:
            import tempo as tp
        except ImportError:
            print("tempo.py not found next to session_segmenter.py - skipping the tempo analysis (or pass --no-tempo)")
            tp = None
        if tp:
            for s_ in res["sets"]:
                tp.analyse(res, s_)
                if "notation" in s_.get("tempo", {}):
                    tp.plot(s_, res["fps"], out / f"tempo_set{s_['summary']['set']}.png")
    if not a.no_classify and res["sets"]:
        try:
            import exercise_classifier as xc
        except ImportError:
            print("exercise_classifier.py not found next to session_segmenter.py - skipping the exercise classification (or pass --no-classify)")
            xc = None
        bank = xc.load_bank(a.bank) if xc else None
        if bank is not None:
            for s_ in res["sets"]:
                s_["exercise"] = xc.classify_set(res, s_, bank)
                if s_["exercise"].get("exercise") == "archer_pullup":      # one rep above = one left+right cycle when the arms alternate
                    s_["exercise"]["arms"] = xc.arm_counts(res, s_)
    if a.tension and res["sets"]:
        try:
            import physics as ph
        except ImportError:
            print("physics.py not found next to session_segmenter.py - skipping the tension estimate (or drop --tension)")
            ph = None
        if ph:
            for s_ in res["sets"]:
                t_, G_ = ph.analyse(res, s_, a.mass, a.height)
                s_["tension"] = t_
                ph.plot_set(G_, res["fps"], t_, out / f"tension_set{s_['summary']['set']}.png",
                            title=f"set {s_['summary']['set']}: estimated demand per muscle group")
                if a.muscles:
                    m_, act_ = ph.analyse_muscles(res, s_, a.mass, a.height)
                    s_["muscles"] = m_
                    ph.plot_muscles(act_, res["fps"], m_, out / f"muscles_set{s_['summary']['set']}.png",
                                    title=f"set {s_['summary']['set']}: estimated muscle activation (model estimate)")
    json.dump(clean(dict(sets=res["sets"], config=res["cfg"], duration_s=len(kp) / fps,
                         track_jumps_s=res["health"]["jumps"], track_identity_swaps_s=res["health"]["swaps"],
                         fast_whole_body_moves_s=res["health"]["fast"], rejected=res["rejected"])), open(out / "sets.json", "w"), indent=1)
    for r_ in res["rejected"]:
        if r_["what"] != "set" or "already counted" not in r_["why"]:
            print(f"  rejected {r_['what']:4s} at {r_['t_s']:6.1f}s: {r_['why']}")
    if res["health"]["swaps"]:
        print(f"WARNING: the tracked person JUMPED at {', '.join(f'{j:.1f}s' for j in res['health']['swaps'][:10])}"
              + (" ..." if len(res["health"]["swaps"]) > 10 else "")
              + " - the pose track probably switched to someone / something else. Check timeline.png (red lines) and overlay.")
    if res["health"]["fast"]:
        print(f"note: {len(res['health']['fast'])} very fast whole-body move(s) at "
              f"{', '.join(f'{j:.1f}s' for j in res['health']['fast'][:8])}{' ...' if len(res['health']['fast']) > 8 else ''} "
              f"(kick-ups, dismounts or keypoint glitches); only {max(_TRACK_INFO['people_max'], 0)} person(s) were ever detected "
              f"in a frame, so this is not an identity swap")
    plot(res, out / "timeline.png")
    plot_angles(res, str(out) + "/")
    if a.overlay != "none":
        if vinfo:
            render_overlay(vinfo[0], vinfo[1], vinfo[2], kp, sc, fps, res, out / "overlay.mp4", a.conf, a.overlay)
        else:
            print("overlay skipped: give the video (--overlay-video) it was computed from")
    print(f"{len(res['sets'])} set(s) in {len(kp) / fps:.0f}s of video")
    for s in res["sets"]:
        m = s["summary"]
        print(f"  set {m['set']}: {m['start_s']:.1f}-{m['end_s']:.1f}s  {m['reps']} reps ({m['short_reps']} short)  "
              f"~{(s.get('tempo') or {}).get('period_s') or m['median_rep_s']}s/rep  joint={m['primary_joint']}  ROM fade {m['rom_fade_pct']}%  "
              f"speed loss {m['speed_loss_pct']}%")
        X_ = s.get("exercise")
        if X_ and X_.get("exercise"):
            ru_ = X_.get("runner_up")
            print(f"      exercise: {X_['name']} ({X_['confidence']} confidence, {X_['vote_share']:.0%} of votes, closest template '{X_['closest_variant']}', "
                  f"view {X_['view']['type']})" + (f"; runner-up {ru_['exercise']} {ru_['vote_share']:.0%}" if ru_ and ru_["vote_share"] >= 0.2 else ""))
            if X_["note"] and not X_["note"].startswith("provisional"):
                print(f"        note: {X_['note']}")
        elif X_:
            print(f"      exercise: not classified ({X_.get('note')})")
        if X_ and X_.get("arms"):
            A_ = X_["arms"]
            print(f"      arms: left {A_['left']} + right {A_['right']} = {A_['single_arm_pulls']} single-arm pulls"
                  + (f"  (the {s['summary']['reps']} reps above are left+right cycles)" if A_["alternating"] else "  (the arms do not alternate: one-sided or both at once)"))
        for k_, d_ in sorted(s.get("tension", {}).get("groups", {}).items(), key=lambda kv: -kv[1]["load_share_pct"])[:3]:
            print(f"      {d_['muscles'].split(' (')[0]:22s} {d_['load_share_pct']:5.1f}% of load, tension {d_['tension_s']:5.1f}s "
                  f"(high {d_['high_s']}s)")
        T_ = s.get("tempo", {})
        if "notation" in T_:
            print(f"      tempo {T_['notation']} (ecc-bottom-con-top, s): con {T_['concentric_s']}s ecc {T_['eccentric_s']}s, "
                  f"pauses top {T_['top_hold_s']}s / bottom {T_['bottom_hold_s']}s, period {T_['period_s']}s | {T_['style']} | "
                  f"TUT {T_['tut_moving_s']}s moving, {T_['tut_loaded_s']}s loaded")
            for n_ in T_["notes"]:
                print(f"        note: {n_}")
        fr_ = s["summary"].get("first_rep_slow")
        if fr_:
            print(f"      note: rep 1 took {fr_['first_s']}s vs {fr_['others_median_s']}s for the others; the speed-loss trend ignores that slow start")
        skipped_ = [(i_ + 1, r_["_tempo_why"]) for i_, r_ in enumerate(s["reps"]) if "_tempo_why" in r_]
        if skipped_:
            print("      tempo: not analysed for " + "; ".join(f"rep {i_} ({w_})" for i_, w_ in skipped_))
        tn_ = s.get("tension")
        if tn_ is not None and not tn_.get("groups"):
            print(f"      tension: camera view {tn_.get('view','?')} (shoulder width {tn_.get('view_shoulder_ratio','?')} torso lengths), raw peak {tn_.get('raw_peak_bw_torso','?')} BW x torso")
            print(f"      tension: NO group above the noise floor (hands loaded {tn_['hands_loaded_pct']:.0f}%, feet {tn_['feet_loaded_pct']:.0f}%)"
                  + "".join(f"\n        note: {n_}" for n_ in tn_["notes"][:2]))
        elif tn_ is not None and tn_["hands_loaded_pct"] < 5 and tn_["feet_loaded_pct"] < 5:
            print("      tension: WARNING no hand or foot contact detected, so the numbers above are not trustworthy (see sets.json notes)")
        top_m = sorted(s.get("muscles", {}).get("muscles", {}).items(), key=lambda kv: -kv[1]["load_share_pct"])[:4]
        if top_m:
            print("      muscles (model estimate): " + ", ".join(
                f"{d['name']} {d['load_share_pct']:.0f}% [{d['load_share_p10_p90'][0]:.0f}-{d['load_share_p10_p90'][1]:.0f}]" for _, d in top_m))
    print(f"wrote {out}/sets.json, timeline.png, angles_timeline.png, angles_set<N>.png, angles.csv"
          + (", tempo_set<N>.png" if not a.no_tempo else ""))


if __name__ == "__main__":
    main()
