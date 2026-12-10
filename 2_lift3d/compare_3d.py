"""Score and compare 3D reconstructions without 3D ground truth.

    python compare_3d.py --dir cmp3d --keypoints muscle_ups_physics/keypoints.npz --sets muscle_ups_physics/sets.json

Reads every cmp3d/pose3d_*.npz, writes cmp3d/report.json, report.md, compare_angles.png, skeleton_views.png.
With --video muscle_ups.MOV it also writes compare_overlay.mp4: the footage beside the angle chart, with a moving cursor.
Checks (each is a sanity check, not an accuracy measure):
  bone_cv        bones keep their length over time (CV of bone length; lower = better)
  lr_asym        left/right bone-length mismatch (|ratio-1|)
  jitter         frame-to-frame roughness in torso lengths (lower = smoother; at a common 25 fps)
  depth_share    share of arm-motion variance along the camera axis: what 2D cannot see (a frontal camera should give a lot)
  angle_r        correlation of each 3D joint angle with the raw 2D angle (low = the 3D model disagrees with what the image shows)
  cycles         number of peaks / valleys of the primary joint's 3D angle inside the set vs the 2D rep count
"""
import argparse, json, pathlib, glob, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
import pose3d_common as pc

BONES = {"upper_arm_L": (5, 7), "forearm_L": (7, 9), "upper_arm_R": (6, 8), "forearm_R": (8, 10),
         "thigh_L": (11, 13), "shank_L": (13, 15), "thigh_R": (12, 14), "shank_R": (14, 16)}
PAIRS = [("upper_arm_L", "upper_arm_R"), ("forearm_L", "forearm_R"), ("thigh_L", "thigh_R"), ("shank_L", "shank_R")]
COL = ["tab:red", "tab:blue", "tab:green", "tab:purple"]


def torso_len(J):
    return np.linalg.norm((J[:, 5] + J[:, 6]) / 2 - (J[:, 11] + J[:, 12]) / 2, axis=1)


def on_grid(J, t, tg):
    out = np.full((len(tg), J.shape[1], J.shape[2]), np.nan)
    for j in range(J.shape[1]):
        for d in range(J.shape[2]):
            y = J[:, j, d]; ok = np.isfinite(y)
            if ok.sum() >= 2:
                out[:, j, d] = np.interp(tg, t[ok], y[ok], left=np.nan, right=np.nan)
    return out


SIDE = None      # None = average left and right; 0 = left only; 1 = right only (set in main; JOINTS[j][0] is left, [1] is right)


def _trips(joint, side):
    tr = pc.JOINTS[joint]
    return list(tr) if side is None else [tr[side]]


def mean_angle(J, joint, side="default"):
    side = SIDE if side == "default" else side
    return np.nanmean([pc.angle3(J, tr) for tr in _trips(joint, side)], axis=0)


def a2d(kp2, joint, side="default"):
    """raw 2D angle (same triplets as the segmenter), NaN where a keypoint is missing"""
    side = SIDE if side == "default" else side
    K3 = np.concatenate([kp2, np.zeros(kp2.shape[:2] + (1,))], 2)
    return np.nanmean([pc.angle3(K3, tr) for tr in _trips(joint, side)], axis=0)


def choose_side(kp, sc, kfps, t0, t1, mode="auto"):
    """Which side's angles to use. A limb hidden behind the body (side-on camera) is a guess for every model, and averaging
    it with the visible limb drags the mean. auto: side-on view (shoulder width < 0.5 torso) -> the side with the higher
    2D keypoint confidence; otherwise both sides."""
    if mode in ("left", "right"):
        return (0 if mode == "left" else 1), f"{mode} side (forced)"
    if mode == "both":
        return None, "both sides averaged (forced)"
    t = np.arange(len(kp)) / kfps
    m = (t >= t0) & (t <= t1)
    sh = np.linalg.norm(kp[m, 5] - kp[m, 6], axis=1)
    tor = np.linalg.norm((kp[m, 5] + kp[m, 6]) / 2 - (kp[m, 11] + kp[m, 12]) / 2, axis=1)
    ratio = float(np.nanmedian(sh / (tor + 1e-9)))
    cl = float(np.nanmean(sc[m][:, [5, 7, 9, 11, 13, 15]])); cr = float(np.nanmean(sc[m][:, [6, 8, 10, 12, 14, 16]]))
    if ratio < 0.5:
        s = 0 if cl >= cr else 1
        return s, f"{'left' if s == 0 else 'right'} side only (view side-on: shoulder width {ratio:.2f} torso; 2D confidence L {cl:.2f} / R {cr:.2f})"
    return None, f"both sides averaged (shoulder width {ratio:.2f} torso: frontal/oblique)"


def cycles(a, fps):
    a = uniform_filter1d(np.nan_to_num(a, nan=np.nanmedian(a)), max(1, int(0.3 * fps)))
    prom = 0.35 * (np.nanpercentile(a, 95) - np.nanpercentile(a, 5))
    if prom < 8:
        return 0, 0
    dist = max(1, int(1.0 * fps))
    return len(find_peaks(a, prominence=prom, distance=dist)[0]), len(find_peaks(-a, prominence=prom, distance=dist)[0])


def score(J, t, kp2, kfps, t0, t1, primary, tg=None):
    m = (t >= t0) & (t <= t1)
    Jw, tw = J[m], t[m]
    res = dict(frames=int(m.sum()), coverage_pct=round(100 * float(np.isfinite(Jw[:, 5, 0]).mean()), 1) if m.any() else 0.0)
    if m.sum() < 10:
        return res
    T = torso_len(Jw)
    Tm = np.nanmedian(T)
    L = {k: np.linalg.norm(Jw[:, a] - Jw[:, b], axis=1) for k, (a, b) in BONES.items()}
    cv = {k: float(np.nanstd(v) / np.nanmean(v)) for k, v in L.items()}
    res["bone_cv_median"] = round(float(np.median(list(cv.values()))), 3)
    res["bone_cv_worst"] = dict(bone=max(cv, key=cv.get), cv=round(max(cv.values()), 3))
    res["lr_asym_max"] = round(max(abs(np.nanmean(L[a]) / np.nanmean(L[b]) - 1) for a, b in PAIRS), 3)
    res["forearm_over_torso"] = round(float(np.nanmean([np.nanmean(L["forearm_L"]), np.nanmean(L["forearm_R"])]) / Tm), 2)
    # smoothness at a common 25 fps
    g = np.arange(tw[0], tw[-1], 1 / 25)
    G = on_grid(Jw[:, pc.BODY], tw, g)
    if len(G) > 5:
        d2 = G[1:-1] - (G[:-2] + G[2:]) / 2
        res["jitter_torso_per_frame"] = round(float(np.sqrt(np.nanmean(d2 ** 2)) / Tm), 4)
    # depth share of arm motion
    sh = {"L": 5, "R": 6}
    shares = []
    for s, (a, e, w) in {"L": (5, 7, 9), "R": (6, 8, 10)}.items():
        for v in (Jw[:, e] - Jw[:, a], Jw[:, w] - Jw[:, e]):
            var = np.nanvar(v, axis=0)
            shares.append(var[2] / (var.sum() + 1e-12))
    res["depth_share_arms"] = round(float(np.mean(shares)), 2)
    # angles vs raw 2D
    kt = np.arange(len(kp2)) / kfps
    ang = {}
    for jn in pc.JOINTS:
        a3 = mean_angle(J, jn)
        a2 = a2d(kp2, jn)
        i3 = np.interp(kt, t, a3, left=np.nan, right=np.nan)
        mm = (kt >= t0) & (kt <= t1) & np.isfinite(i3) & np.isfinite(a2)
        r = float(np.corrcoef(i3[mm], a2[mm])[0, 1]) if mm.sum() > 10 else float("nan")
        ang[jn] = dict(r_vs_2d=round(r, 2), range_3d=[round(float(np.nanpercentile(a3[m], 2))), round(float(np.nanpercentile(a3[m], 98)))],
                       range_2d=[round(float(np.nanpercentile(a2[mm], 2))), round(float(np.nanpercentile(a2[mm], 98)))] if mm.any() else None)
    res["angles"] = ang
    ps = {}
    for jn in ("elbow", "shoulder", "hip", "knee"):
        row = {}
        for nm, sd in (("left", 0), ("right", 1)):
            b3 = mean_angle(Jw, jn, sd)
            row[nm] = [round(float(np.nanpercentile(b3, 2))), round(float(np.nanpercentile(b3, 98)))]
        ps[jn] = row
    res["per_side_range_3d"] = ps
    fps_m = len(tw) / (tw[-1] - tw[0] + 1e-9)
    pk, vl = cycles(mean_angle(Jw, primary), fps_m)
    res["cycles_3d"] = dict(primary=primary, peaks=pk, valleys=vl)
    return res


def pairwise(models, t0, t1):
    """How much do the 3D models agree with EACH OTHER (mean angle per joint on a 25 fps grid inside the set)?"""
    names = list(models)
    if len(names) < 2:
        return {}
    g = np.arange(t0, t1, 1 / 25)
    ser = {n: {jn: np.interp(g, t, mean_angle(J, jn), left=np.nan, right=np.nan) for jn in pc.JOINTS} for n, (J, t) in models.items()}
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            row = {}
            for jn in pc.JOINTS:
                x, y = ser[names[i]][jn], ser[names[j]][jn]
                m = np.isfinite(x) & np.isfinite(y)
                if m.sum() > 10:
                    row[jn] = dict(r=round(float(np.corrcoef(x[m], y[m])[0, 1]), 2), mean_abs_diff_deg=round(float(np.mean(np.abs(x[m] - y[m]))), 1))
            out[f"{names[i]} vs {names[j]}"] = row
    return out


def figures(models, kp2, kfps, t0, t1, tops, out, side_note=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kt = np.arange(len(kp2)) / kfps
    kp3 = np.concatenate([kp2, np.zeros(kp2.shape[:2] + (1,))], 2)
    fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, jn in zip(axs, pc.JOINTS):
        a2 = a2d(kp2, jn)
        ax.plot(kt, a2, c="k", lw=1.6, label="2D (raw RTMPose)")
        for c, (name, (J, t)) in zip(COL, models.items()):
            ax.plot(t, mean_angle(J, jn), c=c, lw=1.2, label=name)
        ax.axvspan(t0, t1, color="g", alpha=.07); ax.set_ylabel(f"{jn} (deg)"); ax.set_xlim(t0 - 2, t1 + 2); ax.set_ylim(0, 190)
    axs[0].legend(ncol=4, fontsize=8, loc="lower right"); axs[-1].set_xlabel("time (s)")
    fig.suptitle("joint angles: 2D vs each 3D model" + (f"\n{side_note}" if side_note else ""), fontsize=10); fig.tight_layout(); fig.savefig(out / "compare_angles.png", dpi=110); plt.close(fig)

    cols = [("2D image", None)] + [(n, m) for n, m in models.items()]
    fig, axs = plt.subplots(len(tops), 1 + 2 * len(models), figsize=(1.8 * (1 + 2 * len(models)), 2.6 * len(tops)))
    axs = np.atleast_2d(axs)
    def draw(ax, P, hx, vx, title=None):
        c0 = np.nanmean(P[[11, 12]], axis=0)
        S = (P - c0)
        for a, b in pc.LIMBS:
            col = "tab:blue" if (a in (5, 7, 9, 11, 13, 15) and b in (5, 7, 9, 11, 13, 15)) else ("tab:red" if (a in (6, 8, 10, 12, 14, 16) and b in (6, 8, 10, 12, 14, 16)) else "gray")
            ax.plot([S[a, hx], S[b, hx]], [S[a, vx], S[b, vx]], c=col, lw=2)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.invert_yaxis()
        if title: ax.set_title(title, fontsize=8)
    for r, tt in enumerate(tops):
        k = min(int(round(tt * kfps)), len(kp2) - 1)
        P2 = kp2[k]; sc = np.nanmedian(np.linalg.norm((P2[5] + P2[6]) / 2 - (P2[11] + P2[12]) / 2)) or 1
        draw(axs[r, 0], P2 / sc, 0, 1, "2D image" if r == 0 else None)
        axs[r, 0].set_ylabel(f"t={tt:.1f}s", fontsize=8)
        for c, (name, (J, t)) in enumerate(models.items()):
            i = int(np.argmin(np.abs(t - tt)))
            P = J[i] / (np.linalg.norm((J[i, 5] + J[i, 6]) / 2 - (J[i, 11] + J[i, 12]) / 2) or 1)
            ok = np.isfinite(P[5:]).all()
            for v, (hx, lab) in enumerate(((0, "front (x,y)"), (2, "side (z,y)"))):
                ax = axs[r, 1 + 2 * c + v]
                if ok:
                    draw(ax, P, hx, 1, f"{name[:18]}\n{lab}" if r == 0 else None)
                else:
                    ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "skeleton_views.png", dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="cmp3d")
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--set", type=int, default=1)
    ap.add_argument("--video", help="source video: also writes compare_overlay.mp4 (footage + 2D skeleton beside the angle chart with a moving cursor)")
    ap.add_argument("--overlay-pad", type=float, default=2.0, help="seconds shown before/after the set in the overlay video")
    ap.add_argument("--overlay-fps", type=float, default=25.0)
    ap.add_argument("--overlay-height", type=int, default=720)
    ap.add_argument("--side", default="auto", choices=["auto", "both", "left", "right"],
                    help="which limbs' angles to plot and score. auto: side-on camera -> the better-seen side only (the hidden limb is a guess)")
    ap.add_argument("--no-skeleton", action="store_true", help="overlay video: do not draw the 2D skeleton on the footage")
    a = ap.parse_args()
    out = pathlib.Path(a.dir)
    kp, sc, kfps, W, H = pc.load_keypoints(a.keypoints)
    S = json.load(open(a.sets))["sets"][a.set - 1]
    t0, t1 = S["summary"]["start_s"], S["summary"]["end_s"]
    primary = S["summary"].get("primary_joint") or "shoulder"
    global SIDE
    SIDE, side_note = choose_side(kp, sc, kfps, t0, t1, a.side)
    print(f"angles use: {side_note}")
    reps2d = S["summary"]["reps"]
    peaks = [r["peak_s"] for r in S["reps"]]
    mids = [(x + y) / 2 for x, y in zip(peaks[:-1], peaks[1:])]
    tops = sorted(peaks[1:4] + mids[1:4]) if len(peaks) >= 5 else list(np.linspace(t0, t1, 6))
    files = sorted(glob.glob(str(out / "pose3d_*.npz")))
    if not files:
        raise SystemExit(f"no pose3d_*.npz in {out}")
    models, report = {}, {}
    for f in files:
        d = pc.load_pose3d(f)
        models[d["name"]] = (d["joints"], d["t"])
        report[d["name"]] = score(d["joints"], d["t"], kp, kfps, t0, t1, primary)
    a2 = a2d(kp, primary)
    pk2, vl2 = cycles(a2[(np.arange(len(kp)) / kfps >= t0) & (np.arange(len(kp)) / kfps <= t1)], kfps)
    ref = dict(set_s=[round(t0, 1), round(t1, 1)], reps_2d=reps2d, primary=primary, raw_2d_cycles=dict(peaks=pk2, valleys=vl2))
    pw = pairwise(models, t0, t1)
    json.dump(dict(reference=ref, models=report, pairwise=pw), open(out / "report.json", "w"), indent=1)
    figures(models, kp, kfps, t0, t1, tops, out, side_note)
    lines = [f"set {a.set}: {t0:.1f}-{t1:.1f}s, 2D reps {reps2d}, primary joint {primary}; raw 2D cycles peaks/valleys {pk2}/{vl2}",
             f"angles use: {side_note}", ""]
    lines.append("| model | cover % | bone CV | L/R asym | jitter | depth share | cycles 3D (pk/vl) | elbow r vs 2D | shoulder r vs 2D |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for n, r in report.items():
        if "angles" not in r:
            lines.append(f"| {n} | {r.get('coverage_pct')} | - | - | - | - | - | - | - |"); continue
        lines.append(f"| {n} | {r['coverage_pct']} | {r['bone_cv_median']} (worst {r['bone_cv_worst']['bone']} {r['bone_cv_worst']['cv']}) | {r['lr_asym_max']} | "
                     f"{r.get('jitter_torso_per_frame')} | {r['depth_share_arms']} | {r['cycles_3d']['peaks']}/{r['cycles_3d']['valleys']} | "
                     f"{r['angles']['elbow']['r_vs_2d']} | {r['angles']['shoulder']['r_vs_2d']} |")
    for n, r in report.items():
        if "per_side_range_3d" in r:
            lines += ["", f"{n}: 3D angle range per side (2nd-98th percentile, deg). A big left/right gap = one limb is being guessed.",
                      "| joint | left | right |", "|---|---|---|"]
            lines += [f"| {jn} | {v['left']} | {v['right']} |" for jn, v in r["per_side_range_3d"].items()]
    for pair, row in pw.items():
        lines += ["", f"agreement between the 3D models: {pair}", "| joint | r | mean abs diff (deg) |", "|---|---|---|"]
        lines += [f"| {jn} | {v['r']} | {v['mean_abs_diff_deg']} |" for jn, v in row.items()]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}/report.json, report.md, compare_angles.png, skeleton_views.png")
    if a.video:
        import overlay_video
        p, (ts, te) = overlay_video.render(a.video, out / "compare_overlay.mp4", kp, kfps, (W, H), models, t0, t1, pad=a.overlay_pad,
                                           fps_out=a.overlay_fps, height=a.overlay_height, skeleton=not a.no_skeleton)
        print(f"wrote {p}  ({ts:.1f}-{te:.1f}s, footage left, angle chart right, black cursor = now)")


if __name__ == "__main__":
    main()
