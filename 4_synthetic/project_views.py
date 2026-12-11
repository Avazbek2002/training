#!/usr/bin/env python3
"""
project_views.py - project the synthetic 3D animations to 2D from several camera azimuths and record the 2D joint
angles over N reps (default 5).

For every animations/<exercise>/joints_<variant>_3reps.{npy,json}:
  1. rebuild an N-rep sequence (60 still frames, N copies of one rep, closing pause). Reps are identical by
     construction, so the rep is tiled; the script reports how well the source reps and the seam match.
  2. project the 17 COCO joints through a static pinhole camera at each azimuth (default 0,45,...,315).
  3. compute the elbow / shoulder / hip / knee angles in 2D with the SAME triplets as the real pipeline
     (pose3d_common.JOINTS), left, right and left/right mean, next to the true 3D angles.

Camera convention (world: Z up, metres; the athlete faces -Y, athlete's left is +X):
  azimuth   0 = camera in front of the athlete (sees the athlete's left on the image right)
  azimuth  90 = camera on the athlete's left side (left limbs nearest)
  azimuth 180 = camera behind
  azimuth 270 = camera on the athlete's right side (right limbs nearest)
  elevation > 0 puts the camera above the subject centre, looking down.
The camera is static, aimed at the middle of the motion's bounding box, and has no lens distortion.
Pixels: x right, y down, default frame 1080x1920 (portrait), focal length 1500 px.

Per variant it writes, in <out>/<exercise>/<variant>/:
    joints3d.npy      (T,17,3) the N-rep 3D sequence (metres)
    kp2d.npy          (A,T,17,2) float32 pixel keypoints, one slab per azimuth
    angles.csv        long format: azimuth_deg, frame, time_s, rep (-1 = pause), sw_ratio, 2D angles, 3D angles
    meta.json         fps, rep boundaries, camera, azimuths, checks
and <out>/summary.csv (one row per variant x azimuth, angle ranges 2D vs 3D) and optionally one PNG per variant.

Usage:
    python project_views.py                      # all animations in ./animations -> ./projections
    python project_views.py --reps 5 --plot
    python project_views.py --only muscleup pullup --azimuths 0,90,270
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# same triplets as pose3d_common.JOINTS (COCO-17 indices; the angle is at the middle point)
JOINTS = {"elbow": ((5, 7, 9), (6, 8, 10)), "shoulder": ((11, 5, 7), (12, 6, 8)),
          "hip": ((5, 11, 13), (6, 12, 14)), "knee": ((11, 13, 15), (12, 14, 16))}
ORDER = ("elbow", "shoulder", "hip", "knee")


def angle3(J, trip):
    """angle at trip[1], degrees. J: (T,K,D) with D = 2 or 3"""
    a, b, c = trip
    u, v = J[:, a] - J[:, b], J[:, c] - J[:, b]
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def angles(J):
    """-> {'<joint>_L', '<joint>_R', '<joint>'} (mean of the two sides), each (T,)"""
    out = {}
    for j in ORDER:
        L, R = (angle3(J, t) for t in JOINTS[j])
        out[j + "_L"], out[j + "_R"], out[j] = L, R, (L + R) / 2
    return out


# ---------------------------------------------------------------------------------------------------------- sequence
def build_sequence(J, meta, reps):
    """J: (T,17,3) source with 3 reps. Returns (J_N, rep_starts, rep_ends, checks)."""
    s, e = list(meta["rep_start_frames"]), list(meta["rep_end_frames"])
    if len(s) < 1 or len(s) != len(e):
        raise ValueError("rep_start_frames / rep_end_frames missing or inconsistent")
    k = len(s) // 2                                  # a middle rep is the template
    L = e[k] - s[k]
    rep = J[s[k]:e[k]]
    # how identical are the source reps and does the end of a rep meet the start of the next one?
    diffs = [float(np.abs(J[s[i]:s[i] + L] - rep).max()) if e[i] - s[i] == L else float("nan") for i in range(len(s))]
    seam = float(np.abs(J[e[k]] - J[s[k]]).max())
    head, tail = J[:s[0]], J[e[-1]:]
    seq = np.concatenate([head] + [rep] * reps + [tail], 0)
    starts = [len(head) + i * L for i in range(reps)]
    ends = [x + L for x in starts]
    return seq, starts, ends, {"template_rep": k, "rep_frames": L, "max_diff_between_source_reps_m": diffs,
                               "seam_gap_m": seam}


# ---------------------------------------------------------------------------------------------------------- camera
def camera_basis(az_deg, el_deg):
    """-> (direction from subject to camera, right, up, forward) as unit vectors, world frame"""
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])   # az 0 -> -Y (in front)
    f = -d
    r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return d, r, u, f


def project(J, az_deg, el_deg=0.0, dist=4.0, focal=1500.0, size=(1080, 1920), centre=None):
    """J (T,K,3) -> pixels (T,K,2). Static pinhole camera `dist` metres from `centre`."""
    if centre is None:
        flat = J.reshape(-1, 3)
        centre = (flat.min(0) + flat.max(0)) / 2
    d, r, u, f = camera_basis(az_deg, el_deg)
    cam = centre + dist * d
    P = J - cam
    depth = P @ f
    x = (P @ r) / depth * focal + size[0] / 2
    y = -(P @ u) / depth * focal + size[1] / 2
    return np.stack([x, y], -1), depth


def sw_ratio(K):
    """2D shoulder width / torso length; > 0.65 front or back view, < 0.4 side-on (the segmenter's rule)"""
    sh = np.linalg.norm(K[:, 5] - K[:, 6], axis=-1)
    tor = np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=-1)
    return sh / (tor + 1e-9)


# ---------------------------------------------------------------------------------------------------------- main
def process(npy, out_root, args, rows):
    meta = json.load(open(npy.with_suffix(".json")))
    exercise = npy.parent.name
    variant = meta.get("variant") or npy.stem.split("_")[1]
    J3 = np.load(npy).astype(np.float64)
    seq, starts, ends, checks = build_sequence(J3, meta, args.reps)
    T = len(seq)
    fps = meta.get("fps", 30)
    centre = (seq.reshape(-1, 3).min(0) + seq.reshape(-1, 3).max(0)) / 2
    rep_id = np.full(T, -1, int)
    for i, (a, b) in enumerate(zip(starts, ends)):
        rep_id[a:b] = i
    A3 = angles(seq)

    odir = out_root / exercise / variant
    odir.mkdir(parents=True, exist_ok=True)
    kp = np.zeros((len(args.azimuths), T, 17, 2), np.float32)
    cols = ["azimuth_deg", "frame", "time_s", "rep", "sw_ratio"]
    names2 = [f"{j}{s}_2d" for j in ORDER for s in ("_L", "_R", "")]
    names3 = [f"{j}{s}_3d" for j in ORDER for s in ("_L", "_R", "")]
    with open(odir / "angles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# 2D angles from projected COCO-17 keypoints (same triplets as the pipeline); 3D = true angle from the joints"])
        w.writerow(["# _L/_R = left/right side, no suffix = mean of both; azimuth 0 = front, 90 = athlete's left, 180 = back, 270 = right"])
        w.writerow(["# rep = -1 for the still frames before the first and after the last rep; elevation %.0f deg, distance %.1f m" % (args.elev, args.dist)])
        w.writerow(cols + names2 + names3)
        for ai, az in enumerate(args.azimuths):
            K, depth = project(seq, az, args.elev, args.dist, args.focal, args.size, centre)
            kp[ai] = K
            A2 = angles(np.concatenate([K, np.zeros((T, 17, 1))], 2))
            sw = sw_ratio(K)
            for t in range(T):
                w.writerow([f"{az:g}", t, f"{t / fps:.4f}", rep_id[t], f"{sw[t]:.3f}"]
                           + [f"{A2[n[:-3]][t]:.2f}" for n in names2] + [f"{A3[n[:-3]][t]:.2f}" for n in names3])
            row = {"exercise": exercise, "variant": variant, "azimuth_deg": f"{az:g}", "reps": args.reps,
                   "frames": T, "sw_ratio_median": f"{np.median(sw):.2f}", "min_depth_m": f"{depth.min():.2f}"}
            for j in ORDER:
                row[f"{j}_2d_min"], row[f"{j}_2d_max"] = f"{A2[j].min():.0f}", f"{A2[j].max():.0f}"
                row[f"{j}_3d_min"], row[f"{j}_3d_max"] = f"{A3[j].min():.0f}", f"{A3[j].max():.0f}"
                row[f"{j}_rmse_2d_vs_3d"] = f"{np.sqrt(np.mean((A2[j] - A3[j]) ** 2)):.1f}"
            rows.append(row)
    np.save(odir / "joints3d.npy", seq.astype(np.float32))
    np.save(odir / "kp2d.npy", kp)
    json.dump({"exercise": exercise, "variant": variant, "source": npy.name, "fps": fps, "frames": T, "reps": args.reps,
               "rep_start_frames": starts, "rep_end_frames": ends, "azimuths_deg": list(args.azimuths),
               "camera": {"elevation_deg": args.elev, "distance_m": args.dist, "focal_px": args.focal,
                          "image_size": list(args.size), "centre_xyz_m": [round(float(c), 3) for c in centre],
                          "convention": "azimuth 0 = in front, 90 = athlete's left, 180 = behind, 270 = athlete's right; "
                                        "athlete faces -Y; pixels x right, y down"},
               "joint_names": meta["joint_names"], "checks": checks}, open(odir / "meta.json", "w"), indent=1)
    if args.plot:
        plot(odir, exercise, variant, seq, kp, args, starts, ends, A3, fps)
    return checks


def plot(odir, exercise, variant, seq, kp, args, starts, ends, A3, fps):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = len(seq); t = np.arange(T) / fps
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    cm = plt.get_cmap("viridis")
    for ai, az in enumerate(args.azimuths):
        A2 = angles(np.concatenate([kp[ai].astype(float), np.zeros((T, 17, 1))], 2))
        for ax, j in zip(axs, ORDER):
            ax.plot(t, A2[j], color=cm(ai / max(1, len(args.azimuths) - 1)), lw=1, label=f"{az:g}°")
    for ax, j in zip(axs, ORDER):
        ax.plot(t, A3[j], "k--", lw=1.6, label="3D (true)")
        ax.set_ylabel(f"{j} (deg)"); ax.set_ylim(0, 185); ax.grid(alpha=.3)
        for a in starts:
            ax.axvline(a / fps, color="gray", lw=.5)
    axs[0].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"{exercise} / {variant}: 2D angle (mean of both sides) per camera azimuth, {args.reps} reps", y=0.995)
    fig.tight_layout(); fig.savefig(odir / "angles.png", dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anim", default=str(HERE / "animations"), help="folder with <exercise>/joints_<variant>_3reps.npy")
    ap.add_argument("--out", default=str(HERE / "projections"))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--azimuths", default="0,45,90,135,180,225,270,315")
    ap.add_argument("--elev", type=float, default=0.0, help="camera elevation above the subject centre, degrees")
    ap.add_argument("--dist", type=float, default=4.0, help="camera distance to the subject centre, metres")
    ap.add_argument("--focal", type=float, default=1500.0, help="focal length in pixels")
    ap.add_argument("--size", default="1080x1920", help="image size WxH")
    ap.add_argument("--only", nargs="*", help="only these exercise folders")
    ap.add_argument("--plot", action="store_true", help="one PNG of the angle curves per variant")
    args = ap.parse_args()
    args.azimuths = [float(a) for a in args.azimuths.split(",")]
    args.size = tuple(int(v) for v in args.size.lower().split("x"))
    anim, out = Path(args.anim), Path(args.out)
    files = sorted(anim.glob("*/joints_*_3reps.npy"))
    if args.only:
        files = [f for f in files if f.parent.name in args.only]
    if not files:
        sys.exit(f"no joints_*_3reps.npy under {anim}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        c = process(f, out, args, rows)
        print(f"{f.parent.name}/{f.stem.replace('joints_', '').replace('_3reps', ''):<12} rep={c['rep_frames']:>4} frames  "
              f"source-rep spread {np.nanmax(c['max_diff_between_source_reps_m']):.4f} m  seam gap {c['seam_gap_m']:.4f} m")
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{len(files)} variants x {len(args.azimuths)} azimuths -> {out}")


if __name__ == "__main__":
    main()
