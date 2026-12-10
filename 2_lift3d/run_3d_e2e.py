"""Video -> sets/reps/tempo -> MotionAGFormer 3D -> comparison with the 2D angles, in one command.

    python run_3d_e2e.py muscle_ups.MOV --out muscle_ups_physics \
        --repo /home/jovyan/work/MotionAGFormer --ckpt /home/jovyan/work/MotionAGFormer/checkpoint/motionagformer-b-h36m.pth.tr

Steps (each is skipped if its output already exists, unless --redo):
  1. session_segmenter.py  video -> <out>/keypoints.npz, sets.json, angles/tempo charts
  2. run_motionagformer.py keypoints -> <out>/cmp3d/pose3d_motionagformer.npz   (the set +- --pad seconds)
  3. compare_3d.py         -> <out>/cmp3d/report.md, compare_angles.png, skeleton_views.png
"""
import argparse, json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
# session_segmenter.py lives in the core-pipeline folder: next to this file, or in ../1_core_pipeline
CORE = next((p for p in (HERE, HERE.parent / "1_core_pipeline") if (p / "session_segmenter.py").exists()), None)
if CORE is None:
    raise SystemExit("session_segmenter.py not found next to this script or in ../1_core_pipeline")


def run(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode:
        sys.exit(f"step failed (exit {r.returncode}): {' '.join(str(c) for c in cmd[:3])} ...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="muscle_ups_physics")
    ap.add_argument("--repo", required=True, help="cloned MotionAGFormer repo")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", type=int, default=1, help="which detected set to analyse in 3D")
    ap.add_argument("--pad", type=float, default=3.0, help="seconds of context before/after the set")
    ap.add_argument("--person-height", type=float, default=1.3, help="input rescaling for the lifter (0 = plain normalisation)")
    ap.add_argument("--redo", action="store_true", help="recompute every step")
    ap.add_argument("--no-overlay", action="store_true", help="skip the footage + angle-chart video")
    ap.add_argument("--device", default="cuda", help="device for the 3D model")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    kp, sets = out / "keypoints.npz", out / "sets.json"
    py = sys.executable

    if a.redo or not (kp.exists() and sets.exists()):
        cmd = [py, CORE / "session_segmenter.py", a.video, "--out", out, "--overlay", "none"]
        if kp.exists() and not a.redo:
            cmd = [py, CORE / "session_segmenter.py", "--keypoints", kp, "--out", out, "--overlay", "none"]
        run(cmd)
    else:
        print(f"step 1 skipped: {kp} and {sets} exist (use --redo to recompute)")
    S = json.load(open(sets))["sets"]
    if not S:
        sys.exit("no set was detected in this video, nothing to lift")
    if a.set > len(S):
        sys.exit(f"only {len(S)} set(s) detected")
    s = S[a.set - 1]["summary"]
    t0, t1 = max(0.0, s["start_s"] - a.pad), s["end_s"] + a.pad
    print(f"\nset {a.set}: {s['start_s']:.1f}-{s['end_s']:.1f}s, {s['reps']} reps -> 3D on {t0:.1f}-{t1:.1f}s")

    cmp = out / "cmp3d"
    p3d = cmp / "pose3d_motionagformer.npz"
    if a.redo or not p3d.exists():
        run([py, HERE / "run_motionagformer.py", "--keypoints", kp, "--repo", a.repo, "--ckpt", a.ckpt, "--out", cmp,
             "--t0", round(t0, 2), "--t1", round(t1, 2), "--device", a.device,
             "--person-height", a.person_height])
    else:
        print(f"step 2 skipped: {p3d} exists")
    run([py, HERE / "compare_3d.py", "--dir", cmp, "--keypoints", kp, "--sets", sets, "--set", a.set]
        + ([] if a.no_overlay else ["--video", a.video]))
    print(f"\nDone. Send me: {cmp}/report.md, {cmp}/compare_angles.png, {cmp}/skeleton_views.png"
          + ('' if a.no_overlay else f", and watch {cmp}/compare_overlay.mp4"))


if __name__ == "__main__":
    main()
