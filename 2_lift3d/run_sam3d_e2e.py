"""Video -> sets/reps -> SAM 3D Body 3D -> comparison with the 2D angles AND with MotionAGFormer, in one command.

    python run_sam3d_e2e.py muscle_ups.MOV --out muscle_ups_physics --repo /home/jovyan/work/sam-3d-body

Steps (each skipped if its output exists; --redo recomputes the 3D model):
  0. preflight: repo cloned, importable, checkpoint + MHR asset present (--download fetches them from Hugging Face)
  1. session_segmenter.py  video -> <out>/keypoints.npz, sets.json            (reused if they exist)
  2. run_sam3d_body.py     -> <out>/cmp3d/pose3d_sam3dbody.npz                  (the set +- --pad seconds)
  3. compare_3d.py         -> <out>/cmp3d/report.md + figures, with every pose3d_*.npz found there (MotionAGFormer included)
"""
import argparse, json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
# session_segmenter.py lives in the core-pipeline folder: next to this file, or in ../1_core_pipeline
CORE = next((p for p in (HERE, HERE.parent / "1_core_pipeline") if (p / "session_segmenter.py").exists()), None)
if CORE is None:
    raise SystemExit("session_segmenter.py not found next to this script or in ../1_core_pipeline")
HF_REPO = "facebook/sam-3d-body-dinov3"


def run(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    if subprocess.run([str(c) for c in cmd]).returncode:
        sys.exit(f"step failed: {' '.join(str(c) for c in cmd[:3])} ...")


def preflight(repo, ckpt_dir, download):
    repo = pathlib.Path(repo).expanduser()
    ck, mhr = ckpt_dir / "model.ckpt", ckpt_dir / "assets" / "mhr_model.pt"
    if not repo.exists():
        sys.exit(f"repo not found: {repo}\n  git clone https://github.com/facebookresearch/sam-3d-body {repo}\n"
                 "  then set up its Python environment as in its INSTALL.md")
    if not (ck.exists() and mhr.exists()):
        if not download:
            sys.exit(f"checkpoint files missing in {ckpt_dir}\n"
                     f"  1) request access (gated): https://huggingface.co/{HF_REPO}  and accept the licence\n"
                     f"  2) pip install 'huggingface_hub[cli]'  &&  hf auth login   (or huggingface-cli login)\n"
                     f"  3) hf download {HF_REPO} --local-dir {ckpt_dir}\n"
                     "  or re-run this script with --download once you have access")
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=HF_REPO, local_dir=str(ckpt_dir))
        except Exception as e:
            sys.exit(f"download failed ({type(e).__name__}: {e})\n  the repo is gated: request access on the model page, then log in "
                     "with `hf auth login` (or set HF_TOKEN) and retry")
        if not (ck.exists() and mhr.exists()):
            sys.exit(f"download finished but {ck} / {mhr} are not there: check the folder layout")
    chk = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, r'{repo}'); import sam_3d_body"], capture_output=True, text=True)
    if chk.returncode:
        sys.exit("`import sam_3d_body` fails in this Python environment:\n" + chk.stderr[-900:] +
                 "\n  its dependencies (see INSTALL.md in the repo; commonly detectron2 and MoGe) are not installed in this environment")
    print("preflight OK: repo, checkpoint, MHR asset and import all fine")
    return ck, mhr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="muscle_ups_physics")
    ap.add_argument("--repo", required=True, help="cloned sam-3d-body repo")
    ap.add_argument("--ckpt-dir", default=None, help="folder with model.ckpt and assets/mhr_model.pt (default <repo>/checkpoints/sam-3d-body-dinov3)")
    ap.add_argument("--download", action="store_true", help="fetch the checkpoint from Hugging Face if missing (needs access + login)")
    ap.add_argument("--set", type=int, default=1)
    ap.add_argument("--pad", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--smooth", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-overlay", action="store_true", help="skip the footage + angle-chart video")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    repo = pathlib.Path(a.repo).expanduser()
    ckpt_dir = pathlib.Path(a.ckpt_dir).expanduser() if a.ckpt_dir else repo / "checkpoints" / "sam-3d-body-dinov3"
    cmp = out / "cmp3d"; p3d = cmp / "pose3d_sam3dbody.npz"
    kp, sets = out / "keypoints.npz", out / "sets.json"
    py = sys.executable

    need_model = a.redo or not p3d.exists()
    if need_model:
        ck, mhr = preflight(repo, ckpt_dir, a.download)
    # --redo redoes the 3D model only. The segmenter (2D pose) is run here only if its output is missing: this script usually runs
    # in the sam3d env, which may not have the 2D pose packages; run_3d_e2e.py --redo is the one that recomputes the segmenter.
    if not (kp.exists() and sets.exists()):
        run([py, CORE / "session_segmenter.py", a.video, "--out", out, "--overlay", "none"] if not kp.exists()
            else [py, CORE / "session_segmenter.py", "--keypoints", kp, "--out", out, "--overlay", "none"])
    S = json.load(open(sets))["sets"]
    if not S or a.set > len(S):
        sys.exit("no such set detected: nothing to lift")
    s = S[a.set - 1]["summary"]
    t0, t1 = max(0.0, s["start_s"] - a.pad), s["end_s"] + a.pad
    print(f"\nset {a.set}: {s['start_s']:.1f}-{s['end_s']:.1f}s, {s['reps']} reps -> 3D on {t0:.1f}-{t1:.1f}s")
    if need_model:
        run([py, HERE / "run_sam3d_body.py", "--video", a.video, "--keypoints", kp, "--repo", repo, "--checkpoint", ck, "--mhr", mhr,
             "--out", cmp, "--t0", round(t0, 2), "--t1", round(t1, 2), "--fps", a.fps, "--smooth", a.smooth, "--device", a.device])
    else:
        print(f"step 2 skipped: {p3d} exists (use --redo)")
    run([py, HERE / "compare_3d.py", "--dir", cmp, "--keypoints", kp, "--sets", sets, "--set", a.set]
        + ([] if a.no_overlay else ["--video", a.video]))
    print(f"\nDone. Send me: {cmp}/report.md, {cmp}/compare_angles.png, {cmp}/skeleton_views.png"
          + ('' if a.no_overlay else f", and watch {cmp}/compare_overlay.mp4"))


if __name__ == "__main__":
    main()
