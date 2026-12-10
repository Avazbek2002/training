"""SAM 3D Body on the athlete, frame by frame, prompted with the athlete's box from our own RTMPose track.

Normally you do not call this directly: run_sam3d_e2e.py does the setup checks, this step and the comparison.

    python run_sam3d_body.py --video muscle_ups.MOV --keypoints muscle_ups_physics/keypoints.npz --repo ~/sam-3d-body \
        --checkpoint <repo>/checkpoints/sam-3d-body-dinov3/model.ckpt --mhr <repo>/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt \
        --out muscle_ups_physics/cmp3d --t0 14.5 --t1 36.7

Joint mapping: the MHR keypoint layout is not documented where I could find it, so for each of the 12 body joints we (1) take the index
from the repo's metadata names if they can be read, else from a remembered layout, and (2) VERIFY it against your RTMPose keypoints by
comparing SAM 3D Body's own 2D projection of that index with the RTMPose joint. A joint whose index disagrees by more than 0.12 torso
lengths is re-assigned to the index that best matches RTMPose, and the script says so.
"""
import argparse, sys, pathlib, time, traceback
import numpy as np
import pose3d_common as pc

NAMES = {5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow", 8: "right_elbow", 9: "left_wrist", 10: "right_wrist",
         11: "left_hip", 12: "right_hip", 13: "left_knee", 14: "right_knee", 15: "left_ankle", 16: "right_ankle"}
FALLBACK = {5: 5, 6: 6, 7: 7, 8: 8, 9: 62, 10: 41, 11: 9, 12: 10, 13: 11, 14: 12, 15: 13, 16: 14}   # Goliath-style order, from memory
OK_ERR = 0.12                                                                                      # torso lengths


def name_map():
    """Index per COCO joint from the repo's metadata names, if they can be read."""
    try:
        import importlib, pkgutil, sam_3d_body.metadata as md
        for m in pkgutil.iter_modules(md.__path__):
            mod = importlib.import_module(f"sam_3d_body.metadata.{m.name}")
            for v in vars(mod).values():
                if isinstance(v, dict) and "keypoint_info" in v:
                    n2i = {d["name"]: i for i, d in v["keypoint_info"].items()}
                    if all(n in n2i for n in NAMES.values()):
                        return {c: int(n2i[n]) for c, n in NAMES.items()}, "repo metadata"
    except Exception as e:
        print("  (could not read keypoint names from the repo metadata:", type(e).__name__, ")")
    return dict(FALLBACK), "remembered layout"


def choose_mapping(samples, base, src):
    """samples: list of (sam2d (J,2), rtm (17,2)) in the same pixel frame. Returns (mapping, report lines)."""
    if not samples:
        return base, ["no 2D samples to verify the mapping with (using the " + src + " as is)"]
    torso = np.median([np.linalg.norm((r[5] + r[6]) / 2 - (r[11] + r[12]) / 2) for _, r in samples])
    S = np.stack([s for s, _ in samples]); R = np.stack([r for _, r in samples])          # (n,J,2), (n,17,2)
    J = S.shape[1]
    mapping, lines = {}, []
    for c, nm in NAMES.items():
        d_all = np.nanmedian(np.linalg.norm(S - R[:, c:c + 1], axis=2), axis=0) / torso        # (J,) error of every index vs this joint
        i0 = base[c]
        e0 = d_all[i0] if i0 < J else np.inf
        i1 = int(np.nanargmin(d_all))
        if e0 <= OK_ERR:
            mapping[c] = i0
        elif d_all[i1] <= 0.25:
            mapping[c] = i1
            lines.append(f"  {nm}: {src} index {i0} disagrees with RTMPose ({e0:.2f} torso) -> using index {i1} ({d_all[i1]:.2f})")
        else:
            mapping[c] = i0
            lines.append(f"  {nm}: NO index matches RTMPose well (best {d_all[i1]:.2f} torso): is pred_keypoints_2d in another pixel frame?")
    if not lines:
        lines = [f"  all 12 joints verified against RTMPose ({src} layout)"]
    return mapping, lines


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / (u + 1e-9)


def predict(est, rgb, box):
    try:
        outs = est.process_one_image(rgb, bboxes=box)
    except TypeError:                                                  # a version without the bboxes argument
        outs = est.process_one_image(rgb)
    if not outs:
        return None
    if len(outs) > 1 and "bbox" in outs[0]:
        outs = sorted(outs, key=lambda o: -iou(np.asarray(o["bbox"], float).reshape(-1), box[0]))
    return outs[0]


def athlete_box(k, W, H, pad=0.15):
    v = np.isfinite(k).all(1)
    if v.sum() < 6:
        return None
    x0, y0 = k[v].min(0); x1, y1 = k[v].max(0); p = pad * max(x1 - x0, y1 - y0)
    return np.array([[max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W), min(y1 + p, H)]], np.float32)


def smooth(J, t, sigma_s):
    from scipy.ndimage import gaussian_filter1d
    if sigma_s <= 0 or len(t) < 5:
        return J
    out = J.copy(); dt = float(np.median(np.diff(t)))
    for j in range(J.shape[1]):
        for d in range(3):
            y = J[:, j, d]; ok = np.isfinite(y)
            if ok.sum() < 3:
                continue
            f = np.interp(t, t[ok], y[ok])
            out[:, j, d] = gaussian_filter1d(f, sigma_s / dt, mode="nearest")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mhr", required=True)
    ap.add_argument("--out", default="cmp3d")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--max-height", type=int, default=1080, help="frames are downscaled to this height before the model (4K gains nothing)")
    ap.add_argument("--smooth", type=float, default=0.15, help="Gaussian smoothing in seconds (the model is per-frame, has no temporal memory); 0 = off")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import cv2
    sys.path.insert(0, str(pathlib.Path(a.repo).expanduser()))
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    t_load = time.time()
    model, cfg = load_sam_3d_body(checkpoint_path=str(pathlib.Path(a.checkpoint).expanduser()), device=a.device,
                                  mhr_path=str(pathlib.Path(a.mhr).expanduser()))
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    print(f"model loaded in {time.time() - t_load:.0f}s")

    kp, sc, kfps, W, H = pc.load_keypoints(a.keypoints)
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t1 = a.t1 if a.t1 is not None else cap.get(cv2.CAP_PROP_FRAME_COUNT) / vfps
    times = np.arange(a.t0, t1, 1.0 / a.fps)
    cur = int(round(a.t0 * vfps)); cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
    print(f"{len(times)} frames to process ({a.t0:.1f}-{t1:.1f}s at {a.fps:g} fps)")

    raw3, raw2, rtm_at = [], [], []
    done = fail = 0; t_start = time.time(); shown_err = False
    for n, t in enumerate(times):
        target = int(round(t * vfps))
        while cur < target:
            cap.grab(); cur += 1
        ok, img = cap.read(); cur += 1
        k = kp[min(int(round(t * kfps)), len(kp) - 1)]
        rtm_at.append(k)
        box = athlete_box(k, W, H)
        if not ok or box is None:
            raw3.append(None); raw2.append(None); continue
        s = min(1.0, a.max_height / img.shape[0])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        try:
            o = predict(est, cv2.cvtColor(small, cv2.COLOR_BGR2RGB), box * s)
        except Exception:
            fail += 1; o = None
            if not shown_err:
                print("first failure:\n" + traceback.format_exc()); shown_err = True
        if o is None:
            raw3.append(None); raw2.append(None); continue
        raw3.append(np.asarray(o["pred_keypoints_3d"], float))
        raw2.append(np.asarray(o["pred_keypoints_2d"], float) / s)           # back to original pixels
        done += 1
        if n % 20 == 0:
            el = time.time() - t_start
            print(f"  frame {n + 1}/{len(times)} (t={t:.1f}s) | {el / (n + 1):.2f}s/frame, ~{el / (n + 1) * (len(times) - n - 1):.0f}s left", flush=True)
    print(f"done: {done} frames, {fail} failed")
    if done == 0:
        sys.exit("no frame produced a result: see the first failure above")

    base, src = name_map()
    samples = [(raw2[i], rtm_at[i]) for i in range(len(times)) if raw2[i] is not None and np.isfinite(rtm_at[i][5:]).all()][:60]
    mapping, lines = choose_mapping(samples, base, src)
    print("joint mapping check:"); [print(l) for l in lines]

    J = np.full((len(times), 17, 3), np.nan)
    for i, k3 in enumerate(raw3):
        if k3 is None:
            continue
        for c, idx in mapping.items():
            J[i, c] = k3[idx]
    J = J - np.nanmean(J[:, [11, 12]], axis=1, keepdims=True)                # root-relative
    Jraw = J.copy()
    J = smooth(J, times, a.smooth)
    Jc, flipped = pc.orient3d(J, np.stack(rtm_at))
    Jr, _ = pc.orient3d(Jraw, np.stack(rtm_at))
    fa = np.nanmedian(np.linalg.norm(Jc[:, 7] - Jc[:, 9], axis=1))
    ta = np.nanmedian(np.linalg.norm((Jc[:, 5] + Jc[:, 6]) / 2 - (Jc[:, 11] + Jc[:, 12]) / 2, axis=1))
    print(f"coverage {100 * done / len(times):.0f}% | forearm/torso = {fa / ta:.2f} (a human is ~0.5-0.65: much else means a wrong wrist index) | y/z flipped: {flipped}")
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pc.save_pose3d(out / "pose3d_sam3dbody.npz", Jc, times, "SAM 3D Body (per frame, box-prompted)", joints_raw=Jr)
    print(f"wrote {out}/pose3d_sam3dbody.npz")


if __name__ == "__main__":
    main()
