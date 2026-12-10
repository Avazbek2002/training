#!/usr/bin/env python3
"""
select_frames.py - pick the frames worth labelling by hand.

  folder of .mov  ->  ffmpeg normalise  ->  RTMPose + ViTPose (each with flip TTA)
  ->  per-frame, per-joint disagreement  ->  two sets of frames:
        B "hard"   : the frames where the models / TTA views disagree most
        A "random" : uniform over frames where an athlete is present, ignoring disagreement
                     (this is your representative set AND your audit of errors the models
                      agree on; never merge A and B when you report accuracy)

Disagreement for a joint, as a fraction of body size (bbox diagonal of the athlete):
  between : largest distance between the models' fused keypoints for that joint
  tta     : spread of the flip/scale views inside one model (stored by hspu_pipeline TTA)
  vis     : if some models see the joint (score > --conf) and others do not
  frame score = the worst joint (nose, shoulders, elbows, wrists, hips, knees, ankles), so a
                single badly placed joint is enough to make a frame 'hard'

Outputs (in --out):
  frames/*.jpg        the clean frames to label (no drawing on them)
  candidates.json     per frame: both models' keypoints + scores, per-joint disagreement
  selection.csv       one row per frame (id, set, video, time, score, flagged joints)
  preview/*.jpg       overlays (red = model 1, blue = model 2, ring = flagged joint);
                      for eyeballing only. Never feed previews to a model.
  selection_summary.json   parameters + score statistics (reproducibility)
  work/<video>/       prepared video + per-model pose cache (re-runs resume from here)

Coordinates in candidates.json are pixels of frames/<image> (after the letterbox crop;
`crop` is stored so you can map back to the prepared video).

Needs hspu_pipeline.py in the same folder, plus its requirements (rtmlib, onnxruntime,
torch, torchvision, transformers, opencv, scipy, ffmpeg or imageio-ffmpeg).

Usage:
  python select_frames.py ./videos --out ./selection --device cuda
  python select_frames.py ./videos --out ./selection --n-hard 40 --n-random 40 --sample-fps 5
"""
import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import hspu_pipeline as hp

JOINTS = {0: "nose", 5: "l_shoulder", 6: "r_shoulder", 7: "l_elbow", 8: "r_elbow", 9: "l_wrist",
          10: "r_wrist", 11: "l_hip", 12: "r_hip", 13: "l_knee", 14: "r_knee", 15: "l_ankle",
          16: "r_ankle"}
KEY = list(JOINTS)
KEY_NAMES = [JOINTS[i] for i in KEY]
COLORS = [(40, 40, 230), (230, 120, 20), (40, 190, 40), (0, 200, 220)]   # BGR, one per model
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


# ----------------------------------------------------------------------------
# 1. pose for every sampled frame, cached per video and per model
# ----------------------------------------------------------------------------
def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def process_video(src, work_root, bodies, views, sample_fps, conf, orientation, uid=None, prepared=None):
    """Returns dict(info, P[M,T,17,2], S[M,T,17], U[M,T,17]) for one video."""
    src = Path(src)
    uid = uid or _slug(src.stem)
    wd = Path(work_root) / uid
    wd.mkdir(parents=True, exist_ok=True)
    prepared = prepared or hp.prepare_video(src, wd)
    fps = hp.video_fps(prepared)
    stride = max(1, int(round(fps / sample_fps)))
    crop = hp.detect_crop(prepared)
    W, H = crop[2] - crop[0], crop[3] - crop[1]
    P, S, U = [], [], []
    for name, body in bodies.items():
        key = f"{name}|stride={stride}|views={len(views)}|orient={orientation}|conf={conf}|crop={crop}"
        cache = wd / f"pose_{_slug(name)}.npz"
        if cache.exists() and cache.stat().st_mtime >= Path(prepared).stat().st_mtime:
            d = np.load(cache, allow_pickle=False)
            if str(d["key"]) == key:
                print(f"  [{src.name}] {name}: cached")
                P.append(d["kp"]); S.append(d["sc"]); U.append(d["unc"])
                continue
        print(f"  [{src.name}] {name}: running pose (every {stride}th frame, ~{fps / stride:.1f} fps)")
        kp, sc, used, ref, unc = hp.run_pose(prepared, crop, stride, 0, body, orientation, conf,
                                             True, views)
        np.savez(cache, kp=kp, sc=sc, unc=unc, key=key)
        P.append(kp); S.append(sc); U.append(unc)
    T = min(len(p) for p in P)
    info = dict(src=str(src), stem=uid, prepared=str(prepared), fps=float(fps),
                stride=stride, crop=list(map(int, crop)), W=int(W), H=int(H), T=int(T),
                sample_fps=float(fps / stride))
    return dict(info=info, P=np.stack([p[:T] for p in P]).astype(np.float64),
                S=np.stack([s[:T] for s in S]).astype(np.float64),
                U=np.stack([u[:T] for u in U]).astype(np.float64))


# ----------------------------------------------------------------------------
# 2. disagreement
# ----------------------------------------------------------------------------
def disagreement(P, S, U, conf, H, vis_penalty=0.15, min_size_frac=0.2):
    """P[M,T,17,2], S[M,T,17], U[M,T,17] (TTA spread, px; NaN without TTA).
    Returns per-frame dict: score[T], d[T,13], between[T,13], tta[T,13], eligible[T],
    size[T], inverted[T], vis[M,T,13]. Distances are fractions of body size."""
    M, T = S.shape[:2]
    vis = (S > conf) & np.isfinite(P).all(-1)                    # M,T,17
    pts = np.where(vis[..., None], P, np.nan).transpose(1, 0, 2, 3).reshape(T, -1, 2)
    nvis = np.isfinite(pts[..., 0]).sum(1)
    ext = np.nanmax(np.where(np.isfinite(pts), pts, -np.inf), 1) - \
        np.nanmin(np.where(np.isfinite(pts), pts, np.inf), 1)
    size = np.hypot(ext[:, 0], ext[:, 1])
    size[nvis < 5] = np.nan
    # between-model: largest pairwise distance among models that see the joint
    between = np.full((T, 17), np.nan)
    for i in range(M):
        for j in range(i + 1, M):
            both = vis[i] & vis[j]
            dist = np.where(both, np.linalg.norm(P[i] - P[j], axis=-1), np.nan)
            between = np.fmax(between, dist)
    tta = np.nanmax(np.where(vis & np.isfinite(U), U, np.nan), axis=0)          # T,17
    sz = size[:, None]
    between, tta = between / sz, tta / sz
    mismatch = (vis.any(0) & ~vis.all(0)).astype(float)
    mismatch[mismatch == 0] = np.nan
    d_all = np.fmax(np.fmax(between, tta), mismatch * vis_penalty)
    d = np.nan_to_num(d_all[:, KEY], nan=0.0)
    score = d.max(1)
    model_ok = ((S > conf) & np.isfinite(P).all(-1)).sum(2) >= 5                 # M,T
    eligible = model_ok.any(0) & np.isfinite(size) & (size >= min_size_frac * H)
    inv = np.zeros(T, bool)
    for t in range(T):
        for m in range(M):
            if hp.inverted_ok(P[m, t], S[m, t], conf) is True:
                inv[t] = True
    return dict(score=np.where(eligible, score, np.nan), d=d, between=between[:, KEY], tta=tta[:, KEY],
                eligible=eligible, size=size, inverted=inv, vis=vis[:, :, KEY])


# ----------------------------------------------------------------------------
# 3. choosing frames
# ----------------------------------------------------------------------------
def _spaced(cands, k, min_gap_s, per_video_cap, taken):
    """Greedy pick from an ordered candidate list [(video_idx, t, t_s)], keeping >= min_gap_s
    between picks in the same video (including `taken`) and <= per_video_cap per video."""
    chosen, per = [], {}
    near = lambda v, ts: any(v == v2 and abs(ts - t2) < min_gap_s for v2, t2 in taken + [(c[0], c[2]) for c in chosen])
    for v, t, ts in cands:
        if len(chosen) >= k:
            break
        if per.get(v, 0) >= per_video_cap or near(v, ts):
            continue
        chosen.append((v, t, ts))
        per[v] = per.get(v, 0) + 1
    return chosen


def select_sets(results, dis, n_hard, n_random, min_gap_s, per_video_cap, min_score, inv_frac, seed):
    rng = np.random.default_rng(seed)
    hard_pool = []
    for v, (r, d) in enumerate(zip(results, dis)):
        sp = r["info"]["sample_fps"]
        for t in np.where(d["eligible"] & (d["score"] >= min_score))[0]:
            hard_pool.append((float(d["score"][t]), v, int(t), t / sp))
    hard_pool.sort(key=lambda z: -z[0])
    hard = _spaced([(v, t, ts) for _, v, t, ts in hard_pool], n_hard, min_gap_s, per_video_cap, [])
    taken = [(v, ts) for v, t, ts in hard]
    inv_pool, other_pool = [], []
    for v, (r, d) in enumerate(zip(results, dis)):
        sp = r["info"]["sample_fps"]
        for t in np.where(d["eligible"])[0]:
            (inv_pool if d["inverted"][t] else other_pool).append((v, int(t), t / sp))
    rng.shuffle(inv_pool)
    rng.shuffle(other_pool)
    n_inv = int(round(n_random * inv_frac))
    rand = _spaced(inv_pool, n_inv, min_gap_s, per_video_cap, taken)
    rand += _spaced(other_pool, n_random - len(rand), min_gap_s, per_video_cap,
                    taken + [(v, ts) for v, t, ts in rand])
    if len(rand) < n_random:                       # top up from whichever pool still has frames
        rest = [c for c in inv_pool + other_pool if (c[0], c[1]) not in {(v, t) for v, t, _ in rand}]
        rng.shuffle(rest)
        rand += _spaced(rest, n_random - len(rand), min_gap_s, per_video_cap,
                        taken + [(v, ts) for v, t, ts in rand])
    return hard, rand


# ----------------------------------------------------------------------------
# 4. writing outputs
# ----------------------------------------------------------------------------
def _entry(set_id, n, v, t, res, d, model_names, flag_thr):
    info = res["info"]
    ts = t / info["sample_fps"]
    joints = {}
    for ji, (cid, name) in enumerate(zip(KEY, KEY_NAMES)):
        joints[name] = dict(
            disagreement=round(float(d["d"][t, ji]), 4),
            between_models=None if not np.isfinite(d["between"][t, ji]) else round(float(d["between"][t, ji]), 4),
            tta_spread=None if not np.isfinite(d["tta"][t, ji]) else round(float(d["tta"][t, ji]), 4),
            models={mn: dict(xy=[round(float(res["P"][m, t, cid, 0]), 1), round(float(res["P"][m, t, cid, 1]), 1)],
                             score=round(float(res["S"][m, t, cid]), 3))
                    for m, mn in enumerate(model_names)})
    flagged = [n_ for n_, j in joints.items() if j["disagreement"] >= flag_thr]
    return dict(id=f"{set_id}{n:03d}", set=set_id, video=info["stem"], source=info["src"],
                prepared=info["prepared"], frame_index=int(t * info["stride"]), t_s=round(ts, 3),
                width=info["W"], height=info["H"], crop=info["crop"],
                score=round(float(d["score"][t]), 4) if np.isfinite(d["score"][t]) else None,
                inverted=bool(d["inverted"][t]), body_size_px=round(float(d["size"][t]), 1),
                flagged_joints=flagged, joints=joints,
                selection="highest model disagreement" if set_id == "B" else "random among athlete-present frames")


def save_frames(entries, results, out_dir, model_names, flag_thr):
    fr, pv = Path(out_dir) / "frames", Path(out_dir) / "preview"
    fr.mkdir(parents=True, exist_ok=True)
    pv.mkdir(parents=True, exist_ok=True)
    by_video = {}
    for e in entries:
        by_video.setdefault(e["video"], []).append(e)
    for v_entries in by_video.values():
        res = next(r for r in results if r["info"]["stem"] == v_entries[0]["video"])
        info = res["info"]
        want = {int(round(e["frame_index"] / info["stride"])): e for e in v_entries}
        for t, frame in hp.iter_frames(info["prepared"], tuple(info["crop"]), info["stride"], 0):
            if t in want:
                e = want.pop(t)
                name = f"{e['id']}_{e['video']}_{e['t_s']:08.2f}s.jpg"
                cv2.imwrite(str(fr / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                e["image"] = f"frames/{name}"
                ov = frame.copy()
                r_ = max(3, int(min(ov.shape[:2]) / 120))
                for jn, j in e["joints"].items():
                    for m, mn in enumerate(model_names):
                        x, y = j["models"][mn]["xy"]
                        if np.isfinite(x) and j["models"][mn]["score"] > 0.3:
                            cv2.circle(ov, (int(x), int(y)), r_, COLORS[m % 4], -1)
                    if j["disagreement"] >= flag_thr:
                        x, y = j["models"][model_names[0]]["xy"]
                        if np.isfinite(x):
                            cv2.circle(ov, (int(x), int(y)), r_ * 3, (255, 255, 255), 2)
                cv2.putText(ov, f"{e['id']} score {e['score']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)
                for i, mn in enumerate(model_names):
                    cv2.putText(ov, mn, (8, 46 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[i % 4], 2)
                cv2.imwrite(str(pv / name), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not want:
                break
        for e in want.values():
            print(f"WARNING: could not re-read frame for {e['id']} ({e['video']} t={e['t_s']}s)")


def write_outputs(out_dir, entries, results, dis, model_names, opts, hard, rand, skipped=()):
    out = Path(out_dir)
    with open(out / "candidates.json", "w") as f:
        json.dump(dict(models=model_names, joints=KEY_NAMES, coords="pixels of frames/<image>",
                       frames=entries), f, indent=1)
    with open(out / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "set", "video", "t_s", "frame_index", "image", "score", "inverted",
                    "n_flagged", "flagged_joints"])
        for e in entries:
            w.writerow([e["id"], e["set"], e["video"], e["t_s"], e["frame_index"], e.get("image", ""),
                        e["score"], int(e["inverted"]), len(e["flagged_joints"]),
                        ";".join(e["flagged_joints"])])
    allscore = np.concatenate([d["score"][d["eligible"]] for d in dis]) if dis else np.array([])
    summ = dict(models=model_names, params={k: v for k, v in vars(opts).items() if not k.startswith("_")},
                videos=[dict(**r["info"], eligible_frames=int(d["eligible"].sum()),
                             inverted_frames=int((d["inverted"] & d["eligible"]).sum()))
                        for r, d in zip(results, dis)],
                score_quantiles={q: round(float(np.quantile(allscore, q / 100)), 4)
                                 for q in (50, 75, 90, 95, 99)} if len(allscore) else {},
                skipped=list(skipped), n_hard=len(hard), n_random=len(rand),
                hard_inverted=sum(e["inverted"] for e in entries if e["set"] == "B"),
                random_inverted=sum(e["inverted"] for e in entries if e["set"] == "A"))
    with open(out / "selection_summary.json", "w") as f:
        json.dump(summ, f, indent=1)
    return summ


def run_selection(videos, out_dir, bodies, opts):
    """bodies: {model_name: callable(img_bgr) -> (kp[N,17,2], sc[N,17])}"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_names = list(bodies)
    views = hp.tta_views(opts.tta_flip, opts.tta_scales)
    print(f"{len(videos)} video(s), models: {model_names}, TTA views per model: {1 + len(views)}")
    results, dis, skipped, seen = [], [], [], set()
    # transcode the next videos in the background (ffmpeg / VideoToolbox) while the models work on the current one
    uids, pool, futs = [], ThreadPoolExecutor(max_workers=max(1, getattr(opts, "prepare_jobs", 2))), []
    for src in videos:
        uid, n = _slug(Path(src).stem), 2
        while uid in seen:
            uid = f"{_slug(Path(src).stem)}_{n}"
            n += 1
        seen.add(uid)
        uids.append(uid)
        wd = out / "work" / uid
        wd.mkdir(parents=True, exist_ok=True)
        futs.append(pool.submit(hp.prepare_video, src, wd, None, False, getattr(opts, "hwaccel", True)))
    for src, uid, fut in zip(videos, uids, futs):
        try:
            r = process_video(src, out / "work", bodies, views, opts.sample_fps, opts.conf,
                              opts.orientation, uid, fut.result())
            d = disagreement(r["P"], r["S"], r["U"], opts.conf, r["info"]["H"], opts.vis_penalty)
        except (SystemExit, Exception) as e:       # one unreadable file must not stop the batch
            msg = " ".join(str(e).strip().splitlines()[-2:])[:200] or type(e).__name__
            print(f"  !! SKIPPED {Path(src).name}: {msg}")
            skipped.append(dict(file=str(src), reason=msg))
            continue
        print(f"  {Path(src).name}: {r['info']['T']} sampled frames, athlete in {int(d['eligible'].sum())}, "
              f"inverted in {int((d['eligible'] & d['inverted']).sum())}")
        results.append(r)
        dis.append(d)
    pool.shutdown(wait=False)
    if not results:
        sys.exit("no video could be processed")
    hard, rand = select_sets(results, dis, opts.n_hard, opts.n_random, opts.min_gap, opts.per_video_cap,
                             opts.min_score, opts.a_inverted_frac, opts.seed)
    entries = [_entry("B", i + 1, v, t, results[v], dis[v], model_names, opts.flag_thr)
               for i, (v, t, _) in enumerate(hard)]
    entries += [_entry("A", i + 1, v, t, results[v], dis[v], model_names, opts.flag_thr)
                for i, (v, t, _) in enumerate(rand)]
    save_frames(entries, results, out, model_names, opts.flag_thr)
    summ = write_outputs(out, entries, results, dis, model_names, opts, hard, rand, skipped)
    print(f"\nscore quantiles over athlete-present frames (fraction of body size): {summ['score_quantiles']}")
    print(f"hard set B: {len(hard)} frames ({summ['hard_inverted']} inverted)"
          + ("" if len(hard) == opts.n_hard else f"  <- fewer than requested: only these reached "
             f"--min-score {opts.min_score}"))
    print(f"random set A: {len(rand)} frames ({summ['random_inverted']} inverted)")
    cnt = {}
    for e in entries:
        if e["set"] == "B":
            for j in e["flagged_joints"]:
                cnt[j] = cnt.get(j, 0) + 1
    if cnt:
        print("joints flagged most often in B: " + ", ".join(f"{j} {n}" for j, n in sorted(cnt.items(), key=lambda z: -z[1])[:6]))
    if skipped:
        print(f"\n{len(skipped)} file(s) SKIPPED (listed in selection_summary.json):")
        for sk in skipped:
            print(f"  {sk['file']}: {sk['reason']}")
    print(f"wrote {out}/frames, candidates.json, selection.csv, preview/")
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with your training videos (.mov etc., searched recursively)")
    ap.add_argument("--out", default="selection")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (mps = Apple GPU/Neural Engine)")
    ap.add_argument("--prepare-jobs", type=int, default=2, help="videos transcoded in parallel with the pose work")
    ap.add_argument("--no-hwaccel", action="store_true", help="do not use macOS VideoToolbox for ffmpeg")
    ap.add_argument("--backends", default="rtmpose,vitpose", help="comma list of rtmpose,vitpose")
    ap.add_argument("--mode", default="balanced", choices=["performance", "balanced", "lightweight"])
    ap.add_argument("--vitpose-model", default="usyd-community/vitpose-base-simple")
    ap.add_argument("--orientation", default="both", choices=["both", "orig", "rot"])
    ap.add_argument("--tta-flip", action=argparse.BooleanOptionalAction, default=True,
                    help="fuse a mirrored pass inside each model (default on; --no-tta-flip to disable)")
    ap.add_argument("--tta-scales", default="1.0", help="extra scales for TTA, e.g. 1.0,1.25")
    ap.add_argument("--sample-fps", type=float, default=5.0,
                    help="frames per second to analyse; neighbouring frames are near-duplicates anyway")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--n-hard", type=int, default=40)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--min-gap", type=float, default=1.0, help="min seconds between picks in one video")
    ap.add_argument("--per-video-cap", type=int, default=10, help="max picks per video per set")
    ap.add_argument("--min-score", type=float, default=0.05,
                    help="hard frames need score >= this (fraction of body size)")
    ap.add_argument("--flag-thr", type=float, default=0.05,
                    help="a joint counts as 'flagged' above this disagreement (fraction of body size)")
    ap.add_argument("--vis-penalty", type=float, default=0.15,
                    help="disagreement assigned when some models see a joint and others do not")
    ap.add_argument("--a-inverted-frac", type=float, default=0.7,
                    help="share of random set A drawn from inverted frames (if enough exist)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    folder = Path(a.folder)
    videos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXT
                    and "prepared" not in p.name)
    if not videos:
        sys.exit(f"no videos found in {folder}")
    names = [b.strip() for b in a.backends.split(",") if b.strip()]
    if len(names) < 2:
        print("WARNING: one model only, so disagreement comes from TTA spread alone.")
    a.device = hp.resolve_device(a.device)
    hp.setup_threads()
    hp.describe_hardware(a.device)
    bodies = {}
    for n in names:
        if n not in ("rtmpose", "vitpose"):
            sys.exit(f"unknown backend {n} (rtmpose, vitpose)")
        body, label = hp.make_backend(SimpleNamespace(backend=n, vitpose_model=a.vitpose_model,
                                                      mode=a.mode, device=a.device))
        bodies[label] = body
    opts = SimpleNamespace(tta_flip=a.tta_flip, tta_scales=[float(x) for x in a.tta_scales.split(",") if x.strip()],
                           sample_fps=a.sample_fps, conf=a.conf, orientation=a.orientation, n_hard=a.n_hard,
                           n_random=a.n_random, min_gap=a.min_gap, per_video_cap=a.per_video_cap,
                           min_score=a.min_score, flag_thr=a.flag_thr, vis_penalty=a.vis_penalty,
                           a_inverted_frac=a.a_inverted_frac, seed=a.seed, prepare_jobs=a.prepare_jobs,
                           hwaccel=not a.no_hwaccel)
    run_selection(videos, a.out, bodies, opts)


if __name__ == "__main__":
    main()
