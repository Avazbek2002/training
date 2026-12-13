#!/usr/bin/env python3
"""
athlete_identity.py - decide WHO the athlete is in a recording with several people, once, for the whole session.

Why: choosing the athlete frame by frame ("whoever moves most") follows the wrong person as soon as a bystander moves more than the
athlete does (leg swings beat a squat). Here the whole recording is looked at first, and the athlete is a persistent identity.

Stages (everything after the pose pass works on the cached keypoints of EVERY person):
  1. tracklets   short, certain links between detections of consecutive frames (motion-predicted, Hungarian). A link that is not
                 clearly better than the alternative (a crossing) is NOT made: the tracklet ends and a new one starts.
  2. descriptors  for each tracklet ~12 good frames (torso visible, nobody overlapping) are cut out as a torso crop that is ROTATED
                 UPRIGHT along the hip->shoulder axis (so a handstand or a plank still looks like a standing person), then described by
                 a colour histogram (HSV, shirt and thighs separately) and, if given, a ReID embedding (OSNet; see OsnetEmbedder).
  3. identities  tracklets are merged by appearance with one hard rule: two tracklets visible in the same frame are different people.
                 The merge threshold comes from the footage itself: similarity of two halves of ONE tracklet (same person) against
                 similarity of tracklets seen together (different people).
  4. the athlete the user chooses an identity once (--athlete N, or --athlete-at x,y,t = "the person at this point of the frame at
                 this time"); the default is the identity present longest. Output = keypoints of that identity only, gaps elsewhere.

Appearance only ever uses the torso crop; nothing is uploaded or kept except small descriptors and (optionally) a few thumbnails.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:                                           # the logic below is testable without OpenCV only partially
    cv2 = None
from scipy.optimize import linear_sum_assignment

CROP_H, CROP_W = 256, 128                                      # the size ReID models expect (height x width)
THUMB_H, THUMB_W = 192, 96
HIST_BINS = (12, 3, 3)                                         # H, S, V
HIST_DIM = int(np.prod(HIST_BINS))                             # per body part


@dataclass
class IdCfg:
    conf: float = 0.3              # keypoint confidence to count as visible
    gate: float = 0.8              # max predicted-centre distance / person size to link two detections
    amb: float = 1.5               # a link needs a rival at least this much worse, else the tracklet ends (crossing)
    max_gap_s: float = 0.6         # a tracklet survives this long without a detection
    n_samples: int = 12            # appearance samples per tracklet
    min_overlap_frames: int = 3    # frames two tracklets must share to count as "seen together" (cannot-link)
    min_tracklet_frames: int = 4   # shorter tracklets (a crossing cuts them to 1-2 frames) are left unassigned: too little to recognise
    w_emb: float = 0.65            # weight of the ReID embedding in the combined similarity (colour gets the rest)
    link_gap_s: float = 1.0        # a tracklet that starts this soon after another ended, right where it ended, is that person (if unique)
    link_dist: float = 0.7         # ... within this many person sizes
    thr_override: float = None     # merge threshold set by hand (--identity-threshold); None = calibrated on the footage
    thr_default: float = 0.70      # merge threshold when the footage gives no calibration (embedding + colour)
    thr_default_colour: float = 0.80   # ... colour only
    keep_thumbs: int = 2


# ----------------------------------------------------------------------------
# detections and tracklets
# ----------------------------------------------------------------------------
def _det_info(k, s, conf):
    vis = (s > conf) & np.isfinite(k).all(1)
    if vis.sum() < 5:
        return None
    pts = k[vis]
    lo, hi = pts.min(0), pts.max(0)
    tor = [i for i in (5, 6, 11, 12) if vis[i]]
    c = k[tor].mean(0) if len(tor) >= 2 else pts.mean(0)
    return dict(c=c.astype(np.float64), size=float(max(np.hypot(*(hi - lo)), 1.0)), box=(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])),
                n=int(vis.sum()), q=float(s[vis].mean()), k=k, vis=vis)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _own_overlap(a, b):
    """share of a's own area that b covers"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return ix * iy / area


def _dedupe(ds):
    """one person can be detected twice (whole body + a partial one): keep the more complete, drop near-identical boxes.
    -> (kept, dropped); a drop is remembered because two people standing one behind the other look exactly like a duplicate."""
    out, dropped = [], []
    for d in sorted(ds, key=lambda d: (-d["n"], -d["q"])):
        twin = next((o for o in out if _iou(d["box"], o["box"]) >= 0.8), None)
        if twin is None:
            out.append(d)
        elif not _same_pose(d, twin):                               # a different body at the same place: someone is hiding behind
            dropped.append(d)
    return sorted(out, key=lambda d: d["j"]), dropped


def _same_pose(a, b, tol=0.02):
    """two detections of ONE person (the detector's twin boxes) have the same joints; two people overlapping do not"""
    both = a["vis"] & b["vis"]
    if both.sum() < 5:
        return False
    return float(np.median(np.linalg.norm(a["k"][both] - b["k"][both], axis=1)) / max(a["size"], b["size"])) < tol


def build_tracklets(cands, fps, cfg=None):
    """cands[f] = list of (kp[17,2], sc[17]). Returns (tracklets, dets): tracklet = dict(frames=[..], idx={f: j}); dets[f] = detection infos."""
    cfg = cfg or IdCfg()
    T = len(cands)
    max_gap = max(1, int(round(cfg.max_gap_s * fps)))
    dets, dropped = [], []
    for cs in cands:
        ds = []
        for j, (k, s) in enumerate(cs):
            info = _det_info(np.asarray(k, np.float64), np.asarray(s, np.float64), cfg.conf)
            if info:
                info["j"] = j
                ds.append(info)
        kept, drop = _dedupe(ds)
        dets.append(kept)
        dropped.append(drop)
    tracks, active = [], []

    def new(f, d):
        tracks.append(dict(frames=[f], idx={f: d["j"]}, c=d["c"], v=np.zeros(2), size=d["size"], f=f))
        active.append(len(tracks) - 1)

    for f in range(T):
        D = dets[f]
        active = [ti for ti in active if f - tracks[ti]["f"] <= max_gap]
        if not D:
            continue
        matched = set()
        if active:
            C = np.full((len(active), len(D)), np.inf)
            for a_i, ti in enumerate(active):
                tr = tracks[ti]
                gap = f - tr["f"]
                pred = tr["c"] + tr["v"] * gap
                gate = cfg.gate + gap / fps
                for d_i, d in enumerate(D):
                    dist = float(np.linalg.norm(pred - d["c"]) / max(tr["size"], d["size"], 1.0))
                    if dist <= gate:
                        C[a_i, d_i] = dist
            big = np.where(np.isfinite(C), C, 1e6)
            rows, cols = linear_sum_assignment(big)
            closed = []
            for a_i, d_i in zip(rows, cols):
                if not np.isfinite(C[a_i, d_i]):
                    continue
                best = C[a_i, d_i]
                rival = min(np.delete(C[a_i], d_i).min(initial=np.inf), np.delete(C[:, d_i], a_i).min(initial=np.inf))
                ti = active[a_i]
                hidden = any(np.linalg.norm(x["c"] - D[d_i]["c"]) < 0.5 * D[d_i]["size"] for x in dropped[f])      # someone fully behind
                if rival < cfg.amb * best + 0.05 or hidden:     # a crossing: do not guess, end this tracklet and start a new one
                    closed.append(ti)
                    continue
                tr, d = tracks[ti], D[d_i]
                gap = f - tr["f"]
                v = (d["c"] - tr["c"]) / gap
                v = np.clip(0.5 * tr["v"] + 0.5 * v, -0.5 * d["size"], 0.5 * d["size"])
                tr.update(c=d["c"], v=v, size=d["size"], f=f)
                tr["frames"].append(f)
                tr["idx"][f] = d["j"]
                matched.add(d_i)
            active = [ti for ti in active if ti not in closed]
        for d_i, d in enumerate(D):
            if d_i not in matched:
                new(f, d)
    for tr in tracks:
        tr["frames"] = np.array(tr["frames"], int)
        for key in ("c", "v", "size", "f"):
            tr.pop(key, None)
    return tracks, dets


# ----------------------------------------------------------------------------
# appearance: upright torso crop, colour histogram, ReID embedding
# ----------------------------------------------------------------------------
def torso_frame(k, s, conf=0.4):
    """(hip_mid, shoulder_mid) of one detection, or None when the trunk is not visible well enough"""
    sh = [k[i] for i in (5, 6) if s[i] > conf and np.isfinite(k[i]).all()]
    hp = [k[i] for i in (11, 12) if s[i] > conf and np.isfinite(k[i]).all()]
    if not sh or not hp:
        return None
    sm, hm = np.mean(sh, 0), np.mean(hp, 0)
    L = float(np.linalg.norm(sm - hm))
    return (hm, sm, L) if L >= 10.0 else None


def torso_crop(frame, k, s, out_hw=(CROP_H, CROP_W), conf=0.4):
    """Head-to-thigh crop rotated so the trunk (hip -> shoulder) points UP, 2:1 like ReID inputs. A handstand or a plank therefore
    looks like a standing person to the appearance model. None when the trunk is not visible."""
    tf = torso_frame(k, s, conf)
    if tf is None or cv2 is None:
        return None
    hm, sm, L = tf
    u = (sm - hm) / L
    r = np.array([-u[1], u[0]])                                 # screen-right of u (no mirroring)
    h_out, w_out = out_hw
    tl = hm + u * 1.7 * L - r * 0.6 * L
    tr_ = hm + u * 1.7 * L + r * 0.6 * L
    bl = hm - u * 0.7 * L - r * 0.6 * L
    M = cv2.getAffineTransform(np.float32([tl, tr_, bl]), np.float32([[0, 0], [w_out - 1, 0], [0, h_out - 1]]))
    return cv2.warpAffine(frame, M, (w_out, h_out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))


def colour_hist(crop):
    """HSV histograms of the shirt (shoulders to hips) and of the thighs, central columns only (arms and background sit at the sides).
    -> (2*HIST_DIM,) each part L1-normalised"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = crop.shape[0]
    parts = [hsv[int(0.31 * h):int(0.70 * h), int(0.16 * CROP_W):int(0.84 * CROP_W)],
             hsv[int(0.73 * h):int(0.97 * h), int(0.16 * CROP_W):int(0.84 * CROP_W)]]
    out = []
    for p in parts:
        hist = cv2.calcHist([p], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).ravel().astype(np.float64)
        out.append(hist / max(hist.sum(), 1e-9))
    return np.concatenate(out)


class OsnetEmbedder:
    """ReID embedding of an upright person crop (BGR uint8, 256x128) -> L2-normalised vector.
    weights: a torchreid / BoxMOT style .pt/.pth checkpoint of an OSNet (needs `torchreid`: pip install
    git+https://github.com/KaiyangZhou/deep-person-reid.git), or an .onnx export of one (needs only onnxruntime).
    Suggested: osnet_x1_0 trained on MSMT17 (diverse lighting), osnet_x0_25 for a phone."""
    name = "osnet"
    MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, weights, arch="osnet_x1_0", device="auto", batch=64):
        self.batch, self.sess, self.model = batch, None, None
        if str(weights).lower().endswith(".onnx"):
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(weights), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                                                                      if p in ort.get_available_providers()])
            self.inp = self.sess.get_inputs()[0].name
            return
        try:
            import torch
            import torchreid
            from torchreid.utils import load_pretrained_weights
        except ImportError as e:
            raise SystemExit(f"ReID needs torchreid for a .pt/.pth file ({e}). Install: pip install git+https://github.com/KaiyangZhou/deep-person-reid.git "
                             f"or give an .onnx export.")
        self.torch = torch
        self.device = torch.device("cuda" if (device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
        self.model = torchreid.models.build_model(name=arch, num_classes=1000, pretrained=False)
        load_pretrained_weights(self.model, str(weights))
        self.model.eval().to(self.device)

    def _prep(self, crops):
        x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]).astype(np.float32) / 255.0
        return ((x - self.MEAN) / self.STD).transpose(0, 3, 1, 2).astype(np.float32)

    def embed(self, crops):
        outs = []
        for i in range(0, len(crops), self.batch):
            x = self._prep(crops[i:i + self.batch])
            if self.sess is not None:
                f = self.sess.run(None, {self.inp: x})[0]
            else:
                with self.torch.no_grad():
                    f = self.model(self.torch.from_numpy(x).to(self.device)).cpu().numpy()
            outs.append(np.asarray(f, np.float32).reshape(len(x), -1))
        E = np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def make_embedder(kind="auto", weights=None, device="auto"):
    """kind: 'off' | 'osnet' | 'auto' (osnet if weights are given, else colour only)"""
    if kind == "off" or (kind == "auto" and not weights):
        return None
    if not weights:
        raise SystemExit("--reid osnet needs --reid-weights (an OSNet .pt/.pth/.onnx file)")
    return OsnetEmbedder(weights, device=device)


def video_frames(video, crop, stride, needed):
    """yield (t, cropped BGR frame) for the analysis frames t in `needed` only (t = decoded frame // stride); one sequential pass"""
    needed = set(int(t) for t in needed)
    if not needed:
        return
    cap = cv2.VideoCapture(str(video))
    last = max(needed)
    x0, y0, x1, y1 = crop
    i = 0
    while True:
        if not cap.grab():
            break
        if i % stride == 0:
            t = i // stride
            if t in needed:
                ok, f = cap.retrieve()
                if ok:
                    yield t, f[y0:y1, x0:x1]
            if t >= last:
                break
        i += 1
    cap.release()


def plan_samples(tracklets, dets, cands, cfg):
    """frames to look at, per tracklet: trunk visible, nobody covering the person; evenly spread over the tracklet's life"""
    plan = {}
    for ti, tr in enumerate(tracklets):
        if len(tr["frames"]) < cfg.min_tracklet_frames:
            continue
        good, alt = [], []
        for f in tr["frames"]:
            k, s = cands[f][tr["idx"][int(f)]]
            if torso_frame(np.asarray(k), np.asarray(s)) is None:
                continue
            me = next(d for d in dets[f] if d["j"] == tr["idx"][int(f)])
            free = all(_own_overlap(me["box"], o["box"]) < 0.25 for o in dets[f] if o["j"] != me["j"])
            (good if free else alt).append(int(f))
        pool = good if len(good) >= max(3, cfg.n_samples // 3) else sorted(good + alt)
        if not pool:
            continue
        pick = sorted({pool[i] for i in np.linspace(0, len(pool) - 1, min(cfg.n_samples, len(pool))).round().astype(int)})
        for f in pick:
            plan.setdefault(f, []).append(ti)
    return plan


def describe(tracklets, dets, cands, frame_source, embedder, cfg, log=print):
    """frame_source(needed_frame_set) -> iterator of (t, BGR frame) (see video_frames). Fills tracklet['samples'], ['hist'], ['emb'], ['thumbs']."""
    plan = plan_samples(tracklets, dets, cands, cfg)
    frames = frame_source(set(plan))
    for tr in tracklets:
        tr.update(samples=[], hist=[], emb=[], thumbs=[])
    pending, n_done = [], 0

    def flush():
        nonlocal pending
        if not pending:
            return
        if embedder is not None:
            E = embedder.embed([c for _, _, c in pending])
            for (ti, f, c), e in zip(pending, E):
                tracklets[ti]["emb"].append(e)
        pending = []

    for t, frame in frames:
        for ti in plan.get(t, ()):
            tr = tracklets[ti]
            k, s = cands[t][tr["idx"][t]]
            c = torso_crop(frame, np.asarray(k, np.float64), np.asarray(s, np.float64))
            if c is None:
                continue
            tr["samples"].append(t)
            tr["hist"].append(colour_hist(c))
            if len(tr["thumbs"]) < cfg.keep_thumbs and len(tr["samples"]) in (1, cfg.n_samples // 2 + 1):
                tr["thumbs"].append(cv2.resize(c, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA))
            pending.append((ti, t, c))
            n_done += 1
            if len(pending) >= 64:
                flush()
    flush()
    for tr in tracklets:
        tr["hist"] = np.array(tr["hist"]).reshape(-1, 2 * HIST_DIM)
        tr["emb"] = np.array(tr["emb"], np.float32).reshape(len(tr["samples"]), -1) if embedder is not None and tr["emb"] else None
    log(f"identity: described {sum(1 for t in tracklets if len(t['samples']))} of {len(tracklets)} tracklets from {n_done} torso crops"
        f" ({'colour + ' + embedder.name if embedder else 'colour only'})")


# ----------------------------------------------------------------------------
# similarity and identities
# ----------------------------------------------------------------------------
def hist_sim(a, b):
    """histogram intersection of the mean shirt / thigh histograms, averaged over the two parts (1 = identical)"""
    a, b = a.reshape(2, HIST_DIM), b.reshape(2, HIST_DIM)
    return float(np.minimum(a, b).sum(1).mean())


def emb_sim(Ea, Eb):
    """mutual best match between two small galleries (cosine)"""
    S = Ea @ Eb.T
    return float(0.5 * (S.max(1).mean() + S.max(0).mean()))


def combined_sim(Ha, Ea, Hb, Eb, cfg):
    sc = hist_sim(Ha.mean(0), Hb.mean(0))
    if Ea is None or Eb is None or Ea.shape[1] != Eb.shape[1]:
        return sc
    return float(cfg.w_emb * emb_sim(Ea, Eb) + (1 - cfg.w_emb) * sc)


def _seen_together(a, b, need):
    """same frame in both tracklets (short tracklets need only as many shared frames as they have)"""
    return _overlap_frames(a, b) >= min(need, len(a["frames"]), len(b["frames"]))


def _overlap_frames(a, b):
    if a["frames"][0] > b["frames"][-1] or b["frames"][0] > a["frames"][-1]:
        return 0
    return len(np.intersect1d(a["frames"], b["frames"], assume_unique=True))


def _split_halves(tr):
    n = len(tr["samples"])
    ia, ib = np.arange(0, n, 2), np.arange(1, n, 2)
    g = lambda arr, i: None if arr is None else arr[i]
    return (tr["hist"][ia], g(tr["emb"], ia)), (tr["hist"][ib], g(tr["emb"], ib))


def calibrate(tracklets, cfg):
    """similarities of (same person: two halves of one tracklet) and (different people: tracklets seen together) -> threshold"""
    use = [i for i, t in enumerate(tracklets) if len(t["samples"]) >= 1]
    pos, neg = [], []
    for i in use:
        t = tracklets[i]
        if len(t["samples"]) >= 4:
            (Ha, Ea), (Hb, Eb) = _split_halves(t)
            pos.append(combined_sim(Ha, Ea, Hb, Eb, cfg))
    for a in range(len(use)):
        for b in range(a + 1, len(use)):
            ta, tb = tracklets[use[a]], tracklets[use[b]]
            if _overlap_frames(ta, tb) >= max(cfg.min_overlap_frames, 5):
                neg.append(combined_sim(ta["hist"], ta["emb"], tb["hist"], tb["emb"], cfg))
    has_emb = any(t["emb"] is not None for t in tracklets)
    if cfg.thr_override is not None:
        return float(cfg.thr_override), np.array(pos), np.array(neg), "set by hand"
    thr = cfg.thr_default if has_emb else cfg.thr_default_colour
    how = "default (no calibration pairs in this footage)"
    if len(pos) >= 5 and len(neg) >= 3:
        lo, hi = float(np.percentile(pos, 10)), float(np.percentile(neg, 90))
        if lo > hi:
            thr, how = (lo + hi) / 2, "calibrated on this footage (same-person and different-person similarities separate)"
        else:
            thr, how = hi + 0.02, "calibrated but OVERLAPPING (some different people look like the same person): merges only above the look-alike level"
    return thr, np.array(pos), np.array(neg), how


class Identities:
    def __init__(self, cands, fps, tracklets, dets, cfg, W=None, H=None):
        self.cands, self.fps, self.tracklets, self.dets, self.cfg, self.W, self.H = cands, fps, tracklets, dets, cfg, W, H
        self.T = len(cands)
        self.owner = {(int(f), tr["idx"][int(f)]): ti for ti, tr in enumerate(tracklets) for f in tr["frames"]}
        self.thr, self.pos, self.neg, self.how = None, np.array([]), np.array([]), ""
        self.cluster_of = np.full(len(tracklets), -1)
        self.clusters = []
        self.close = []

    # ---- clustering -------------------------------------------------------------------------------------------------------------
    def cluster(self):
        tr, cfg = self.tracklets, self.cfg
        use = [i for i, t in enumerate(tr) if len(t["samples"]) >= 1]
        self.thr, self.pos, self.neg, self.how = calibrate(tr, cfg)
        n = len(use)
        w = np.array([len(tr[i]["frames"]) for i in use], float)
        S = np.zeros((n, n))
        CL = np.zeros((n, n), bool)
        for a in range(n):
            for b in range(a + 1, n):
                ta, tb = tr[use[a]], tr[use[b]]
                S[a, b] = S[b, a] = combined_sim(ta["hist"], ta["emb"], tb["hist"], tb["emb"], cfg)
                CL[a, b] = CL[b, a] = _seen_together(ta, tb, cfg.min_overlap_frames)
        self._continuity(use, S, CL)
        members = {a: [a] for a in range(n)}
        M = S * np.outer(w, w)                                 # weighted sum of pairwise similarities between clusters
        W_ = w.copy()
        alive = np.ones(n, bool)
        np.fill_diagonal(M, 0)
        while alive.sum() > 1:
            avg = M / np.maximum(np.outer(W_, W_), 1e-9)
            avg[~alive, :] = -1
            avg[:, ~alive] = -1
            avg[CL] = -1
            np.fill_diagonal(avg, -1)
            a, b = np.unravel_index(np.argmax(avg), avg.shape)
            if avg[a, b] < self.thr:
                break
            M[a, :] += M[b, :]
            M[:, a] += M[:, b]
            M[a, a] = 0
            W_[a] += W_[b]
            CL[a, :] |= CL[b, :]
            CL[:, a] |= CL[:, b]
            CL[a, a] = False
            alive[b] = False
            members[a] += members.pop(b)
        groups = [[use[m] for m in ms] for a, ms in members.items() if alive[a]]
        groups.sort(key=lambda g: -sum(len(tr[i]["frames"]) for i in g))
        self.clusters = []
        self.cluster_of[:] = -1
        for cid, g in enumerate(groups, 1):
            frames = np.unique(np.concatenate([tr[i]["frames"] for i in g]))
            self.clusters.append(dict(id=cid, tracklets=g, frames=int(len(frames)), present_s=len(frames) / self.fps,
                                      first_s=float(frames[0] / self.fps), last_s=float(frames[-1] / self.fps)))
            for i in g:
                self.cluster_of[i] = cid
        # clusters that are nearly similar enough to merge (so the user can add them with --athlete 1,4)
        self.close = []
        real = [x for x, c in enumerate(self.clusters) if c["present_s"] >= 15.0]
        if len(real) > 1:
            for xi, x in enumerate(real):
                for y in real[xi + 1:]:
                    gx, gy = self.clusters[x]["tracklets"], self.clusters[y]["tracklets"]
                    if any(_seen_together(tr[i], tr[j], cfg.min_overlap_frames) for i in gx for j in gy):
                        continue
                    sims = [combined_sim(tr[i]["hist"], tr[i]["emb"], tr[j]["hist"], tr[j]["emb"], cfg) for i in gx[:8] for j in gy[:8]]
                    if sims and np.mean(sims) >= self.thr - 0.12:
                        self.close.append((self.clusters[x]["id"], self.clusters[y]["id"], float(np.mean(sims))))
            self.close = sorted(self.close, key=lambda t: -t[2])[:6]
        return self

    def _continuity(self, use, S, CL):
        """B starts within link_gap_s after A ended, right where A ended, and nobody else could be A's continuation or B's origin
        -> same person, whatever the appearance says (appearance changes with pose, view and light; motion does not)."""
        tr, cfg, fps = self.tracklets, self.cfg, self.fps
        edge = []
        for a in use:
            f0, f1 = int(tr[a]["frames"][0]), int(tr[a]["frames"][-1])
            d0 = next(d for d in self.dets[f0] if d["j"] == tr[a]["idx"][f0])
            d1 = next(d for d in self.dets[f1] if d["j"] == tr[a]["idx"][f1])
            edge.append((f0, d0["c"], d0["size"], f1, d1["c"], d1["size"]))
        n, gap = len(use), cfg.link_gap_s * fps
        nxt = {i: [] for i in range(n)}
        prv = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(n):
                g = edge[j][0] - edge[i][3]
                if i != j and 0 < g <= gap and np.linalg.norm(edge[i][4] - edge[j][1]) / max(edge[i][5], edge[j][2]) <= cfg.link_dist:
                    nxt[i].append(j)
                    prv[j].append(i)
        for i in range(n):
            if len(nxt[i]) == 1 and len(prv[nxt[i][0]]) == 1 and not CL[i, nxt[i][0]]:
                S[i, nxt[i][0]] = S[nxt[i][0], i] = 1.0

    # ---- choosing and extracting ------------------------------------------------------------------------------------------------
    def at(self, x, y, t_s):
        """identity id of the person standing at fractional frame position (x, y) at time t_s (searches +-1 s), or None"""
        if self.W is None:
            raise SystemExit("this cache has no frame size; re-run pose")
        px, py = x * self.W, y * self.H
        f0 = int(round(t_s * self.fps))
        for df in sorted(range(-int(self.fps), int(self.fps) + 1), key=abs):      # nearest frame in time first
            f = f0 + df
            if not 0 <= f < self.T:
                continue
            hits = []
            for d in self.dets[f]:
                bx0, by0, bx1, by1 = d["box"]
                pad = 0.1 * max(bx1 - bx0, by1 - by0)
                if bx0 - pad <= px <= bx1 + pad and by0 - pad <= py <= by1 + pad:
                    hits.append((float(np.hypot(*(d["c"] - [px, py]))), d["j"]))
            if hits:
                cid = int(self.cluster_of[self.owner[(f, min(hits)[1])]])
                return cid if cid > 0 else None
        return None

    def choose(self, spec="auto", at=None):
        if at is not None:
            cid = self.at(*at)
            if cid is None:
                raise SystemExit(f"--athlete-at {at}: nobody (with a usable torso) at that point and time; look at the identity thumbnails")
            return [cid]
        if spec in (None, "", "auto"):
            return [self.clusters[0]["id"]] if self.clusters else []
        ids = [int(v) for v in str(spec).split(",") if v.strip()]
        bad = [i for i in ids if not any(c["id"] == i for c in self.clusters)]
        if bad:
            raise SystemExit(f"no person {bad} (have 1..{len(self.clusters)})")
        return ids

    def stream(self, ids):
        """keypoints of the chosen identities: kp[T,17,2] (NaN = gap), sc[T,17], tid[T] (cluster id, -1 = gap)"""
        KP = np.full((self.T, 17, 2), np.nan, np.float32)
        SC = np.zeros((self.T, 17), np.float32)
        tid = np.full(self.T, -1)
        want = set(ids)
        for f in range(self.T):
            best = None
            for d in self.dets[f]:
                ti = self.owner.get((f, d["j"]))
                if ti is None or int(self.cluster_of[ti]) not in want:
                    continue
                if best is None or d["size"] > best[0]:
                    best = (d["size"], d["j"], int(self.cluster_of[ti]))
            if best is not None:
                k, s = self.cands[f][best[1]]
                KP[f], SC[f], tid[f] = k, s, best[2]
        return KP, SC, tid

    # ---- reporting --------------------------------------------------------------------------------------------------------------
    def table(self, extra=None, chosen=()):
        total = self.T / self.fps
        lines = []
        for c in self.clusters:
            if c["present_s"] < 3.0 and c["id"] not in chosen:
                continue
            e = f"  {extra[c['id']]}" if extra and c["id"] in extra else ""
            lines.append(f"  {'>' if c['id'] in chosen else ' '} person {c['id']}: present {c['present_s']:5.0f}s of {total:.0f}s ({c['present_s'] / total:4.0%}), "
                         f"first {c['first_s']:.0f}s last {c['last_s']:.0f}s, {len(c['tracklets'])} tracklets{e}")
        hidden = sum(1 for c in self.clusters if c["present_s"] < 3.0 and c["id"] not in chosen)
        if hidden:
            lines.append(f"    (+{hidden} short fragments under 3 s)")
        for a, b, s in self.close:
            lines.append(f"    persons {a} and {b} look alike (similarity {s:.2f}, threshold {self.thr:.2f}) and never appear together: "
                         f"if they are the same athlete (clothes changed, long gap) use --athlete {a},{b}")
        return "\n".join(lines)

    def save_thumbs(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for c in self.clusters:
            th = []
            for i in sorted(c["tracklets"], key=lambda i: -len(self.tracklets[i]["frames"])):
                th += self.tracklets[i].get("thumbs", [])
                if len(th) >= 4:
                    break
            if not th:
                continue
            img = np.concatenate(th[:4], axis=1)
            cv2.putText(img, f"person {c['id']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"person {c['id']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            p = out_dir / f"person_{c['id']}.jpg"
            cv2.imwrite(str(p), img)
            saved.append(str(p))
        return saved

    def similarity_report(self):
        if len(self.pos) == 0 and len(self.neg) == 0:
            return "similarity check: no pairs to calibrate on (nobody was ever in frame together, or tracklets are too short)"
        q = lambda a: "n/a" if len(a) == 0 else f"{np.percentile(a, 10):.2f}-{np.percentile(a, 50):.2f}-{np.percentile(a, 90):.2f}"
        return (f"similarity check (10th-50th-90th percentile): same person {q(self.pos)} (n={len(self.pos)}), different people {q(self.neg)} "
                f"(n={len(self.neg)}); merge threshold {self.thr:.2f}, {self.how}")

    def plot_similarity(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        bins = np.linspace(0, 1, 41)
        for arr, col, name in ((self.pos, "#257de0", "same person (halves of one tracklet)"), (self.neg, "#f47230", "different people (seen together)")):
            if len(arr):
                ax.hist(arr, bins=bins, color=col, alpha=0.75, label=f"{name}, n={len(arr)}", edgecolor="white", linewidth=0.6)
        ax.axvline(self.thr, color="#191919", lw=1.2)
        ax.text(self.thr, ax.get_ylim()[1] * 0.97, " merge threshold", fontsize=8.5, color="#191919", va="top")
        ax.set_xlabel("appearance similarity", color="#666666")
        ax.set_ylabel("pairs", color="#666666")
        ax.set_title("Can appearance tell the people in this recording apart?", loc="left", fontsize=11.5, fontweight="bold", color="#191919")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.9))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=130, facecolor="white")
        plt.close(fig)

    def to_json(self, chosen):
        return dict(threshold=self.thr, calibration=self.how, chosen=list(chosen), embedder=any(t.get("emb") is not None for t in self.tracklets),
                    persons=[dict(id=c["id"], present_s=round(c["present_s"], 1), first_s=round(c["first_s"], 1), last_s=round(c["last_s"], 1),
                                  tracklets=len(c["tracklets"])) for c in self.clusters],
                    look_alike=[dict(a=a, b=b, similarity=round(s, 3)) for a, b, s in self.close])


# ----------------------------------------------------------------------------
# caches
# ----------------------------------------------------------------------------
def save_candidates(path, cands, fps, W, H, crop, stride):
    t, kp, sc = [], [], []
    for f, cs in enumerate(cands):
        for k, s in cs:
            t.append(f)
            kp.append(np.asarray(k, np.float32))
            sc.append(np.asarray(s, np.float32))
    np.savez_compressed(path, T=len(cands), t=np.array(t, np.int32), kp=np.array(kp, np.float32).reshape(-1, 17, 2),
                        sc=np.array(sc, np.float32).reshape(-1, 17), fps=fps, W=W, H=H, crop=np.array(crop), stride=stride)


def load_candidates(path):
    d = np.load(path, allow_pickle=False)
    cands = [[] for _ in range(int(d["T"]))]
    for f, k, s in zip(d["t"], d["kp"], d["sc"]):
        cands[int(f)].append((k, s))
    return cands, dict(fps=float(d["fps"]), W=int(d["W"]), H=int(d["H"]), crop=tuple(int(v) for v in d["crop"]), stride=int(d["stride"]))


def save_descriptors(path, tracklets, embedder_name):
    """one row per described detection (frame, joint-set index in that frame, histogram, embedding): independent of how tracklets are cut,
    so a later change of the tracking does not invalidate it"""
    sf, sj, hist, emb = [], [], [], []
    emb_dim = max([t["emb"].shape[1] for t in tracklets if t.get("emb") is not None] or [0])
    for t in tracklets:
        for n, f in enumerate(t["samples"]):
            sf.append(int(f))
            sj.append(int(t["idx"][int(f)]))
            hist.append(t["hist"][n])
            if emb_dim:
                emb.append(t["emb"][n] if t.get("emb") is not None else np.zeros(emb_dim, np.float32))
    np.savez_compressed(path, fmt=2, sf=np.array(sf, np.int32), sj=np.array(sj, np.int32), hist=np.array(hist, np.float32).reshape(-1, 2 * HIST_DIM),
                        emb=np.array(emb, np.float32).reshape(len(sf), emb_dim), has_emb=bool(emb_dim and any(t.get("emb") is not None for t in tracklets)),
                        embedder=embedder_name)


def load_descriptors(path):
    """-> ({(frame, j): (hist, emb or None)}, embedder name). Reads the current format and the first one (per-tracklet arrays)."""
    d = np.load(path, allow_pickle=False)
    table = {}
    if "fmt" in d.files:
        has = bool(d["has_emb"])
        for f, j, h, e in zip(d["sf"], d["sj"], d["hist"], d["emb"]):
            table[(int(f), int(j))] = (h, e if has else None)
        return table, str(d["embedder"])
    n_fr, n_sm, frames, jj, samples, hist, emb, has_emb = (d[k] for k in ("n_fr", "n_sm", "frames", "j", "samples", "hist", "emb", "has_emb"))   # read each array once
    o_f = o_s = 0
    for i, (nf, ns) in enumerate(zip(n_fr, n_sm)):
        idx = {int(f): int(j) for f, j in zip(frames[o_f:o_f + nf], jj[o_f:o_f + nf])}
        has = bool(has_emb[i]) and emb.size
        for n in range(ns):
            f = int(samples[o_s + n])
            table[(f, idx[f])] = (hist[o_s + n], emb[o_s + n] if has else None)
        o_f += nf
        o_s += ns
    return table, str(d["embedder"])


# ----------------------------------------------------------------------------
# one call for the pipeline
# ----------------------------------------------------------------------------
def identify(cands, fps, W=None, H=None, frame_source=None, embedder=None, cfg=None, cache=None, log=print):
    """Tracklets -> descriptors -> identities. frame_source(needed) -> iterator of (t, frame), e.g. lambda n: video_frames(video, crop, stride, n);
    None = use the descriptor cache at `cache` (a .npz written earlier). Returns an Identities object (clustered)."""
    cfg = cfg or IdCfg()
    tracklets, dets = build_tracklets(cands, fps, cfg)
    log(f"identity: {sum(len(c) for c in cands)} detections -> {len(tracklets)} tracklets")
    cache = Path(cache) if cache else None
    if frame_source is None:
        if cache is None or not cache.exists():
            raise SystemExit("no video frames and no descriptor cache: run the pose pass (give the video) first")
        table, name = load_descriptors(cache)
        got = 0
        for tr in tracklets:
            rows = [(int(f), table[(int(f), tr["idx"][int(f)])]) for f in tr["frames"] if (int(f), tr["idx"][int(f)]) in table]
            tr.update(samples=[f for f, _ in rows], hist=np.array([r[0] for _, r in rows]).reshape(-1, 2 * HIST_DIM),
                      emb=np.array([r[1] for _, r in rows], np.float32) if rows and rows[0][1][1] is not None else None, thumbs=[])
            got += len(rows) > 0
        long_ = sum(1 for t in tracklets if len(t["frames"]) >= cfg.min_tracklet_frames)
        if table and got < 0.5 * min(long_, len(tracklets)):
            raise SystemExit("the descriptor cache hardly matches these candidates (different run?); re-run with the video")
        log(f"identity: descriptors from cache ({name}), {len(table)} described detections")
    else:
        describe(tracklets, dets, cands, frame_source, embedder, cfg, log)
        if cache is not None:
            save_descriptors(cache, tracklets, embedder.name if embedder else "colour")
    return Identities(cands, fps, tracklets, dets, cfg, W, H).cluster()
