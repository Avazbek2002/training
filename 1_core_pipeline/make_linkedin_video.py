#!/usr/bin/env python3
"""
make_linkedin_video.py - turn an hspu_pipeline.py run into a share-ready video:
the athlete with a skeleton overlay, live joint-angle labels, and animated angle curves that
draw themselves in sync, with a rep counter. Output is H.264 (plays everywhere, LinkedIn-friendly).

Usage
  1) python hspu_pipeline.py clip.mov --out out          # produces keypoints.npz, angles_set1.csv, metrics.json, prepared.mp4
  2) python make_linkedin_video.py out --title "Handstand push-ups" --subtitle "6 reps - strict"

Layouts
  --layout stack   1080x1350 (4:5 portrait, default; best in the LinkedIn feed)
  --layout side    1920x1080 (landscape, video left, charts right)
  --layout square  1080x1080

Useful options
  --video PATH       video to draw on (default out/prepared.mp4; must be the SAME file the pipeline analysed)
  --set N            which handstand set (default 1)
  --pad 1.0          seconds of footage kept before the first and after the last point of the set
  --speed 0.5        playback speed (0.5 = slow motion)
  --joints elbow_deg,shoulder_open_deg,hip_deg,knee_deg    first = big chart, the rest = small charts
  --handle "@you"    small credit line
  --line-width 3     thinner/thicker skeleton (the face is never drawn on)
  --poster           also write a PNG still (first rep's bottom position)

Needs only what hspu_pipeline.py already needs (numpy, scipy, opencv) and ffmpeg for the final H.264 encode.
Angles are 2D image-plane angles from a single camera - the footer says so.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import hspu_pipeline as hp

# ---------------------------------------------------------------- style (BGR)
BG = (24, 20, 18)
PANEL = (38, 32, 30)
GRID = (62, 56, 52)
TXT = (245, 245, 245)
DIM = (160, 152, 146)
GOOD = (120, 220, 120)
SIDE_L, SIDE_R, SIDE_C = (255, 190, 60), (60, 140, 255), (235, 235, 235)   # left / right / centre bones
JOINT_COL = {"elbow_deg": (60, 200, 255), "shoulder_open_deg": (255, 190, 90), "hip_deg": (150, 230, 120),
             "knee_deg": (200, 140, 255), "banana_deg": (120, 120, 255)}
JOINT_NAME = {"elbow_deg": "Elbow", "shoulder_open_deg": "Shoulder", "hip_deg": "Hip",
              "knee_deg": "Knee", "banana_deg": "Back arch"}
FONT = cv2.FONT_HERSHEY_DUPLEX
LEFT_IDX, RIGHT_IDX = {5, 7, 9, 11, 13, 15}, {6, 8, 10, 12, 14, 16}


def text(img, s, org, scale=0.8, col=TXT, thick=1, anchor="l"):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    x, y = org
    if anchor == "c":
        x -= w // 2
    elif anchor == "r":
        x -= w
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, col, thick, cv2.LINE_AA)
    return w


def dashed_v(img, x, y0, y1, col, dash=6):
    for y in range(int(y0), int(y1), dash * 2):
        cv2.line(img, (int(x), y), (int(x), min(y + dash, int(y1))), col, 1, cv2.LINE_AA)


def interp_nan(t, y, tq):
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return np.full(len(tq), np.nan)
    return np.interp(tq, t[ok], y[ok], left=np.nan, right=np.nan)


class Chart:
    """One angle-vs-time panel. Static parts (grid, rep bands, faint full curve) are drawn once;
    per frame only the revealed curve, cursor and value are drawn."""

    def __init__(self, rect, key, vals, times, ylim, reps, big):
        self.x, self.y, self.w, self.h = rect
        self.key, self.vals, self.big = key, vals, big
        self.col = JOINT_COL.get(key, (255, 255, 255))
        self.t0, self.t1 = times[0], times[-1]
        self.px0, self.px1 = (64 if big else 48), self.w - 16
        self.py0, self.py1 = (50 if big else 40), self.h - (30 if big else 14)
        self.ylim = ylim
        self.bg = np.zeros((self.h, self.w, 3), np.uint8)
        self.bg[:] = PANEL
        self.xs = self.px0 + (times - self.t0) / (self.t1 - self.t0) * (self.px1 - self.px0)
        self.ys = self.py1 - (vals - ylim[0]) / (ylim[1] - ylim[0]) * (self.py1 - self.py0)
        self._static(times, reps)

    def tx(self, t):
        return self.px0 + (t - self.t0) / (self.t1 - self.t0) * (self.px1 - self.px0)

    def _static(self, times, reps):
        bg, big = self.bg, self.big
        step = 30 if (self.ylim[1] - self.ylim[0]) > 90 else 10 if (self.ylim[1] - self.ylim[0]) < 45 else 20
        v = np.ceil(self.ylim[0] / step) * step
        while v <= self.ylim[1]:
            y = int(self.py1 - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.py1 - self.py0))
            cv2.line(bg, (self.px0, y), (self.px1, y), GRID, 1, cv2.LINE_AA)
            text(bg, f"{v:.0f}", (self.px0 - 8, y + 5), 0.45 if big else 0.4, DIM, 1, "r")
            v += step
        if self.key == "elbow_deg" and self.ylim[0] < 180 < self.ylim[1] + 1:      # lockout reference
            y = int(self.py1 - (180 - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.py1 - self.py0))
            for x in range(self.px0, self.px1, 14):
                cv2.line(bg, (x, y), (min(x + 7, self.px1), y), GOOD, 1, cv2.LINE_AA)
        for r in reps:                                                                # rep bands + bottoms
            a, b = self.tx(r["t_start_s"]), self.tx(r["t_end_s"])
            valid = r.get("rep_class", "valid") == "valid"
            if b > self.px0 and a < self.px1:
                a, b = max(a, self.px0), min(b, self.px1)
                band = bg[self.py0:self.py1, int(a):int(b)]
                band[:] = (band * (0.80 if valid else 0.9) + np.array(self.col) * (0.20 if valid else 0.06)).astype(np.uint8)
                if big:
                    dashed_v(bg, self.tx(r["t_bottom_s"]), self.py0, self.py1, DIM)
                    text(bg, str(r["rep"]) if valid else "x", (self.tx(r["t_bottom_s"]), self.py0 - 8), 0.5,
                         TXT if valid else DIM, 1, "c")
        pts = np.stack([self.xs, self.ys], 1)
        ok = np.isfinite(pts).all(1)
        ghost = tuple(int(c * 0.35 + 30) for c in self.col)
        for seg in _runs(ok):
            if len(seg) > 1:
                cv2.polylines(bg, [pts[seg].astype(np.int32)], False, ghost, 2, cv2.LINE_AA)
        text(bg, JOINT_NAME.get(self.key, self.key) + " angle", (self.px0, 26 if big else 22), 0.7 if big else 0.55,
             self.col, 1)
        text(bg, "deg", (self.px1, 26 if big else 22), 0.5, DIM, 1, "r")
        if big:
            t = np.ceil(self.t0)
            while t <= self.t1:
                x = int(self.tx(t))
                cv2.line(bg, (x, self.py1), (x, self.py1 + 5), DIM, 1)
                text(bg, f"{t - self.t0:.0f}s", (x, self.py1 + 22), 0.42, DIM, 1, "c")
                t += max(1, round((self.t1 - self.t0) / 8))

    def draw(self, canvas, k):
        roi = canvas[self.y:self.y + self.h, self.x:self.x + self.w]
        roi[:] = self.bg
        pts = np.stack([self.xs[:k + 1], self.ys[:k + 1]], 1)
        ok = np.isfinite(pts).all(1)
        for seg in _runs(ok):
            if len(seg) > 1:
                cv2.polylines(roi, [pts[seg].astype(np.int32)], False, self.col, 3 if self.big else 2, cv2.LINE_AA)
        if np.isfinite(self.xs[k]) and np.isfinite(self.ys[k]):
            p = (int(self.xs[k]), int(self.ys[k]))
            cv2.line(roi, (p[0], self.py0), (p[0], self.py1), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.circle(roi, p, 8 if self.big else 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(roi, p, 5 if self.big else 4, self.col, -1, cv2.LINE_AA)
        v = self.vals[k]
        if np.isfinite(v):
            text(roi, f"{v:.0f}°".replace("°", " deg") if False else f"{v:.0f}",
                 (self.px1 - (40 if self.big else 30), 30 if self.big else 24), 1.2 if self.big else 0.8,
                 TXT, 2 if self.big else 1, "r")


def _runs(ok):
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def layout(name, n_small):
    if name == "side":
        W, H = 1920, 1080
        return dict(W=W, H=H, video=(0, 0, 1080, 1080), head=(1100, 0, 800, 120),
                    big=(1100, 130, 800, 330),
                    small=[(1100, 475 + i * 190, 800, 180) for i in range(n_small)], foot=(1100, 1068))
    if name == "square":
        W = H = 1080
        sw = (W - 60 - 20 * (n_small - 1)) // n_small
        return dict(W=W, H=H, video=(0, 100, 1080, 520), head=(0, 0, 1080, 100),
                    big=(30, 630, 1020, 250),
                    small=[(30 + i * (sw + 20), 890, sw, 150) for i in range(n_small)], foot=(30, 1066))
    W, H = 1080, 1350
    sw = (W - 60 - 20 * (n_small - 1)) // n_small
    return dict(W=W, H=H, video=(0, 112, 1080, 700), head=(0, 0, 1080, 112),
                big=(30, 822, 1020, 290),
                small=[(30 + i * (sw + 20), 1124, sw, 190) for i in range(n_small)], foot=(30, 1338))


def fit(frame_wh, rect):
    fw, fh = frame_wh
    x, y, w, h = rect
    s = min(w / fw, h / fh)
    nw, nh = int(round(fw * s)), int(round(fh * s))
    return s, x + (w - nw) // 2, y + (h - nh) // 2, nw, nh


def draw_skeleton(img, P, S, conf, scale, ox, oy, lw=3):
    """Body only (shoulders down): face points and the neck lines are skipped so the face stays clear."""
    def pt(j):
        p = P[j]
        return None if (S[j] < conf or not np.isfinite(p).all()) else (int(p[0] * scale + ox), int(p[1] * scale + oy))
    for a, b in hp.BONES:
        if a < 5 or b < 5:                       # COCO 0-4 = nose, eyes, ears
            continue
        pa, pb = pt(a), pt(b)
        if pa is None or pb is None:
            continue
        col = SIDE_L if (a in LEFT_IDX and b in LEFT_IDX) else SIDE_R if (a in RIGHT_IDX and b in RIGHT_IDX) else SIDE_C
        cv2.line(img, pa, pb, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.line(img, pa, pb, col, lw, cv2.LINE_AA)
    for j in range(5, 17):
        p = pt(j)
        if p:
            cv2.circle(img, p, lw + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, p, max(1, lw - 1), (255, 255, 255), -1, cv2.LINE_AA)


def elbow_arc(img, P, S, conf, near, scale, ox, oy, col):
    s, e, w = (5, 7, 9) if near == "L" else (6, 8, 10)
    if min(S[s], S[e], S[w]) < conf or not np.isfinite(P[[s, e, w]]).all():
        return
    c = P[e]
    a1 = np.degrees(np.arctan2(*(P[s] - c)[::-1]))
    a2 = np.degrees(np.arctan2(*(P[w] - c)[::-1]))
    d = (a2 - a1 + 180) % 360 - 180
    lo, hi = (a1, a1 + d) if d >= 0 else (a1 + d, a1)
    ctr = (int(c[0] * scale + ox), int(c[1] * scale + oy))
    ov = img.copy()
    cv2.ellipse(ov, ctr, (46, 46), 0, lo, hi, col, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    cv2.ellipse(img, ctr, (46, 46), 0, lo, hi, col, 2, cv2.LINE_AA)


def pill(img, s, anchor, col):
    (w, h), _ = cv2.getTextSize(s, FONT, 0.7, 2)
    x, y = int(anchor[0]), int(anchor[1])
    x0, y0 = max(4, x - w // 2 - 8), max(4, y - h - 8)
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + w + 16, y0 + h + 14), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)
    cv2.putText(img, s, (x0 + 8, y0 + h + 5), FONT, 0.7, col, 2, cv2.LINE_AA)


def encode(tmp, dst, fps):
    ff = None
    try:
        ff = hp.find_ffmpeg()
    except SystemExit:
        pass
    if not ff:
        Path(tmp).replace(dst)
        print("ffmpeg not found: wrote an mp4v file; re-encode it to H.264 before posting.")
        return
    for enc in (["-c:v", "libx264", "-preset", "medium", "-crf", "18"],):
        r = subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp), *enc,
                            "-pix_fmt", "yuv420p", "-r", f"{fps:g}", "-movflags", "+faststart", str(dst)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            Path(tmp).unlink(missing_ok=True)
            return
    sys.exit(f"ffmpeg failed:\n{r.stderr[-600:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="folder written by hspu_pipeline.py")
    ap.add_argument("--video", help="default <out_dir>/prepared.mp4")
    ap.add_argument("--set", type=int, default=1)
    ap.add_argument("--layout", choices=["stack", "side", "square"], default="stack")
    ap.add_argument("--title", default="Handstand push-ups")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--handle", default="")
    ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--joints", default="elbow_deg,shoulder_open_deg,hip_deg,knee_deg")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--line-width", type=int, default=3, help="skeleton line thickness in px (default 3; points scale with it)")
    ap.add_argument("--no-skeleton", action="store_true")
    ap.add_argument("--poster", action="store_true")
    ap.add_argument("-o", "--output", help="default <out_dir>/linkedin.mp4")
    a = ap.parse_args()

    od = Path(a.out_dir)
    video = a.video or str(od / "prepared.mp4")
    for p in (od / "keypoints.npz", od / f"angles_set{a.set}.csv", od / "metrics.json", Path(video)):
        if not p.exists():
            sys.exit(f"missing {p} (run hspu_pipeline.py first; --video if the clip is elsewhere)")
    d = np.load(od / "keypoints.npz", allow_pickle=True)
    kp, sc, fps = d["kp"].astype(float), d["sc"], float(d["fps"])
    crop = tuple(int(v) for v in d["crop"])
    backend = str(d["backend"]) if "backend" in d.files else ""
    csv = np.genfromtxt(od / f"angles_set{a.set}.csv", delimiter=",", names=True)
    met = json.load(open(od / "metrics.json"))
    sets = met["summary"].get("sets", [])
    sinfo = next((s for s in sets if s.get("set") == a.set), sets[0] if sets else {})
    near = sinfo.get("near_side", "L")
    reps = [r for r in met["reps"] if r.get("set", a.set) == a.set]

    joints = [j.strip() for j in a.joints.split(",") if j.strip()]
    for j in joints:
        if j not in csv.dtype.names:
            sys.exit(f"angle '{j}' not in angles csv; available: {', '.join(csv.dtype.names[1:])}")
    ct = csv["time_s"]
    T = len(kp)
    f0 = max(0, int(np.floor((ct[0] - a.pad) * fps)))
    f1 = min(T - 1, int(np.ceil((ct[-1] + a.pad) * fps)))
    times = np.arange(f0, f1 + 1) / fps
    V = {j: interp_nan(ct, csv[j], times) for j in joints}
    kc = hp.clean_keypoints(kp[f0:f1 + 1], sc[f0:f1 + 1], fps, a.conf)
    vfps = hp.video_fps(video)
    stride = max(1, int(round(vfps / fps)))

    L = layout(a.layout, len(joints) - 1)
    big_rect, sm_rects = L["big"], L["small"]

    def ylim(j):
        if j == "elbow_deg":
            return (30.0, 190.0)
        v = V[j][np.isfinite(V[j])]
        lo, hi = (v.min(), v.max()) if len(v) else (0, 1)
        lo, hi = np.floor((lo - 10) / 10) * 10, np.ceil((hi + 10) / 10) * 10
        if hi - lo < 40:
            mid = (hi + lo) / 2
            lo, hi = mid - 20, mid + 20
        return (float(lo), float(hi))

    charts = [Chart(big_rect, joints[0], V[joints[0]], times, ylim(joints[0]), reps, True)]
    charts += [Chart(r, j, V[j], times, ylim(j), reps, False) for r, j in zip(sm_rects, joints[1:])]

    base = np.zeros((L["H"], L["W"], 3), np.uint8)
    base[:] = BG
    hx, hy, hw, hh = L["head"]
    text(base, a.title, (hx + 30, hy + 52), 1.25, TXT, 2)
    if a.subtitle:
        text(base, a.subtitle, (hx + 30, hy + 90), 0.75, DIM, 1)
    nvalid_total = sum(r.get("rep_class", "valid") == "valid" for r in reps)
    fx, fy = L["foot"]
    note = "2D joint angles from single-camera pose estimation" + (f" ({backend.split(':')[0]})" if backend else "")
    text(base, note + (f"   {a.handle}" if a.handle else ""), (fx, fy), 0.45, DIM, 1)
    vx, vy, vw, vh = L["video"]

    out = Path(a.output) if a.output else od / "linkedin.mp4"
    tmp = out.with_suffix(".tmp.mp4")
    writer, geom, poster_k = None, None, None
    if reps:
        poster_k = int(round(reps[0]["t_bottom_s"] * fps)) - f0
    poster_k = poster_k if poster_k is not None and 0 <= poster_k <= f1 - f0 else (f1 - f0) // 2
    n = 0
    for t, fr in hp.iter_frames(video, crop, stride, 0, prefetch=6):
        if t < f0:
            continue
        if t > f1:
            break
        k = t - f0
        if geom is None:
            geom = fit((fr.shape[1], fr.shape[0]), L["video"])
        s, ox, oy, nw, nh = geom
        canvas = base.copy()
        canvas[vy:vy + vh, vx:vx + vw] = 0
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        if not a.no_skeleton:
            P, S = kc[k], np.where(np.isfinite(kc[k]).all(1), 1.0, 0.0)
            elbow_arc(canvas, P, S, 0.5, near, s, ox, oy, JOINT_COL["elbow_deg"])
            draw_skeleton(canvas, P, S, 0.5, s, ox, oy, a.line_width)
            idx = {"elbow_deg": 7 if near == "L" else 8, "shoulder_open_deg": 5 if near == "L" else 6,
                   "hip_deg": 11 if near == "L" else 12, "knee_deg": 13 if near == "L" else 14}
            for j in joints:
                i, v = idx.get(j), V[j][k]
                if i is not None and np.isfinite(v) and S[i] > 0:
                    pill(canvas, f"{v:.0f}", (P[i][0] * s + ox + 52, P[i][1] * s + oy - 6), JOINT_COL[j])
        for c in charts:
            c.draw(canvas, k)
        tnow = t / fps
        done = [r for r in reps if r["t_end_s"] <= tnow and r.get("rep_class", "valid") == "valid"]
        rc = f"REP {len(done)}"
        text(canvas, rc, (hx + hw - 30, hy + 60), 1.5, GOOD if done else DIM, 2, "r")
        text(canvas, f"of {nvalid_total}", (hx + hw - 30, hy + 92), 0.7, DIM, 1, "r")
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps * a.speed, (L["W"], L["H"]))
        writer.write(canvas)
        if a.poster and k == poster_k:
            cv2.imwrite(str(out.with_suffix(".png")), canvas)
        n += 1
    if writer is None:
        sys.exit("no frames read: is --video the same file the pipeline analysed (same crop and fps)?")
    writer.release()
    encode(tmp, out, fps * a.speed)
    print(f"wrote {out}  ({n} frames, {n / fps / a.speed:.1f}s, {L['W']}x{L['H']})"
          + (f"\nwrote {out.with_suffix('.png')}" if a.poster else ""))


if __name__ == "__main__":
    main()
