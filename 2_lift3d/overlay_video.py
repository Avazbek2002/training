"""Video + live angle chart, side by side, with a moving cursor.

Left: the footage (2D skeleton drawn on it). Right: the joint-angle chart (2D and every 3D model) with a vertical
cursor at the current time and a dot on each curve, so you can watch the video and the curves move together.
Used by compare_3d.py (--video), importable on its own: render(...).
"""
import subprocess, shutil, pathlib
import numpy as np
import cv2
import pose3d_common as pc

COL = ["tab:red", "tab:blue", "tab:green", "tab:purple"]
SK = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def _rgb255(name):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(name)
    return int(r * 255), int(g * 255), int(b * 255)


def _chart(series, t0, t1, ts, te, size):
    """Static chart image (BGR) + a function t -> pixel x, and for each series a function (t) -> pixel y per row."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w, h = size
    fig, axs = plt.subplots(len(series), 1, figsize=(w / 100, h / 100), dpi=100, sharex=True)
    axs = np.atleast_1d(axs)
    for ax, (jn, curves) in zip(axs, series.items()):
        for k, (name, t, v) in enumerate(curves):
            ax.plot(t, v, c="k" if k == 0 else COL[(k - 1) % len(COL)], lw=1.8 if k == 0 else 1.3, label=name)
        ax.axvspan(t0, t1, color="g", alpha=.07)
        ax.set_ylabel(f"{jn} (deg)", fontsize=9); ax.set_xlim(ts, te); ax.set_ylim(0, 190)
        ax.tick_params(labelsize=8); ax.grid(alpha=.25)
    axs[0].legend(ncol=2, fontsize=7, loc="lower right", framealpha=.85)
    axs[-1].set_xlabel("time (s)", fontsize=9)
    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
    H = img.shape[0]

    def tx(t):
        return axs[0].transData.transform(np.c_[np.atleast_1d(t), np.zeros(np.size(t))])[:, 0]

    def ty(row, t, v):
        return H - axs[row].transData.transform(np.c_[np.atleast_1d(t), np.atleast_1d(v)])[:, 1]

    boxes = [(ax.get_position().y0, ax.get_position().y1) for ax in axs]
    plt.close(fig)
    return img, tx, ty, boxes


def render(video, out, kp, kfps, kpwh, models, t0, t1, pad=2.0, fps_out=25.0, height=720, chart_w=960, skeleton=True, keep_raw=False):
    """models: {name: (J (T,17,3), t seconds)}; kp: (T,17,2) pixel keypoints at kfps."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts, te = max(0.0, t0 - pad), min(t1 + pad, (nfr - 1) / vfps if nfr > 0 else t1 + pad)
    kt = np.arange(len(kp)) / kfps
    # curves
    from compare_3d import a2d, mean_angle
    series = {}
    for jn in pc.JOINTS:
        cur = [("2D (raw RTMPose)", kt, a2d(kp, jn))]
        for name, (J, t) in models.items():
            cur.append((name, t, mean_angle(J, jn)))
        series[jn] = cur
    img, tx, ty, boxes = _chart(series, t0, t1, ts, te, (chart_w, height))
    grid = np.arange(ts, te, 1.0 / fps_out)
    X = tx(grid)
    Y = {}
    for row, (jn, curves) in enumerate(series.items()):
        for k, (name, t, v) in enumerate(curves):
            vv = np.interp(grid, t, np.nan_to_num(v, nan=np.nanmedian(v)), left=np.nan, right=np.nan)
            Y[(row, k)] = ty(row, grid, vv)
    left_x = tx(ts)[0]; right_x = tx(te)[0]
    # video geometry from the first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * vfps))
    ok, f0 = cap.read()
    if not ok:
        raise SystemExit("cannot read the video at the start time")
    fh, fw = f0.shape[:2]
    vw = int(round(fw * height / fh)) // 2 * 2
    kscale = np.array([vw / float(kpwh[0]), height / float(kpwh[1])])   # keypoint pixels -> panel pixels
    outp = pathlib.Path(out)
    raw = outp.with_suffix(".raw.mp4")
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (vw + chart_w, height))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * vfps))
    pos = int(ts * vfps)
    last = None
    colors = [_rgb255(c)[::-1] for c in COL]
    for gi, t in enumerate(grid):
        target = int(round(t * vfps))
        while pos <= target:
            ok = cap.grab(); pos += 1
            if not ok:
                break
        ok, fr = cap.retrieve() if ok else (False, None)
        if ok:
            last = cv2.resize(fr, (vw, height), interpolation=cv2.INTER_AREA)
        if last is None:
            continue
        v = last.copy()
        if skeleton:
            i = int(np.clip(round(t * kfps), 0, len(kp) - 1))
            P = kp[i] * kscale
            for a, b in SK:
                if np.isfinite(P[[a, b]]).all():
                    c = (60, 60, 230) if (a % 2 == 1 and b % 2 == 1) or (a in (5, 7, 9, 11, 13, 15) and b in (5, 7, 9, 11, 13, 15)) else (230, 120, 40)
                    cv2.line(v, tuple(P[a].astype(int)), tuple(P[b].astype(int)), c, 3, cv2.LINE_AA)
        cv2.rectangle(v, (0, 0), (210, 36), (0, 0, 0), -1)
        cv2.putText(v, f"t = {t:6.2f} s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        ch = img.copy()
        x = int(X[gi])
        cv2.line(ch, (x, 0), (x, height), (0, 0, 0), 2, cv2.LINE_AA)
        for (row, k), yy in Y.items():
            if np.isfinite(yy[gi]):
                cv2.circle(ch, (x, int(yy[gi])), 5, (0, 0, 0) if k == 0 else colors[(k - 1) % len(colors)], -1, cv2.LINE_AA)
        wr.write(np.hstack([v, ch]))
    wr.release(); cap.release()
    # h264 for sharing (browsers/phones); keep mp4v if ffmpeg is missing
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(outp)])
        if r.returncode == 0 and not keep_raw:
            raw.unlink()
        elif r.returncode != 0:
            raw.rename(outp)
    else:
        raw.rename(outp)
    return outp, (ts, te)

