"""Cut a time range out of a video and downscale it, with OpenCV only (use this if ffmpeg is not installed).
    python trim_clip.py muscle_ups.MOV clip.mp4 --start 12 --dur 28 --height 1080
Remember --start as --t-offset for run_gvhmr.py."""
import argparse, cv2
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--dur", type=float, default=30.0)
ap.add_argument("--height", type=int, default=1080)
a = ap.parse_args()
cap = cv2.VideoCapture(a.src)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a.start * fps)))
n = int(round(a.dur * fps)); w = None
for i in range(n):
    ok, f = cap.read()
    if not ok:
        break
    if w is None:
        h0, w0 = f.shape[:2]; h = min(a.height, h0); w = int(round(w0 * h / h0 / 2) * 2); h = int(h // 2 * 2)
        out = cv2.VideoWriter(a.dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    out.write(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if f.shape[0] != h else f)
out.release(); print(f"wrote {a.dst}: {i} frames at {fps:g} fps, {w}x{h}, starting at {a.start}s in the source")
