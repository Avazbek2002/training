#!/usr/bin/env python3
"""
hspu_pipeline.py - zero-shot, single-camera handstand push-up (HSPU) analysis.

  video -> crop letterbox -> pose (RTMPose on original AND 180-degree-rotated frame,
  best candidate per frame) -> clean + smooth -> gravity-tilt correction ->
  4 independent rep signals (cross-checked) -> rep segmentation -> per-rep metrics ->
  rule-based faults -> outputs.

Outputs (in --out):
  keypoints.npz        cached pose result (re-run analysis fast with --load-keypoints)
  metrics.json         per-set summaries, per-rep metrics (with set number), faults
  signals_setN.png     the 4 rep signals for each detected set, with detected bottoms
  angles_setN.png/.csv every joint angle over time (elbow, shoulder opening, hip/waist, knee,
                       body line, signed banana, segment leans); the CSV is for your own analysis
  overlay.mp4          skeleton + rep counter + fault flags
  keyframes/*.jpg      bottom/top frames of the worst rep
  feedback_prompt.md   grounded prompt: paste it (+ keyframes) into a VLM for coaching text

Setup:
  pip install rtmlib onnxruntime opencv-python-headless scipy matplotlib imageio-ffmpeg
  ViTPose backend additionally:  pip install torch torchvision transformers
  (GPU: pip install onnxruntime-gpu and use --device cuda; imageio-ffmpeg is only
   needed if ffmpeg is not already installed)

Input: .mov / .mp4 from a phone is fine. The video is first normalised with ffmpeg to an
upright, constant-frame-rate, SDR H.264 MP4 (<out>/prepared.mp4); see prepare_video().

Usage:
  python hspu_pipeline.py clip.mp4 --out out                              # RTMPose (default)
  python hspu_pipeline.py clip.mov --out out_vit --backend vitpose        # ViTPose-B
  python hspu_pipeline.py clip.mov --out out_vit --backend vitpose --device cuda \\
      --vitpose-model usyd-community/vitpose-plus-large                   # bigger ViTPose
  (use a different --out per backend, then compare the metrics.json files)
  python hspu_pipeline.py clip.mov --out out --tta-flip --tta-scales 1.0,1.25
      # test-time augmentation: fuse mirrored/rescaled passes (4 views = ~2x slower than 2 passes)
  python hspu_pipeline.py clip.mp4 --out out --load-keypoints out/keypoints.npz

All thresholds in CONFIG are uncalibrated placeholders: tune them on your own clips
(override with --rules rules.json, e.g. {"rules": {"lockout_deg_min": 170}}).
"""
import argparse
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # ops the Apple GPU lacks run on the CPU instead of crashing

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
CONFIG = {
    "count": {
        # 1) find candidate bottoms permissively; 2) judge each against the set's own typical rep
        "cand_elbow_prom_deg": 8.0,   # any dip this deep (elbow angle) is a candidate
        "cand_height_prom_bu": 0.04,  # ... or this deep in a height signal (arm lengths)
        "cand_gap_s": 0.25,
        "cluster_s": 0.4,             # candidates closer than this are one physical bottom
        "window_s": 0.2,              # +- window used to measure each dip's depth
        "top_percentile": 90,         # "typical top"   = this percentile of the signal
        "typical_quantile": 25,       # "typical bottom" = the deepest quartile of the dips
        "valid_depth": 0.7,           # depth ratio >= this           -> valid rep
        "artifact_depth": 0.25,       # depth ratio <  this           -> not an attempt (noise/adjustment)
        "abs_valid_elbow_deg": 110.0, # a rep whose elbow never gets below this can't be 'valid'
        "min_report_depth": 0.10,     # ignore dips that no signal sees deeper than this
    },
    "segment": {
        "gap_s": 0.7,        # bridge pose dropouts shorter than this inside a set
        "min_s": 2.0,        # a set must stay inverted at least this long (drops kick-up attempts)
    },
    "rules": {
        "lockout_deg_min": 165.0,          # elbow angle at the top
        "head_h_bottom_bu_max": 0.30,      # nose height above hand line at bottom (arm lengths)
        "banana_deg_max": 12.0,            # signed shoulder-hip-ankle bend: + = back arched (banana)
        "pike_deg_max": 12.0,              # same bend in the other direction (hips behind the line)
        "knee_bend_deg_max": 15.0,         # knee flexion = 180 - knee angle
        "shoulder_open_deg_min": 165.0,    # trunk-to-upper-arm angle at the top (180 = fully open)
        "hip_angle_range_deg_max": 25.0,   # shoulder-hip-knee range within a rep (kip proxy)
        "descent_s_min": 0.5,              # faster than this = uncontrolled descent
        "lean_deg_max": 20.0,              # wrist->ankle line vs true vertical, at the top
    },
}

# COCO-17 keypoint indices
NOSE = 0
SIDES = {
    "L": dict(sho=5, elb=7, wri=9, hip=11, kne=13, ank=15),
    "R": dict(sho=6, elb=8, wri=10, hip=12, kne=14, ank=16),
}
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]



# ----------------------------------------------------------------------------
# Hardware: pick the fastest usable device (NVIDIA GPU, Apple GPU/Neural Engine, or CPU)
# ----------------------------------------------------------------------------
def perf_cores():
    """Performance-core count on Apple silicon (efficiency cores slow a thread pool down); else all cores."""
    if sys.platform == "darwin":
        try:
            return int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True,
                                               stderr=subprocess.DEVNULL).strip())
        except Exception:
            pass
    return os.cpu_count() or 4


def resolve_device(req="auto"):
    """'auto' | 'cpu' | 'cuda' | 'mps' -> 'cuda' | 'mps' | 'cpu', only what this machine can really use.
    mps = Apple GPU / Neural Engine: PyTorch MPS for ViTPose, ONNX Runtime CoreML for RTMPose."""
    req = (req or "auto").lower()
    if req == "cpu":
        return "cpu"
    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
    except Exception:
        provs = []
    try:
        import torch
        t_cuda, t_mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    except Exception:
        t_cuda = t_mps = False
    cuda_ok = "CUDAExecutionProvider" in provs or t_cuda
    mps_ok = sys.platform == "darwin" and ("CoreMLExecutionProvider" in provs or t_mps)
    if req == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    ok = {"cuda": cuda_ok, "mps": mps_ok}.get(req)
    if ok is None:
        sys.exit(f"unknown --device {req!r} (auto | cpu | cuda | mps)")
    if not ok:
        print(f"WARNING: --device {req} is not available on this machine, using the CPU.")
        return "cpu"
    return req


def setup_threads():
    n = perf_cores()
    cv2.setNumThreads(n)
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass
    return n


def describe_hardware(device):
    bits = [f"{sys.platform}", f"{os.cpu_count()} logical cores ({perf_cores()} used for CPU work)"]
    try:
        import onnxruntime as ort
        bits.append("ONNX providers: " + ", ".join(p.replace("ExecutionProvider", "") for p in ort.get_available_providers()))
    except Exception:
        bits.append("onnxruntime missing")
    try:
        import torch
        bits.append(f"torch {torch.__version__} (mps {'yes' if torch.backends.mps.is_available() else 'no'}, "
                    f"cuda {'yes' if torch.cuda.is_available() else 'no'})")
    except Exception:
        pass
    print(f"hardware: {'; '.join(bits)}\ndevice: {device}")


# ----------------------------------------------------------------------------
# Video helpers
# ----------------------------------------------------------------------------
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # pip install imageio-ffmpeg  (bundles an ffmpeg binary)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def prepare_video(src, out_dir, target_fps=None, force=False, hw=True):
    """Phone footage (.mov / HEVC / HDR / variable frame rate / rotation tag) ->
    upright, constant-frame-rate, SDR H.264 MP4 (cached as <out>/prepared.mp4).

    Why: OpenCV can mishandle HEVC, ignore the rotation tag, and treats variable-frame-rate
    video as constant, which skews every time measurement (tempo, rep timing).
    ffmpeg applies the rotation automatically while transcoding."""
    src = Path(src)
    if not src.exists():
        sys.exit(f"video not found: {src}")
    dst = Path(out_dir) / "prepared.mp4"
    if dst.exists() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        return str(dst)
    ff = find_ffmpeg()
    if ff is None:
        print("WARNING: ffmpeg not found (install it, or `pip install imageio-ffmpeg`). Reading the "
              "original file directly: rotation, variable frame rate and HDR are NOT handled.")
        return str(src)
    info = subprocess.run([ff, "-hide_banner", "-i", str(src)], capture_output=True, text=True).stderr
    m = re.search(r"(\d+(?:\.\d+)?) fps", info)
    fps = int(target_fps or min(60, round(float(m.group(1))) if m else 30))
    hdr = bool(re.search(r"arib-std-b67|smpte2084|bt2020", info))
    vf_sdr = f"fps={fps},format=yuv420p"
    vf_hdr = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
              "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,"
              f"fps={fps},format=yuv420p")
    print(f"preparing {src.name}: -> {fps} fps constant, upright, "
          f"{'HDR tone-mapped to SDR, ' if hdr else ''}H.264 (this can take a minute)")
    hw_ok = hw and sys.platform == "darwin" and has_videotoolbox(ff)
    encoders = ([(["-hwaccel", "videotoolbox"], ["-c:v", "h264_videotoolbox", "-q:v", "70"], "VideoToolbox (hardware)")]
                if hw_ok else []) + [([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"], "x264 (software)")]
    for vf in ([vf_hdr, vf_sdr] if hdr else [vf_sdr]):
        for pre, enc, label in encoders:
            cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", *pre, "-i", str(src), "-map", "0:v:0", "-an",
                   "-vf", vf, *enc, "-movflags", "+faststart", str(dst)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and dst.exists():
                print(f"  encoded with {label}")
                return str(dst)
            if "hardware" in label:
                print("  hardware transcode failed, retrying in software.")
        if vf is vf_hdr:
            print("  HDR tone-mapping unavailable in this ffmpeg; retrying without it "
                  "(colours may look washed out).")
    sys.exit(f"ffmpeg failed:\n{r.stderr[-800:]}")


def has_videotoolbox(ff):
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        return "h264_videotoolbox" in out
    except Exception:
        return False


def detect_crop(path, n_samples=15, thr=6.0):
    """Find the non-black region (removes letterbox bars). Returns (x0, y0, x1, y1)."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc = None
    for i in np.linspace(0, max(n - 1, 0), n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else np.maximum(acc, g)
    cap.release()
    if acc is None:
        sys.exit(f"cannot read {path}")
    H, W = acc.shape
    rows = np.where(acc.mean(axis=1) > thr)[0]
    cols = np.where(acc.mean(axis=0) > thr)[0]
    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, W, H)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def video_fps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(fps)


def _iter_frames(path, crop, stride=1, max_frames=0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open video: {path}")
    x0, y0, x1, y1 = crop
    i = t = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            yield t, f[y0:y1, x0:x1]
            t += 1
            if max_frames and t >= max_frames:
                break
        i += 1
    cap.release()


def iter_frames(path, crop, stride=1, max_frames=0, prefetch=0):
    """Yield (t, cropped BGR frame). prefetch=N decodes up to N frames ahead on a background
    thread (OpenCV releases the GIL), so decoding overlaps with the model running on the
    previous frame instead of taking turns with it."""
    gen = _iter_frames(path, crop, stride, max_frames)
    if prefetch <= 0:
        yield from gen
        return
    q, stop, END = queue.Queue(maxsize=prefetch), threading.Event(), object()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for item in gen:
                if not put(item):
                    break
            put(END)
        except BaseException as e:          # incl. SystemExit from "cannot open video": re-raised below
            put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


# ----------------------------------------------------------------------------
# Stage 1: pose (zero-shot RTMPose, with inversion handling)
# ----------------------------------------------------------------------------
def person_stats(k, s, thr):
    vis = s > thr
    if vis.sum() < 5:
        return None
    pts = k[vis]
    ext = pts.max(0) - pts.min(0)
    return {"size": float(np.hypot(*ext)), "center": pts.mean(0), "meanconf": float(s.mean())}


def pick_person(ks, ss, thr, prev):
    """Pick the athlete among detections: big, confident, and close to the previous frame.
    (Ignores small figures such as the people printed on gym posters.)"""
    best, bj, bst = -1.0, None, None
    for j in range(len(ks)):
        st = person_stats(ks[j], ss[j], thr)
        if st is None:
            continue
        v = st["size"] * st["meanconf"]
        if prev is not None:
            d = float(np.linalg.norm(st["center"] - prev["center"]))
            v *= math.exp(-d / max(prev["size"], 1.0))
        if v > best:
            best, bj, bst = v, j, st
    return bj, bst


def inverted_ok(k, s, thr):
    """In a handstand (image coords, y down): ankles above hips above shoulders."""
    def gy(ids):
        v = [k[i, 1] for i in ids if s[i] > thr]
        return float(np.mean(v)) if v else None
    sho, hip, ank = gy((5, 6)), gy((11, 12)), gy((15, 16))
    if None in (sho, hip, ank):
        return None
    return ank < hip < sho


def _onnx_providers(tool):
    try:
        return tool.session.get_providers()
    except Exception:
        return []


class Resilient:
    """Call an accelerated model; if a call fails (e.g. CoreML cannot handle an empty detection),
    run just that call on a lazily built CPU copy. After 8 failures stay on the CPU for good."""

    def __init__(self, factory, device, label="model"):
        self.factory, self.label, self.fails, self.cpu = factory, label, 0, None
        self.fast = factory(device) if device != "cpu" else None
        if self.fast is None:
            self.cpu = factory("cpu")

    def __call__(self, *a, **k):
        if self.fast is not None:
            try:
                return self.fast(*a, **k)
            except Exception as e:
                self.fails += 1
                if self.fails == 1:
                    print(f"  note: {self.label} failed on the accelerator for one call "
                          f"({str(e).splitlines()[0][:90]}); running that call on the CPU.")
                if self.fails >= 8:
                    print(f"  {self.label}: too many accelerator failures, staying on the CPU.")
                    self.fast = None
        if self.cpu is None:
            self.cpu = self.factory("cpu")
        return self.cpu(*a, **k)


class RTMPoseBackend:
    """RTMPose (rtmlib / ONNX): YOLOX person detector + RTMPose, COCO-17 keypoints.
    device 'mps' = ONNX Runtime CoreML (Apple GPU / Neural Engine); verified by a warm-up call,
    with automatic fallback to the CPU if CoreML cannot run the models."""

    def __init__(self, mode, device):
        from rtmlib import Body  # pip install rtmlib onnxruntime
        self.device = device
        dummy = np.full((480, 640, 3), 127, np.uint8)
        try:
            self.body = Body(mode=mode, to_openpose=False, backend="onnxruntime", device=device)
            if device != "cpu":
                t0 = time.time()
                self.body(dummy)                                # first call compiles the model for the accelerator
                print(f"  RTMPose warm-up on {device}: {time.time() - t0:.1f}s")
        except Exception as e:
            if device == "cpu":
                raise
            print(f"WARNING: RTMPose could not run on {device} ({str(e)[:120]}); using the CPU.")
            self.device = "cpu"
            self.body = Body(mode=mode, to_openpose=False, backend="onnxruntime", device="cpu")
        if self.device == "mps":
            prov = _onnx_providers(getattr(self.body, "pose_model", None))
            if prov and "CoreMLExecutionProvider" not in prov:
                print("WARNING: CoreML is not active (ONNX Runtime fell back to the CPU).")
        if self.device != "cpu":      # per-call safety net: a bad frame must not kill the video
            fast = self.body
            self.body = Resilient(lambda d: fast if d != "cpu" else Body(mode=mode, to_openpose=False,
                                  backend="onnxruntime", device="cpu"), self.device, "RTMPose")

    def __call__(self, img_bgr):
        k, s = self.body(img_bgr)
        return np.asarray(k, np.float32), np.asarray(s, np.float32)


class ViTPoseBackend:
    """ViTPose (Hugging Face transformers) on person boxes from rtmlib's YOLOX detector
    (ViTPose itself needs boxes). COCO-17 keypoints, same order as RTMPose.
    --mode picks the detector size; --vitpose-model picks the ViTPose size, e.g.
    usyd-community/vitpose-base-simple | vitpose-plus-large | vitpose-plus-huge.
    Runs on CUDA, Apple MPS or CPU; an op or runtime error on an accelerator drops it to the CPU."""

    def __init__(self, model_name, mode, device):
        import torch  # pip install torch torchvision transformers
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        from rtmlib import YOLOX, Body
        self.torch = torch
        m = Body.MODE[mode]                       # only the detector is downloaded, not RTMPose
        try:
            self.det = YOLOX(m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device=device)
        except Exception as e:
            print(f"WARNING: detector could not run on {device} ({str(e)[:100]}); using the CPU.")
            self.det = YOLOX(m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device="cpu")
        if device != "cpu":
            fast_det = self.det
            self.det = Resilient(lambda d: fast_det if d != "cpu" else YOLOX(
                m["det"], model_input_size=m["det_input_size"], backend="onnxruntime", device="cpu"),
                device, "detector")
        self.dev = {"cuda": "cuda", "mps": "mps"}.get(device, "cpu")
        if self.dev == "cuda" and not torch.cuda.is_available():
            print("WARNING: torch cannot see a CUDA GPU, so ViTPose runs on the CPU (slow).")
            self.dev = "cpu"
        if self.dev == "mps" and not torch.backends.mps.is_available():
            print("WARNING: torch cannot see the Apple GPU (MPS), so ViTPose runs on the CPU (slow).")
            self.dev = "cpu"
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.model = VitPoseForPoseEstimation.from_pretrained(model_name).to(self.dev).eval()
        self.plus = "plus" in model_name.lower()   # multi-dataset MoE checkpoints need dataset_index

    def _forward(self, inputs, n_boxes):
        torch = self.torch
        def go(dev):
            kw = {"dataset_index": torch.zeros(n_boxes, dtype=torch.long, device=dev)} if self.plus else {}
            with torch.no_grad():
                return self.model(**inputs.to(dev), **kw)
        try:
            return go(self.dev)
        except RuntimeError as e:
            if self.dev == "cpu":
                raise
            print(f"WARNING: ViTPose failed on {self.dev} ({str(e)[:120]}); switching to the CPU for the rest of the run.")
            self.dev = "cpu"
            self.model.to("cpu")
            return go("cpu")

    def __call__(self, img_bgr):
        boxes = self.det(img_bgr)
        boxes = np.zeros((0, 4), np.float32) if boxes is None else np.asarray(boxes, np.float32).reshape(-1, 4)[:, :4]
        if len(boxes) == 0:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
        xywh = boxes.copy()                       # detector gives xyxy, ViTPose wants COCO xywh
        xywh[:, 2] -= xywh[:, 0]
        xywh[:, 3] -= xywh[:, 1]
        inputs = self.proc(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), boxes=[xywh], return_tensors="pt")
        out = self._forward(inputs, len(xywh))
        res = self.proc.post_process_pose_estimation(out, boxes=[xywh])[0]
        k = np.stack([r["keypoints"].float().cpu().numpy() for r in res]).astype(np.float32)
        sc = np.stack([r["scores"].float().cpu().numpy() for r in res]).astype(np.float32)
        return k, sc


def make_backend(a):
    dev = resolve_device(getattr(a, "device", "auto"))
    if a.backend == "vitpose":
        return ViTPoseBackend(a.vitpose_model, a.mode, dev), f"vitpose:{a.vitpose_model}"
    return RTMPoseBackend(a.mode, dev), f"rtmpose:{a.mode}"


def benchmark(video, crop, a, n=12):
    """Time every backend on every device this machine offers (the accelerator is not always faster)."""
    devs = ["cpu"] + [d for d in ("mps", "cuda") if resolve_device(d) == d]
    print(f"benchmark: {n} frames each, devices {devs}")
    for bk in ("rtmpose", "vitpose"):
        for dev in devs:
            try:
                body, _ = make_backend(SimpleNamespace(backend=bk, vitpose_model=a.vitpose_model, mode=a.mode, device=dev))
                run_pose(video, crop, 1, 2, body, "orig", a.conf, False)             # warm-up
                t0 = time.time()
                run_pose(video, crop, 1, n, body, "orig", a.conf, False)
                dt = (time.time() - t0) / n
                print(f"  {bk:8s} {dev:5s} {dt * 1000:7.0f} ms/frame  ({1 / dt:.1f} fps)")
            except Exception as e:
                print(f"  {bk:8s} {dev:5s} failed: {str(e)[:100]}")


# COCO-17 left/right pairs: a horizontally mirrored image swaps them
FLIP_IDX = np.arange(17)
for _a, _b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
    FLIP_IDX[_a], FLIP_IDX[_b] = _b, _a


def tta_views(flip, scales):
    """Extra (flip, scale) views to run besides the plain one. Cost = (1 + len) x model passes."""
    views = [(f, float(s)) for f in ((False, True) if flip else (False,)) for s in scales]
    return [v for v in views if v != (False, 1.0)]


def infer_view(body, img, flip, scale):
    """Run `body` on a mirrored/rescaled copy of img; return keypoints in img's own pixel
    coordinates with left/right labels restored (a mirrored person has L and R swapped)."""
    H, W = img.shape[:2]
    v = cv2.flip(img, 1) if flip else img
    fx = fy = 1.0
    if scale != 1.0:
        nw, nh = max(8, int(round(W * scale))), max(8, int(round(H * scale)))
        v = cv2.resize(v, (nw, nh), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
        fx, fy = nw / W, nh / H
    k, s = body(v)
    k = np.asarray(k, np.float32).copy()
    s = np.asarray(s, np.float32)
    if k.size == 0:
        return k.reshape(0, 17, 2), s.reshape(0, 17)
    k[..., 0] = (k[..., 0] + 0.5) / fx - 0.5
    k[..., 1] = (k[..., 1] + 0.5) / fy - 0.5
    if flip:
        k[..., 0] = W - 1 - k[..., 0]
        k = k[:, FLIP_IDX]
        s = s[:, FLIP_IDX]
    return k, s


def match_person(ks, ss, anchor_k, anchor_s, conf):
    """Index of the person in this view that is the same athlete as the anchor (or None)."""
    sa = person_stats(anchor_k, anchor_s, conf)
    if sa is None:
        return None
    best, bj = None, None
    for j in range(len(ks)):
        st = person_stats(ks[j], ss[j], conf)
        if st is None:
            continue
        d = float(np.linalg.norm(st["center"] - sa["center"])) / max(sa["size"], 1.0)
        if d < 0.5 and (best is None or d < best):
            best, bj = d, j
    return bj


def fuse_keypoints(Ks, Ss, size):
    """Confidence-weighted average of V views of one person.
    With >=3 views, a view whose point is far from the per-point median (> 6% of body size) is
    dropped first, so one bad view cannot drag the mean. Returns (kp, score, spread_px);
    spread is the weighted std across views, a free per-point uncertainty estimate."""
    K = np.stack(Ks).astype(np.float64)          # V,17,2
    S = np.stack(Ss).astype(np.float64)          # V,17
    keep = np.ones(S.shape, bool)
    if len(K) >= 3:
        d = np.linalg.norm(K - np.median(K, axis=0), axis=2)
        keep = d <= max(0.06 * size, 4.0)
        keep |= d == d.min(axis=0)               # never drop every view of a point
    w = np.clip(S, 1e-3, None) * keep
    wsum = w.sum(0)
    kp = (K * w[..., None]).sum(0) / wsum[:, None]
    sc = (S * keep).sum(0) / keep.sum(0)
    spread = np.sqrt((w * np.sum((K - kp) ** 2, axis=2)).sum(0) / wsum)
    return kp.astype(np.float32), sc.astype(np.float32), spread.astype(np.float32)


def predict_views(frame, body, orientation, conf, check_inverted, views=(), prev=None, max_people=4):
    """Pose for ONE image: run the original and/or 180-rotated frame, keep the better orientation,
    then run the extra TTA `views` on that orientation only. Returns None (no athlete found) or
    dict(name, Ks, Ss, st): Ks/Ss are lists of [17,2]/[17] arrays in the frame's own pixel
    coordinates, the anchor (un-augmented) view first. Fusing them is left to the caller."""
    H, W = frame.shape[:2]
    cands = []
    if orientation in ("both", "orig"):
        k, s = body(frame)
        cands.append(("orig", np.asarray(k, dtype=np.float32), np.asarray(s, dtype=np.float32)))
    if orientation in ("both", "rot"):
        k, s = body(cv2.rotate(frame, cv2.ROTATE_180))
        k = np.asarray(k, dtype=np.float32).copy()
        if k.size:  # map back to the original frame
            k[..., 0] = W - 1 - k[..., 0]
            k[..., 1] = H - 1 - k[..., 1]
        cands.append(("rot", k, np.asarray(s, dtype=np.float32)))
    best = None
    for name, k, s in cands:
        if len(k) == 0:
            continue
        j, st = pick_person(k, s, conf, prev)
        if j is None:
            continue
        q = st["meanconf"]
        if check_inverted:
            ok = inverted_ok(k[j], s[j], conf)
            q *= 1.0 if ok else (0.6 if ok is None else 0.25)
        if best is None or q > best[0]:
            best = (q, name, k[j], s[j], st, k, s)
    if best is None:
        return None
    _, name, k, s, st, k_all, s_all = best
    Ks, Ss = [k], [s]
    if views:
        base = frame if name == "orig" else cv2.rotate(frame, cv2.ROTATE_180)
        for fl, sc_ in views:
            kv, sv = infer_view(body, base, fl, sc_)
            if name == "rot" and len(kv):
                kv = kv.copy()
                kv[..., 0] = W - 1 - kv[..., 0]
                kv[..., 1] = H - 1 - kv[..., 1]
            j = match_person(kv, sv, k, s, conf) if len(kv) else None
            Ks.append(kv[j] if j is not None else None)
            Ss.append(sv[j] if j is not None else None)
    order = sorted((i for i in range(len(k_all)) if person_stats(k_all[i], s_all[i], conf) is not None),
                   key=lambda i: -person_stats(k_all[i], s_all[i], conf)["size"])[:max_people]
    return dict(name=name, Ks=Ks, Ss=Ss, st=st, All=[(k_all[i], s_all[i]) for i in order])


def run_pose(video, crop, stride, max_frames, body, orientation, conf, check_inverted, views=()):
    """views: extra test-time-augmentation views (see tta_views). They run only on the orientation
    that won the per-frame comparison, so cost is (2 + len(views)) passes, not 2 x (1 + len)."""
    KP, SC, UNC, USED, ref, prev = [], [], [], [], None, None
    for t, frame in iter_frames(video, crop, stride, max_frames, prefetch=6):
        if ref is None:
            ref = frame.copy()
        res = predict_views(frame, body, orientation, conf, check_inverted, views, prev)
        if res is None:
            KP.append(np.full((17, 2), np.nan, np.float32))
            SC.append(np.zeros(17, np.float32))
            UNC.append(np.full(17, np.nan, np.float32))
            USED.append("none")
        else:
            k, s, st = res["Ks"][0], res["Ss"][0], res["st"]
            unc = np.full(17, np.nan, np.float32)
            got = [(kk, ss) for kk, ss in zip(res["Ks"], res["Ss"]) if kk is not None]
            if len(got) > 1:
                k, s, unc = fuse_keypoints([g[0] for g in got], [g[1] for g in got], st["size"])
                st = person_stats(k, s, conf) or st
            KP.append(k.astype(np.float32))
            SC.append(s.astype(np.float32))
            UNC.append(unc)
            USED.append(res["name"])
            prev = st
        if t % 25 == 0:
            print(f"  pose: frame {t} ({USED[-1]})", flush=True)
    if not KP:
        sys.exit("no frames read")
    return np.stack(KP), np.stack(SC), USED, ref, np.stack(UNC)


# ----------------------------------------------------------------------------
# Stage 2: cleaning, camera tilt, geometry
# ----------------------------------------------------------------------------
def clean_keypoints(kp, sc, fps, conf):
    """Drop low-confidence points, interpolate gaps, median + Savitzky-Golay smoothing."""
    out = kp.astype(float).copy()
    T = len(out)
    out[sc < conf] = np.nan
    win = max(int(round(fps * 0.25)) // 2 * 2 + 1, 5)
    if win > T:
        win = T if T % 2 == 1 else T - 1
    for j in range(out.shape[1]):
        for c in range(2):
            y = out[:, j, c]
            good = ~np.isnan(y)
            if good.sum() < max(5, T // 10):
                out[:, j, c] = np.nan
                continue
            y = np.interp(np.arange(T), np.where(good)[0], y[good])
            y = median_filter(y, size=5, mode="nearest")
            if win >= 5:
                y = savgol_filter(y, win, 2)
            out[:, j, c] = y
    return out


def estimate_tilt_deg(frame, max_dev=15.0, top_k=25):
    """Camera roll from long near-vertical scene lines (walls, pipes, posts).
    Returns degrees by which 'scene vertical' leans to image-right (0 if unsure).
    Does not correct perspective convergence from a tilted-up camera."""
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(g, 60, 160)
    H = frame.shape[0]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=int(0.15 * H), maxLineGap=8)
    if lines is None:
        return 0.0
    angs, lens = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):  # shape differs across OpenCV versions
        dx, dy = float(x2 - x1), float(y2 - y1)
        if dy > 0:
            dx, dy = -dx, -dy
        if dy == 0:
            continue
        a = math.degrees(math.atan2(dx, -dy))
        if abs(a) <= max_dev:
            angs.append(a)
            lens.append(math.hypot(dx, dy))
    if len(angs) < 3:
        return 0.0
    order = np.argsort(lens)[::-1][:top_k]
    return float(np.median(np.array(angs)[order]))


def rotate_points(P, deg, center):
    phi = math.radians(deg)
    c, s = math.cos(phi), math.sin(phi)
    R = np.array([[c, -s], [s, c]])
    return (P - center) @ R.T + center


def angle3(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def ang_from_up(v):
    """Signed degrees from image-up; + = leaning to image-right."""
    return np.degrees(np.arctan2(v[..., 0], -v[..., 1]))


def pick_side(sc):
    ids_by_side = {k: list(v.values()) for k, v in SIDES.items()}
    return max(ids_by_side, key=lambda k: float(np.mean([np.median(sc[:, i]) for i in ids_by_side[k]])))


def estimate_facing(kp_raw, sc, conf, override="auto"):
    """+1 if the athlete faces image-right, -1 if image-left (nose sits in front of the ears)."""
    if override in ("left", "right"):
        return 1 if override == "right" else -1
    ear = np.where(sc[:, [3, 4]] > conf, kp_raw[:, [3, 4], 0], np.nan)
    d = np.where(sc[:, 0] > conf, kp_raw[:, 0, 0], np.nan) - np.nanmean(ear, axis=1)
    d = d[~np.isnan(d)]
    if len(d) < 10:
        print("  facing: nose/ears not visible enough, assuming RIGHT (set --facing left|right)")
        return 1
    f = 1 if np.median(d) >= 0 else -1
    print(f"  facing: {'right' if f > 0 else 'left'} (from nose vs ears; override with --facing)")
    return f


def joint_angles(P, facing):
    """All joint angles per frame, in degrees (side view, image plane).
      elbow_deg          shoulder-elbow-wrist              180 = straight arm
      shoulder_open_deg  hip-shoulder-elbow (trunk vs arm) 180 = arm in line with trunk
      hip_deg            shoulder-hip-knee (waist)         180 = torso and thigh in line
      knee_deg           hip-knee-ankle                    180 = straight leg
      body_line_deg      shoulder-hip-ankle                180 = straight body
      banana_deg         SIGNED bend of the body line: + = back arched (hips toward the facing
                         side of the shoulder-ankle line = banana), - = piked
      *_lean_deg         segment angle from true vertical, + = leaning toward the facing side"""
    sho, elb, wri, hip, kne, ank = (P[k] for k in ("sho", "elb", "wri", "hip", "kne", "ank"))
    A = {
        "elbow_deg": angle3(sho, elb, wri),
        "shoulder_open_deg": angle3(hip, sho, elb),
        "hip_deg": angle3(sho, hip, kne),
        "knee_deg": angle3(hip, kne, ank),
        "body_line_deg": angle3(sho, hip, ank),
    }
    u, v = ank - sho, hip - sho
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    side_sign = facing * np.sign(-u[:, 1]) * np.sign(cross)   # + = hip on the facing side of the chord
    A["banana_deg"] = side_sign * (180.0 - A["body_line_deg"])
    A["arm_lean_deg"] = facing * ang_from_up(sho - wri)
    A["trunk_lean_deg"] = facing * ang_from_up(hip - sho)
    A["leg_lean_deg"] = facing * ang_from_up(ank - hip)
    return A


def build_signals(kp, side, facing=1):
    ids = SIDES[side]
    P = {k: kp[:, v] for k, v in ids.items()}
    arm = float(np.nanmedian(np.linalg.norm(P["sho"] - P["elb"], axis=1)
                             + np.linalg.norm(P["elb"] - P["wri"], axis=1)))
    ground_y = float(np.nanmedian(P["wri"][:, 1]))  # hands are planted: wrist line = ground

    def h(p):  # height above the hand line, in arm lengths ("body units")
        return (ground_y - p[:, 1]) / arm

    sig = {
        "elbow_deg": angle3(P["sho"], P["elb"], P["wri"]),
        "shoulder_h": h(P["sho"]),
        "hip_h": h(P["hip"]),
        "ankle_h": h(P["ank"]),
    }
    extra = {"nose_h": h(kp[:, NOSE])}
    extra.update(joint_angles(P, facing))
    return P, arm, ground_y, sig, extra


# ----------------------------------------------------------------------------
# Stage 3: reps, metrics, faults
# ----------------------------------------------------------------------------
def fill(x):
    x = np.asarray(x, float)
    if np.all(np.isnan(x)):
        return np.zeros_like(x)
    return np.where(np.isnan(x), np.nanmedian(x), x)


def find_bottoms(x, fps, prom, min_gap_s):
    idx, _ = find_peaks(-fill(x), prominence=prom, distance=max(1, int(min_gap_s * fps)))
    return idx


def win(idx, w, T):
    return slice(max(0, idx - w), min(T, idx + w + 1))


def rep_metrics(i, s, b, e, top, fps, sig, extra, P, arm):
    """s/e = frames where the rep leaves/returns to within 10% of the top; b = bottom;
    top = frame of the peak (lockout) that ends the rep."""
    T = len(sig["elbow_deg"])
    w = max(1, int(round(0.15 * fps)))
    seg = slice(s, e + 1)
    sh = sig["shoulder_h"][seg]
    rom = float(np.nanmax(sh) - np.nanmin(sh))
    low = sh <= (np.nanmin(sh) + 0.1 * rom)
    lean = np.abs(ang_from_up(P["ank"] - P["wri"]))
    hipang = extra["hip_deg"][seg]
    m = dict(
        rep=i + 1,
        t_start_s=s / fps, t_bottom_s=b / fps, t_end_s=e / fps,
        descent_s=(b - s) / fps, ascent_s=(e - b) / fps, pause_s=float(low.sum() / fps),
        min_elbow_deg=float(np.nanmin(sig["elbow_deg"][seg])),
        lockout_deg=float(np.nanmax(sig["elbow_deg"][e:min(T, top + w + 1)])),
        rom_bu=rom,
        head_h_bottom_bu=float(np.nanmin(extra["nose_h"][win(b, w, T)])),
        banana_deg_max=float(np.nanmax(extra["banana_deg"][seg])),
        banana_deg_min=float(np.nanmin(extra["banana_deg"][seg])),
        knee_flexion_deg_max=float(180.0 - np.nanmin(extra["knee_deg"][seg])),
        shoulder_open_top_deg=float(extra["shoulder_open_deg"][top]),
        hip_angle_range_deg=float(np.nanmax(hipang) - np.nanmin(hipang)),
        lean_deg_top=float(lean[top]),
        stack_sho_over_wri_bu=float(abs(P["sho"][top, 0] - P["wri"][top, 0]) / arm),
        stack_hip_over_sho_bu=float(abs(P["hip"][top, 0] - P["sho"][top, 0]) / arm),
    )
    # every joint angle: value at the top (lockout), at the bottom, and min/max/mean over the rep
    m["angles"] = {}
    for name, x in extra.items():
        if name.endswith("_deg"):
            xs = x[seg]
            m["angles"][name] = dict(top=float(x[top]), bottom=float(x[b]), min=float(np.nanmin(xs)),
                                     max=float(np.nanmax(xs)), mean=float(np.nanmean(xs)))
    return m


def evaluate_faults(m, r):
    def bad(v, cond):
        return v == v and cond  # NaN never flags (shows up as null in the JSON instead)
    f = []
    if bad(m["lockout_deg"], m["lockout_deg"] < r["lockout_deg_min"]):
        f.append("incomplete_lockout")
    if bad(m["head_h_bottom_bu"], m["head_h_bottom_bu"] > r["head_h_bottom_bu_max"]):
        f.append("shallow_depth")
    if bad(m["banana_deg_max"], m["banana_deg_max"] > r["banana_deg_max"]):
        f.append("banana_arch")
    if bad(m["banana_deg_min"], m["banana_deg_min"] < -r["pike_deg_max"]):
        f.append("pike")
    if bad(m["knee_flexion_deg_max"], m["knee_flexion_deg_max"] > r["knee_bend_deg_max"]):
        f.append("knee_bend")
    if bad(m["shoulder_open_top_deg"], m["shoulder_open_top_deg"] < r["shoulder_open_deg_min"]):
        f.append("limited_shoulder_opening")
    if bad(m["hip_angle_range_deg"], m["hip_angle_range_deg"] > r["hip_angle_range_deg_max"]):
        f.append("kipping")
    if bad(m["descent_s"], m["descent_s"] < r["descent_s_min"]):
        f.append("uncontrolled_descent")
    if bad(m["lean_deg_top"], m["lean_deg_top"] > r["lean_deg_max"]):
        f.append("leaning_off_vertical")
    return f


def inverted_mask(kp, sc, conf):
    """True where the athlete is upside down: ankles above hips above shoulders above wrists
    (image y grows downward). Frames with missing joints are False; short gaps are bridged later.
    This is the 'active state' for handstand push-ups. Another exercise would define its own."""
    def gy(ids):
        ys = np.where(sc[:, ids] > conf, kp[:, ids, 1], np.nan)
        return np.nanmean(ys, axis=1)
    ank, hip, sho, wri = gy([15, 16]), gy([11, 12]), gy([5, 6]), gy([9, 10])
    return (ank < hip) & (hip < sho) & (sho < wri)


def bool_runs(b):
    """Run-length encode a boolean array: [(value, start, end_exclusive), ...]."""
    out, start = [], 0
    for i in range(1, len(b) + 1):
        if i == len(b) or b[i] != b[start]:
            out.append((bool(b[start]), start, i))
            start = i
    return out


def detect_segments(kp, sc, fps, conf, cfg):
    """Find the sets: stretches where the athlete is continuously inverted.
    Empty frames, walking, standing and chalking up are excluded automatically.
    Returns ([(start, end_exclusive), ...], diagnostics)."""
    sg = cfg["segment"]
    T = len(kp)
    inv = inverted_mask(kp, sc, conf)
    gap, mn = int(sg["gap_s"] * fps), int(sg["min_s"] * fps)
    b = inv.copy()
    for v, s, e in bool_runs(inv):               # bridge short dropouts (pose misses, one bad frame)
        if not v and (e - s) <= gap and s > 0 and e < T:
            b[s:e] = True
    # no padding: standing/walking frames at the edges would corrupt the height signals
    segs = [(s, e) for v, s, e in bool_runs(b) if v and (e - s) >= mn]
    info = dict(athlete_detected_frac=float(np.mean((sc > conf).sum(1) >= 5)),
                inverted_frac=float(inv.mean()))
    return segs, info


def depth_events(sig, fps, cc):
    """Find every plausible bottom, then judge each by how deep it goes compared with this set's
    own typical rep:  depth ratio = (typical top - dip) / (typical top - typical bottom).
    Measured on all four signals at the event time, then the median is taken, so a wobble seen by
    only one signal gets a low ratio. 'Typical bottom' is the deepest quartile of the set's dips,
    so fatigue (shallower later reps) lowers the ratio of those reps instead of redefining normal.
    Returns (events, attempts_per_signal); events = [{idx, ratio, by_signal, cls}], cls in
    valid | partial | artifact."""
    names = list(sig)
    T = len(sig[names[0]])
    X = {k: fill(v) for k, v in sig.items()}
    cand = []
    for k in names:
        prom = cc["cand_elbow_prom_deg"] if k == "elbow_deg" else cc["cand_height_prom_bu"]
        cand += [int(i) for i in find_bottoms(X[k], fps, prom, cc["cand_gap_s"])]
    if not cand:
        return [], {k: 0 for k in names}
    cand.sort()
    gap, dw = int(cc["cluster_s"] * fps), max(1, int(cc["window_s"] * fps))
    groups = [[cand[0]]]
    for i in cand[1:]:                            # same physical bottom seen by several signals
        if i - groups[-1][-1] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    idx = []
    for g in groups:
        c = int(np.median(g))
        lo, hi = max(0, c - dw), min(T, c + dw + 1)
        idx.append(lo + int(np.argmin(X["elbow_deg"][lo:hi])))
    E = len(idx)
    ratio = {}
    dips = {}
    for k in names:
        dips[k] = np.array([X[k][max(0, i - dw):i + dw + 1].min() for i in idx])
        top = float(np.percentile(X[k], cc["top_percentile"]))
        deep = float(np.percentile(dips[k], cc["typical_quantile"]) if E >= 4 else dips[k].min())
        span = top - deep
        ratio[k] = np.clip((top - dips[k]) / span, 0, 1.5) if span > 1e-9 else np.zeros(E)
    med = np.median(np.vstack([ratio[k] for k in names]), axis=0)
    events = []
    for e in range(E):
        r = float(med[e])
        if max(float(ratio[k][e]) for k in names) < cc["min_report_depth"]:
            continue                              # not even one signal sees a real dip: pure noise
        cls = "valid" if r >= cc["valid_depth"] else ("partial" if r >= cc["artifact_depth"] else "artifact")
        if cls == "valid" and dips["elbow_deg"][e] > cc["abs_valid_elbow_deg"]:
            cls = "partial"                       # absolute anchor: relative depth alone can't catch a set of all-shallow reps
        events.append(dict(idx=idx[e], ratio=r, cls=cls,
                           by_signal={k: float(ratio[k][e]) for k in names}))
    counts = {k: int(sum(1 for e in range(E) if ratio[k][e] >= cc["artifact_depth"])) for k in names}
    return events, counts


def analyse(kp_raw, sc, fps, W, H, tilt, conf, cfg, facing_opt="auto"):
    T = len(kp_raw)
    kp = clean_keypoints(kp_raw, sc, fps, conf)
    kp_c = rotate_points(kp.reshape(-1, 2), -tilt, np.array([W / 2.0, H / 2.0])).reshape(kp.shape)
    side = pick_side(sc)
    facing = estimate_facing(kp_raw, sc, conf, facing_opt)
    P, arm, ground_y, sig, extra = build_signals(kp_c, side, facing)
    if not np.isfinite(arm) or arm <= 0:
        raise ValueError("could not measure arm length: pose confidence too low in this segment")

    cc = cfg["count"]
    events, counts = depth_events(sig, fps, cc)
    keep = [e for e in events if e["cls"] != "artifact"]          # attempts: valid + partial
    n_attempts = len(keep)
    n_valid = sum(e["cls"] == "valid" for e in keep)
    agree = (max(counts.values()) - min(counts.values())) <= 1
    primary = next((k for k in ("elbow_deg", "shoulder_h", "hip_h", "ankle_h") if counts[k] == n_attempts),
                   "elbow_deg")
    v = [e["idx"] for e in keep]
    x = fill(sig[primary])

    reps = []
    for i, b in enumerate(v):
        lo = int(v[i - 1]) if i > 0 else 0
        hi = int(v[i + 1]) if i + 1 < len(v) else T - 1
        b = int(b)
        pk_s = lo + int(np.argmax(x[lo:b + 1]))      # top before the bottom
        pk_e = b + int(np.argmax(x[b:hi + 1]))       # top after the bottom
        thr_s = x[pk_s] - 0.1 * (x[pk_s] - x[b])
        thr_e = x[pk_e] - 0.1 * (x[pk_e] - x[b])
        s = pk_s + int(np.max(np.where(x[pk_s:b + 1] >= thr_s)[0]))   # last frame still at the top
        e = b + int(np.min(np.where(x[b:pk_e + 1] >= thr_e)[0]))      # first frame back at the top
        m = rep_metrics(i, s, b, e, pk_e, fps, sig, extra, P, arm)
        ev = keep[i]
        m["rep_class"], m["depth_ratio"], m["depth_ratio_by_signal"] = ev["cls"], ev["ratio"], ev["by_signal"]
        m["faults"] = evaluate_faults(m, cfg["rules"])
        if ev["cls"] == "partial":
            m["faults"].insert(0, "partial_rep")
        m["_idx"] = (s, int(b), e)
        reps.append(m)

    ids = list(SIDES[side].values())
    fault_counts = {}
    for m in reps:
        for f in m["faults"]:
            fault_counts[f] = fault_counts.get(f, 0) + 1
    drift = (float((P["wri"][v[-1], 0] - P["wri"][v[0], 0]) / arm) if len(v) >= 2 else None)

    res = dict(
        summary=dict(
            valid_reps=n_valid, partial_reps=n_attempts - n_valid, attempts=n_attempts,
            rejected_candidates=[dict(t_s=e["idx"] / fps, depth_ratio=e["ratio"])
                                 for e in events if e["cls"] == "artifact"],
            reps_by_signal=counts, signals_agree=bool(agree),
            primary_signal=primary, near_side=side, facing="right" if facing > 0 else "left",
            camera_tilt_deg=float(tilt),
            arm_length_px=arm, fps=float(fps), n_frames=int(T),
            frames_with_good_near_side_pose=float(np.mean((sc[:, ids] > conf).all(1))),
            wrist_drift_bu=drift, fault_counts=fault_counts,
        ),
        reps=reps,
    )
    aux = dict(sig=sig, extra=extra, events=events, primary=primary, kp=kp)
    return res, aux


# ----------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------
def clean_json(o):
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 3)
    if isinstance(o, np.integer):
        return int(o)
    return o


def mark_events(ax, events, t, label=False):
    """red = valid rep, orange = partial rep, grey dashed = rejected candidate (noise/adjustment)."""
    for e in events:
        style = dict(valid=dict(color="r", alpha=0.35, lw=1.2), partial=dict(color="orange", alpha=0.9, lw=1.6),
                     artifact=dict(color="gray", alpha=0.9, lw=1.0, ls="--"))[e["cls"]]
        ax.axvline(t[e["idx"]], **style)
        if label:
            ax.text(t[e["idx"]], 1.0, f"{e['ratio']:.2f}", transform=ax.get_xaxis_transform(),
                    fontsize=7, ha="center", va="bottom")


def plot_signals(path, sig, events, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(sig), 1, figsize=(10, 2.0 * len(sig)), sharex=True)
    T = len(next(iter(sig.values())))
    t = np.arange(T) / fps
    nv = sum(e["cls"] == "valid" for e in events)
    npart = sum(e["cls"] == "partial" for e in events)
    nart = sum(e["cls"] == "artifact" for e in events)
    for j, (ax, (k, x)) in enumerate(zip(axs, sig.items())):
        ax.plot(t, x, lw=1)
        mark_events(ax, events, t, label=(j == 0))
        ax.set_ylabel(k)
    axs[0].set_title(f"{nv} valid (red) | {npart} partial (orange) | {nart} rejected (grey dashed)"
                     "   numbers = depth ratio", fontsize=8, loc="right", pad=14)
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_angles_csv(path, aux, s0, fps):
    cols = dict(aux["sig"])
    cols.update(aux["extra"])
    names = list(cols)
    T = len(cols[names[0]])
    M = np.column_stack([(np.arange(T) + s0) / fps] + [np.asarray(cols[n], float) for n in names])
    np.savetxt(path, M, delimiter=",", header=",".join(["time_s"] + names), comments="", fmt="%.3f")


def plot_angles(path, aux, fps, ncols=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [k for k in aux["extra"] if k.endswith("_deg")]
    rows = (len(names) + ncols - 1) // ncols
    fig, axs = plt.subplots(rows, ncols, figsize=(11, 2.2 * rows), sharex=True)
    axs = np.atleast_1d(axs).ravel()
    t = np.arange(len(aux["extra"][names[0]])) / fps
    for ax, n in zip(axs, names):
        ax.plot(t, aux["extra"][n], lw=1)
        ax.set_ylabel(n, fontsize=8)
        mark_events(ax, aux["events"], t)
    for ax in axs[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def worst_rep(reps):
    if not reps:
        return None
    return max(reps, key=lambda m: (len(m["faults"]), -m["lockout_deg"] if m["lockout_deg"] == m["lockout_deg"] else 0))


def render(video, crop, stride, kp, sc, fps, res, out_dir, conf, max_frames, segs, angles=None):
    out_dir = Path(out_dir)
    (out_dir / "keyframes").mkdir(exist_ok=True)
    reps = res["reps"]
    wr = worst_rep(reps)
    keyframes = {}
    if wr:
        s, b, e = wr["_idx"]
        keyframes[b] = f"set{wr['set']}_rep{wr['rep']}_bottom.jpg"
        keyframes[e] = f"set{wr['set']}_rep{wr['rep']}_top.jpg"
    writer = None
    for t, frame in iter_frames(video, crop, stride, max_frames, prefetch=6):
        if t >= len(kp):
            break
        img = frame.copy()
        for a, b_ in BONES:
            if sc[t, a] > conf and sc[t, b_] > conf and not np.isnan(kp[t, a]).any() and not np.isnan(kp[t, b_]).any():
                cv2.line(img, tuple(int(v) for v in kp[t, a]), tuple(int(v) for v in kp[t, b_]), (0, 255, 0), 3)
        for j in range(17):
            if sc[t, j] > conf and not np.isnan(kp[t, j]).any():
                cv2.circle(img, tuple(int(v) for v in kp[t, j]), 5, (0, 0, 255), -1)
        cur = next((k for k, (s0, e1) in enumerate(segs, 1) if s0 <= t < e1), None)
        if cur is None:
            txt = ["not analysed (no handstand)"]
        else:
            done = [m for m in reps if m["set"] == cur and m["_idx"][1] <= t]
            nvalid = sum(m["rep_class"] == "valid" for m in done)
            npart = len(done) - nvalid
            txt = [f"set {cur}  reps: {nvalid}" + (f"  (+{npart} partial)" if npart else "")]
            if done:
                last = done[-1]
                txt.append(f"rep {last['rep']}: " + (", ".join(last["faults"]) or "no flags"))
            if angles:
                def g(k, fmt=".0f"):
                    v = angles[k][t]
                    return "--" if np.isnan(v) else format(v, fmt)
                txt.append(f"elbow {g('elbow_deg')}  shoulder {g('shoulder_open_deg')}")
                txt.append(f"hip {g('hip_deg')}  knee {g('knee_deg')}  banana {g('banana_deg', '+.0f')}")
        for k, line in enumerate(txt):
            cv2.putText(img, line, (12, 34 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
            cv2.putText(img, line, (12, 34 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (w, h))
        writer.write(img)
        if t in keyframes:
            cv2.imwrite(str(out_dir / "keyframes" / keyframes[t]), img)
    if writer is None:
        sys.exit("render: no frames were read from the video (wrong path, or crop/stride mismatch)")
    writer.release()
    return sorted(keyframes.values())


PROMPT = """You are an experienced calisthenics coach reviewing handstand push-ups (one or more
sets) filmed from the side with a single camera. Only the stretches where the athlete was
inverted were analysed; time spent preparing or off-camera was ignored.

Rules
- Use ONLY the measurements below. Do not invent numbers. If a value is null, say it could not be measured.
- Fault flags come from uncalibrated placeholder thresholds: phrase them as "likely", not as fact.
- If a set's `signals_agree` is false or its `frames_with_good_near_side_pose` is low, say that set's analysis is unreliable.
- Angle conventions: 180 = straight for elbow, hip (waist), knee and body_line; shoulder_open 180 = arm in line with the
  trunk; banana_deg > 0 = back arched (banana), < 0 = piked; *_lean_deg > 0 = leaning toward the facing side.
  Each rep has an `angles` block with top (lockout), bottom, min, max, mean per joint.
- `rep_class` is valid or partial. A partial is a real attempt that did not go deep enough (a no-rep); report it
  separately from valid reps. `rejected_candidates` are dips judged to be noise or adjustments, not attempts:
  mention them only if there are several. `depth_ratio` is 1.0 for a full-depth rep.
- Each rep carries a `set` number; compare sets (e.g. fatigue) only if there is more than one.
- No medical advice.

Write
1. A 2-sentence summary of the set (rep count, overall quality).
2. The 2-3 most important issues, each tied to a metric and the rep numbers.
3. One concrete cue or drill per issue.
4. Any measurement you do not trust, and why.

Keyframes (bottom/top of the worst rep): {frames}

Measurements:
```json
{data}
```
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", default="out")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (mps = Apple GPU/Neural Engine)")
    ap.add_argument("--no-hwaccel", action="store_true", help="do not use macOS VideoToolbox for the ffmpeg step")
    ap.add_argument("--benchmark", action="store_true", help="time each model on each device with the first frames, then exit")
    ap.add_argument("--backend", default="rtmpose", choices=["rtmpose", "vitpose"],
                    help="pose model family (ViTPose needs: pip install torch torchvision transformers)")
    ap.add_argument("--vitpose-model", default="usyd-community/vitpose-base-simple",
                    help="Hugging Face ViTPose checkpoint (used with --backend vitpose)")
    ap.add_argument("--mode", default="balanced", choices=["performance", "balanced", "lightweight"],
                    help="model size: RTMPose+detector (rtmpose) or the YOLOX detector only (vitpose)")
    ap.add_argument("--orientation", default="both", choices=["both", "orig", "rot"],
                    help="run pose on original, 180-rotated, or both (best per frame)")
    ap.add_argument("--tta-flip", action="store_true",
                    help="test-time augmentation: also run on the mirrored frame and fuse (2x cost)")
    ap.add_argument("--tta-scales", default="1.0",
                    help="comma list of extra frame scales to fuse, e.g. 1.0,1.25 (combined with "
                         "--tta-flip it runs every flip x scale combination)")
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--tilt", type=float, default=None, help="override camera roll estimate (deg)")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--facing", default="auto", choices=["auto", "left", "right"],
                    help="which way you face in the image; sets the sign of banana/lean angles")
    ap.add_argument("--no-trim", action="store_true",
                    help="analyse the whole clip instead of only the detected handstand sets")
    ap.add_argument("--no-prepare", action="store_true",
                    help="skip the ffmpeg normalisation step (.mov/HEVC/HDR/VFR/rotation handling)")
    ap.add_argument("--fps", type=int, default=None,
                    help="target constant fps for the prepared video (default: source rate, max 60)")
    ap.add_argument("--not-inverted", action="store_true", help="disable the inverted-skeleton check")
    ap.add_argument("--rules", help="JSON file overriding CONFIG (partial dicts are merged)")
    ap.add_argument("--load-keypoints", help="reuse keypoints.npz from an earlier run")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()

    cfg = json.loads(json.dumps(CONFIG))
    if a.rules:
        for sect, vals in json.load(open(a.rules)).items():
            cfg[sect].update(vals)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.device = resolve_device(a.device)
    setup_threads()
    describe_hardware(a.device)
    if a.video and not a.no_prepare:
        a.video = prepare_video(a.video, out, a.fps, hw=not a.no_hwaccel)

    if a.load_keypoints:
        d = np.load(a.load_keypoints)
        kp, sc = d["kp"], d["sc"]
        fps, W, H = float(d["fps"]), int(d["W"]), int(d["H"])
        crop, tilt = tuple(int(v) for v in d["crop"]), float(d["tilt"])
        backend_name = str(d["backend"]) if "backend" in d else "unknown"
    else:
        if not a.video:
            sys.exit("give a video path (or --load-keypoints)")
        fps = video_fps(a.video) / a.stride
        cap = cv2.VideoCapture(a.video)
        ok, f0 = cap.read()
        cap.release()
        if not ok:
            sys.exit(f"cannot read {a.video}")
        crop = (0, 0, f0.shape[1], f0.shape[0]) if a.no_crop else detect_crop(a.video)
        print(f"crop {crop}, fps {fps:.1f}")
        if a.benchmark:
            benchmark(a.video, crop, a)
            return
        backend, backend_name = make_backend(a)
        print(f"pose backend: {backend_name}")
        views = tta_views(a.tta_flip, [float(x) for x in a.tta_scales.split(",") if x.strip()])
        if views:
            print(f"TTA: {1 + len(views)} views per frame "
                  f"(+{len(views)} extra passes on the winning orientation): "
                  + ", ".join(f"{'flip ' if f else ''}x{sc_:g}" for f, sc_ in [(False, 1.0)] + views))
        kp, sc, used, ref, unc = run_pose(a.video, crop, a.stride, a.max_frames, backend,
                                          a.orientation, a.conf, not a.not_inverted, views)
        H, W = ref.shape[:2]
        tilt = estimate_tilt_deg(ref)
        print(f"pose chose: " + ", ".join(f"{n}={used.count(n)}" for n in set(used)))
        if views:
            ok = np.isfinite(unc)
            if ok.any():
                print(f"TTA view disagreement: median {np.median(unc[ok]):.1f}px, "
                      f"90th pct {np.percentile(unc[ok], 90):.1f}px (spread across views, per keypoint)")
        np.savez(out / "keypoints.npz", kp=kp, sc=sc, fps=fps, W=W, H=H, crop=np.array(crop), tilt=tilt,
                 backend=backend_name + (f"+tta{len(views) + 1}" if views else ""), unc=unc)
    if a.tilt is not None:
        tilt = a.tilt
    print(f"camera tilt estimate: {tilt:.2f} deg")

    # ---- 1. find when the exercise actually happens (skip empty frames and prep) ------
    T = len(kp)
    if a.no_trim:
        segs, info = [(0, T)], {}
    else:
        segs, info = detect_segments(kp, sc, fps, a.conf, cfg)
        found = ", ".join(f"{s0 / fps:.1f}-{e1 / fps:.1f}s" for s0, e1 in segs) or "NONE FOUND"
        print(f"handstand sets: {found}  (athlete detected in {info['athlete_detected_frac']:.0%} "
              f"of frames, inverted in {info['inverted_frac']:.0%})")
        if not segs:
            print("  no inverted stretch >= %.1fs. Check overlay.mp4; try --orientation both, "
                  "lower --conf, or --no-trim to analyse the whole clip." % cfg["segment"]["min_s"])

    # ---- 2. analyse each set separately -------------------------------------------------
    kp_disp = kp.astype(float).copy()
    kp_disp[sc <= a.conf] = np.nan                     # raw skeleton outside the sets
    all_reps, set_summaries = [], []
    angle_disp = {k: np.full(T, np.nan) for k in
                  ("elbow_deg", "shoulder_open_deg", "hip_deg", "knee_deg", "banana_deg")}
    for k, (s0, e1) in enumerate(segs, 1):
        try:
            r, x = analyse(kp[s0:e1], sc[s0:e1], fps, W, H, tilt, a.conf, cfg, a.facing)
        except ValueError as err:
            print(f"set {k}: skipped ({err})")
            set_summaries.append(dict(set=k, start_s=s0 / fps, end_s=e1 / fps, error=str(err)))
            continue
        for m in r["reps"]:
            for key in ("t_start_s", "t_bottom_s", "t_end_s"):
                m[key] += s0 / fps                      # times relative to the whole clip
            m["_idx"] = tuple(i + s0 for i in m["_idx"])
            m["set"] = k
        ss = r["summary"]
        ss.update(set=k, start_s=s0 / fps, end_s=e1 / fps)
        for rj in ss["rejected_candidates"]:
            rj["t_s"] += s0 / fps                       # time in the whole clip
        set_summaries.append(ss)
        all_reps += r["reps"]
        kp_disp[s0:e1] = x["kp"]
        plot_signals(out / f"signals_set{k}.png", x["sig"], x["events"], fps)
        plot_angles(out / f"angles_set{k}.png", x, fps)
        write_angles_csv(out / f"angles_set{k}.csv", x, s0, fps)
        for name in angle_disp:
            angle_disp[name][s0:e1] = x["extra"][name]
        print(f"set {k} [{s0 / fps:.1f}-{e1 / fps:.1f}s]: {ss['valid_reps']} valid, {ss['partial_reps']} partial, "
              f"{len(ss['rejected_candidates'])} rejected  | attempts by signal {ss['reps_by_signal']}  "
              f"agree: {ss['signals_agree']}")
    fault_counts = {}
    for m in all_reps:
        for f in m["faults"]:
            fault_counts[f] = fault_counts.get(f, 0) + 1
    res = dict(summary=dict(n_sets=len(segs), total_reps=sum(m["rep_class"] == "valid" for m in all_reps),
                            partial_reps=sum(m["rep_class"] == "partial" for m in all_reps), trimmed=not a.no_trim, pose_backend=backend_name,
                            detection=info, fault_counts=fault_counts, sets=set_summaries),
               reps=all_reps)

    frames = []
    if a.video and not a.no_render:
        frames = render(a.video, crop, a.stride, kp_disp, sc, fps, res, out, a.conf, a.max_frames, segs,
                        angle_disp)
    data = clean_json(res)
    (out / "metrics.json").write_text(json.dumps(data, indent=2))
    (out / "feedback_prompt.md").write_text(
        PROMPT.format(frames=", ".join(f"keyframes/{f}" for f in frames) or "(none)",
                      data=json.dumps(data, indent=2)))
    print(f"wrote outputs to {out}/")


if __name__ == "__main__":
    main()
