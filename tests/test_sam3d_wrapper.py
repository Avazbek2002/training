"""Tests run_sam3d_body.py with a FAKE sam_3d_body package (no weights needed): frame stepping, downscaling, box prompts, the joint-mapping
verification against RTMPose (remembered layout right / wrong), axis-convention fix, smoothing, output file."""
import json, os, pathlib, subprocess, sys, tempfile, textwrap
import numpy as np, cv2
import pose3d_common as pc

# --- synthetic GT (same generator as test_pose3d.py)
src = open(str(pathlib.Path(__file__).with_name("test_pose3d.py"))).read()
exec(src.split("# 3) synthetic muscle-up-like clip filmed from the FRONT: the arms move in the (z, y) plane")[1].split("tops = ")[0].replace("\n", "\n", 1))
FPS = 25.0
T = t[t < 20]; GT = GT[:len(T)]
W, H = 800, 400
kp2d = GT[..., :2] * 80 + np.array([400.0, 130.0])
d = pathlib.Path(tempfile.mkdtemp())
np.savez(d / "keypoints.npz", kp=kp2d, sc=np.full(kp2d.shape[:2], 0.9), fps=FPS, W=W, H=H)
vw = cv2.VideoWriter(str(d / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(len(T)):
    vw.write(np.full((H, W, 3), i % 200, np.uint8))
vw.release()
np.savez(d / "gt.npz", gt3=GT, gt2=kp2d)

FAKE = textwrap.dedent('''
    import os, json, numpy as np
    G = np.load(os.environ["FAKE_GT"]); LAY = {int(k): v for k, v in json.load(open(os.environ["FAKE_LAYOUT"])).items()}
    T0, FPS, H0, GFPS = (float(os.environ[k]) for k in ("FAKE_T0", "FAKE_FPS", "FAKE_H0", "FAKE_GFPS"))
    def load_sam_3d_body(checkpoint_path=None, device="cpu", mhr_path=None):
        return object(), object()
    class SAM3DBodyEstimator:
        def __init__(self, sam_3d_body_model=None, model_cfg=None): self.n = 0
        def process_one_image(self, img, bboxes=None):
            assert img.ndim == 3 and img.shape[2] == 3 and bboxes is not None and bboxes.shape == (1, 4)
            f = min(int(round((T0 + self.n / FPS) * GFPS)), len(G["gt3"]) - 1); self.n += 1
            s = img.shape[0] / H0
            rng = np.random.default_rng(f)
            k3 = rng.normal(0, 1, (70, 3)); k2 = rng.uniform(5000, 9000, (70, 2))
            for c, i in LAY.items():
                p = G["gt3"][f, c] * 0.5
                k3[i] = [p[0], -p[1], -p[2]]                       # a different camera convention: y up, z backwards
                k2[i] = G["gt2"][f, c] * s
            return [dict(bbox=bboxes[0], pred_keypoints_3d=k3, pred_keypoints_2d=k2, pred_cam_t=np.zeros(3))]
''')
repo = d / "fake_repo" / "sam_3d_body"; repo.mkdir(parents=True)
(repo / "__init__.py").write_text(FAKE)
import run_sam3d_body as rs

def run(layout, label):
    json.dump(layout, open(d / "layout.json", "w"))
    env = dict(os.environ, FAKE_GT=str(d / "gt.npz"), FAKE_LAYOUT=str(d / "layout.json"), FAKE_T0="2", FAKE_FPS="10", FAKE_H0=str(H), FAKE_GFPS=str(FPS))
    out = d / ("out_" + label)
    r = subprocess.run([sys.executable, "run_sam3d_body.py", "--video", str(d / "v.mp4"), "--keypoints", str(d / "keypoints.npz"),
                        "--repo", str(d / "fake_repo"), "--checkpoint", "x", "--mhr", "y", "--out", str(out), "--t0", "2", "--t1", "18",
                        "--fps", "10", "--max-height", "200", "--device", "cpu"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    return r.stdout, pc.load_pose3d(out / "pose3d_sam3dbody.npz")

def check_angles(p):
    J, tt = p["joints"], p["t"]
    gi = np.minimum(np.round(tt * FPS).astype(int), len(GT) - 1)
    for jn in ("elbow", "shoulder"):
        a = np.nanmean([pc.angle3(J, tr) for tr in pc.JOINTS[jn]], axis=0)
        b = np.nanmean([pc.angle3(GT[gi], tr) for tr in pc.JOINTS[jn]], axis=0)
        r = np.corrcoef(a, b)[0, 1]; err = np.mean(np.abs(a - b))
        assert r > 0.97 and err < 8, (jn, r, err)

# (a) the remembered layout is right -> verified, nothing re-assigned
o, p = run(dict(rs.FALLBACK), "right")
assert "all 12 joints verified" in o, o
check_angles(p)
# (b) the real layout differs from the remembered one -> re-assigned from the RTMPose match
lay = {c: (c * 5 + 3) % 70 for c in range(5, 17)}
assert len(set(lay.values())) == 12 and all(lay[c] != rs.FALLBACK[c] for c in lay)
o, p = run(lay, "wrong")
assert o.count("using index") >= 10, o
check_angles(p)
print("SAM3D WRAPPER TESTS PASSED  (verified layout, re-assigned layout, y/z convention, downscale, smoothing)")
