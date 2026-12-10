"""Tests the plumbing of the 3D comparison on synthetic data (the model wrappers themselves need the real weights)."""
import json, pathlib, subprocess, sys, tempfile
import numpy as np
import pose3d_common as pc

rng = np.random.default_rng(5)
# 1) conversions
X = rng.normal(size=(50, 17, 3))
Y = pc.h36m2coco(pc.coco2h36m(X))
assert np.allclose(Y[:, 5:], X[:, 5:]), "COCO -> H36M -> COCO must keep the 12 body joints"
# 2) window runner: identity-like model, short and long sequences, odd lengths
fn = lambda w: np.repeat(w[:, :, :1], 3, axis=2)
for N in (100, 243, 700, 1001):
    A = rng.normal(size=(N, 17, 3)); out = pc.lift_windows(fn, A, 243, 81)
    assert out.shape == (N, 17, 3) and np.allclose(out[..., 0], A[..., 0]), N
# 3) synthetic muscle-up-like clip filmed from the FRONT: the arms move in the (z, y) plane
FPS = 25.0; t = np.arange(0, 30, 1 / FPS)
Lu, Lf, Lt, Lth, Lsh = 0.65, 0.55, 1.0, 0.9, 0.9
def pose(p):
    th = np.radians(165 - 150 * p); al = 0.6 * p
    J = np.full((17, 3), np.nan)
    for side, x in ((0, -0.4), (1, 0.4)):
        w = np.array([x, 0.0, 0.0]); e = w + Lf * np.array([0, np.cos(al), np.sin(al)])
        phi = np.arctan2(-np.cos(al), -np.sin(al)) + th
        s = e + Lu * np.array([0, np.sin(phi), np.cos(phi)])
        h = s + np.array([-x * 0.25, Lt, 0.1]); k = h + np.array([0, Lth, 0]); a = k + np.array([0, Lsh, 0])
        for idx, v in zip((5, 7, 9, 11, 13, 15), (s, e, w, h, k, a)):
            J[idx + side] = v
    return J
p = np.where((t >= 3) & (t < 16), 0.5 - 0.5 * np.cos(2 * np.pi * (t - 3) / 2.6), 0.0)
GT = np.stack([pose(x) for x in p])
mid = (GT[:, 5] + GT[:, 6]) / 2
for f in range(5): GT[:, f] = mid
kp = np.stack([GT[..., 0], GT[..., 1]], -1) * 200 + np.array([1000.0, 300.0])
sc = np.full(kp.shape[:2], 0.9)
tops = [3 + 1.3 + 2.6 * k for k in range(5)]
d = pathlib.Path(tempfile.mkdtemp())
np.savez(d / "keypoints.npz", kp=kp, sc=sc, fps=FPS, W=2000, H=1000)
json.dump(dict(sets=[dict(summary=dict(start_s=3.0, end_s=16.0, reps=5, primary_joint="elbow"), reps=[dict(peak_s=x) for x in tops])]), open(d / "sets.json", "w"))
good = GT + rng.normal(0, 0.01, GT.shape); good[:, :5] = np.nan
bad = GT.copy(); bad[..., 2] *= 0.05                                                   # lost the depth
bad = bad * (1 + rng.normal(0, 0.1, (len(t), 1, 1))) + rng.normal(0, 0.03, GT.shape); bad[:, :5] = np.nan
pc.save_pose3d(d / "pose3d_good.npz", good, t, "good")
pc.save_pose3d(d / "pose3d_bad.npz", bad, t, "bad")
r = subprocess.run([sys.executable, "compare_3d.py", "--dir", str(d), "--keypoints", str(d / "keypoints.npz"), "--sets", str(d / "sets.json")],
                   capture_output=True, text=True)
print(r.stdout[-1500:]); assert r.returncode == 0, r.stderr[-1500:]
rep = json.load(open(d / "report.json"))["models"]
g, b = rep["good"], rep["bad"]
assert g["bone_cv_median"] < 0.03 and b["bone_cv_median"] > 2 * g["bone_cv_median"], (g["bone_cv_median"], b["bone_cv_median"])
assert g["depth_share_arms"] > 0.3 and b["depth_share_arms"] < 0.5 * g["depth_share_arms"], (g["depth_share_arms"], b["depth_share_arms"])
assert g["cycles_3d"]["valleys"] == 5, g["cycles_3d"]
pw = json.load(open(d / "report.json"))["pairwise"]
assert len(pw) == 1 and "elbow" in list(pw.values())[0], pw
assert (d / "compare_angles.png").exists() and (d / "skeleton_views.png").exists()
print("POSE3D TESTS PASSED")
