"""An archer pull-up shifts the body sideways by about one torso length; with the hands fixed on the bar that must not stop the set from
being found (the old drift limit of 1.0 torso did). Walking (hands not fixed) must still be rejected: see test_session / test_bystander."""
import json, sys
from pathlib import Path
import numpy as np
import project_views as pv
import session_segmenter as ss

A = Path("animations")
if not A.is_dir():
    print("archer tests skipped: animations/ missing"); sys.exit(0)
J = np.load(A / "archer_pullup" / "joints_alternating_3reps.npy").astype(float)
m = json.load(open(A / "archer_pullup" / "joints_alternating_3reps.json"))
seq, _, _, _ = pv.build_sequence(J, m, 5)
fps = 30
full = np.concatenate([np.repeat(seq[:1], 8 * fps, 0), seq, np.repeat(seq[-1:], 4 * fps, 0)], 0)
for az in (0, 157):                          # front and rear: the sideways shift is fully visible
    K, _ = pv.project(full, az, 0.0, 4.5, 1500.0, (1080, 1920), np.array([0, 0, 1.2]))
    tor = np.median(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=-1))
    K = (K + np.random.default_rng(1).normal(0, 0.006 * tor, K.shape)).astype(np.float32)
    res = ss.segment(K, np.full(K.shape[:2], 0.9, np.float32), fps)
    assert len(res["sets"]) == 1 and res["sets"][0]["summary"]["reps"] == 5, (az, [s["summary"] for s in res["sets"]])
cfg = ss.Cfg()
assert cfg.max_drift_fixed > cfg.max_drift and cfg.max_drift == 1.0
print("archer drift test passes")

# single-arm counts: an alternating archer set of 5 left+right cycles = 5 left + 5 right pulls
import exercise_classifier as xc
if Path("reference_bank.npz").is_file():
    K, _ = pv.project(full, 45, 0.0, 4.5, 1500.0, (1080, 1920), np.array([0, 0, 1.2]))
    tor = np.median(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=-1))
    K = (K + np.random.default_rng(1).normal(0, 0.006 * tor, K.shape)).astype(np.float32)
    res = ss.segment(K, np.full(K.shape[:2], 0.9, np.float32), fps)
    arms = xc.arm_counts(res, res["sets"][0])
    assert arms and abs(arms["left"] - 5) <= 1 and abs(arms["right"] - 5) <= 1 and arms["alternating"], arms
    print("arm counts", arms)
