"""exercise classification inside session_segmenter.py, end to end on synthetic sessions made from the animations:
keypoints (3D animation -> pinhole projection -> noise) -> segmenter -> sets.json['exercise'].
Needs animations/ and reference_bank.npz next to the sources (tests/run_tests.sh copies them)."""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import project_views as pv
import exercise_classifier as xc

A = Path("animations")
if not A.is_dir() or not Path("reference_bank.npz").is_file():
    print("classify tests skipped: animations/ or reference_bank.npz missing"); sys.exit(0)

def session(ex, var, az, seed=1, hold_s=8, fps=30, noise=0.006):
    J = np.load(A / ex / f"joints_{var}_3reps.npy").astype(float); m = json.load(open(A / ex / f"joints_{var}_3reps.json"))
    seq, _, _, _ = pv.build_sequence(J, m, 5)
    full = np.concatenate([np.repeat(seq[:1], hold_s * fps, 0), seq, np.repeat(seq[-1:], hold_s * fps // 2, 0)], 0)
    K, _ = pv.project(full, az, 0.0, 4.5, 1500.0, (1080, 1920), np.array([0, 0, 1.2]))
    tor = np.median(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=-1))
    K = K + np.random.default_rng(seed).normal(0, noise * tor, K.shape)
    return K.astype(np.float32), np.full(K.shape[:2], 0.9, np.float32), fps

def run(ex, var, az, *extra):
    kp, sc, fps = session(ex, var, az)
    d = Path(tempfile.mkdtemp())
    np.savez(d / "kp.npz", kp=kp, sc=sc, fps=fps)
    p = subprocess.run([sys.executable, "session_segmenter.py", "--keypoints", str(d / "kp.npz"), "--out", str(d / "o"),
                        "--overlay", "none", "--no-tempo", *extra], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-500:]
    return json.load(open(d / "o" / "sets.json"))["sets"], p.stdout

# 1) the CLI names the set; reps are still counted correctly
for ex, var, az in (("squat", "deep", 45), ("pullup", "strict", 90), ("muscleup", "kip", 0), ("pushup", "strict", 45), ("dragon_flag", "full", 45)):
    sets, out = run(ex, var, az)
    assert len(sets) == 1 and sets[0]["summary"]["reps"] == 5, (ex, [s["summary"]["reps"] for s in sets])
    X = sets[0]["exercise"]
    assert X["exercise"] == ex and X["confidence"] in ("high", "medium"), (ex, X["exercise"], X["confidence"])
    assert f"exercise: {X['name']}" in out, "printed line"
# 2) --no-classify leaves the field out; a missing bank skips gracefully and the sets are unchanged
sets, out = run("squat", "deep", 45, "--no-classify")
assert "exercise" not in sets[0] and "exercise:" not in out
sets, out = run("squat", "deep", 45, "--bank", "no_such_bank.npz")
assert len(sets) == 1 and "exercise" not in sets[0]
# 3) held-out: with the variant removed from the bank, the other variant still names the exercise (a loose check)
bank = xc.load_bank(exclude=["squat/deep"])
assert "squat/deep" not in {f"{c}/{v}" for c, v in zip(bank.cls, bank.var)} and "squat" in bank.classes
kp, sc, fps = session("squat", "deep", 67)
import session_segmenter as ss
res = ss.segment(kp, sc, fps)
assert res["sets"] and xc.classify_set(res, res["sets"][0], bank)["exercise"] == "squat"
# 4) too few reps: says why instead of guessing
s_ = {"reps": [{"start_s": 1.0, "end_s": 2.0, "peak_s": 1.5}]}
assert xc.classify_set(res, s_, bank)["exercise"] is None
# 5) caption helper: '' without a label, ? for medium, ?? for low confidence
X = lambda c: {"exercise": {"exercise": "squat", "name": "squat", "confidence": c}}
assert ss._ex_label({}) == "" and ss._ex_label(X("high")) == " - squat" and ss._ex_label(X("medium")) == " - squat ?" and ss._ex_label(X("low"), ", ") == ", squat ??"
print("classify tests pass")
