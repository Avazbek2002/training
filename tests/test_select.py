import sys, shutil, json, csv, numpy as np, cv2
from pathlib import Path
from types import SimpleNamespace
import os as _os; sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", d) for d in ("1_core_pipeline", "2_lift3d", "3_utilities")]
import hspu_pipeline as hp, select_frames as sf

W, H = 640, 480
base = np.array([[320,100],[310,92],[330,92],[300,100],[340,100],[280,170],[360,170],[270,240],[370,240],
                 [265,300],[375,300],[295,300],[345,300],[290,390],[350,390],[288,460],[352,460]], np.float32)
for i in (1,3,5,7,9,11,13,15):
    if base[i,0] < base[i+1,0]: base[[i,i+1],0] = base[[i+1,i],0]
inv = base.copy(); inv[:,0] = W-1-inv[:,0]; inv[:,1] = H-1-inv[:,1]    # handstand
GROUPS = [[0]] + [[i, i+1] for i in range(1, 17, 2)]
COLS = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255),(128,255,0),(255,128,0),(0,128,255)]
def render(P, mark=None):
    img = np.zeros((H, W, 3), np.uint8)
    for g, c in zip(GROUPS, COLS):
        for i in g: cv2.circle(img, (int(round(P[i,0])), int(round(P[i,1]))), 7, c, -1)
    if mark:   # corner markers survive flips/rotations; they tell the mock which window it is in
        col = (255,255,255) if mark == "hard" else (128,128,128)
        for (x, y) in ((0,0),(W-12,0),(0,H-12),(W-12,H-12)): img[y:y+12, x:x+12] = col
    return img

class Mock:
    """Fake upright-person model with independent noise. Optional per-window systematic errors."""
    def __init__(self, seed, hard_nose_bias=0.0, shared_hip_bias=0.0):
        self.rng = np.random.default_rng(seed); self.hnb, self.shb = hard_nose_bias, shared_hip_bias
    def __call__(self, img):
        hard = img[2,2].mean() > 200 or img[2,-3].mean() > 200 or img[-3,2].mean() > 200
        shared = (not hard) and abs(float(img[2,2].mean()) - 128) < 10
        pts = {}
        for gi, c in enumerate(COLS):
            m = cv2.inRange(img, np.array(c)-40, np.array(c)+40)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            pts[gi] = [cen[j] for j in sorted([j for j in range(1, n) if st[j,4] > 6], key=lambda j: cen[j][0])]
        k = np.full((17,2), np.nan, np.float32)
        for gi, g in enumerate(GROUPS):
            p = pts[gi]
            if len(g) == 1 and len(p) >= 1: k[0] = p[0]
            elif len(g) == 2 and len(p) >= 2: k[g[1]] = p[0]; k[g[0]] = p[-1]
        if np.isnan(k).any() or k[15:17,1].mean() < k[5:7,1].mean():
            return np.zeros((0,17,2),np.float32), np.zeros((0,17),np.float32)
        k = k + self.rng.normal(0, 3, k.shape).astype(np.float32)
        if hard: k[0,1] += self.hnb
        if shared: k[11:13,1] += self.shb
        return k[None], np.full((1,17), 0.9, np.float32)

def make_video(fn, secs=20, fps=10, hard=(8, 10), shared=(14, 15), empty=(0, 3)):
    vw = cv2.VideoWriter(str(fn), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in range(secs * fps):
        t = f / fps
        if empty[0] <= t < empty[1]: img = np.zeros((H, W, 3), np.uint8)
        else:
            mark = "hard" if hard and hard[0] <= t < hard[1] else ("shared" if shared and shared[0] <= t < shared[1] else None)
            img = render(inv, mark)
        vw.write(img)
    vw.release()

root = Path("sel_test"); shutil.rmtree(root, ignore_errors=True); (root/"videos").mkdir(parents=True)
make_video(root/"videos"/"session1.mp4")
make_video(root/"videos"/"session2.mp4", secs=12, hard=None, shared=None, empty=(0, 1))
(root/"videos"/"IMG_BAD.MOV").write_bytes(b"\x00\x00\x00\x18ftypqt  " + b"junk" * 500)   # no moov atom

bodies = {"modelA": Mock(1), "modelB": Mock(2, hard_nose_bias=40, shared_hip_bias=0)}
# model A also gets the shared hip error in the shared window; make B share it:
bodies["modelA"].shb = 40; bodies["modelB"].shb = 40
opts = SimpleNamespace(tta_flip=True, tta_scales=[1.0], sample_fps=5, conf=0.3, orientation="both", n_hard=8,
                       n_random=10, min_gap=1.0, per_video_cap=6, min_score=0.05, flag_thr=0.05,
                       vis_penalty=0.15, a_inverted_frac=0.7, seed=0)
entries = sf.run_selection(sorted(p for p in (root/"videos").iterdir() if p.suffix.lower() in (".mp4", ".mov")), root/"out", bodies, opts)

B = [e for e in entries if e["set"] == "B"]; A = [e for e in entries if e["set"] == "A"]
print("B times:", [(e["video"], e["t_s"]) for e in B])
print("A times:", sorted((e["video"], e["t_s"]) for e in A))
# 1. hard picks come only from the window where models disagree (session1, 8-10 s) and flag the nose
assert B and all(e["video"] == "session1" and 8 <= e["t_s"] < 10 for e in B), "hard set should be the disagreement window"
assert all("nose" in e["flagged_joints"] for e in B)
assert len(B) == 2, f"2 s window with 1 s spacing -> 2 picks, got {len(B)}"
# 2. shared failure (both models wrong the same way, 14-15 s) is NOT selected as hard...
assert not any(14 <= e["t_s"] < 15 for e in B)
# 3. no empty frames, spacing, and no overlap with B in A
for e in A + B: assert not (e["video"] == "session1" and e["t_s"] < 3), "empty frames must be ineligible"
allp = [(e["video"], e["t_s"]) for e in entries]
for i, x in enumerate(allp):
    for y in allp[i+1:]:
        assert not (x[0] == y[0] and abs(x[1]-y[1]) < 1.0 - 1e-6), ("spacing violated", x, y)
assert len(A) == 10 and all(e["inverted"] for e in A)
# 4. outputs
for e in entries:
    assert (root/"out"/e["image"]).exists()
    img = cv2.imread(str(root/"out"/e["image"])); assert img.shape[:2] == (e["height"], e["width"])
assert (root/"out"/"candidates.json").exists() and (root/"out"/"selection.csv").exists()
c = json.load(open(root/"out"/"candidates.json"))
j = c["frames"][0]["joints"]["nose"]; print("sample nose entry:", json.dumps(j)[:200])
assert set(j["models"]) == {"modelA", "modelB"}
# 5. cache: second run must not re-run pose
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    sf.run_selection(sorted(p for p in (root/"videos").iterdir() if p.suffix.lower() in (".mp4", ".mov")), root/"out", bodies, opts)
assert "cached" in buf.getvalue() and "running pose" not in buf.getvalue(), "cache not used"
summ = json.load(open(root/"out"/"selection_summary.json"))
assert len(summ["skipped"]) == 1 and "IMG_BAD" in summ["skipped"][0]["file"], summ["skipped"]
print("skipped ->", summ["skipped"][0]["reason"][:90])
print("ALL SELECT TESTS PASSED")
