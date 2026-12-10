import sys, numpy as np, cv2
import os as _os; sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", d) for d in ("1_core_pipeline", "2_lift3d", "3_utilities")]
import hspu_pipeline as hp

W, H = 640, 480
rng = np.random.default_rng(0)
# upright person facing camera: true-LEFT (odd COCO ids) at larger x
base = np.array([[320,100],[310,92],[330,92],[300,100],[340,100],[280,170],[360,170],[270,240],[370,240],
                 [265,300],[375,300],[295,300],[345,300],[290,390],[350,390],[288,460],[352,460]], np.float32)
for i in (1,3,5,7,9,11,13,15):                       # make true-left (odd id) the larger x
    if base[i,0] < base[i+1,0]: base[[i,i+1],0] = base[[i+1,i],0]
# group colours: nose, eyes, ears, sho, elb, wri, hip, kne, ank
GROUPS = [[0]] + [[i, i+1] for i in range(1, 17, 2)]
COLS = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255),(128,255,0),(255,128,0),(0,128,255)]
def render(P):
    img = np.zeros((H, W, 3), np.uint8)
    for g, c in zip(GROUPS, COLS):
        for i in g: cv2.circle(img, (int(round(P[i,0])), int(round(P[i,1]))), 7, c, -1)
    return img

class MockBody:
    """Fake upright-person model: finds the colour dots, labels each L/R pair 'larger x = left'
    (what a real model does with a mirrored image), adds independent 3px noise, and fails on
    inverted people (like a model that never saw handstands)."""
    def __init__(self, sigma=3.0, bias=0.0): self.sigma, self.bias, self.calls = sigma, bias, 0
    def __call__(self, img):
        self.calls += 1
        pts = {}
        for gi, c in enumerate(COLS):
            m = cv2.inRange(img, np.array(c)-40, np.array(c)+40)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            comps = [(cen[j], st[j, 4]) for j in range(1, n) if st[j, 4] > 6]
            pts[gi] = [c_[0] for c_ in sorted(comps, key=lambda z: z[0][0])]
        k = np.full((17, 2), np.nan, np.float32)
        for gi, g in enumerate(GROUPS):
            p = pts[gi]
            if len(g) == 1 and len(p) >= 1: k[0] = p[0]
            elif len(g) == 2 and len(p) >= 2:
                k[g[1]] = p[0]; k[g[0]] = p[-1]       # larger x = left (odd id)
        if np.isnan(k).any(): return np.zeros((0,17,2),np.float32), np.zeros((0,17),np.float32)
        if k[15:17,1].mean() < k[5:7,1].mean():       # inverted -> model fails
            return np.zeros((0,17,2),np.float32), np.zeros((0,17),np.float32)
        k = k + rng.normal(0, self.sigma, k.shape).astype(np.float32) + self.bias
        return k[None], np.full((1,17), 0.9, np.float32)

def write_video(P, n, fn):
    vw = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    img = render(P)
    for _ in range(n): vw.write(img)
    vw.release()

def rmse(K, P): return float(np.sqrt(np.mean(np.sum((K - P) ** 2, axis=-1))))

# --- 1. upright, orientation=orig: flip + scales must cut noise and keep L/R correct
write_video(base, 60, "tta_up.mp4")
crop = (0, 0, W, H)
r = {}
for name, views in [("none", ()), ("flip", hp.tta_views(True, [1.0])),
                    ("flip+scales", hp.tta_views(True, [1.0, 1.25])), ("scales only", hp.tta_views(False, [0.8, 1.25]))]:
    mb = MockBody()
    kp, sc, used, ref, unc = hp.run_pose("tta_up.mp4", crop, 1, 0, mb, "orig", 0.3, True, views)
    r[name] = rmse(kp, base[None])
    print(f"upright  {name:12s} views={1+len(views)} calls/frame={mb.calls/60:.1f}  RMSE {r[name]:.2f}px  "
          f"median spread {np.nanmedian(unc) if np.isfinite(unc).any() else float('nan'):.2f}")
print("noise ratio flip/none %.2f (ideal 0.71), flip+scales/none %.2f (ideal ~0.5)" % (r["flip"]/r["none"], r["flip+scales"]/r["none"]))
assert r["flip"] < 0.85*r["none"] and r["flip+scales"] < 0.7*r["none"] and r["flip+scales"] < 15, "L/R swap bug or no gain"

# --- 2. inverted athlete, orientation=both: TTA runs only on the winning (rotated) orientation
inv = base.copy(); inv[:,0] = W-1-inv[:,0]; inv[:,1] = H-1-inv[:,1]
write_video(inv, 60, "tta_inv.mp4")
for name, views in [("none", ()), ("flip+scales", hp.tta_views(True, [1.0, 1.25]))]:
    mb = MockBody()
    kp, sc, used, ref, unc = hp.run_pose("tta_inv.mp4", crop, 1, 0, mb, "both", 0.3, True, views)
    print(f"inverted {name:12s} calls/frame={mb.calls/60:.1f} chose {set(used)}  RMSE {rmse(kp, inv[None]):.2f}px")
    assert set(used) == {"rot"} and rmse(kp, inv[None]) < 15
assert abs(mb.calls/60 - (2 + 3)) < 0.01, "extra views should only run on the winning orientation"

# --- 3. outlier rejection: one wild view must not drag the fused point
Ks = [base + rng.normal(0, 2, base.shape) for _ in range(3)] + [base + 80]
Ss = [np.full(17, 0.9)] * 4
k, s, sp = hp.fuse_keypoints(Ks, Ss, 400.0)
print("fuse with one wild view: RMSE %.2f px (wild view was 113 px off)" % rmse(k, base))
assert rmse(k, base) < 5

# --- 4. matching: pick the athlete, not the poster person
a_k, a_s = base.copy(), np.full(17, .9, np.float32)
poster = (base * 0.25 + np.array([500, 20], np.float32)).astype(np.float32)
j = hp.match_person(np.stack([poster, base + 4]), np.stack([np.full(17,.9)]*2).astype(np.float32), a_k, a_s, 0.3)
print("match picks person", j); assert j == 1
# --- 5. flip index is an involution that swaps only L/R
assert (hp.FLIP_IDX[hp.FLIP_IDX] == np.arange(17)).all() and hp.FLIP_IDX[0] == 0 and hp.FLIP_IDX[5] == 6
print("ALL TTA TESTS PASSED")
