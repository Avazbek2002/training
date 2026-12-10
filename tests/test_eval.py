import sys, shutil, io, contextlib, tarfile, csv, numpy as np, cv2
from pathlib import Path
import os as _os; sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", d) for d in ("1_core_pipeline", "2_lift3d", "3_utilities")]
import hspu_pipeline as hp, eval_dataset as ev
exec(open("test_select.py").read().split("def make_video")[0].split("root = Path")[0])   # W,H,base,inv,render,Mock (no side effects)

rng = np.random.default_rng(5)
OPN = ["nose","neck","right_shoulder","right_elbow","right_wrist","left_shoulder","left_elbow","left_wrist",
       "right_hip","right_knee","right_ankle","left_hip","left_knee","left_ankle","right_eye","left_eye","right_ear","left_ear"]
def to_op(P):                       # COCO-17 truth -> 18 OpenPose points (neck = shoulder midpoint)
    q = np.zeros((18, 2)); 
    for c, o in enumerate(ev.COCO_FROM_OP): q[o] = P[c]
    q[1] = (P[5] + P[6]) / 2
    return q

def make_dataset(root, n_up=8, n_inv=8, layout="xml"):
    root = Path(root); shutil.rmtree(root, ignore_errors=True); (root/"images").mkdir(parents=True); (root/"collages").mkdir()
    ann, rows = [], []
    for i in range(n_up + n_inv):
        P = base + rng.normal(0, 6, base.shape).astype(np.float32)
        for k in (1,3,5,7,9,11,13,15):                      # keep left (odd) at larger x, well separated
            if P[k,0] < P[k+1,0]: P[[k,k+1],0] = P[[k+1,k],0]
            gap = P[k,0] - P[k+1,0]
            if gap < 24: P[k,0] += (24-gap)/2; P[k+1,0] -= (24-gap)/2
        if i >= n_up: P = P.copy(); P[:,0] = W-1-P[:,0]; P[:,1] = H-1-P[:,1]
        cv2.imwrite(str(root/"images"/f"{i+1}.jpg"), render(P), [cv2.IMWRITE_JPEG_QUALITY, 98])
        cv2.imwrite(str(root/"collages"/f"{i+1}.jpg"), render(P) + 7)       # must be ignored
        q = to_op(P); pres = {10, 13} if i % 3 == 0 else set()               # some ankles 'presumed'
        pts = "".join(f'<points label="{OPN[j]}" source="manual" occluded="0" points="{q[j,0]:.2f},{q[j,1]:.2f}" z_order="0">'
                      f'<attribute name="Presumed_Location">{"True" if j in pres else "False"}</attribute></points>' for j in range(18))
        ann.append((i+1, pts)); 
    if layout == "xml":
        body = "".join(f'<image id="{i}" name="images/{i}.jpg" width="{W}" height="{H}">{p}</image>' for i, p in ann)
        (root/"annotations.xml").write_text(f'<?xml version="1.0"?><annotations>{body}</annotations>')
    else:                                                       # Hugging Face layout
        with tarfile.open(root/"images.tar.gz", "w:gz") as tf:
            for f in sorted((root/"images").iterdir()): tf.add(f, arcname=f"images/{f.name}")
        shutil.rmtree(root/"images")
        with open(root/"pose_estimation.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image_id", "shapes"])
            for i, p in ann: w.writerow([i, p])
make_dataset("ds_xml"); make_dataset("ds_hf", layout="hf")

# --- parsing / inspect
for d in ("ds_xml", "ds_hf"):
    imgs = ev.find_images(d); gt, src = ev.load_gt(d)
    assert len(imgs) == 16 and len(gt) == 16 and all(len(v[0]) == 18 for v in gt.values()), (d, len(imgs), len(gt))
    assert not any("collage" in str(p) for p in imgs.values())
    print(d, "parsed OK:", src)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): ev.inspect(Path("ds_xml"), *ev.load_gt("ds_xml"), ev.find_images("ds_xml"))
assert "Presumed_Location values seen: {'True'" in buf.getvalue() or "'False'" in buf.getvalue(), buf.getvalue()[:600]

# --- evaluation with mock models: A precise, B noisier
import types
mocks = {"rtmpose": (Mock(1), "rtmpose:mockA"), "vitpose": (Mock(2), "vitpose:mockB")}
mocks["vitpose"][0].rng = np.random.default_rng(2)
class Noisy(Mock):
    def __call__(self, img):
        k, s = Mock.__call__(self, img)
        if len(k): k = k + self.rng.normal(0, 5, k.shape).astype(np.float32)   # extra noise -> weaker model
        return k, s
mocks["vitpose"] = (Noisy(2), "vitpose:mockB")
hp.make_backend = lambda ns: mocks[ns.backend]
shutil.rmtree("eval_t", ignore_errors=True)
sys.argv = ["e", "ds_xml", "--out", "eval_t", "--viz", "2"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf): ev.main()
txt = buf.getvalue()
print(txt[txt.index("### ALL"):txt.index("### UPRIGHT")][:4200])
import json
R = json.load(open("eval_t/results.json"))
inv = {r["config"]: r for r in [v for k, v in R.items() if k.startswith("FULLY INVERTED")][0]}
allr = {r["config"]: r for r in R["ALL images"]}
k0 = [c for c in inv if "RTMPose" in c and "orig only" in c][0]
assert inv[k0]["detected"] == "0%", "mock cannot see inverted bodies without the rotation trick"
rot = [c for c in inv if "RTMPose" in c and c.endswith("+rot")][0]; tta = [c for c in inv if "RTMPose" in c and "TTA" in c][0]
assert inv[rot]["detected"] == "100%" and inv[tta]["nme"] < inv[rot]["nme"], "TTA should reduce error"
ens = inv["ensemble: +rot +TTA"]; vb = [c for c in inv if "ViTPose" in c and c.endswith("+rot")][0]
assert ens["nme"] < inv[vb]["nme"], "ensemble should beat the weaker model"
assert max(r["lr_swap"] for r in R["ALL images"]) < 10, "left/right mapping looks wrong"
assert all(r["pck10"] > 90 for r in [v for k, v in R.items() if k.startswith("FULLY INVERTED")][0] if "orig only" not in r["config"])
assert (Path("eval_t")/"viz").exists() and len(list(Path("eval_t/viz").glob("*.jpg"))) == 2
# presumed points skipped by default
assert "presumed/occluded skipped" in txt
# --- HF layout end-to-end + cache reuse
mocks["rtmpose"] = (Mock(1), "rtmpose:mockA"); mocks["vitpose"] = (Noisy(2), "vitpose:mockB")
shutil.rmtree("eval_h", ignore_errors=True); sys.argv = ["e", "ds_hf", "--out", "eval_h"]
with contextlib.redirect_stdout(io.StringIO()) as b2: ev.main()
buf = io.StringIO()
with contextlib.redirect_stdout(buf): ev.main()
assert "using cached predictions" in buf.getvalue()
print("ALL EVAL TESTS PASSED")
