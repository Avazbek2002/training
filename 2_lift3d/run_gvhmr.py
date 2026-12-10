"""GVHMR: step 1 runs in the GVHMR repo, step 2 (this script) converts its result to our common format.

Step 1 (in the GVHMR repo, see its README for the checkpoints and the SMPL-X body model licence):
    ffmpeg -ss 12 -t 28 -i muscle_ups.MOV -vf scale=-2:1080 -an clip.mp4        # 4K is slow and gains nothing; keep the set +- a few s
    python tools/demo/demo.py --video=clip.mp4 -s                                 # -s = static camera (tripod)
    -> outputs/demo/clip/hmr4d_results.pt
Step 2 (needs `pip install smplx torch opencv-python`):
    python run_gvhmr.py --results ~/GVHMR/outputs/demo/clip/hmr4d_results.pt --video clip.mp4 --t-offset 12 \
        --body-models ~/GVHMR/inputs/checkpoints/body_models --out cmp3d
    (body-models folder must contain smplx/SMPLX_NEUTRAL.npz)
--t-offset is the time in the ORIGINAL video where clip.mp4 starts (the -ss value above).
"""
import argparse, pathlib
import numpy as np
import pose3d_common as pc

SMPLX22_TO_COCO = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}


def smplx_joints(params, body_models, device="cpu", chunk=64):
    import torch, smplx
    model = smplx.create(str(pathlib.Path(body_models).expanduser()), model_type="smplx", gender="neutral", use_pca=False,
                         num_betas=10, batch_size=chunk, ext="npz").to(device)
    T = params["body_pose"].shape[0]
    out = []
    for s in range(0, T, chunk):
        sl = slice(s, min(s + chunk, T)); n = sl.stop - sl.start
        g = lambda k: torch.as_tensor(np.asarray(params[k][sl]), dtype=torch.float32, device=device)
        betas = g("betas")
        if betas.shape[0] == 1 or betas.ndim == 1:
            betas = betas.reshape(1, -1).expand(n, -1)
        pad = lambda x: torch.cat([x, x[-1:].expand(chunk - n, *x.shape[1:])], 0) if n < chunk else x
        with torch.no_grad():
            o = model(betas=pad(betas), global_orient=pad(g("global_orient")), body_pose=pad(g("body_pose")), transl=pad(g("transl")))
        out.append(o.joints[:n, :22].cpu().numpy())
    return np.concatenate(out, 0)


def to_coco(j22):
    J = np.full((len(j22), 17, 3), np.nan)
    for c, s in SMPLX22_TO_COCO.items():
        J[:, c] = j22[:, s]
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--video", required=True, help="the clip GVHMR was run on (for its frame rate)")
    ap.add_argument("--t-offset", type=float, default=0.0)
    ap.add_argument("--body-models", required=True)
    ap.add_argument("--keypoints", default=None, help="optional: our keypoints.npz, used to check the y axis orientation")
    ap.add_argument("--out", default="cmp3d")
    a = ap.parse_args()
    import torch, cv2
    r = torch.load(str(pathlib.Path(a.results).expanduser()), map_location="cpu")
    vfps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 30.0
    inc = {k: v.numpy() if hasattr(v, "numpy") else np.asarray(v) for k, v in r["smpl_params_incam"].items()}
    glo = {k: v.numpy() if hasattr(v, "numpy") else np.asarray(v) for k, v in r["smpl_params_global"].items()}
    print("keys in smpl_params_incam:", sorted(inc), "| frames:", inc["body_pose"].shape[0], f"| video fps {vfps:g}")
    J = to_coco(smplx_joints(inc, a.body_models))
    Jw = to_coco(smplx_joints(glo, a.body_models))
    t = a.t_offset + np.arange(len(J)) / vfps
    flipped = False
    if a.keypoints:
        kp, sc, fps, W, H = pc.load_keypoints(a.keypoints)
        K, _, _ = pc.resample_kp(kp, sc, fps, vfps, a.t_offset, t[-1])
        n = min(len(K), len(J))
        J, flipped = pc.orient3d(J, K[:n])
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    pc.save_pose3d(out / "pose3d_gvhmr.npz", J, t, "GVHMR (world-grounded mesh, camera frame)", joints_world=Jw)
    print(f"wrote {out}/pose3d_gvhmr.npz  (flipped: {flipped})")


if __name__ == "__main__":
    main()
