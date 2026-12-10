"""MotionAGFormer on your saved RTMPose keypoints (no video needed).

Setup (once):
    git clone https://github.com/TaatiTeam/MotionAGFormer   # follow its README for the checkpoint download
    # checkpoint: motionagformer-b-h36m.pth.tr (the 'base' model, 243 frames)
Run:
    python run_motionagformer.py --keypoints muscle_ups_physics/keypoints.npz --repo ~/MotionAGFormer \
        --ckpt ~/MotionAGFormer/checkpoint/motionagformer-b-h36m.pth.tr --out cmp3d --t0 12 --t1 40
"""
import argparse, sys, pathlib
import numpy as np
import pose3d_common as pc


def load_ckpt(path):
    """torch>=2.6 refuses to unpickle the numpy scalars stored next to the weights (e.g. the best MPJPE). Try the safe route with an
    allowlist first; only if that fails, load with weights_only=False (the file is from the authors' own download link)."""
    import torch
    try:
        try:
            from numpy._core.multiarray import scalar
        except ImportError:
            from numpy.core.multiarray import scalar
        allow = [scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(allow):
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        print("safe load failed (" + type(e).__name__ + "), loading with weights_only=False - only do this for a file you trust")
        return torch.load(path, map_location="cpu", weights_only=False)


def build_model(repo, ckpt, device):
    import torch, torch.nn as nn
    sys.path.insert(0, str(pathlib.Path(repo).expanduser()))
    from model.MotionAGFormer import MotionAGFormer                       # from the cloned repo
    m = MotionAGFormer(n_layers=16, dim_in=3, dim_feat=128, dim_rep=512, dim_out=3, mlp_ratio=4, act_layer=nn.GELU,
                       attn_drop=0.0, drop=0.0, drop_path=0.0, use_layer_scale=True, layer_scale_init_value=1e-5,
                       use_adaptive_fusion=True, num_heads=8, qkv_bias=False, qkv_scale=None, hierarchical=False,
                       num_joints=17, use_temporal_similarity=True, temporal_connection_len=1, use_tcn=False,
                       graph_only=False, neighbour_num=2, n_frames=243)
    sd = load_ckpt(str(pathlib.Path(ckpt).expanduser()))
    sd = sd.get("model", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    miss = m.load_state_dict(sd, strict=False)
    if miss.missing_keys:
        print("WARNING missing keys when loading the checkpoint (wrong config for this checkpoint?):", miss.missing_keys[:5])
    return m.to(device).eval()


def normalise(xy, K, W, H, person_height):
    """Pixels -> the model's screen coordinates. Plain normalisation (x/W*2-1, y/W*2-H/W) leaves a person who fills 15-20% of a 4K frame
    ~3x smaller than anybody in Human3.6M (who fill 60-70%), and lifters are sensitive to that. With person_height > 0 the clip is
    scaled about the athlete's median hip position (one constant scale for the whole clip, so motion is not distorted)."""
    if person_height <= 0:
        return xy / W * 2 - np.array([1.0, H / W]), dict(scale=1.0)
    body = K[:, 5:17]
    h = np.nanmedian(np.nanmax(body[..., 1], axis=1) - np.nanmin(body[..., 1], axis=1)) / W * 2      # current body height, screen units
    c = np.nanmedian((K[:, 11] + K[:, 12]) / 2, axis=0)
    scale = person_height / max(h, 1e-6)
    out = (xy - c) / W * 2 * scale
    print(f"athlete is {h:.2f} screen units tall (Human3.6M: ~1.3): scaling the input by {scale:.2f}x about the hips")
    return out, dict(scale=scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="cmp3d")
    ap.add_argument("--fps", type=float, default=50.0, help="the model was trained on 50 fps: keypoints are linearly resampled to it")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--person-height", type=float, default=1.3,
                    help="height of the body in normalised screen units after rescaling (Human3.6M people span ~1.2-1.4); 0 = plain image normalisation")
    a = ap.parse_args()
    import torch
    kp, sc, fps, W, H = pc.load_keypoints(a.keypoints)
    K, S, t = pc.resample_kp(kp, sc, fps, a.fps, a.t0, a.t1)
    print(f"{len(t)} frames at {a.fps:g} fps ({t[0]:.1f}-{t[-1]:.1f} s)")
    X = np.concatenate([K, S[..., None]], -1)                           # (N,17,3) x, y, conf
    X = np.where(np.isfinite(X), X, 0.0)
    Xh = pc.coco2h36m(X)
    Xh[..., :2], info = normalise(Xh[..., :2], K, W, H, a.person_height)
    model = build_model(a.repo, a.ckpt, a.device)

    def fn(w):
        with torch.no_grad():
            x = torch.from_numpy(w[None].astype(np.float32)).to(a.device)
            return model(x)[0].cpu().numpy()
    J = pc.lift_windows(fn, Xh)                                          # (N,17,3) H36M, root-relative
    J = J - J[:, :1]
    Jc = pc.h36m2coco(J)
    Jc, flipped = pc.orient3d(Jc, K)
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    pc.save_pose3d(out / "pose3d_motionagformer.npz", Jc, t, "MotionAGFormer-B (lifter)")
    print(f"wrote {out}/pose3d_motionagformer.npz  (y/z flipped to match the image: {flipped})")


if __name__ == "__main__":
    main()
