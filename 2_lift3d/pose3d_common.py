"""Shared helpers for the 3D comparison (MotionAGFormer / GVHMR / SAM 3D Body).

Common output format of every runner: pose3d_<model>.npz with
    joints (T,17,3)  COCO-17 order, camera frame (x right, y down, z forward), units ~ metres, root-relative is fine
                     (face joints 0-4 are NaN for models that do not predict them)
    t      (T,)      seconds on the ORIGINAL video's clock
    name   str
"""
import numpy as np

COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
        "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
BODY = list(range(5, 17))
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# same angle definitions as session_segmenter.JOINTS: angle at the middle point
JOINTS = {"elbow": ((5, 7, 9), (6, 8, 10)), "shoulder": ((11, 5, 7), (12, 6, 8)),
          "hip": ((5, 11, 13), (6, 12, 14)), "knee": ((11, 13, 15), (12, 14, 16))}

# H36M-17: 0 pelvis 1 R hip 2 R knee 3 R ankle 4 L hip 5 L knee 6 L ankle 7 spine 8 thorax 9 neck/nose 10 head
#          11 L shoulder 12 L elbow 13 L wrist 14 R shoulder 15 R elbow 16 R wrist
_H2C = {5: 11, 6: 14, 7: 12, 8: 15, 9: 13, 10: 16, 11: 4, 12: 1, 13: 5, 14: 2, 15: 6, 16: 3}


def coco2h36m(k):
    """k (T,17,C) COCO order (C = x,y[,conf]) -> (T,17,C) H36M order. Synthesised joints take the min confidence of their parts."""
    k = np.asarray(k, float)
    o = np.zeros_like(k)
    hip, sh = (k[:, 11] + k[:, 12]) / 2, (k[:, 5] + k[:, 6]) / 2
    ear = (k[:, 3] + k[:, 4]) / 2
    o[:, 0] = hip
    o[:, 1], o[:, 2], o[:, 3] = k[:, 12], k[:, 14], k[:, 16]
    o[:, 4], o[:, 5], o[:, 6] = k[:, 11], k[:, 13], k[:, 15]
    o[:, 8] = sh
    o[:, 7] = (hip + sh) / 2
    o[:, 9] = k[:, 0]
    o[:, 10] = ear + (ear - sh) * 0.3                       # head top: above the ears, away from the thorax
    o[:, 11], o[:, 12], o[:, 13] = k[:, 5], k[:, 7], k[:, 9]
    o[:, 14], o[:, 15], o[:, 16] = k[:, 6], k[:, 8], k[:, 10]
    if k.shape[2] >= 3:
        c = lambda *i: np.min(k[:, list(i), 2], axis=1)
        o[:, 0, 2] = c(11, 12); o[:, 8, 2] = c(5, 6); o[:, 7, 2] = c(5, 6, 11, 12)
        o[:, 10, 2] = c(3, 4, 5, 6)
    return o


def h36m2coco(j):
    """(T,17,3) H36M -> (T,17,3) COCO order; face joints NaN."""
    j = np.asarray(j, float)
    o = np.full_like(j, np.nan)
    for c, h in _H2C.items():
        o[:, c] = j[:, h]
    return o


def resample_kp(kp, sc, fps_in, fps_out, t0=0.0, t1=None):
    """Linear resampling of 2D keypoints (T,17,2) + conf (T,17) onto a new frame rate over [t0, t1]. Returns kp, sc, t."""
    T = len(kp)
    t_in = np.arange(T) / fps_in
    t1 = t_in[-1] if t1 is None else min(t1, t_in[-1])
    t_out = np.arange(max(t0, 0.0), t1 + 1e-9, 1.0 / fps_out)
    K = np.empty((len(t_out), 17, 2)); S = np.empty((len(t_out), 17))
    for j in range(17):
        for d in range(2):
            y = kp[:, j, d]; ok = np.isfinite(y)
            K[:, j, d] = np.interp(t_out, t_in[ok], y[ok]) if ok.sum() >= 2 else np.nan
        S[:, j] = np.interp(t_out, t_in, np.nan_to_num(sc[:, j]))
    return K, S, t_out


def lift_windows(fn, X, T=243, stride=81):
    """Run a fixed-window sequence model over a long sequence. fn((T,17,C)) -> (T,17,3). Overlaps are blended with triangular weights."""
    N = len(X)
    if N < T:
        Xp = np.concatenate([X, np.repeat(X[-1:], T - N, 0)], 0)
        return fn(Xp)[:N]
    starts = list(range(0, N - T + 1, stride))
    if starts[-1] != N - T:
        starts.append(N - T)
    acc = np.zeros((N, 17, 3)); w_acc = np.zeros(N)
    w = np.minimum(np.arange(1, T + 1), np.arange(T, 0, -1)).astype(float)
    for s in starts:
        out = fn(X[s:s + T])
        acc[s:s + T] += out * w[:, None, None]; w_acc[s:s + T] += w
    return acc / w_acc[:, None, None]


def orient3d(J, kp2d_at_t):
    """Make the 3D y axis point down like the image (shoulders above hips for most of the clip), flipping y and z together
    (a rotation, so handedness is kept). Different models use different camera conventions."""
    sh3 = np.nanmedian((J[:, 5, 1] + J[:, 6, 1]) / 2 - (J[:, 11, 1] + J[:, 12, 1]) / 2)
    sh2 = np.nanmedian((kp2d_at_t[:, 5, 1] + kp2d_at_t[:, 6, 1]) / 2 - (kp2d_at_t[:, 11, 1] + kp2d_at_t[:, 12, 1]) / 2)
    if np.isfinite(sh3) and np.isfinite(sh2) and np.sign(sh3) != np.sign(sh2):
        J = J.copy(); J[..., 1] *= -1; J[..., 2] *= -1
        return J, True
    return J, False


def save_pose3d(path, joints, t, name, **extra):
    np.savez(path, joints=np.asarray(joints, np.float32), t=np.asarray(t, np.float64), name=name, **extra)


def load_pose3d(path):
    d = np.load(path, allow_pickle=True)
    return dict(joints=d["joints"].astype(float), t=d["t"], name=str(d["name"]))


def load_keypoints(path):
    d = np.load(path, allow_pickle=True)
    return d["kp"].astype(float), d["sc"].astype(float), float(d["fps"]), int(d["W"]), int(d["H"])


def angle3(J, trip):
    a, b, c = trip
    u, v = J[:, a] - J[:, b], J[:, c] - J[:, b]
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))
