"""project_views.py: camera geometry, angle fidelity on a planar motion, rep tiling (synthetic data, no animation files needed)."""
import numpy as np
import project_views as pv

def mk_pose(elbow_deg, T=1):
    """sagittal-plane (Y-Z) COCO-17 pose, athlete facing -Y, left/right limbs coincident in X offsets +-0.19/0.1"""
    J = np.zeros((T, 17, 3))
    def put(i, y, z, x):
        J[:, i] = [x, y, z]
    for side, sx, hx in ((0, .19, .1), (1, -.19, -.1)):
        sh = (0, 1.5); hip = (0, 1.0); kn = (0, 0.58); an = (0, 0.15)
        put(5 + side, *sh, sx); put(11 + side, *hip, hx); put(13 + side, *kn, hx); put(15 + side, *an, hx)
        put(7 + side, 0.0, 1.5 - 0.285, sx)          # elbow hangs below the shoulder
        a = np.radians(elbow_deg)                                   # forearm bends toward -Y (forward) by 180-elbow
        put(9 + side, -0.27 * np.sin(np.pi - a), 1.5 - 0.285 - 0.27 * np.cos(np.pi - a), sx)
    return J

# 1) conventions: az 0 = in front (athlete's left on the image right), 90 = athlete's left side nearest, 180 = behind
J = mk_pose(120)
K0, d0 = pv.project(J, 0); K180, _ = pv.project(J, 180); K90, d90 = pv.project(J, 90); K270, d270 = pv.project(J, 270)
assert K0[0, 5, 0] > K0[0, 6, 0], "front view: left shoulder must be right of the right shoulder"
assert K180[0, 5, 0] < K180[0, 6, 0], "rear view mirrors left/right"
assert d90[0, 5] < d90[0, 6] and d270[0, 5] > d270[0, 6], "side views: near shoulder has the smaller depth"
assert (K0[0, :, 1] < 1920).all() and (K0[0, :, 1] > 0).all(), "athlete inside the frame"
assert K0[0, 5, 1] < K0[0, 15, 1], "image y is down: shoulder above ankle"

# 2) view type indicator follows the segmenter rule
assert pv.sw_ratio(K0)[0] > 0.65 and pv.sw_ratio(K90)[0] < 0.4

# 3) a planar elbow bend seen side-on (az 90 / 270) is close to the true angle; seen from the front it is foreshortened
for e in (60, 100, 150):
    Jt = mk_pose(e)
    true = pv.angles(Jt)["elbow_L"][0]
    side = pv.angles(np.concatenate([pv.project(Jt, 90)[0], np.zeros((1, 17, 1))], 2))["elbow_L"][0]
    front = pv.angles(np.concatenate([pv.project(Jt, 0)[0], np.zeros((1, 17, 1))], 2))["elbow_L"][0]
    assert abs(side - true) < 3, (e, true, side)
    assert abs(front - true) > 15 or e > 140, (e, true, front)

# 4) angle function matches a hand-made right angle
P = np.zeros((1, 17, 3)); P[0, 5] = [0, 1, 0]; P[0, 7] = [0, 0, 0]; P[0, 9] = [1, 0, 0]
assert abs(pv.angle3(P, (5, 7, 9))[0] - 90) < 1e-6

# 5) tiling: 3 source reps -> N reps, boundaries line up, seam is continuous
L, head, tail = 40, 10, 10
rep = np.zeros((L, 17, 3)); rep[:, 9, 2] = 1 + np.sin(np.linspace(0, 2 * np.pi, L, endpoint=False))
src = np.concatenate([np.repeat(rep[:1], head, 0), rep, rep, rep, rep[:1], np.repeat(rep[:1], tail - 1, 0)], 0)
meta = {"rep_start_frames": [head, head + L, head + 2 * L], "rep_end_frames": [head + L, head + 2 * L, head + 3 * L]}
seq, st, en, ch = pv.build_sequence(src, meta, 5)
assert len(seq) == head + 5 * L + tail and st == [head + i * L for i in range(5)] and en[-1] == head + 5 * L
assert ch["seam_gap_m"] < 1e-9 and np.nanmax(ch["max_diff_between_source_reps_m"]) < 1e-9
assert np.abs(np.diff(seq[:, 9, 2])).max() < 0.2, "no jump at the seams"
print("project_views tests pass")
