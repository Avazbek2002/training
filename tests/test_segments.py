"""exercise_classifier.segment_angles: orientation of body segments against the vertical (level camera, unsigned)."""
import numpy as np
import exercise_classifier as xc


def pose(sh, hp, an):
    """straight body: shoulders, hips, ankles at the given (x, y) points, image y pointing down; knees halfway, elbows below shoulders"""
    K = np.zeros((1, 17, 2))
    K[:, [5, 6]], K[:, [11, 12]], K[:, [15, 16]] = sh, hp, an
    K[:, [13, 14]] = (np.array(hp) + np.array(an)) / 2
    K[:, [7, 8]] = np.array(sh) + [0, 1]
    return K


def deg(K, name):
    return float(xc.segment_angles(K)[name][0][0])


# 0 = pointing up the body towards the head, 90 = horizontal, 180 = pointing down
upright, inverted = pose([0, 0], [0, 1], [0, 2]), pose([0, 2], [0, 1], [0, 0])
flat_r, flat_l = pose([0, 0], [1, 0], [2, 0]), pose([0, 0], [-1, 0], [-2, 0])
for n in ("trunk", "body", "thigh", "shank"):
    assert abs(deg(upright, n)) < 1e-6 and abs(deg(inverted, n) - 180) < 1e-6, n
    assert abs(deg(flat_r, n) - 90) < 1e-6 and abs(deg(flat_l, n) - 90) < 1e-6, n + ": mirror image gives the same angle"
assert abs(deg(upright, "uparm")) < 1e-6, "arm hanging down: the elbow-to-shoulder vector points up"
# a 45 degree lean, to either side
lean = pose([0, 0], [1, 1], [2, 2])
assert abs(deg(lean, "body") - 45) < 1e-6 and abs(deg(pose([0, 0], [-1, 1], [-2, 2]), "body") - 45) < 1e-6

# a dragon flag: straight body swinging about the shoulders. The hinge angles stay near 180, the body line sweeps 90 -> 30 -> 90.
T = 90
ph = (1 - np.cos(np.linspace(0, 2 * np.pi, T, endpoint=False))) / 2
theta = np.radians(90 - 60 * ph)                              # angle of the body line from the vertical, 90 = flat
K = np.zeros((T, 17, 2))
for k, d in ((11, 1.0), (12, 1.0), (13, 1.5), (14, 1.5), (15, 2.0), (16, 2.0)):
    K[:, k] = np.stack([np.sin(theta) * d, -np.cos(theta) * d], 1)       # legs along the body line, shoulders at the origin
K[:, [5, 6]] = 0; K[:, [7, 8]] = [0, 1]; K[:, [9, 10]] = [0, -1]
A = xc.segment_angles(K)
assert np.ptp(A["body"][0]) > 55 and np.ptp(A["trunk"][0]) > 55, "the body line sweeps"
ang_h = np.stack([xc.angle3(K, xc.JOINTS[j][0]) for j in xc.ORDER])
assert np.nanmax(np.ptp(ang_h[2:], axis=1)) < 1.0, "hip and knee hinges do not move at all"
sig = xc.signature(np.stack(list(ang_h) + [A[j][0] for j in xc.SEG_ORDER]))
assert sig["raw"].shape == (9, xc.NP) and sig["rom_abs"].shape == (9,)
assert sig["rom_abs"][xc.CHANNELS.index("body")] * 180 > 55 and sig["rom_abs"][xc.CHANNELS.index("knee")] * 180 < 1

# a bank of the old 4-channel layout still works
raw = np.random.default_rng(0).random((12, 4, xc.NP)).astype(np.float32)
b = xc.Bank(raw, np.zeros((12, 5), np.float32), np.array(["a"] * 6 + ["b"] * 6), np.array(["v"] * 12), np.zeros(12), np.zeros(5), np.ones(5))
assert set(b.halves) == {"up", "lo"} and len(xc.score_rep(np.random.default_rng(1).random((9, xc.NP)), np.zeros(5, np.float32), b)) == 12
print("segment orientation tests pass")

# left/right elbow asymmetry in the context (7 values): both arms bend together / one arm bends / arms take turns / side-on
def arms(eL, eR, sw=0.8):
    """frontal skeleton, shoulders sw torso apart; arm segments 0.5 torso long; eL, eR = elbow interior angles (deg) per frame"""
    T = len(eL); K = np.zeros((T, 17, 2))
    K[:, 5], K[:, 6] = [-sw / 2, 0], [sw / 2, 0]; K[:, 11], K[:, 12] = [-0.1, 1], [0.1, 1]
    for (s, e, w, sx), a in ((((5, 7, 9, -sw / 2)), eL), ((6, 8, 10, sw / 2), eR)):
        K[:, e] = np.stack([np.full(T, sx), np.full(T, -0.5)], 1)              # elbow above the shoulder
        ang = np.radians(a)                                                     # forearm bends back from the upper arm by (180 - a)
        K[:, w] = K[:, e] + 0.5 * np.stack([np.sin(np.radians(180 - a)), np.cos(np.radians(180 - a))], 1) * [1, 1]
    return K
t = np.linspace(0, 4 * np.pi, 120)
bend = 110 + 60 * np.cos(t)                      # elbow 50..170
still = np.full(120, 170.0)
for name, (eL, eR), want in (("both in step", (bend, bend), (0, 1)), ("one arm only", (bend, still), (1, 0)),
                             ("taking turns", (bend, 110 - 60 * np.cos(t)), (0, -1))):
    c = xc.context(arms(eL, eR))
    assert c.shape == (7,), c.shape
    assert abs(c[5] - want[0]) < 0.25 and abs(c[6] - want[1]) < 0.25, (name, c[5:], want)
c = xc.context(arms(bend, still, sw=0.2))
assert abs(c[5]) < 1e-6 and abs(c[6] - 1) < 1e-6, "side-on: both arms look alike, so the asymmetry stays neutral"
c = xc.context(arms(still, still))
assert abs(c[5]) < 1e-6 and abs(c[6] - 1) < 1e-6, "no arm moves: neutral"
print("asymmetry context tests pass")
