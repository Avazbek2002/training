"""make_bank.py / eval_bank.py: retargeting, tempo warp, ROM scaling, phase-shift invariant signature, context, kNN. Synthetic only."""
import numpy as np
import make_bank as mb
import eval_bank as eb
rng = np.random.default_rng(1)

# a rigid skeleton (constant bone lengths) moving through time: fixed offsets, time-varying rotation + translation
off = rng.normal(0, 0.4, (17, 3)); off[11] = [-.1, 0, 0]; off[12] = [.1, 0, 0]; off[5] = [-.2, 0, .5]; off[6] = [.2, 0, .5]
T = 40
R = []
for t in range(T):
    a = 0.6 * np.sin(2 * np.pi * t / T); c, s = np.cos(a), np.sin(a)
    R.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
J = np.stack([off @ r.T + [0, 0, 1 + 0.1 * np.sin(2 * np.pi * t / T)] for t, r in enumerate(R)])
E = mb.extend(J)
tab = mb.bone_tables(E)

# 1) identity retarget reproduces the joints when nothing is changed
one = {k: 1.0 for k in mb.GROUPS}; one["head"] = 1.0
assert np.abs(mb.retarget(E, tab, one, 1.0)[:, :17] - J).max() < 1e-6, "identity retarget"
# 2) scaling every bone by 1.2 scales the bone lengths by 1.2 and keeps the directions
big = {k: 1.2 for k in mb.GROUPS}; big["head"] = 1.2
Eb = mb.retarget(E, tab, big, 1.0)
for p, c in mb.TREE:
    assert abs(np.linalg.norm(Eb[0, c] - Eb[0, p]) / np.linalg.norm(E[0, c] - E[0, p]) - 1.2) < 1e-6
# 3) ROM scaling: amp=1 returns the direction, amp=0 the reference, amp=0.5 half the angle
d = np.array([[np.sin(t), 0, np.cos(t)] for t in (0.0, 0.8, 1.6)]); d0 = d[0:1]
assert np.abs(mb.rot_scale(d, d0, 1.0) - d).max() < 1e-9
assert np.abs(mb.rot_scale(d, d0, 0.0) - d0).max() < 1e-9
h = mb.rot_scale(d, d0, 0.5)
assert abs(np.degrees(np.arccos(np.clip((h[2] * d0[0]).sum(), -1, 1))) - np.degrees(1.6) / 2) < 1e-6
# 4) tempo warp: length, closure, identity
rep = E.copy()
assert len(mb.warp(rep, 2.0, 0.0)) == T // 2 and len(mb.warp(rep, 0.5, 0.0)) == 2 * T
assert np.abs(mb.warp(rep, 1.0, 0.0) - rep).max() < 1e-9
w = mb.warp(rep, 1.0, 0.3); assert np.abs(w[0] - rep[0]).max() < 1e-9 and len(w) == T
# 5) signature: the cut point of the rep does not matter; absolute blocks are unaffected
ph = np.linspace(0, 2 * np.pi, 120, endpoint=False)
ang = np.stack([120 + 50 * np.cos(ph), 100 + 40 * np.cos(ph - 0.5), 165 + 6 * np.cos(ph), 170 + 3 * np.cos(ph)])
s0 = mb.signature(ang)
for shift in (7, 31, 77):
    s1 = mb.signature(np.roll(ang, shift, axis=1))
    assert np.abs(s0["shape"] - s1["shape"]).max() < 0.06, ("shape not shift invariant", shift)
    assert np.abs(s0["level"] - s1["level"]).max() < 1e-3 and np.abs(s0["part"] - s1["part"]).max() < 1e-3
assert s0["part"][0] > 0.4 and s0["part"][3] < 0.05
# 6) context: upright, horizontal, inverted trunk
def ctx_of(sh_y, hip_y):
    K = np.zeros((5, 17, 2)); K[:, 5] = [-10, sh_y]; K[:, 6] = [10, sh_y]; K[:, 11] = [-5, hip_y]; K[:, 12] = [5, hip_y]
    K[:, 9] = K[:, 10] = [0, sh_y - 30]; K[:, 15] = K[:, 16] = [0, hip_y + 40]
    return mb.context(K)
assert ctx_of(100, 200)[0] > 0.99 and ctx_of(200, 100)[0] < -0.99          # y is down: shoulders above hips = +1
assert ctx_of(100, 200)[2] > 0                                              # hands above the shoulders
# 7) kNN: separable clusters, k votes, nearest breaks ties
Xa = np.vstack([rng.normal(0, .1, (30, 3)), rng.normal(3, .1, (30, 3))]); ya = np.array(["a"] * 30 + ["b"] * 30, dtype=object)
assert (eb.knn(Xa, ya, np.array([[0.1, 0, 0], [3, 3.1, 3]]), 5) == np.array(["a", "b"])).all()
# 8) parameters are reproducible per seed and stay in range
p1 = mb.set_params(np.random.default_rng([0, 1, 2, 3]), 90.0); p2 = mb.set_params(np.random.default_rng([0, 1, 2, 3]), 90.0)
assert p1["tempo"] == p2["tempo"] and 0.75 <= p1["tempo"] <= 1.3 and 80 <= p1["az"] <= 100 and 0.9 <= p1["g"] <= 1.1
print("bank tests pass")
