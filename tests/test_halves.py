"""halves_knn.py: similarity of curve shapes, shift tolerance, voting."""
import numpy as np
import halves_knn as hk
ph = np.linspace(0, 2 * np.pi, 64, endpoint=False)
def rep(shape):   # (4,64) min-max curves
    return np.stack([shape, shape, shape, shape])
tri = (1 + np.cos(ph)) / 2
saw = ph / (2 * np.pi)
X = np.stack([rep(tri), rep(np.roll(tri, 3)), rep(np.roll(tri, 20)), rep(saw)])
for idx in (hk.UP, hk.LO):
    S = hk.half_sim(X, idx)
    assert S.shape == (4, 4) and np.allclose(np.diag(S), 1, atol=1e-3), "a curve is identical to itself"
    assert S[0, 1] > 0.99, "a 3-sample shift is within the tolerance"
    assert S[0, 2] < 0.9, "a 20-sample shift is not"
    assert S[0, 3] < S[0, 1] and abs(S[0, 3] - S[3, 0]) < 0.05, "a different shape scores lower"
# vote: nearest 5 of a clear cluster win; the single nearest breaks a 2-2-1 tie
S = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.1]])
y = np.array(["a", "a", "a", "b", "b", "b", "c"], dtype=object)
assert hk.vote(S, y, 5)[0] == "a"
S2 = np.array([[0.9, 0.2, 0.8, 0.7, 0.6, 0.1]]); y2 = np.array(["a", "b", "b", "a", "c", "c"], dtype=object)
assert hk.vote(S2, y2, 4)[0] == "a", "tie between a and b: the nearest neighbour (a) decides"
print("halves tests pass")
