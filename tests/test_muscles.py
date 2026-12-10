"""Per-muscle static optimisation. Needs test_session.py alongside."""
import sys, time
exec(open(__file__.replace('test_muscles.py', 'test_session.py')).read().split('spec = [')[0])
import physics as ph
J = ph.JOINTS

# 1) the solver reproduces any feasible joint-torque demand, activations non-negative
rng2 = np.random.default_rng(5)
A, F = ph._matrices()
worst = 0
for _ in range(40):
    a_true = rng2.random(len(ph.MUSCLES)) * (rng2.random(len(ph.MUSCLES)) < 0.4) * 0.5
    tau = (A * F[None, :]) @ a_true
    act, force = ph.muscle_activations(tau[None, :])
    res_ = (A * F[None, :]) @ act[0]
    worst = max(worst, np.abs(res_ - tau).max() / max(np.abs(tau).max(), 1e-9))
    assert (act >= -1e-9).all()
print(f"solver: worst torque mismatch {worst:.2%} over 40 random feasible demands")
assert worst < 0.02

# 2) pure elbow-closing torque (nothing else) -> elbow flexors, never the triceps
tau = np.array([[0.0, -40.0, 0.0, 0.0]])
act, force = ph.muscle_activations(tau)
sh = {m[0]: float(force[0, i]) for i, m in enumerate(ph.MUSCLES)}
tot = sum(sh.values())
print("elbow flexion 40 N*m ->", {k: f"{100*v/tot:.0f}%" for k, v in sorted(sh.items(), key=lambda kv: -kv[1]) if v > 0.01 * tot})
assert sh["triceps_long"] == 0 and sh["triceps_short"] == 0
assert sh["brachialis"] + sh["biceps"] + sh["brachioradialis"] > 0.6 * tot
# strongest x longest-lever elbow flexor takes most: brachialis (853 N) > biceps (855 N but weaker via the shoulder coupling) > BR
assert sh["brachioradialis"] < sh["brachialis"]

# 3) end to end on synthetic sets: pull-ups -> elbow flexors AND shoulder extensors (lats / teres); dips -> triceps
sp = [("idle", 8, {}), ("pullup", 8 * 2.6 + 3, dict(T=2.6, reps=8)), ("idle", 8, {}), ("dip", 12 * 2.0 + 3, dict(T=2.0, reps=12)), ("idle", 8, {})]
K, S, tr = sess(sp)
res = ss.segment(K, S, FPS)
assert len(res["sets"]) == 2
t0 = time.time()
for s, name in zip(res["sets"], ("pull-up", "dip")):
    m, act = ph.analyse_muscles(res, s, mass=75, height=1.78)
    top = sorted(m["muscles"].items(), key=lambda kv: -kv[1]["load_share_pct"])[:4]
    print(f"{name}: " + ", ".join(f"{d['name']} {d['load_share_pct']:.0f}% ({d['load_share_p10_p90'][0]:.0f}-{d['load_share_p10_p90'][1]:.0f})" for _, d in top))
    names = [k for k, _ in top]
    if name == "pull-up":
        assert {"biceps", "brachialis"} & set(names[:3]) and ({"lats", "teres_major", "pec_sternal", "post_deltoid"} & set(names))
    else:
        assert {"triceps_short", "triceps_long"} & set(names[:2])
    for d in m["muscles"].values():                                       # nominal share inside (or very near) the MC spread
        lo, hi = d["load_share_p10_p90"]; assert lo - 6 <= d["load_share_pct"] <= hi + 6, d
    ph.plot_muscles(act, res["fps"], m, f"/tmp/muscles_{name}.png")
print(f"muscle analysis time {time.time()-t0:.1f}s (2 sets incl. 12 Monte-Carlo runs each)")
print("MUSCLE TESTS PASSED")
