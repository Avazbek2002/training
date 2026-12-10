"""Squats (hands free, feet down) and pull-ups in one session: both must be found with exact rep counts; walking and arm swings must still be rejected.
Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_squat.py', 'test_session.py')).read().split('spec = [')[0])
rng = np.random.default_rng(7)

def squat(t, T, depth=0.85, x0=5.0, arms="front"):
    u = raised(t / T)                                   # 0 standing -> 1 bottom -> 0
    Hp = (x0 - 0.35 * depth * u, G - 1.78 + depth * 0.75 * u)        # hips go down and back, knees flex via ik
    S = (Hp[0] + 0.25 * depth * u, Hp[1] - 1.0 + 0.1 * depth * u)
    W = (S[0] + 0.7, S[1] + 0.35 - 0.1 * u) if arms == "front" else (S[0] + 0.05, S[1] + 1.1)   # held in front / hanging at the sides
    return body(S, Hp, W, (x0, G), side=1)

_old = sess
ARMS = {"v": "front"}
def sess2(spec, noise=0.012, drop=0.02):
    K, Sc, truth, t0 = [], [], [], 0.0
    for name, dur, kw in spec:
        n = int(dur * FPS)
        if name == "squat":
            for i in range(n):
                t = i / FPS; k = squat(ex_time(t, kw), kw["T"], kw.get("depth", 0.85), arms=ARMS["v"]) + rng.normal(0, noise, (17, 2))
                s = np.full(17, 0.9); s[rng.random(17) < drop] = 0.1; K.append(k); Sc.append(s)
            h0 = kw.get("hold", 1.5); truth.append((t0 + h0, t0 + h0 + kw["reps"] * kw["T"], kw["reps"], name))
        else:
            k_, s_, tr = _old([(name, dur, kw)], noise, drop)
            K += list(k_ / 100); Sc += list(s_)
            truth += [(a + t0, b + t0, n_, nm) for a, b, n_, nm in tr]
        t0 += dur
    return np.array(K) * 100, np.array(Sc), truth

# main case, shaped like the real recording: squats, rest, pull-ups, rest, squats, rest
spec = [("idle", 6, {}), ("squat", 24 * 1.2 + 3, dict(T=1.2, reps=24)), ("idle", 10, {}),
        ("pullup", 15 * 2.4 + 3, dict(T=2.4, reps=15)), ("idle", 10, {}), ("walk", 8, {}), ("arms", 8, {}),
        ("squat", 30 * 1.1 + 3, dict(T=1.1, reps=30)), ("idle", 8, {})]
kp, sc, truth = sess2(spec)
res = ss.segment(kp, sc, FPS)
print("truth:"); [print(f"  {a:6.1f}-{b:6.1f}s  {n:2d} reps  {k}") for a, b, n, k in truth]
print("found:")
for s_ in res["sets"]:
    m = s_["summary"]; print(f"  {m['start_s']:6.1f}-{m['end_s']:6.1f}s  {m['reps']:2d} reps  joint={m['primary_joint']}")
assert len(res["sets"]) == 3, f"expected 3 sets, got {len(res['sets'])}"
for (a, b, n, k), s_ in zip(truth, res["sets"]):
    m = s_["summary"]
    assert m["reps"] == n, f"{k}: reps {m['reps']} vs {n}"
    assert abs(m["start_s"] - a) < 2.5 and abs(m["end_s"] - b) < 3.0, f"{k}: bounds {m['start_s']:.1f}-{m['end_s']:.1f} vs {a:.1f}-{b:.1f}"
print("squat + pull-up session OK")

# shallow squats (like the real clip) and the legacy switch
rng = np.random.default_rng(8)
kp, sc, truth = sess2([("idle", 6, {}), ("squat", 20 * 1.2 + 3, dict(T=1.2, reps=20, depth=0.45)), ("idle", 8, {})])
res = ss.segment(kp, sc, FPS); got = [s_["summary"]["reps"] for s_ in res["sets"]]
print("shallow squats: truth 20, got", got); assert got == [20], got
# exact counts over depth x tempo x arm position (held in front / hanging)
bad = []
for arms in ("front", "down"):
    ARMS["v"] = arms
    for depth in (0.3, 0.45, 0.6, 0.85, 1.0):
        for T in (1.0, 1.5, 2.5):
            rng = np.random.default_rng(3)
            kp, sc, _ = sess2([("idle", 6, {}), ("squat", 15 * T + 3, dict(T=T, reps=15, depth=depth)), ("idle", 8, {})])
            got = [s_["summary"]["reps"] for s_ in ss.segment(kp, sc, FPS)["sets"]]
            if got != [15]: bad.append((arms, depth, T, got))
print("rep-count sweep (30 squat sets): wrong =", bad); assert not bad
# hands hanging (unloaded): the old gate rejected this; free_lower=False must restore that behaviour
ARMS["v"] = "down"; rng = np.random.default_rng(4)
kp, sc, _ = sess2([("idle", 6, {}), ("squat", 20 * 1.2 + 3, dict(T=1.2, reps=20, depth=0.7)), ("idle", 8, {})])
assert [s_["summary"]["reps"] for s_ in ss.segment(kp, sc, FPS)["sets"]] == [20]
assert len(ss.segment(kp, sc, FPS, ss.Cfg(free_lower=False))["sets"]) == 0, "free_lower=False must reject unloaded squats"
ARMS["v"] = "front"
# walking + arm swings alone must NEVER produce a set
rng = np.random.default_rng(9)
kp, sc, _ = sess2([("idle", 5, {}), ("walk", 25, {}), ("arms", 25, {}), ("idle", 10, {}), ("walk", 15, {})])
res = ss.segment(kp, sc, FPS); assert len(res["sets"]) == 0, [s_["summary"] for s_ in res["sets"]]
print("SQUAT TESTS PASSED")
