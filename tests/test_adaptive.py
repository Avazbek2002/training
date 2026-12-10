"""Fatigue slowdown, irregular tempo, and same-bar sets with a hanging rest. Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_adaptive.py', 'test_session.py')).read().split('spec = [')[0])
rng = np.random.default_rng(21)

def build(durs, x0=5.0, pre=8, hold=1.5, post=8):
    edges = np.r_[0, np.cumsum(durs)]; K = []
    total = pre + hold + edges[-1] + hold + post
    for i in range(int(total * FPS)):
        t = i / FPS - pre - hold
        if t < -hold or t > edges[-1] + hold: K.append(stand(i / FPS)); continue
        t = min(max(t, 0), edges[-1]); k = min(np.searchsorted(edges, t, side="right") - 1, len(durs) - 1)
        th = 170 - 100 * raised((t - edges[k]) / durs[k])
        W = (x0, G - 2.6); S = (x0, W[1] - dd(th)); Hp = (x0, S[1] + 1.0)
        K.append(body(S, Hp, W, (x0 - 0.5, Hp[1] + 1.2), side=1))
    K = (np.array(K) + rng.normal(0, 0.012, (len(K), 17, 2))) * 100
    return K, np.full(K.shape[:2], 0.9), pre + hold, pre + hold + edges[-1]

# 1) fatigue: reps slow down and wobble, one long pause (the failure seen on a real session)
for grow, label in ((0.22, "moderate slowdown 2.4 -> ~4 s"), (0.35, "harsh slowdown 2.4 -> ~5 s")):
    durs = np.array([2.4 + grow * i + rng.uniform(-.25, .25) for i in range(9)]); durs[5] += 0.9
    K, S, t0, t1 = build(durs)
    r = ss.segment(K, S, FPS)
    got = [(x["summary"]["start_s"], x["summary"]["end_s"], x["summary"]["reps"]) for x in r["sets"]]
    print(f"{label:32s} truth {t0:.1f}-{t1:.1f}s 9 reps | found {[(round(a,1), round(b,1), n) for a,b,n in got]}")
    assert len(got) == 1 and got[0][2] == 9 and abs(got[0][1] - t1) < 2.5

# 2) two sets on the same bar with the athlete hanging in between (must stay two sets, exact counts)
def bar_session(rest, n=8, T=2.6):
    fr = [stand(i / FPS) for i in range(int(8 * FPS))]
    def run_set(): return [pullup(min(max(i / FPS - 1.5, 0), n * T), T) for i in range(int((1.5 + n * T + 1.5) * FPS))]
    fr += run_set() + [pullup(0, T, active=False) for _ in range(int(rest * FPS))] + run_set() + [stand(i / FPS) for i in range(int(8 * FPS))]
    K = (np.array(fr) + rng.normal(0, 0.012, (len(fr), 17, 2))) * 100
    return K, np.full(K.shape[:2], 0.9)
for rest in (4, 8, 20, 45):
    K, S = bar_session(rest); r = ss.segment(K, S, FPS)
    got = [x["summary"]["reps"] for x in r["sets"]]
    print(f"hanging rest {rest:2d}s -> reps per set {got}")
    assert got == [8, 8], got
K, S = bar_session(0.5); r = ss.segment(K, S, FPS)
print("hanging rest 0.5s -> reps per set", [x["summary"]["reps"] for x in r["sets"]], "(a 3.5 s pause is the same set)")
assert [x["summary"]["reps"] for x in r["sets"]] == [16]
print("ADAPTIVE TESTS PASSED")
