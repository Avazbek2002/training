"""Tempo / phase analysis against sets with KNOWN phase durations. Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_tempo.py', 'test_session.py')).read().split('spec = [')[0])
import tempo as tp
rng = np.random.default_rng(77)

def ramp(x): return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))

def phased(con, top, ecc, bot):
    """progress 0 (rest) -> 1 (peak) -> 0 with a smooth concentric ramp, hold, smooth eccentric ramp, rest pause (pull-up logic)."""
    def f(t):
        if t < con: return ramp(t / con)
        if t < con + top: return 1.0
        if t < con + top + ecc: return 1 - ramp((t - con - top) / ecc)
        return 0.0
    return f, con + top + ecc + bot

def pull_p(p, x0=5.0):
    th = 175 - 130 * p
    W = (x0, G - 4.8); S = (x0, W[1] + dd(th)); Hp = (x0, S[1] + 1.0)
    return body(S, Hp, W, (x0 - 0.1, Hp[1] + 1.55), side=1)

def dip_p(p, x0=5.0):
    th = 170 - 100 * p
    W = (x0, G - 2.6); S = (x0, W[1] - dd(th)); Hp = (x0, S[1] + 1.0)
    return body(S, Hp, W, (x0 - 0.5, Hp[1] + 1.2), side=1)

def build(frame_fn, reps, hang_pre=5.0, hang_post=5.0, idle=8):
    fr = [stand(i / FPS) for i in range(int(idle * FPS))] + [frame_fn(0.0) for _ in range(int(hang_pre * FPS))]
    for fn, dur in reps:
        fr += [frame_fn(fn(i / FPS)) for i in range(int(round(dur * FPS)))]
    fr += [frame_fn(0.0) for _ in range(int(hang_post * FPS))] + [stand(i / FPS) for i in range(int(idle * FPS))]
    K = (np.array(fr) + rng.normal(0, 0.012, (len(fr), 17, 2))) * 100
    return K, np.full(K.shape[:2], 0.9)

def run(frame_fn, reps, label, **kw):
    K, S = build(frame_fn, reps, **kw)
    res = ss.segment(K, S, FPS)
    assert len(res["sets"]) == 1, (label, [x["summary"] for x in res["sets"]])
    s = res["sets"][0]; tp.analyse(res, s)
    return s, s["tempo"]

def show(label, T, s):
    print(f"{label:26s} reps={s['summary']['reps']} notation {T['notation']}  con {T['concentric_s']} ecc {T['eccentric_s']} "
          f"top {T['top_hold_s']} bot {T['bottom_hold_s']} period {T['period_s']} | {T['style']} | con is {T['concentric_is']} "
          f"| TUT {T['tut_moving_s']}/{T['tut_loaded_s']} | fatigue {T['fatigue_slowdown']}")

near = lambda a, b, tol: abs(a - b) <= tol

# a) 3-1-3-1 pull-ups, 6 reps (slow tempo with pauses)
f, d = phased(3, 1, 3, 1); s, T = run(pull_p, [(f, d)] * 6, "3-1-3-1")
show("pull-ups 3(c)-1-3(e)-1", T, s)
assert s["summary"]["reps"] == 6 and T["concentric_is"] == "out"
assert near(T["concentric_s"], 3, 0.6) and near(T["eccentric_s"], 3, 0.6) and near(T["top_hold_s"], 1, 0.5) and near(T["bottom_hold_s"], 1, 0.5)
assert "slow tempo" in T["style"] and "pauses" in T["style"] and near(T["period_s"], 8, 0.3) and not T["fatigue_slowdown"]
assert T["notation"] == "3-1-3-1", T["notation"]

# b) fast continuous reps: no phantom holds even though a sinusoid dwells near its extremes
f, d = phased(0.7, 0, 0.7, 0); s, T = run(pull_p, [(f, d)] * 10, "fast")
show("pull-ups 0.7/0.7 fast", T, s)
assert T["style"] == "fast tempo" and T["top_hold_s"] == 0 and T["bottom_hold_s"] == 0 and near(T["period_s"], 1.4, 0.2)

# c) slow eccentric (negatives): 1.5 s up, 4 s down
f, d = phased(1.5, 0, 4, 0); s, T = run(pull_p, [(f, d)] * 8, "neg")
show("pull-ups 1.5 up / 4 down", T, s)
assert T["style"] == "slow eccentric" and near(T["concentric_s"], 1.5, 0.5) and near(T["eccentric_s"], 4, 0.7)

# d) dips: rest = arms straight (top), 'out' = lowering = ECCENTRIC; down 3 s, up 1.5 s
f, d = phased(3, 0, 1.5, 0); s, T = run(dip_p, [(f, d)] * 8, "dips")
show("dips 3 down / 1.5 up", T, s)
assert T["concentric_is"] == "back" and near(T["eccentric_s"], 3, 0.6) and near(T["concentric_s"], 1.5, 0.5) and T["style"].startswith("slow eccentric")

# e) fatigue: concentric 1.5 -> 3.0 s over 8 reps, eccentric fixed at 2 s  vs  a deliberately slow constant tempo
reps = []
for i in range(8):
    f, d = phased(1.5 + 1.5 * i / 7, 0, 2, 0); reps.append((f, d))
s, T = run(pull_p, reps, "fatigue")
show("pull-ups fatiguing", T, s)
assert T["fatigue_slowdown"] and T["concentric_change_pct"] >= 25
f, d = phased(3, 0, 3, 0); s, T = run(pull_p, [(f, d)] * 6, "intended")
show("pull-ups steady 3/3", T, s)
assert not T["fatigue_slowdown"] and T["style"] == "slow tempo" and T["tempo_consistency_cv"] < 0.15

# f) chart renders
tp.plot(s, 10.0, "/tmp/tempo_demo.png")
print("TEMPO TESTS PASSED")
