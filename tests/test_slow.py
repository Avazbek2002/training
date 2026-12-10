"""Stage 0: slow first rep must be counted; genuinely slow sets (4-6 s/rep) must be found. Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_slow.py', 'test_session.py')).read().split('spec = [')[0])
rng = np.random.default_rng(33)

def prog(knots, t):                           # piecewise-linear progress 0..1 through (time, value) knots, smoothed by raised()
    ts, vs = zip(*knots); return float(np.interp(t, ts, vs))

def pull_frames(p_fn, dur, x0=5.0):
    return [pullup_p(p_fn(i / FPS), x0) for i in range(int(dur * FPS))]

def pullup_p(p, x0=5.0):                      # p in [0,1]: 0 = dead hang, 1 = top
    th = 175 - 130 * p
    W = (x0, G - 4.8); S = (x0, W[1] + dd(th)); Hp = (x0, S[1] + 1.0)
    return body(S, Hp, W, (x0 - 0.1, Hp[1] + 1.55), side=1)

def smooth_rep(T):                            # one regular rep as a progress function of local time
    return lambda t: 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(t / T, 0, 1))

def build(reps, hang_pre=6.0, hang_post=6.0, idle=8):
    """reps: list of progress-functions with durations [(fn, dur)]."""
    fr = [stand(i / FPS) for i in range(int(idle * FPS))]
    fr += [pullup_p(0) for _ in range(int(hang_pre * FPS))]
    peaks, t = [], idle + hang_pre
    for fn, dur in reps:
        fr += [pullup_p(fn(i / FPS)) for i in range(int(round(dur * FPS)))]; t += dur
    fr += [pullup_p(0) for _ in range(int(hang_post * FPS))] + [stand(i / FPS) for i in range(int(idle * FPS))]
    K = (np.array(fr) + rng.normal(0, 0.012, (len(fr), 17, 2))) * 100
    return K, np.full(K.shape[:2], 0.9), idle + hang_pre, t

# hesitant first rep: pull to 45%, stall, pull to the top, hold 2 s at the top, lower slowly -> ~6.5 s
hesitant = lambda t: prog([(0, 0), (1.5, 0.45), (2.0, 0.45), (3.3, 1.0), (5.3, 1.0), (6.5, 0)], t)
rep = smooth_rep(2.7)
for label, first_dur in (("hesitant first rep, 6.5 s", 6.5),):
    K, S, t0, t1 = build([(hesitant, 6.5)] + [(rep, 2.7)] * 4)
    r = ss.segment(K, S, FPS)
    got = [(round(x["summary"]["start_s"], 1), round(x["summary"]["end_s"], 1), x["summary"]["reps"]) for x in r["sets"]]
    print(f"{label}: truth {round(t0,1)}-{round(t1,1)} s, 5 reps | found {got}")
    assert len(got) == 1 and got[0][2] == 5, got
    assert got[0][0] < t0 + 3.0, "set should start at the first rep"

# a genuinely slow set: 6 reps at 5 s (2.5 s up, 2.5 s down), no pauses
slow = smooth_rep(5.0)
K, S, t0, t1 = build([(slow, 5.0)] * 6, hang_pre=4, hang_post=4)
r = ss.segment(K, S, FPS)
got = [(round(x["summary"]["start_s"], 1), round(x["summary"]["end_s"], 1), x["summary"]["reps"], x["summary"].get("scale")) for x in r["sets"]]
print(f"slow set 6 x 5 s: truth {round(t0,1)}-{round(t1,1)} s | found {got}")
assert len(got) == 1 and got[0][2] == 6, got
print("SLOW TESTS PASSED")
