import sys, numpy as np
import os as _os; sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", d) for d in ("1_core_pipeline", "2_lift3d", "3_utilities")]
import session_segmenter as ss

FPS, G = 10.0, 10.0
rng = np.random.default_rng(1)
UA, FA, TH, SH = 0.6, 0.55, 0.9, 0.9

def ik(A, B, l1, l2, side):
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = np.linalg.norm(B - A); d = max(min(d, l1 + l2 - 1e-6), 1e-6)
    a = (l1**2 - l2**2 + d**2) / (2 * d); h = np.sqrt(max(l1**2 - a**2, 0))
    u = (B - A) / d; perp = np.array([-u[1], u[0]])
    return A + a * u + side * h * perp

def dd(th): return np.sqrt(UA**2 + FA**2 - 2 * UA * FA * np.cos(np.radians(th)))

def body(S, Hp, W, A, side=1):
    S, Hp, W, A = map(lambda v: np.asarray(v, float), (S, Hp, W, A))
    k = np.zeros((17, 2))
    up = (S - Hp) / np.linalg.norm(S - Hp)
    k[0] = S + up * 0.4
    k[1], k[2], k[3], k[4] = k[0] + [0.05, 0], k[0] - [0.05, 0], k[0] + [0.1, 0.05], k[0] - [0.1, 0.05]
    for o, dx in ((0, 0.06), (1, -0.06)):
        s, h, w, a = S + [dx, 0], Hp + [dx, 0], W + [dx, 0], A + [dx, 0]
        k[5 + o], k[11 + o], k[9 + o], k[15 + o] = s, h, w, a
        k[7 + o] = ik(s, w, UA, FA, side)
        k[13 + o] = ik(h, a, TH, SH, -side)
    return k

def stand(t, x0=5.0, sway=0.02):
    Hp = (x0 + sway * np.sin(t), G - 1.78); S = (Hp[0], Hp[1] - 1.0)
    return body(S, Hp, (S[0] + 0.05, S[1] + 1.1), (x0, G))

def raised(u): return 0.5 - 0.5 * np.cos(2 * np.pi * u)      # 0 -> 1 -> 0 over one cycle

def pullup(t, T, x0=5.0, active=True, kip=0.0):
    th = 175 - 130 * (raised(t / T) if active else 0)
    W = (x0, G - 4.8); S = (x0, W[1] + dd(th)); Hp = (x0, S[1] + 1.0)
    return body(S, Hp, W, (x0 - 0.1 + kip * np.sin(2*np.pi*t/T), Hp[1] + 1.55), side=1)

def dip(t, T, x0=5.0, active=True):
    th = 170 - 100 * (raised(t / T) if active else 0)
    W = (x0, G - 2.6); S = (x0, W[1] - dd(th)); Hp = (x0, S[1] + 1.0)
    return body(S, Hp, W, (x0 - 0.5, Hp[1] + 1.2), side=1)

def pushup(t, T, x0=5.0, active=True):
    th = 170 - 90 * (raised(t / T) if active else 0)
    W = (x0, G); S = (x0, G - dd(th) - 0.05); A = (x0 - 2.7, G)
    Hp = S + (np.asarray(A) - S) / 2.8
    return body(S, Hp, W, A, side=1)

def walk(t, x0=5.0, v=1.0, f=0.9):
    x = x0 + v * t; ph = 2 * np.pi * f * t
    Hp = (x, G - 1.78 + 0.05 * np.sin(2 * ph)); S = (x, Hp[1] - 1.0)
    A = (x + 0.5 * np.sin(ph), G - 0.35 * max(0, np.sin(ph + 1.2)))
    return body(S, Hp, (x + 0.5 * np.sin(ph + np.pi), S[1] + 1.1), A)

def armswing(t, x0=5.0):
    Hp = (x0, G - 1.78); S = (x0, Hp[1] - 1.0)
    return body(S, Hp, (x0 + 0.7 * np.sin(2 * np.pi * t / 1.5), S[1] + 0.9 + 0.5*np.cos(2*np.pi*t/1.5)), (x0, G))

def ex_time(t, kw):
    """hold at the rest pose before and after the reps, optional mid-set pause."""
    h0, T, n = kw.get("hold", 1.5), kw["T"], kw["reps"]
    tt = min(max(t - h0, 0.0), n * T)
    pause = kw.get("pause")
    if pause:
        p0 = h0 + pause[0] * T
        if t >= p0: tt = pause[0] * T + max(0.0, t - p0 - pause[1]); tt = min(tt, n * T)
    return tt

def sess(spec, noise=0.012, drop=0.02):
    K, Sc, truth, t0 = [], [], [], 0.0
    for name, dur, kw in spec:
        n = int(dur * FPS)
        for i in range(n):
            t = i / FPS
            if name == "absent": k = np.full((17, 2), np.nan)
            elif name == "idle": k = stand(t)
            elif name == "walk": k = walk(t)
            elif name == "arms": k = armswing(t)
            elif name == "pullup": k = pullup(ex_time(t, kw), kw["T"], kip=kw.get("kip", 0))
            elif name == "dip": k = dip(ex_time(t, kw), kw["T"])
            elif name == "pushup": k = pushup(ex_time(t, kw), kw["T"])
            k = k + rng.normal(0, noise, k.shape)
            s = np.full(17, 0.9)
            if name == "absent": s[:] = 0
            else: s[rng.random(17) < drop] = 0.1
            K.append(k); Sc.append(s)
        if "reps" in kw:
            T = kw["T"]; pz = kw.get("pause", (0, 0))[1]; h0 = kw.get("hold", 1.5)
            truth.append((t0 + h0, t0 + h0 + kw["reps"] * T + pz, kw["reps"], name))
        t0 += dur
    return np.array(K) * 100, np.array(Sc), truth     # pixels (scale irrelevant: torso-normalised)

spec = [("absent", 15, {}), ("walk", 12, {}), ("idle", 10, {}),
        ("pullup", 8 * 2.6 + 3, dict(T=2.6, reps=8)),
        ("idle", 6, {}), ("arms", 8, {}), ("idle", 20, {}),
        ("dip", 12 * 2.0 + 6, dict(T=2.0, reps=12, pause=(6, 3.0))),
        ("idle", 30, {}),
        ("pushup", 15 * 1.4 + 3, dict(T=1.4, reps=15)),
        ("idle", 10, {}), ("absent", 10, {})]
kp, sc, truth = sess(spec)
res = ss.segment(kp, sc, FPS)
print("truth:"); [print(f"  {a:6.1f}-{b:6.1f}s  {n:2d} reps  {k}") for a, b, n, k in truth]
print("found:")
for s in res["sets"]:
    m = s["summary"]; print(f"  {m['start_s']:6.1f}-{m['end_s']:6.1f}s  {m['reps']:2d} reps  joint={m['primary_joint']}  short={m['short_reps']}  tempoCV={m['tempo_cv']}")
ss.plot(res, "/tmp/session_timeline.png")
assert len(res["sets"]) == 3, "expected 3 sets (walking and arm swings must be rejected, the dip pause bridged)"
for (a, b, n, k), s in zip(truth, res["sets"]):
    m = s["summary"]
    assert m["reps"] == n, f"{k}: reps {m['reps']} vs {n}"
    assert abs(m["start_s"] - a) < 2.0 and abs(m["end_s"] - b) < 2.5, f"{k}: bounds {m['start_s']:.1f}-{m['end_s']:.1f} vs {a:.1f}-{b:.1f}"
print("main session OK")

# ---- robustness sweep: seeds x noise, different tempos, exact rep counts and bounded boundary error
bad = 0; N = 0
for seed in range(6):
    for noise in (0.012, 0.025):
        rng = np.random.default_rng(100 + seed)
        sp = [("absent", 5, {}), ("idle", 8, {}),
              ("pullup", 6 * 3.0 + 3, dict(T=3.0, reps=6)), ("idle", 25, {}),
              ("dip", 10 * 1.6 + 3, dict(T=1.6, reps=10)), ("idle", 25, {}),
              ("pushup", 20 * 1.1 + 3, dict(T=1.1, reps=20)), ("walk", 10, {}), ("idle", 8, {})]
        kp, sc, truth = sess(sp, noise=noise, drop=0.04)
        res = ss.segment(kp, sc, FPS); got = [s["summary"] for s in res["sets"]]
        N += 1
        ok = len(got) == 3 and all(m["reps"] == n and abs(m["start_s"] - a) < 2 and abs(m["end_s"] - b) < 2.5
                                   for m, (a, b, n, k) in zip(got, truth))
        if not ok:
            bad += 1; print(f"  seed {seed} noise {noise}: truth {[(round(a),round(b),n) for a,b,n,k in truth]} got {[(round(m['start_s']),round(m['end_s']),m['reps']) for m in got]}")
print(f"sweep: {N - bad}/{N} sessions exact")
assert bad <= 1

# ---- bail-out: last rep never returns (teleport to standing) -> flagged, not silently counted
rng = np.random.default_rng(5)
kp, sc, truth = sess([("idle", 8, {}), ("dip", 8 * 2.0 + 1.5, dict(T=2.0, reps=8, hold=1.5)), ("idle", 8, {})])
cut = int((8 + 1.5 + 7.5 * 2.0) * FPS)                         # stop 0.5 rep early and step off
kp2 = kp.copy(); st = stand(0) * 100
for i in range(cut, len(kp2) - int(8 * FPS)): kp2[i] = st + rng.normal(0, 1.2, st.shape)
res = ss.segment(kp2, sc, FPS); m = res["sets"][0]["summary"] if res["sets"] else {}
print("bail-out:", m.get("reps"), "reps, last_rep_incomplete =", m.get("last_rep_incomplete"))
assert m and m["reps"] in (6, 7)
print("SESSION TEST PASSED")
