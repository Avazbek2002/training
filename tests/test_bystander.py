"""Bystander in frame: old per-frame 'biggest x most confident' choice vs activity-based athlete tracking."""
exec(open(__file__.replace('test_bystander.py', 'test_session.py')).read().split('spec = [')[0])
rng = np.random.default_rng(4)
sp = [("idle", 8, {}), ("pullup", 8 * 2.6 + 3, dict(T=2.6, reps=8)), ("idle", 10, {})]
K, S, truth = sess(sp)
T = len(K)

def bystander(walk):
    out = []
    for i in range(T):
        b = stand(i / FPS, x0=9.0, sway=0.01) * 100
        b = (b - b.mean(0)) * 1.25 + b.mean(0)                          # closer to the camera -> LARGER than the athlete
        if walk:                                                         # strolls across the scene with swinging arms
            b[:, 0] += 100 * (i / FPS) * 0.08
            b[[9, 10], 1] += 6 * np.sin(2 * np.pi * i / FPS * 0.9)
        out.append((b + rng.normal(0, 1.0, b.shape), np.full(17, 0.97, np.float32)))
    return out

for name, walk in (("static bystander", False), ("walking bystander", True)):
    by = bystander(walk)
    cands = []
    for i in range(T):
        ath = (K[i], np.minimum(S[i], 0.9))                              # athlete less confident than bystander
        cands.append([by[i], ath] if i % 2 else [ath, by[i]])            # order carries no information
    # OLD behaviour: per frame biggest * confidence, no activity
    old = np.array([max(range(2), key=lambda j: np.hypot(*(c[j][0].max(0) - c[j][0].min(0))) * c[j][1].mean()) for c in cands])
    kp, sc, info = ss.select_athlete(cands, FPS)
    err = np.nanmean(np.linalg.norm(kp - K, axis=2)[np.isfinite(kp).all((1, 2))])
    ok = np.isfinite(kp).all((1, 2)).mean()
    r = ss.segment(kp, sc, FPS)
    got = [(round(x["summary"]["start_s"], 1), round(x["summary"]["end_s"], 1), x["summary"]["reps"]) for x in r["sets"]]
    print(f"{name}: tracks={info['n_tracks']} switches={len(info['switches_s'])} athlete frames kept={ok:.0%} mean err={err:.2f}px")
    print(f"   truth {[(round(a,1), round(b,1), n) for a,b,n,_ in truth]}  found {got}  (old rule picked the bystander in {np.mean(old == (1 - (np.arange(T) % 2)) ) :.0%} of frames)")
    assert info["n_tracks"] <= 4 and err < 1.0 and ok > 0.95
    assert len(got) == 1 and got[0][2] == 8, got
# short athlete dropout (2 s, e.g. head over the bar / blur): gap must stay a gap, not become the bystander
by = bystander(False); cands = []
for i in range(T):
    ath = (K[i], np.minimum(S[i], 0.9)); lost = 18 * FPS <= i < 20 * FPS
    cands.append([by[i]] if lost else [by[i], ath])
kp, sc, info = ss.select_athlete(cands, FPS)
lost_frames = slice(int(18 * FPS) + 1, int(19.5 * FPS))
print("dropout 2 s: frames left empty in the middle of the gap:", np.isnan(kp[lost_frames]).all((1, 2)).mean())
assert np.isnan(kp[lost_frames]).all((1, 2)).mean() > 0.95
print("BYSTANDER TEST PASSED")
