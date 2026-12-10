"""Identity swap: for 20 s the tracker follows a static bystander instead of the athlete."""
import sys
exec(open(__file__.replace('test_swap.py', 'test_session.py')).read().split('spec = [')[0])
rng = np.random.default_rng(9)
sp = [("idle", 8, {}), ("pullup", 8 * 2.6 + 3, dict(T=2.6, reps=8)), ("idle", 10, {})]
K, S, truth = sess(sp)
a, b = int(14 * FPS), int(34 * FPS)                                          # swap in the middle of the set
for i in range(a, b):
    K[i] = (stand(i / FPS, x0=9.0, sway=0.01) + rng.normal(0, 0.012, (17, 2))) * 100
r = ss.segment(K, S, FPS)
print("truth set:", [(round(x, 1), round(y, 1), n) for x, y, n, _ in truth])
print("found sets:", [(round(s_["summary"]["start_s"], 1), round(s_["summary"]["end_s"], 1), s_["summary"]["reps"]) for s_ in r["sets"]])
print("jumps at:", [round(j, 1) for j in r["health"]["jumps"]], "(swap starts 14.0 s, ends 34.0 s)")
assert len(r["health"]["jumps"]) == 2 and abs(r["health"]["jumps"][0] - 14.0) < 0.5 and abs(r["health"]["jumps"][1] - 34.0) < 0.5
# a normal session must report no jumps
K0, S0, _ = sess(sp); r0 = ss.segment(K0, S0, FPS)
print("no swap -> jumps:", r0["health"]["jumps"])
assert r0["health"]["jumps"] == []
ss.plot(r, "/tmp/swap_timeline.png")
print("SWAP TEST PASSED")
