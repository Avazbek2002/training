"""Contact detection must survive a wobbling wrist keypoint and a clip with very little standing (your muscle-up failure).
Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_contacts.py', 'test_session.py')).read().split('spec = [')[0])
import physics as ph

def case(standing_s, wobble_px, label):
    sp = [("idle", standing_s, {}), ("pullup", 5 * 2.6 + 3, dict(T=2.6, reps=5)), ("absent", 4, {})]
    K, S, tr = sess(sp)
    t = np.arange(len(K)) / FPS
    wob = wobble_px * np.sin(2 * np.pi * t / 1.7)[:, None] * np.array([1.0, 0.6])
    for j in (9, 10):
        K[:, j] += np.where((t > standing_s)[:, None], wob, 0)
    res = ss.segment(K, S, FPS)
    assert len(res["sets"]) == 1, label
    s = res["sets"][0]
    out, _ = ph.analyse(res, s)
    top = max(out["groups"].items(), key=lambda kv: kv[1]["load_share_pct"])[0] if out["groups"] else None
    print(f"{label:34s} hands {out['hands_loaded_pct']:.0f}% feet {out['feet_loaded_pct']:.0f}% -> top group {top}")
    assert out["hands_loaded_pct"] > 90 and out["feet_loaded_pct"] < 10 and top == "elbow_flexion", (label, out)

case(8, 0, "8 s standing, steady wrists")
case(3, 0, "3 s standing, steady wrists")
case(3, 14, "3 s standing, wobbling wrists")
case(3, 20, "3 s standing, wobble 0.2 torso")
print("CONTACT TESTS PASSED")
