"""Joint-torque module vs hand-calculable cases. Needs test_session.py alongside."""
import sys
exec(open(__file__.replace('test_tension.py', 'test_session.py')).read().split('spec = [')[0])
import physics as ph

def run(frames, fps=10.0):
    Pf = np.array(frames); valid = np.ones(len(Pf), bool)
    return Pf, valid, ph.joint_torques(Pf, valid, fps)

def G_of(tq): return ph.group_series(tq["tau"])
gi = {f"{j}_{k}": i for i, (j, k, _) in enumerate(ph.GROUPS)}

# 1) arm held straight out in front, standing: shoulder FLEXORS, value = arm weight x lever arm, either facing direction
UA, FA = 0.6, 0.55
exp = ph.M["ua"] * ph.COM_UA * UA + ph.M["fa"] * (UA + ph.COM_FA * FA)
for sgn, name in ((+1, "facing right"), (-1, "facing left")):
    fr = []
    for i in range(40):
        Hp = (5.0, G - 1.78); S = (5.0, Hp[1] - 1.0)
        fr.append(body(S, Hp, (S[0] + sgn * (UA + FA), S[1]), (5.0, G)))
    Pf, v, tq = run(fr); g = G_of(tq)[20]
    print(f"arm out {name}: shoulder flexion {g[gi['shoulder_flexion']]:.3f} (expected {exp:.3f}), extension {g[gi['shoulder_extension']]:.3f}, "
          f"hands loaded={tq['hand'][20]}, feet={tq['foot'][20]}")
    assert abs(g[gi["shoulder_flexion"]] - exp) < 0.05 * exp and g[gi["shoulder_extension"]] == 0
    assert tq["foot"][20] and not tq["hand"][20]

# 2) hanging with straight legs held forward (L-sit on a bar): hip FLEXORS = legs' weight x lever arm; shoulder carries it too
TH_, SH_ = 0.9, 0.9
exp_hip = ph.M["th"] * ph.COM_TH * TH_ + ph.M["sh"] * (TH_ + ph.COM_SH * SH_)
fr = [stand(i / FPS) for i in range(40)]
for i in range(60):
    Hp = (5.0, G - 4.8 + 1.0 + 1.0); S = (5.0, Hp[1] - 1.0)
    fr.append(body(S, Hp, (5.0, G - 4.8), (5.0 + TH_ + SH_, Hp[1])))
fr = [f for f in fr]
Pf, v, tq = run(fr); g = G_of(tq)[85]
print(f"hanging L-sit: hip flexion {g[gi['hip_flexion']]:.3f} (expected {exp_hip:.3f}), hands={tq['hand'][85]} feet={tq['foot'][85]} Fh={tq['Fh'][85]:.2f}")
assert abs(g[gi["hip_flexion"]] - exp_hip) < 0.06 * exp_hip and tq["hand"][85] and not tq["foot"][85] and abs(tq["Fh"][85] - 1) < 1e-6

# 3) plank / push-up top: both contacts, hands carry the larger share; supports at both ends + weight in the middle = a beam
#    that wants to SAG, so the hip needs a FLEXION torque (the core is not modelled, it shows up here)
fr = [pushup(0.0, 2.0) for _ in range(40)]
Pf, v, tq = run(fr); g = G_of(tq)[20]
print(f"plank: Fh={tq['Fh'][20]:.2f} Fa={tq['Fa'][20]:.2f}, hip flexion {g[gi['hip_flexion']]:.3f}, hip extension {g[gi['hip_extension']]:.3f}")
assert tq["hand"][20] and tq["foot"][20] and abs(tq["Fh"][20] + tq["Fa"][20] - 1) < 1e-9 and 0.45 < tq["Fh"][20] < 0.75
assert g[gi["hip_flexion"]] > 0.05 and g[gi["hip_extension"]] == 0

# 4) pull-up cycle: elbow flexor demand peaks mid-pull, ~0 at lockout; mirror image gives identical demand
fr = [stand(i / FPS) for i in range(40)]
T = 2.6
for i in range(int(8 * T * FPS)): fr.append(pullup(i / FPS, T))
Pf, v, tq = run(fr); Gm = G_of(tq)
ef = Gm[:, gi["elbow_flexion"]]
print(f"pull-up: elbow flexion peak {ef.max():.3f} BW*TL, at lockout {ef[40]:.3f}; hands loaded {tq['hand'][60:].mean():.0%}, feet {tq['foot'][60:].mean():.0%}")
assert ef.max() > 0.15 and ef[40:44].max() < 0.05 and tq["hand"][60:].mean() > 0.95 and tq["foot"][60:].mean() < 0.05
Pm = Pf.copy(); Pm[..., 0] = 10 - Pm[..., 0]
tqm = ph.joint_torques(Pm, v, 10.0)
assert np.allclose(G_of(tqm), Gm, atol=1e-6), "demand must not depend on which way the athlete faces"

# 5) set summary: zones add up, load shares sum to 100
res = dict(Pf=Pf, valid=v, fps=10.0)
s = dict(summary=dict(start_s=4.0, end_s=4.0 + 8 * T))
out, Gs = ph.analyse(res, s, mass=75, height=1.78)
print({k: (d["tension_s"], d["low_s"], d["medium_s"], d["high_s"], d["load_share_pct"], d.get("peak_Nm")) for k, d in out["groups"].items()})
assert abs(sum(d["load_share_pct"] for d in out["groups"].values()) - 100) < 0.6
for d in out["groups"].values():
    assert abs(d["tension_s"] - (d["low_s"] + d["medium_s"] + d["high_s"])) < 0.15
assert out["groups"]["elbow_flexion"]["high_s"] > 0 and out["hands_loaded_pct"] > 90 and out["feet_loaded_pct"] < 10
ph.plot_set(Gs, 10.0, out, "/tmp/tension_demo.png")
print("TENSION TESTS PASSED")
