#!/usr/bin/env python3
"""
halves_knn.py - kNN with a separate pattern distance for the UPPER body (elbow, shoulder) and the LOWER body (hip, knee),
combined by taking the larger of the two similarities. Compares that rule with a few variants.

Per half, two reps are compared by the shape of the curves only (each joint min-max normalised over the rep, absolute angles
ignored), allowing a small circular time shift:
    d  = min over shifts s in [-S, S] of  rms( curve_a - roll(curve_b, s) )          (rms over the half's joints and phase samples)
    sim = 1 - min(d / 0.5, 1)         (0.5 ~ the distance between unrelated min-max curves)
Variants (all use the same neighbours-by-similarity kNN, k = 5):
  V0  raw min-max curves, sim = max(upper, lower)                       <- the rule as proposed
  V1  ROM-gated curves (a joint that barely moves is flat), max
  V2  as V1, but a half only counts if it is active in BOTH reps (range of motion >= 15 deg), else its similarity is 0; max
  V3  as V2, but the mean of the two halves weighted by the smaller of the two ROMs, instead of the max
  V4  as V1, mean of the two halves (no max)
  upper only / lower only (V2-style, so a static half scores 0)
  V0+ctx  V0 averaged 50/50 with a context similarity (trunk verticality, hand height, ankle height; standardised distance)
Same splits as eval_bank.py (test reps never share a set with training reps).

    python halves_knn.py [--bank bank/bank.npz] [-k 5]
"""
import argparse, csv
from pathlib import Path

import numpy as np

import eval_bank as eb

HERE = Path(__file__).resolve().parent
UP, LO = (0, 1), (2, 3)            # indices into (elbow, shoulder, hip, knee)
SHIFT = 8                          # +- samples of 64
ACTIVE_DEG = 15.0
D_REF = 0.5


def half_sim(curves, idx, shift=SHIFT):
    """curves (N,4,64) -> (N,N) similarity matrix for the joints idx, time-shift tolerant (float32)"""
    X = curves[:, list(idx), :].astype(np.float32)
    N, J, P = X.shape
    A = X.reshape(N, -1)
    na = (A ** 2).sum(1)
    best = np.full((N, N), -np.inf, np.float32)
    for s in range(-shift, shift + 1):
        B = np.roll(X, s, axis=2).reshape(N, -1)
        np.maximum(best, A @ B.T, out=best)
    d2 = np.maximum(na[:, None] + na[None, :] - 2 * best, 0)
    d = np.sqrt(d2 / (J * P))
    return np.clip(1 - d / D_REF, 0, 1).astype(np.float32)


def vote(S, ytr, k):
    """S (n_test, n_train) similarities -> predicted labels; nearest neighbour breaks ties"""
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(S, idx, 1).argsort(1)[:, ::-1]
    idx = np.take_along_axis(idx, order, 1)
    votes = ytr[idx]
    pred = np.empty(len(S), dtype=object)
    for i in range(len(S)):
        cnt = {}
        for r, c in enumerate(votes[i]):
            cnt[c] = cnt.get(c, 0.0) + 1 + 1e-3 * (k - r)
        pred[i] = max(cnt, key=cnt.get)
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=str(HERE / "bank" / "bank.npz"))
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = np.load(args.bank, allow_pickle=False)
    meta = {k: d[k] for k in d.files if k not in eb.BLOCKS}
    y = meta["exercise"].astype(object)
    classes = sorted(set(y))
    raw, gated = d["raw"].astype(np.float32), d["shape"].astype(np.float32)
    rom = d["rom_abs"].astype(np.float32) * 180
    N = len(y)
    print(f"{N} reps; computing half similarities (shift +-{SHIFT}) ...", flush=True)
    sU0, sL0 = half_sim(raw, UP), half_sim(raw, LO)
    sU1, sL1 = half_sim(gated, UP), half_sim(gated, LO)
    romU, romL = rom[:, list(UP)].max(1), rom[:, list(LO)].max(1)
    actU, actL = romU >= ACTIVE_DEG, romL >= ACTIVE_DEG
    bothU, bothL = actU[:, None] & actU[None, :], actL[:, None] & actL[None, :]
    sU2, sL2 = np.where(bothU, sU1, 0).astype(np.float32), np.where(bothL, sL1, 0).astype(np.float32)
    wU, wL = np.minimum(romU[:, None], romU[None, :]), np.minimum(romL[:, None], romL[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        s3 = np.nan_to_num((wU * sU2 + wL * sL2) / (wU * bothU + wL * bothL + 1e-6)).astype(np.float32)
    def ctx_sim(cols):
        C = d["ctx"].astype(np.float32)[:, cols]; C = (C - C.mean(0)) / (C.std(0) + 1e-6)
        cn = (C ** 2).sum(1)
        return np.clip(1 - np.sqrt(np.maximum(cn[:, None] + cn[None] - 2 * C @ C.T, 0) / C.shape[1]) / 1.5, 0, 1).astype(np.float32)
    s_ctx = ctx_sim(slice(0, 5))                                  # the original 5 context values
    seg = raw.shape[1] == 9
    if seg:                                                       # bank with the 5 segment-orientation channels
        sU9, sL9, sB9 = half_sim(raw, (0, 1, 8)), half_sim(raw, (2, 3, 6, 7)), half_sim(raw, (4, 5))
        pat9 = np.maximum(np.maximum(sU9, sL9), sB9)
        s_ctx7 = ctx_sim(slice(0, 7)) if d["ctx"].shape[1] >= 7 else None     # + left/right elbow asymmetry
    variants = {
        "V0 raw curves, max of halves  (as proposed)": np.maximum(sU0, sL0),
        "V1 gated curves, max": np.maximum(sU1, sL1),
        "V2 gated, both-active only, max": np.maximum(sU2, sL2),
        "V3 gated, both-active only, ROM-weighted mean": s3,
        "V4 gated, mean of halves (no max)": (sU1 + sL1) / 2,
        "V0 + context (50/50)": 0.5 * np.maximum(sU0, sL0) + 0.5 * s_ctx,
        "upper only (both-active)": sU2,
        "lower only (both-active)": sL2,
    }
    if seg:
        variants.update({
            "S1 hinge halves + context(5)  [= before segments]": 0.5 * np.maximum(sU0, sL0) + 0.5 * s_ctx,
            "S2 + segments in the halves and a body half, context(5)  ": 0.5 * pat9 + 0.5 * s_ctx,
            "S3 segments only (trunk + body line), pattern": sB9,
            "S4 pattern only, 3 halves with segments": pat9,
        })
        if s_ctx7 is not None:
            variants.update({"S5 = S2 with left/right asymmetry in the context (7 values)  [new default]": 0.5 * pat9 + 0.5 * s_ctx7,
                             "S6 hinge halves + context(7)": 0.5 * np.maximum(sU0, sL0) + 0.5 * s_ctx7})
    rng = np.random.default_rng(args.seed)
    out = Path(args.bank).parent / "eval"; out.mkdir(exist_ok=True)
    rows, per_class = [], {}
    for sp in eb.SPLITS:
        folds = eb.make_folds(meta, sp, rng)
        for name, S in variants.items():
            pred = np.full(N, "", dtype=object)
            for tr, te in folds:
                ti, ei = np.where(tr)[0], np.where(te)[0]
                if len(ti) == 0 or len(ei) == 0:
                    continue
                pred[ei] = vote(S[np.ix_(ei, ti)], y[ti], args.k)
            m = pred != ""
            rec = {c: float((pred[m & (y == c)] == c).mean()) for c in classes if (m & (y == c)).any()}
            rows.append({"split": sp, "variant": name, "accuracy": round(float((pred[m] == y[m]).mean()), 3),
                         "balanced_accuracy": round(float(np.mean(list(rec.values()))), 3)})
            per_class[(sp, name)] = rec
            print(f"{sp:<18} {name:<48} acc {rows[-1]['accuracy']:.3f}  balanced {rows[-1]['balanced_accuracy']:.3f}", flush=True)
    with open(out / "halves_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / "halves_report.md", "w") as fh:
        fh.write(f"# Upper/lower-body pattern kNN (k={args.k}, {N} reps)\n\n| variant | " + " | ".join(eb.SPLITS) + " |\n|---|" + "---|" * len(eb.SPLITS) + "\n")
        for name in variants:
            fh.write(f"| {name} | " + " | ".join(f"{[r for r in rows if r['split'] == sp and r['variant'] == name][0]['accuracy']:.3f}" for sp in eb.SPLITS) + " |\n")
        fh.write("\nRecall per exercise, leave-variant-out:\n\n| variant | " + " | ".join(classes) + " |\n|---|" + "---|" * len(classes) + "\n")
        for name in variants:
            r = per_class[("leave-variant-out", name)]
            fh.write(f"| {name} | " + " | ".join(f"{r.get(c, float('nan')):.2f}" for c in classes) + " |\n")
        sh = {c: (float((actU[y == c]).mean()), float((actL[y == c]).mean())) for c in classes}
        fh.write("\nShare of reps whose half is active (ROM >= 15 deg):\n\n| exercise | upper | lower |\n|---|---|---|\n")
        for c in classes:
            fh.write(f"| {c} | {sh[c][0]:.2f} | {sh[c][1]:.2f} |\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
