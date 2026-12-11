#!/usr/bin/env python3
"""
knn_groups.py - kNN with a SEPARATE pattern distance for the upper body (elbow + shoulder) and the lower body (hip + knee).

Pattern, not absolute angle:  each joint's curve over one rep is z-normalised (mean 0, spread 1), so only its shape counts.
Cycle position:               the distance is minimised over circular shifts, so it does not matter where the rep was cut
                              (one shift per body group, shared by its two joints, so the elbow/shoulder lag is kept).
Static joints:                a joint that barely moves has no shape, only noise. Each joint's z-curve is multiplied by an
                              activity gate = clip(ROM / 15 deg, 0, 1). Both groups static -> distance 0; one static and one
                              moving -> distance = the moving one's full weight; both moving -> compares the shapes.
Distance between reps i, j:
    d_group(i,j)^2 = min_s | gate_i*z_i(shift s) - gate_j*z_j |^2 / S        (summed over the group's joints)
    D = w_upper * d_upper^2 + w_lower * d_lower^2   [+ w_ctx * d_ctx^2  if context is used]
Context is optional: image-plane trunk verticality, hand height and ankle height (not an angle pattern, see make_bank.py).

Usage:
    python knn_groups.py [--bank bank/bank.npz] [-k 5]
As a library:  curves = group_curves(shape, rom_abs); D = pair_distance(curves_query, curves_bank)
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

import eval_bank as eb

HERE = Path(__file__).resolve().parent
S = 32                       # phase samples used for the distance
GATE_DEG = 15.0
GROUPS = {"upper": (0, 1), "lower": (2, 3)}      # indices into (elbow, shoulder, hip, knee)


def group_curves(shape, rom_abs, gate_deg=GATE_DEG):
    """shape (N,4,64) aligned per-joint curves, rom_abs (N,4) = ROM/180. -> {group: (N, n_joints*S)} gated z-curves / sqrt(S)"""
    N = len(shape)
    x = shape.reshape(N, 4, S, 64 // S).mean(-1)                      # 64 -> 32 samples
    z = x - x.mean(-1, keepdims=True)
    sd = z.std(-1, keepdims=True)
    z = np.where(sd > 1e-4, z / np.maximum(sd, 1e-9), 0.0)
    gate = np.clip(rom_abs * 180.0 / gate_deg, 0, 1)[..., None]
    c = z * gate / np.sqrt(S)
    return {g: c[:, list(ix)].reshape(N, -1).astype(np.float32) for g, ix in GROUPS.items()}


def pair_distance(Q, B, chunk=128):
    """squared shift-minimised distance between the rows of Q (nq, J*S) and B (nb, J*S); one shift shared by the group's joints"""
    J = Q.shape[1] // S
    Qs = Q.reshape(len(Q), J, S)
    nq, nb = len(Q), len(B)
    qq = (Q ** 2).sum(1)[:, None]
    bb = (B ** 2).sum(1)[None]
    out = np.empty((nq, nb), np.float32)
    for a in range(0, nq, chunk):
        q = Qs[a:a + chunk]
        rolled = np.stack([np.roll(q, s, axis=2) for s in range(S)], 1)      # (c, S, J, S)
        dots = rolled.reshape(len(q) * S, J * S) @ B.T                        # (c*S, nb)
        best = dots.reshape(len(q), S, nb).max(1)
        out[a:a + chunk] = qq[a:a + chunk] + bb - 2 * best
    return np.maximum(out, 0)


def context_distance(ctx, tr):
    """squared Euclidean on standardised context, averaged over its dims, full matrix (N,N)"""
    mu, sd = ctx[tr].mean(0), ctx[tr].std(0) + 1e-6
    z = (ctx - mu) / sd
    d = (z ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None] - 2 * z @ z.T
    return (np.maximum(d, 0) / ctx.shape[1]).astype(np.float32)


def knn_from_distance(D, ytr, k):
    """D: (nte, ntr) distances; majority vote of the k nearest, nearest breaks ties"""
    idx = np.argsort(D, axis=1)[:, :k]
    votes = ytr[idx]
    pred = np.empty(len(D), dtype=ytr.dtype)
    classes = np.unique(ytr)
    for i in range(len(D)):
        cnt = {c: 0.0 for c in classes}
        for r, c in enumerate(votes[i]):
            cnt[c] += 1 + 1e-3 * (k - r)
        pred[i] = max(cnt, key=cnt.get)
    return pred


def evaluate(Dm, y, folds, k):
    pred = np.full(len(y), "", dtype=object)
    for tr, te in folds:
        if tr.sum() and te.sum():
            pred[te] = knn_from_distance(Dm[np.ix_(te, tr)], y[tr], k)
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=str(HERE / "bank" / "bank.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--gate-deg", type=float, default=GATE_DEG)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B, meta = eb.load(args.bank)
    N = len(meta["exercise"])
    y = meta["exercise"].astype(object)
    d = np.load(args.bank)
    cur = group_curves(d["shape"], d["rom_abs"], args.gate_deg)
    out = Path(args.out) if args.out else Path(args.bank).parent / "eval_groups"
    out.mkdir(parents=True, exist_ok=True)
    print("computing pairwise distances ...", flush=True)
    Du = pair_distance(cur["upper"], cur["upper"]); Dl = pair_distance(cur["lower"], cur["lower"])
    # context standardisation uses all reps (a distance, not a learned model); fine for a comparison
    Dc = context_distance(B["ctx"].astype(np.float64), np.ones(N, bool))
    mats = {"upper body only (elbow+shoulder)": Du, "lower body only (hip+knee)": Dl,
            "upper + lower (pattern only)": Du + Dl, "upper + lower + context": Du + Dl + Dc,
            "context only": Dc}
    rng = np.random.default_rng(args.seed)
    rows, preds = [], {}
    for sp in eb.SPLITS:
        folds = eb.make_folds(meta, sp, rng)
        for name, Dm in mats.items():
            p = evaluate(Dm, y, folds, args.k)
            m = p != ""
            classes = sorted(set(y))
            rec = [float((p[m & (y == c)] == c).mean()) for c in classes if (m & (y == c)).any()]
            rows.append({"split": sp, "distance": name, "accuracy": round(float((p[m] == y[m]).mean()), 3),
                         "balanced_accuracy": round(float(np.mean(rec)), 3)})
            preds[(sp, name)] = p
            print(f"{sp:<18} {name:<36} acc {rows[-1]['accuracy']:.3f}", flush=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    classes = sorted(set(y))
    MAIN = "upper + lower + context"
    with open(out / "report.md", "w") as fh:
        fh.write(f"# Upper/lower pattern distance, kNN k={args.k}, {N} reps\n\n| split | " + " | ".join(mats) + " |\n|---|" + "---|" * len(mats) + "\n")
        for sp in eb.SPLITS:
            fh.write(f"| {sp} | " + " | ".join(f"{[r for r in rows if r['split'] == sp and r['distance'] == n][0]['accuracy']:.3f}" for n in mats) + " |\n")
        for name in ("upper + lower (pattern only)", MAIN):
            fh.write(f"\nPer class, {name}:\n\n| split | " + " | ".join(classes) + " |\n|---|" + "---|" * len(classes) + "\n")
            for sp in eb.SPLITS:
                p = preds[(sp, name)]; m = p != ""
                fh.write(f"| {sp} | " + " | ".join(f"{float((p[m & (y == c)] == c).mean()) if (m & (y == c)).any() else float('nan'):.2f}" for c in classes) + " |\n")
        fh.write("\nConfusion, leave-variant-out, upper + lower (pattern only) (row = true):\n\n| true \\ pred | " + " | ".join(classes) + " |\n|---|" + "---|" * len(classes) + "\n")
        p = preds[("leave-variant-out", "upper + lower (pattern only)")]
        for c in classes:
            fh.write(f"| {c} | " + " | ".join(f"{float(np.mean(p[y == c] == c2)):.2f}" for c2 in classes) + " |\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
