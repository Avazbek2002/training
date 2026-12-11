#!/usr/bin/env python3
"""
eval_bank.py - how well does a kNN on the synthetic signatures tell the exercises apart, and from which camera angles?

Reads bank/bank.npz (make_bank.py). Class = exercise (7 classes). Several feature sets are compared, so the
"compare patterns, not absolute values" choice can be tested (shape-only vs with absolute angle levels).

Splits (a test rep never has a training rep from the same set; sets are the unit):
  grouped CV        5 folds over sets                                 - the optimistic bound
  leave-variant-out train without one variant (e.g. no kip pull-up), test on it   - new form of a known exercise
  unseen azimuths   train on nominal azimuths 0/90/180/270, test on 45/135/225/315, and the reverse
  both              leave-variant-out AND unseen azimuths            - the hardest split

Outputs (bank/eval/): results.csv, per-class and per-azimuth accuracy, confusion.png, azimuth_heatmap.png, report.md.

    python eval_bank.py [--bank bank/bank.npz] [-k 5]
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BLOCKS = ("shape", "raw", "part", "harm", "lag", "rom_abs", "level", "ctx")
CONFIGS = {
    "absolute only (rom+level)": {"rom_abs": 1, "level": 1},
    "shape only": {"shape": 1},
    "shape + participation": {"shape": 1, "part": 1},
    "shape + part + harm + lag": {"shape": 1, "part": 1, "harm": 1, "lag": 1},
    "everything incl. absolute": {"shape": 1, "part": 1, "harm": 1, "lag": 1, "rom_abs": 1, "level": 1},
    "context only": {"ctx": 1},
    "pattern + context": {"shape": 1, "part": 1, "harm": 1, "lag": 1, "ctx": 1},
    "absolute + context": {"rom_abs": 1, "level": 1, "ctx": 1},
}
MAIN = "pattern + context"


def load(path):
    d = np.load(path, allow_pickle=False)
    B = {k: d[k].reshape(len(d[k]), -1).astype(np.float64) for k in BLOCKS}
    meta = {k: d[k] for k in d.files if k not in BLOCKS}
    return B, meta


def features(B, cfg, tr):
    """per-block standardise on the training rows, give each block total variance 1, apply its weight"""
    parts = []
    for k, w in cfg.items():
        X = B[k]
        mu = X[tr].mean(0)
        s = np.sqrt(((X[tr] - mu) ** 2).mean()) * np.sqrt(X.shape[1]) + 1e-9
        parts.append((X - mu) / s * w)
    return np.concatenate(parts, 1)


def knn(Xtr, ytr, Xte, k):
    d = (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None] - 2 * Xte @ Xtr.T
    idx = np.argsort(d, axis=1)[:, :k]
    votes = ytr[idx]
    pred = np.empty(len(Xte), dtype=ytr.dtype)
    classes = np.unique(ytr)
    for i in range(len(Xte)):
        cnt = {c: 0.0 for c in classes}
        for r, c in enumerate(votes[i]):
            cnt[c] += 1 + 1e-3 * (k - r)             # nearest neighbour breaks ties
        pred[i] = max(cnt, key=cnt.get)
    return pred


def run_split(B, y, cfg, folds, k):
    """folds: list of (train_mask, test_mask). Returns predictions (NaN-safe: '' where never tested)."""
    pred = np.full(len(y), "", dtype=object)
    for tr, te in folds:
        if tr.sum() == 0 or te.sum() == 0:
            continue
        X = features(B, cfg, tr)
        pred[te] = knn(X[tr], y[tr], X[te], k)
    return pred


def make_folds(meta, kind, rng):
    ex, var, az, sets = meta["exercise"], meta["variant"], meta["az_nominal"], meta["set"]
    n = len(ex)
    folds = []
    if kind == "grouped CV":
        us = np.unique(sets); rng.shuffle(us)
        fold_of = {s: i % 5 for i, s in enumerate(us)}
        f = np.array([fold_of[s] for s in sets])
        for i in range(5):
            folds.append((f != i, f == i))
    elif kind == "leave-variant-out":
        for e, v in sorted({(a, b) for a, b in zip(ex, var)}):
            te = (ex == e) & (var == v)
            folds.append((~te, te))
    elif kind == "unseen azimuths":
        a = np.isin(az, [0, 90, 180, 270])
        folds = [(a, ~a), (~a, a)]
    elif kind == "both":
        a = np.isin(az, [0, 90, 180, 270])
        for e, v in sorted({(p, q) for p, q in zip(ex, var)}):
            te_v = (ex == e) & (var == v)
            for tr_az, te_az in ((a, ~a), (~a, a)):
                folds.append((~te_v & tr_az, te_v & te_az))
    return folds


SPLITS = ("grouped CV", "leave-variant-out", "unseen azimuths", "both")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=str(HERE / "bank" / "bank.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B, meta = load(args.bank)
    y = meta["exercise"].astype(object)
    out = Path(args.out) if args.out else Path(args.bank).parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    classes = sorted(set(y))
    rng = np.random.default_rng(args.seed)

    rows, preds = [], {}
    for sp in SPLITS:
        folds = make_folds(meta, sp, rng)
        for name, cfg in CONFIGS.items():
            p = run_split(B, y, cfg, folds, args.k)
            m = p != ""
            acc = float((p[m] == y[m]).mean())
            rec = [float((p[m & (y == c)] == c).mean()) for c in classes if (m & (y == c)).any()]
            rows.append({"split": sp, "features": name, "accuracy": round(acc, 3), "balanced_accuracy": round(float(np.mean(rec)), 3),
                         "tested_reps": int(m.sum())})
            preds[(sp, name)] = p
            print(f"{sp:<18} {name:<28} acc {acc:.3f}  balanced {np.mean(rec):.3f}  ({m.sum()} reps)", flush=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # per-class and per-azimuth detail for the main feature set
    detail = {}
    for sp in SPLITS:
        p = preds[(sp, MAIN)]; m = p != ""
        detail[sp] = {"per_class": {c: round(float((p[m & (y == c)] == c).mean()), 3) for c in classes if (m & (y == c)).any()},
                      "per_azimuth": {f"{a:g}": round(float((p[m & (meta['az_nominal'] == a)] == y[m & (meta['az_nominal'] == a)]).mean()), 3)
                                      for a in sorted(set(meta['az_nominal'])) if (m & (meta['az_nominal'] == a)).any()}}
    json.dump(detail, open(out / "detail.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # confusion matrix, leave-variant-out, main features
    p = preds[("leave-variant-out", MAIN)]
    C = np.array([[np.mean(p[y == a] == b) for b in classes] for a in classes])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(C, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right"); ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if C[i, j] >= 0.005:
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", color="white" if C[i, j] > .5 else "black", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"leave-variant-out, {MAIN}\n(row = true exercise)")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=110); plt.close(fig)
    # accuracy by exercise x nominal azimuth, leave-variant-out
    azs = sorted(set(meta["az_nominal"]))
    H = np.array([[np.mean(p[(y == c) & (meta["az_nominal"] == a)] == c) for a in azs] for c in classes])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    im = ax.imshow(H, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(azs)), [f"{a:g}°" for a in azs]); ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(azs)):
            ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("camera azimuth (0 = front, 90/270 = side, 180 = behind)"); ax.set_title("kNN accuracy, leave-variant-out")
    fig.colorbar(im, ax=ax, fraction=0.03); fig.tight_layout(); fig.savefig(out / "azimuth_heatmap.png", dpi=110); plt.close(fig)

    with open(out / "report.md", "w") as fh:
        fh.write(f"# kNN on synthetic signatures (k={args.k}, {len(y)} reps, {len(classes)} exercises)\n\n")
        fh.write("| split | " + " | ".join(CONFIGS) + " |\n|---|" + "---|" * len(CONFIGS) + "\n")
        for sp in SPLITS:
            fh.write(f"| {sp} | " + " | ".join(f"{[r for r in rows if r['split'] == sp and r['features'] == n][0]['accuracy']:.3f}" for n in CONFIGS) + " |\n")
        fh.write(f"\nPer class ({MAIN}):\n\n| split | " + " | ".join(classes) + " |\n|---|" + "---|" * len(classes) + "\n")
        for sp in SPLITS:
            fh.write(f"| {sp} | " + " | ".join(f"{detail[sp]['per_class'].get(c, float('nan')):.2f}" for c in classes) + " |\n")
        fh.write(f"\nPer nominal azimuth ({MAIN}):\n\n| split | " + " | ".join(f"{a:g}°" for a in azs) + " |\n|---|" + "---|" * len(azs) + "\n")
        for sp in SPLITS:
            fh.write(f"| {sp} | " + " | ".join(f"{detail[sp]['per_azimuth'].get(f'{a:g}', float('nan')):.2f}" for a in azs) + " |\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
