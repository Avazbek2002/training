#!/usr/bin/env python3
"""
embed_pca.py - experiment: do the exercises separate in a 2D PCA of the classifier's own features?

Features of every rep in the synthetic bank (bank/bank.npz, from make_bank.py):
  pattern  = the 9 angle curves (4 hinge angles + 5 segment orientations), phase-normalised to 64 samples, min-max scaled per channel
  context  = trunk verticality, hand height, ankle height, left/right elbow asymmetry (7 values, standardised)
  both     = the two blocks, each scaled to the same total variance (the classifier weights them 50/50)

One PCA per feature set, plotted by exercise; a fourth panel colours the combined embedding by camera azimuth (does the view dominate?).
Optionally projects the cycles of real sets onto the same PCA (--real keypoints.npz from session_segmenter.py).
As a number for what 2D throws away: 5-NN accuracy (test reps never share a set with training reps) in the 2D embedding vs the full space.

    python 4_synthetic/embed_pca.py                       # -> bank/eval/pca_embedding.png, pca_report.md
    python 4_synthetic/embed_pca.py --real out/keypoints.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1_core_pipeline"))
import eval_bank as eb                      # noqa: E402  (grouped folds)
import halves_knn as hk                     # noqa: E402  (vote)
import exercise_classifier as xc            # noqa: E402

INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_ORDER = ["muscleup", "pullup", "archer_pullup", "pushup", "handstand_pushup", "squat", "pistol", "dragon_flag"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # categorical slots 1-8 (validated)
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]                                                  # second encoding: never colour alone


def pca2(X, ref=None):
    """-> (scores (N,2), explained variance share (2,), basis). ref: (mean, Vt) from another fit to project onto."""
    if ref is None:
        mu = X.mean(0)
        _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
        var = sv ** 2 / (sv ** 2).sum()
        return (X - mu) @ Vt[:2].T, var[:2], (mu, Vt[:2], sv)
    mu, V = ref[0], ref[1]
    return (X - mu) @ V.T, None, ref


def spread_labels(pos, xr, yr, iters=200):
    """nudge label positions apart (vertical first) so the direct labels do not sit on top of each other"""
    pos = np.array(pos, float)
    for _ in range(iters):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx, dy = abs(pos[i, 0] - pos[j, 0]) / xr, abs(pos[i, 1] - pos[j, 1]) / yr
                if dx < 0.20 and dy < 0.055:
                    sgn = 1 if pos[i, 1] >= pos[j, 1] else -1
                    pos[i, 1] += sgn * 0.006 * yr; pos[j, 1] -= sgn * 0.006 * yr; moved = True
        if not moved:
            break
    return pos


def knn_accuracy(F, y, meta, k=5, seed=0):
    rng = np.random.default_rng(seed)
    pred = np.full(len(y), "", dtype=object)
    for tr, te in eb.make_folds(meta, "grouped CV", rng):
        ti, ei = np.where(tr)[0], np.where(te)[0]
        A, B = F[ei].astype(np.float32), F[ti].astype(np.float32)
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T          # squared Euclidean, no (n, m, dim) temporary
        pred[ei] = hk.vote(-d, y[ti], k)
    return float((pred == y).mean())


def real_cycles(path):
    """peak-to-peak cycles of the sets found in a keypoints.npz -> list of (label, raw (9,64), ctx (7))"""
    import session_segmenter as ss
    d = np.load(path)
    res = ss.segment(d["kp"], d["sc"], float(d["fps"]))
    out = []
    for si, s in enumerate(res["sets"], 1):
        pk = [r["peak_s"] for r in s["reps"]]
        for a, b in zip(pk[:-1], pk[1:]):
            i0, i1 = int(round(a * res["fps"])), int(round(b * res["fps"]))
            if i1 - i0 < 6:
                continue
            ang, ctx, _, _ = xc.rep_features(res["Pf"], res["sc"], i0, i1)
            if np.isfinite(ang).all():
                out.append((f"set {si}", xc.signature(ang)["raw"], ctx))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default=str(HERE / "bank" / "bank.npz"))
    ap.add_argument("--out", default=str(HERE / "bank" / "eval"))
    ap.add_argument("--real", help="keypoints.npz of a real session: its rep cycles are projected onto the combined embedding")
    ap.add_argument("--real-label", default="real archer set")
    a = ap.parse_args()
    d = np.load(a.bank, allow_pickle=False)
    y = d["exercise"].astype(object)
    classes = [c for c in CLASS_ORDER if c in set(y)]
    meta = {k: d[k] for k in d.files if k not in eb.BLOCKS}
    raw = d["raw"].reshape(len(y), -1).astype(np.float64)
    ctx = d["ctx"].astype(np.float64)
    cm, cs = ctx.mean(0), ctx.std(0) + 1e-9
    ctxz = (ctx - cm) / cs
    rn = raw.var(0).sum()
    cn = ctxz.var(0).sum()
    blocks = {"pattern": raw, "context": ctxz, "both": np.hstack([raw / np.sqrt(rn), ctxz / np.sqrt(cn)])}

    emb, var, fits, acc2d, accfull = {}, {}, {}, {}, {}
    for name, X in blocks.items():
        emb[name], var[name], fits[name] = pca2(X)
        acc2d[name] = knn_accuracy(emb[name], y, meta)
        accfull[name] = knn_accuracy(X, y, meta)
        print(f"{name:8s} PC1+PC2 = {var[name].sum():.0%} of the variance; 5-NN accuracy {acc2d[name]:.3f} in 2D vs {accfull[name]:.3f} in the full space", flush=True)

    real = real_cycles(a.real) if a.real else []
    real_xy = None
    if real:
        Xr = np.vstack([np.hstack([r[1].ravel() / np.sqrt(rn), ((r[2][:ctx.shape[1]] - cm) / cs) / np.sqrt(cn)]) for r in real])
        real_xy, _, _ = pca2(Xr, ref=fits["both"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": QUIET, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET})
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 11.5))
    titles = {"pattern": "A. Movement pattern only", "context": "B. Posture context only", "both": "C. Pattern + context (what the classifier uses)"}
    notes = {"pattern": "9 angle curves x 64 samples", "context": "trunk, hands, ankles, arm asymmetry", "both": "both blocks, equal variance"}
    rng = np.random.default_rng(0)
    for ax, name in zip(axs.ravel()[:3], ("pattern", "context", "both")):
        E = emb[name]
        lo, hi = np.percentile(E, 0.7, axis=0), np.percentile(E, 99.3, axis=0)     # a few extreme reps would stretch the axes
        pad = 0.08 * (hi - lo)
        xl, yl = (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])
        idx = rng.permutation(len(y))
        for c in classes:
            m = idx[y[idx] == c]
            k = CLASS_ORDER.index(c)
            ax.scatter(E[m, 0], E[m, 1], s=9 if c != "dragon_flag" else 16, c=COLORS[k], marker=MARKERS[k], alpha=0.5, linewidths=0, rasterized=True)
        ax.set_xlim(xl); ax.set_ylim(yl)
        meds = [np.median(E[y == c], 0) for c in classes]
        lab = spread_labels(np.clip(meds, [xl[0] + pad[0], yl[0] + pad[1]], [xl[1] - pad[0], yl[1] - pad[1]]), xl[1] - xl[0], yl[1] - yl[0])
        for c, p_ in zip(classes, lab):
            ax.text(p_[0], p_[1], c.replace("_", " "), fontsize=9, fontweight="bold", color=INK, ha="center", va="center", path_effects=halo, zorder=6)
        if name == "both" and real_xy is not None:
            ax.scatter(real_xy[:, 0], real_xy[:, 1], s=46, facecolors="white", edgecolors=INK, linewidths=1.5, marker="o", zorder=5)
            c0 = real_xy.mean(0)
            ax.annotate(a.real_label + f" ({len(real_xy)} cycles)", c0, xytext=(0.30, 0.90), textcoords="axes fraction", fontsize=9.5, color=INK,
                        ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.9), path_effects=halo, zorder=7)
        ax.set_title(titles[name], loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24)
        ax.text(0, 1.012, f"{notes[name]}  |  PC1+PC2: {var[name].sum():.0%} of variance  |  5-NN: {acc2d[name]:.2f} in 2D, {accfull[name]:.2f} in full space",
                transform=ax.transAxes, fontsize=8.3, color=QUIET, va="bottom")
        ax.set_xlabel(f"PC1 ({var[name][0]:.0%})"); ax.set_ylabel(f"PC2 ({var[name][1]:.0%})")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axs[1, 1]
    az = d["az_nominal"].astype(float) % 360
    view = np.where(np.isin(az, (0, 180)), 0, np.where(np.isin(az, (90, 270)), 1, 2))
    E = emb["both"]
    lo, hi = np.percentile(E, 0.7, axis=0), np.percentile(E, 99.3, axis=0); pad = 0.08 * (hi - lo)
    for v_, name_, col_ in ((2, "oblique (45, 135, 225, 315)", "#b8b8b8"), (0, "front or rear (0, 180)", COLORS[0]), (1, "side-on (90, 270)", COLORS[1])):
        m = view == v_
        ax.scatter(E[m, 0], E[m, 1], s=7, c=col_, alpha=0.45, linewidths=0, rasterized=True, label=name_)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    leg = ax.legend(loc="lower right", fontsize=8.8, frameon=False, markerscale=2.2, title="camera view", title_fontsize=8.8)
    for t_ in leg.get_texts():
        t_.set_color(INK)
    ax.set_title("D. Same embedding as C, coloured by camera view", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.012, "if the view dominated, colour (not exercise) would form the clusters", transform=ax.transAxes, fontsize=8.3, color=QUIET, va="bottom")
    ax.set_xlabel(f"PC1 ({var['both'][0]:.0%})"); ax.set_ylabel(f"PC2 ({var['both'][1]:.0%})")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("Do the exercises separate in 2D?  PCA of 6,800 synthetic reps (8 exercises, 8 camera angles)", x=0.01, ha="left", fontsize=14.5, fontweight="bold", color=INK)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=MARKERS[CLASS_ORDER.index(c)], color="none", markerfacecolor=COLORS[CLASS_ORDER.index(c)], markeredgecolor="none",
                      markersize=9, label=c.replace("_", " ")) for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=len(classes), frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.035, 1, 0.965), h_pad=2.2)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pca_embedding.png", dpi=150, facecolor="white")
    plt.close(fig)

    with open(out / "pca_report.md", "w") as fh:
        fh.write(f"# PCA embedding of the bank ({len(y)} reps, {len(classes)} exercises)\n\n")
        fh.write("| features | PC1+PC2 variance | 5-NN accuracy in 2D | 5-NN accuracy, full space |\n|---|---|---|---|\n")
        for n in blocks:
            fh.write(f"| {n} | {var[n].sum():.0%} | {acc2d[n]:.3f} | {accfull[n]:.3f} |\n")
        fh.write("\nAccuracy: grouped CV (test reps never share a set with training reps), k = 5, Euclidean distance. "
                 "The 2D number is what the picture can show; the gap to the full space is what PCA throws away.\n")
        if real_xy is not None:
            E = emb["both"]
            nn = []
            for p in real_xy:
                dd = ((E - p) ** 2).sum(1)
                nn.append(y[np.argsort(dd)[:5]].tolist())
            top = {}
            for l in nn:
                for c in l:
                    top[c] = top.get(c, 0) + 1
            fh.write(f"\nReal cycles projected ({len(real)}): nearest 5 bank reps in the 2D embedding, counted over all cycles: "
                     + ", ".join(f"{k} {v}" for k, v in sorted(top.items(), key=lambda kv: -kv[1])) + "\n")
    print(f"written to {out / 'pca_embedding.png'}")


if __name__ == "__main__":
    main()
