"""
Per-rep tempo and phases: concentric, eccentric, holds, time under tension, tempo notation, trend and a style label.

Input: the sets found by session_segmenter (each rep carries its position curve u: 0 = rest pose, 1 = its own peak).

How the phases are found
  - speed = |du/dt| over +-0.3 s; "quiet" = speed below 10% of the rep's fast speed (floor 0.06 ROM/s).
  - out phase  = from the end of the quiet spell at the rest pose to the start of the quiet spell at the peak,
    back phase = from the end of the peak spell to the start of the next rest spell.
  - a quiet spell of >= 0.4 s at the peak / at rest is a HOLD (shorter = just the turnaround, counted as 0).
    Velocity (not "time above 90% of ROM") is used on purpose: a smooth sinusoidal rep spends a fifth of its time in
    the top 10% of range without anyone pausing.
  - which phase is CONCENTRIC: the one in which the moving body part rises against gravity (torso for upper-body
    work, feet for lower-body work), decided once per set from the vertical motion; if it barely rises the set is
    flagged `concentric_uncertain` and "out" is called concentric.
Notation = eccentric - bottom pause - concentric - top pause, in seconds ("3-1-2-0"); bottom/top mean lowest / highest
body position, not the rest pose.

Time under tension: `tut_moving_s` = sum over reps of (out + peak hold + back); `tut_loaded_s` = first rep start to
last rep end (includes the pauses between reps).

Style cut-offs are guesses (TempoCfg) - they describe tempo, they do not claim any adaptation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TempoCfg:
    quiet_rel: float = 0.10        # speed below this x the rep's fast speed = "quiet"
    quiet_floor: float = 0.06      # ...but never below this (ROM / s): pose noise
    hold_s: float = 0.40           # a quiet spell this long is a hold
    max_rest_hold_s: float = 10.0  # a longer gap between reps is a break, not a pause
    fast_s: float = 1.5            # phase shorter than this = fast
    slow_s: float = 2.75           # phase this long or longer = slow (a prescribed 3 s phase measures 2.9-3.1 s)
    pause_s: float = 0.8           # median pause this long = "with pauses"
    fatigue_pct: float = 25.0      # concentric 25% longer in the last third than in the first third = fatigue slowdown
    rise_min: float = 0.15         # torso lengths: less vertical motion than this -> concentric label uncertain
    sticking: float = 0.25         # mid-phase speed below this x the phase's mean speed = sticking point


def _speed(u, fps):
    k = max(1, int(round(0.3 * fps)))
    v = np.zeros_like(u)
    if len(u) > 2 * k:
        v[k:-k] = (u[2 * k:] - u[:-2 * k]) * fps / (2 * k)
        v[:k], v[-k:] = v[k], v[-k - 1]
    return v


def _model(t, t0, c, h, e):
    """0 (rest) -> 1 (peak): smooth rise over c s starting at t0, hold h s, smooth fall over e s, then rest."""
    r = lambda x: 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))
    up = r((t - t0) / max(c, 1e-3))
    dn = r((t - (t0 + c + h)) / max(e, 1e-3))
    return np.where(t < t0 + c + h, up, 1.0 - dn)


def _rep_phases(rep, fps, cfg):
    """Fit rise / hold / fall to the rep's position curve; the fitted durations ARE the phase times (a threshold on speed or
    range would clip the slow start and end of a smooth movement and shorten every phase by ~10%).
    Returns dict(out0, out1, back0, back1, peak, hold, sticking) in absolute frame indices, or None."""
    from scipy.optimize import least_squares
    u = np.asarray(rep["_ua"] if "_ua" in rep else rep["_u"], float)    # primary-joint angle if available, else body position
    i0 = rep["_i0"]
    rep.pop("_tempo_why", None)
    if len(u) < 8:
        rep["_tempo_why"] = "curve too short"
        return None
    bad = ~np.isfinite(u)
    if bad.any():                                                      # missing keypoints inside the window: interpolate, give up if mostly missing
        if bad.mean() > 0.4:
            rep["_tempo_why"] = f"{100 * bad.mean():.0f}% of the curve missing"
            return None
        u = u.copy(); u[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), u[~bad])
    ip = int(np.clip(round(rep["peak_s"] * fps) - i0, 0, len(u) - 1))
    ip = int(np.argmax(u[max(0, ip - 2):ip + 3])) + max(0, ip - 2)
    pad = int(round(0.3 * fps))
    left_min = float(u[:ip + 1].min()) if ip > 0 else 0.0
    lo = int(np.flatnonzero(u[:ip + 1] <= left_min + 0.03)[-1]) if ip > 0 else 0
    right_min = float(u[ip:].min())
    r0 = ip + int(np.flatnonzero(u[ip:] <= right_min + 0.03)[0])
    r1 = r0
    while r1 + 1 < len(u) and u[r1 + 1] <= right_min + 0.05 and r1 - r0 < int(round(0.5 * fps)):
        r1 += 1
    l = max(0, lo - pad)
    t = np.arange(l, r1 + 1) / fps
    y = u[l:r1 + 1]
    if len(y) < 8 or y.max() < 0.6:
        rep["_tempo_why"] = "movement too small in this rep" if len(y) >= 8 else "curve too short"
        return None

    def crossing(level, rising):
        for k in range(1, len(y)):
            if rising and y[k - 1] < level <= y[k] or (not rising and y[k - 1] >= level > y[k]):
                return t[k - 1] + (level - y[k - 1]) / (y[k] - y[k - 1] + 1e-12) / fps
        return None
    u10, u90, d90, d10 = crossing(0.1, True), crossing(0.9, True), crossing(0.9, False), crossing(0.1, False)
    tp_ = t[min(max(ip - l, 0), len(t) - 1)]
    c0 = max((u90 - u10) / 0.59, 0.3) if (u10 is not None and u90 is not None) else max(tp_ - t[0], 0.4)
    e0 = max((d10 - d90) / 0.59, 0.3) if (d10 is not None and d90 is not None) else max(t[-1] - tp_, 0.4)
    t00 = (u10 - 0.2048 * c0) if u10 is not None else t[0]
    h0 = max((d90 - 0.2048 * e0) - (t00 + c0), 0.0) if d90 is not None else 0.0
    span = max(t[-1] - t[0], 1.0)
    try:
        fit = least_squares(lambda q: _model(t, *q) - y, x0=[t00, c0, h0, e0],
                            bounds=([t[0] - 1.0, 0.2, 0.0, 0.2], [t[-1], span, span, span]))
    except Exception as ex:                                            # fit failed: fall back to the threshold crossings instead of dropping the rep
        if u10 is None or u90 is None or d90 is None or d10 is None:
            rep["_tempo_why"] = f"phase fit failed ({type(ex).__name__})"
            return None
        fit = type("F", (), dict(x=np.array([t00, c0, h0, e0]), fun=np.zeros(1)))()
    t0, c, h, e = (float(v) for v in fit.x)
    rmse = float(np.sqrt(np.mean(fit.fun ** 2)))
    held = h >= cfg.hold_s
    if not held:
        c, h = c + h / 2, 0.0
        e = e + 0.0                                         # a sub-threshold hold is just the turnaround
    out1 = t0 + c
    back0 = out1 + h
    back1 = back0 + e
    sticking = False
    sp = np.abs(_speed(u, fps))
    a, b = int(round(t0 * fps)), int(round(out1 * fps))
    a, b = max(a, 0), min(b, len(u) - 1)
    if b - a >= 4 and (b - a) / fps > 1.3:
        seg_u, seg_s = u[a:b + 1], sp[a:b + 1]
        mid = (seg_u > 0.2) & (seg_u < 0.8)
        if mid.sum() >= 4:
            core = seg_s[mid][len(seg_s[mid]) // 5: len(seg_s[mid]) - len(seg_s[mid]) // 5]
            sticking = bool(core.size and core.min() < cfg.sticking * np.mean(seg_s[mid]))
    return dict(out0=i0 + t0 * fps, out1=i0 + out1 * fps, back0=i0 + back0 * fps, back1=i0 + back1 * fps,
                peak=i0 + ip, hold=h if held else 0.0, sticking=sticking, rmse=rmse)


def analyse(res, s, cfg=TempoCfg()):
    """Adds s['tempo'] (set level) and rep['tempo'] (per rep). Returns the list of per-rep phase dicts for plotting."""
    fps, Pf = res["fps"], res["Pf"]
    reps = s["reps"]
    ph = [_rep_phases(r, fps, cfg) for r in reps]
    if sum(p is not None for p in ph) < 3:
        s["tempo"] = dict(note="too few reps with a usable position curve")
        return ph
    # concentric = the phase in which the moving body part rises against gravity
    grp = s["summary"].get("dominant_group", "upper")
    ids = (15, 16, 13, 14) if grp == "lower" else (5, 6, 11, 12)
    cen_y = np.nanmean(Pf[:, ids, 1], axis=1)                                  # image y grows downward
    rises = [cen_y[int(p["out0"])] - cen_y[int(p["peak"])] for p in ph if p is not None]
    rise = float(np.median(rises))
    unc = abs(rise) < cfg.rise_min
    out_is_con = rise > 0 or unc
    rows = []
    for n, (r, p) in enumerate(zip(reps, ph)):
        if p is None:
            continue
        out_s = (p["out1"] - p["out0"]) / fps
        back_s = (p["back1"] - p["back0"]) / fps
        hold_peak = p["hold"]
        gap = None
        if n + 1 < len(ph) and ph[n + 1] is not None:
            g = (ph[n + 1]["out0"] - p["back1"]) / fps
            gap = g if 0.0 <= g <= cfg.max_rest_hold_s else None
        rest_hold = gap if (gap is not None and gap >= cfg.hold_s) else 0.0
        if out_is_con:
            con, ecc, top, bottom = out_s, back_s, hold_peak, rest_hold
        else:
            ecc, con, bottom, top = out_s, back_s, hold_peak, rest_hold
        period = (reps[n + 1]["peak_s"] - r["peak_s"]) if n + 1 < len(reps) else None
        t = dict(concentric_s=round(con, 2), eccentric_s=round(ecc, 2), top_hold_s=round(top, 2), bottom_hold_s=round(bottom, 2),
                 tut_s=round(out_s + back_s + hold_peak, 2), sticking_point=p["sticking"],
                 period_s=round(period, 2) if period is not None else None,
                 t_out=[round(p["out0"] / fps, 2), round(p["out1"] / fps, 2)], t_back=[round(p["back0"] / fps, 2), round(p["back1"] / fps, 2)])
        r["tempo"] = t
        rows.append(t)
    con = np.array([t["concentric_s"] for t in rows]); ecc = np.array([t["eccentric_s"] for t in rows])
    top = np.array([t["top_hold_s"] for t in rows]); bot = np.array([t["bottom_hold_s"] for t in rows])
    per = np.array([t["period_s"] for t in rows if t["period_s"] is not None])
    third = max(1, len(rows) // 3)

    def change(x):                                                             # last third vs first third, %
        a, b = float(np.mean(x[:third])), float(np.mean(x[-third:]))
        return 100 * (b - a) / a if a > 1e-6 else 0.0

    def cv(x):
        return float(np.std(x) / np.mean(x)) if np.mean(x) > 1e-6 else 0.0

    mc, me, mt, mb = (float(np.median(x)) for x in (con, ecc, top, bot))
    cls = lambda d: "slow" if d >= cfg.slow_s else ("fast" if d < cfg.fast_s else "controlled")
    if mc >= cfg.slow_s and me >= cfg.slow_s:
        style, loading = "slow tempo", "long time under tension (slow)"
    elif me >= cfg.slow_s:
        style, loading = "slow eccentric", "long time under tension (slow lowering)"
    elif mc >= cfg.slow_s:
        style, loading = "slow concentric", "long time under tension (slow lifting)"
    elif mc < cfg.fast_s and me < cfg.fast_s:
        style, loading = "fast tempo", "speed / power oriented"
    else:
        style, loading = "controlled tempo", "standard"
    if max(mt, mb) >= cfg.pause_s:
        style += " with pauses"
    con_ch, ecc_ch = change(con), change(ecc)
    fatigue = con_ch >= cfg.fatigue_pct and ecc_ch < cfg.fatigue_pct * 0.6
    notes = []
    if fatigue:
        notes.append(f"concentric slowed {con_ch:.0f}% across the set while the eccentric did not: fatigue, not an intended tempo")
    elif max(con_ch, ecc_ch) >= cfg.fatigue_pct:
        notes.append(f"phases lengthened across the set (concentric {con_ch:+.0f}%, eccentric {ecc_ch:+.0f}%)")
    if len(rows) >= 4:
        for k_, t_ in enumerate(rows):
            if t_["concentric_s"] > 2.0 * max(mc, 0.3) and t_["concentric_s"] - mc > 1.0:
                notes.append(f"rep {k_ + 1} is much slower than the set (concentric {t_['concentric_s']}s vs median {mc:.1f}s): "
                             "mixed tempo; the notation above is the typical rep, see per-rep values in sets.json")
    if unc:
        notes.append("the moving body part barely rises, so which phase is concentric is a guess (out = concentric)")
    if sum(t["sticking_point"] for t in rows):
        notes.append(f"{sum(t['sticking_point'] for t in rows)} rep(s) slowed mid-range (sticking point)")
    if min(float(con.min()), float(ecc.min())) < 0.5:
        notes.append("a phase under 0.5 s is near the 0.1 s frame resolution: treat its length as approximate")
    first, last = reps[0], reps[-1]
    s["tempo"] = dict(
        notation=f"{me:.0f}-{mb:.0f}-{mc:.0f}-{mt:.0f}", notation_meaning="eccentric - bottom pause - concentric - top pause (s)",
        concentric_s=round(mc, 2), eccentric_s=round(me, 2), top_hold_s=round(mt, 2), bottom_hold_s=round(mb, 2),
        period_s=round(float(np.median(per)), 2) if len(per) else None,
        concentric_is=("out" if out_is_con else "back"), concentric_uncertain=bool(unc), torso_rise=round(rise, 2),
        tut_moving_s=round(float(sum(t["tut_s"] for t in rows)), 1),
        tut_loaded_s=round(float(last["end_s"] - first["start_s"]), 1),
        phase_signal=("primary joint angle (" + str(s["summary"].get("primary_joint")) + ")") if all("_ua" in r for r in reps) else "body position",
        style=style, loading=loading, concentric_class=cls(mc), eccentric_class=cls(me),
        concentric_change_pct=round(con_ch, 0), eccentric_change_pct=round(ecc_ch, 0),
        tempo_consistency_cv=round(max(cv(con), cv(ecc)), 2), fatigue_slowdown=bool(fatigue), notes=notes)
    return ph


def plot(s, fps, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reps = [r for r in s["reps"] if "tempo" in r]
    if not reps:
        return
    T = s["tempo"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [1.2, 1]})
    col = dict(con="#d62728", ecc="#1f77b4", hold="#bbbbbb")
    out_con = T["concentric_is"] == "out"
    for r in reps:
        u, i0 = np.asarray(r["_ua"] if "_ua" in r else r["_u"]), r["_i0"]
        ax[0].plot((i0 + np.arange(len(u))) / fps, u, c="k", lw=1)
        t = r["tempo"]
        ax[0].axvspan(*t["t_out"], color=col["con"] if out_con else col["ecc"], alpha=.25, lw=0)
        ax[0].axvspan(*t["t_back"], color=col["ecc"] if out_con else col["con"], alpha=.25, lw=0)
        ax[0].axvspan(t["t_out"][1], t["t_back"][0], color=col["hold"], alpha=.5, lw=0)
    ax[0].set_ylabel("position (0 = rest, 1 = peak)")
    ax[0].set_xlabel("time (s)")
    ax[0].set_title(title or f"tempo {T['notation']}  (ecc-bottom-con-top, s)  |  {T['style']}  |  TUT {T['tut_moving_s']} s moving, {T['tut_loaded_s']} s loaded")
    n = np.arange(1, len(reps) + 1)
    c = np.array([r["tempo"]["concentric_s"] for r in reps]); e = np.array([r["tempo"]["eccentric_s"] for r in reps])
    tp = np.array([r["tempo"]["top_hold_s"] for r in reps]); bt = np.array([r["tempo"]["bottom_hold_s"] for r in reps])
    ax[1].bar(n, e, color=col["ecc"], label="eccentric")
    ax[1].bar(n, bt, bottom=e, color="#9ecae1", label="bottom pause")
    ax[1].bar(n, c, bottom=e + bt, color=col["con"], label="concentric")
    ax[1].bar(n, tp, bottom=e + bt + c, color="#fcae91", label="top pause")
    ax[1].set_xlabel("rep"); ax[1].set_ylabel("seconds"); ax[1].set_xticks(n); ax[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False)
    for r, x in zip(reps, n):
        if r["tempo"]["sticking_point"]:
            ax[1].text(x, 0.02, "grind", ha="center", va="bottom", fontsize=7, rotation=90)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
