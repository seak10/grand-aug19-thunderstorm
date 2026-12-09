#!/usr/bin/env python3
"""ENGLISH figure 05: initiation-aligned physical growth curves of single flashes.

Two panels, both aligned at flash initiation (t = 0):
  (a) vertical growth      z(t)
  (b) horizontal expansion r_horiz(t)
Each panel carries the P2 / P3 median + IQR envelopes, the distance-matched
(20-35 km) dashed medians, 50 faint real single-flash tracks and - in (b) -
the 10 / 20 km/s constant-speed reference rays.

Sample definition (identical to the Chinese reference set):
  near-field high-quality single flashes
  rho < 35 km, chi2 < 5, n_du >= 8, 1.5 <= z <= 7.2 km, N >= 20 events,
  flash duration >= 30 ms, chained with dt <= 0.4 s and 5 km spacing;
  only 20 ms bins holding >= 10 active flashes are drawn.

Usage:  MPLCONFIGDIR=/tmp/mplcache <python> make_en_05.py
"""
from __future__ import annotations

import sys
import os

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_common as EC

C = EC.C


def build_catalog():
    """Near-field high-quality single-flash catalogue (rtol-free, cached only)."""
    E = EC.load_clean(chi_max=5.0, ndu_min=8, zlo=1.5, zhi=7.2)
    i = np.where(E["rho"] < 35.0)[0]
    sub = {k: E[k][i] for k in ("t", "x", "y", "z", "rho")}
    fl = EC.make_flashes(sub, dtmax=0.4, dmax_km=5.0)
    big = [f for f in fl if len(f) >= 20 and (sub["t"][f[-1]] - sub["t"][f[0]]) >= 0.03]
    return sub, fl, big


def overlap_report(pairs):
    """Print pixel-space overlap tests for the main callouts (defect guard)."""
    for name_a, art_a, name_b, art_b in pairs:
        try:
            ba = art_a.get_window_extent()
            bb = art_b.get_window_extent()
        except Exception as exc:               # pragma: no cover - diagnostics only
            print("  [bbox] %s vs %s: skipped (%s)" % (name_a, name_b, exc))
            continue
        ox = max(0.0, min(ba.x1, bb.x1) - max(ba.x0, bb.x0))
        oy = max(0.0, min(ba.y1, bb.y1) - max(ba.y0, bb.y0))
        print("  [bbox] %-28s vs %-22s overlap = %6.1f x %5.1f px  -> %s"
              % (name_a, name_b, ox, oy, "COLLISION" if (ox > 0 and oy > 0) else "clear"))


def main():
    EC.apply_style(10.5)

    S, all_flashes, flashes = build_catalog()
    print("[catalogue] near-field events (rho<35 km) = %d" % len(S["t"]))
    print("[catalogue] chained clusters             = %d" % len(all_flashes))
    print("[catalogue] high-quality single flashes  = %d  (N>=20 events, dur>=30 ms)"
          % len(flashes))

    T, X, Y, Z, RHO = S["t"], S["x"], S["y"], S["z"], S["rho"]

    t_p2 = (EC.ts("2026-08-19T19:00"), EC.ts("2026-08-19T21:40"))
    t_p3 = (EC.ts("2026-08-19T21:40"), EC.ts("2026-08-19T22:40"))
    edges = np.arange(0.0, 420.0, 20.0)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    nb = len(ctrs)

    def collect(t_a, t_b, rho_min=0.0, rho_max=1e9):
        """Per-bin binned median z(t) and r_horiz(t) for flashes starting in [t_a, t_b)."""
        z_mat, r_mat = [], []
        for f in flashes:
            t0 = T[f[0]]
            if not (t_a <= t0 < t_b):
                continue
            if not (rho_min <= float(np.median(RHO[f])) < rho_max):
                continue
            k0 = min(5, len(f))
            x0 = float(np.median(X[f[:k0]]))
            y0 = float(np.median(Y[f[:k0]]))
            dt = (T[f] - t0) * 1000.0
            zf = Z[f]
            rf = np.hypot(X[f] - x0, Y[f] - y0)
            zb = np.full(nb, np.nan)
            rb = np.full(nb, np.nan)
            for b in range(nb):
                mb = (dt >= edges[b]) & (dt < edges[b + 1])
                if mb.any():
                    zb[b] = float(np.median(zf[mb]))
                    rb[b] = float(np.median(rf[mb]))
            z_mat.append(zb)
            r_mat.append(rb)
        return np.array(z_mat), np.array(r_mat)

    z2, r2 = collect(*t_p2)
    z3, r3 = collect(*t_p3)
    z2m, r2m = collect(*t_p2, rho_min=20.0, rho_max=35.0)
    z3m, r3m = collect(*t_p3, rho_min=20.0, rho_max=35.0)
    print("[sample] P2 flashes = %d (distance-matched 20-35 km: %d)" % (len(z2), len(z2m)))
    print("[sample] P3 flashes = %d (distance-matched 20-35 km: %d)" % (len(z3), len(z3m)))
    print("[sample] P2 + P3 in comparison = %d / catalogue %d"
          % (len(z2) + len(z3), len(flashes)))

    def summarize(mat, min_n=10):
        med = np.full(nb, np.nan)
        q25 = np.full(nb, np.nan)
        q75 = np.full(nb, np.nan)
        cnt = np.zeros(nb, int)
        for b in range(nb):
            v = mat[:, b]
            v = v[np.isfinite(v)]
            cnt[b] = len(v)
            if len(v) >= min_n:
                med[b], q25[b], q75[b] = np.percentile(v, [50, 25, 75])
        return med, q25, q75, cnt

    z2_med, z2_25, z2_75, z2_n = summarize(z2)
    z3_med, z3_25, z3_75, z3_n = summarize(z3)
    z2m_med = summarize(z2m)[0]
    z3m_med = summarize(z3m)[0]
    r2_med, r2_25, r2_75, _ = summarize(r2)
    r3_med, r3_25, r3_75, _ = summarize(r3)
    r2m_med = summarize(r2m)[0]
    r3m_med = summarize(r3m)[0]

    print("[bins] drawn bins P2 = %d, P3 = %d (of %d 20 ms bins over 0-420 ms)"
          % (int(np.isfinite(z2_med).sum()), int(np.isfinite(z3_med).sum()), nb))
    print("[bins] P2 active count a->b->c = %d -> %d -> %d"
          % (z2_n[0], z2_n[10], z2_n[-1]))
    print("[bins] P3 active count a->b->c = %d -> %d -> %d"
          % (z3_n[0], z3_n[10], z3_n[-1]))
    print("[median] z P2 @ %3.0f ms = %.2f km | P3 = %.2f km"
          % (ctrs[5], z2_med[5], z3_med[5]))
    print("[median] z P2 @ %3.0f ms = %.2f km | P3 = %.2f km"
          % (ctrs[-1], z2_med[-1], z3_med[-1]))
    print("[median] r_horiz P2 @ 100 ms = %.2f km | P3 = %.2f km"
          % (r2_med[4], r3_med[4]))
    print("[median] r_horiz P2 @ 200 ms = %.2f km | P3 = %.2f km"
          % (r2_med[9], r3_med[9]))
    print("[median] implicit speed P2 0-200 ms = %.1f km/s | P3 = %.1f km/s"
          % (r2_med[9] / 0.200, r3_med[9] / 0.200))

    rng = np.random.default_rng(42)
    pick2 = rng.choice(len(z2), size=min(50, len(z2)), replace=False) if len(z2) else np.array([], int)
    pick3 = rng.choice(len(z3), size=min(50, len(z3)), replace=False) if len(z3) else np.array([], int)

    z0med = EC.load_json("part2_summary.json")["core"]["z0_med"]
    print("[layer] main initiation layer z0_med = %.4f km -> label %.2f km"
          % (z0med, z0med))

    # ---- hard sanity checks against the reference cache -------------------
    assert len(flashes) == 622, "near-field catalogue drifted: %d != 622" % len(flashes)
    assert len(z2) == 345, "P2 sample drifted: %d != 345" % len(z2)
    assert len(z3) == 268, "P3 sample drifted: %d != 268" % len(z3)
    print("[check] OK: catalogue 622 == 622, P2 345 == 345, P3 268 == 268")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.828, bottom=0.155, wspace=0.18)

    # ------------------------------- (a) vertical growth z(t) --------------
    for idx in pick2:
        ok = np.isfinite(z2[idx])
        ax1.plot(ctrs[ok], z2[idx, ok], "-", lw=0.8, color=C["p2"], alpha=0.13, zorder=1)
    for idx in pick3:
        ok = np.isfinite(z3[idx])
        ax1.plot(ctrs[ok], z3[idx, ok], "-", lw=0.8, color=C["p3"], alpha=0.13, zorder=1)
    ok2 = np.isfinite(z2_med)
    ok3 = np.isfinite(z3_med)
    ax1.fill_between(ctrs[ok2], z2_25[ok2], z2_75[ok2], color=C["p2"], alpha=0.25, zorder=2)
    ax1.fill_between(ctrs[ok3], z3_25[ok3], z3_75[ok3], color=C["p3"], alpha=0.18, zorder=2)
    ax1.plot(ctrs[ok2], z2_med[ok2], "-o", ms=4.0, lw=2.6, color="#1d91c0",
             label="P2 rapid intensification (N=%d, median + IQR)" % len(z2), zorder=4)
    ax1.plot(ctrs[ok3], z3_med[ok3], "-s", ms=4.0, lw=2.6, color=C["p3"],
             label="P3 mature burst (N=%d, median + IQR)" % len(z3), zorder=5)
    ok2m = np.isfinite(z2m_med)
    ok3m = np.isfinite(z3m_med)
    ax1.plot(ctrs[ok2m], z2m_med[ok2m], "--", lw=1.4, color="#1d91c0", alpha=0.85,
             label="P2 distance-matched 20-35 km median (N=%d)" % len(z2m), zorder=4)
    ax1.plot(ctrs[ok3m], z3m_med[ok3m], "--", lw=1.6, color=C["accent"], alpha=0.90,
             label="P3 distance-matched 20-35 km median (N=%d)" % len(z3m), zorder=6)
    ax1.axhline(z0med, ls=":", lw=1.3, color="#444444", zorder=3)
    txt_layer = ax1.text(14, z0med - 0.10, "Main initiation layer %.2f km" % z0med,
                         ha="left", va="top", fontsize=8.8, color="#333333",
                         bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.8))
    allz = (np.concatenate([z2[np.isfinite(z2)], z3[np.isfinite(z3)]])
            if len(z2) + len(z3) else np.array([4.0, 6.5]))
    zlo_, zhi_ = np.percentile(allz, 1), np.percentile(allz, 99)
    ax1.set_xlim(0, 405)
    ax1.set_ylim(zlo_ - 0.15, zhi_ + 0.25)
    ax1.set_xlabel("Time after initiation $t$ (ms)", fontsize=10.6)
    ax1.set_ylabel("Channel altitude $z(t)$ (km)", fontsize=10.6)
    tit_a = ax1.set_title(
        "(a) Vertical growth is identical in both phases: onset at ~%.2f km "
        "followed by a slight upward drift" % z0med, fontsize=9.6, loc="left")
    ax1.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white",
               framealpha=0.93, edgecolor="#dddddd")
    EC.despine(ax1)
    EC.grid(ax1)

    # ------------------------- (b) horizontal expansion r_horiz(t) ---------
    for idx in pick2:
        ok = np.isfinite(r2[idx])
        ax2.plot(ctrs[ok], r2[idx, ok], "-", lw=0.8, color=C["p2"], alpha=0.13, zorder=1)
    for idx in pick3:
        ok = np.isfinite(r3[idx])
        ax2.plot(ctrs[ok], r3[idx, ok], "-", lw=0.8, color=C["p3"], alpha=0.13, zorder=1)
    t_ref = np.linspace(0, 400, 100)
    ax2.plot(t_ref, 0.010 * t_ref, ":", lw=1.3, color="#666666", zorder=2)
    ax2.plot(t_ref, 0.020 * t_ref, ":", lw=1.3, color="#666666", zorder=2)
    ok2r = np.isfinite(r2_med)
    ok3r = np.isfinite(r3_med)
    ax2.fill_between(ctrs[ok2r], r2_25[ok2r], r2_75[ok2r], color=C["p2"], alpha=0.25, zorder=2)
    ax2.fill_between(ctrs[ok3r], r3_25[ok3r], r3_75[ok3r], color=C["p3"], alpha=0.18, zorder=2)
    ax2.plot(ctrs[ok2r], r2_med[ok2r], "-o", ms=4.0, lw=2.6, color="#1d91c0",
             label="P2 rapid intensification (N=%d, median + IQR)" % len(r2), zorder=4)
    ax2.plot(ctrs[ok3r], r3_med[ok3r], "-s", ms=4.0, lw=2.6, color=C["p3"],
             label="P3 mature burst (N=%d, median + IQR)" % len(r3), zorder=5)
    ok2mr = np.isfinite(r2m_med)
    ok3mr = np.isfinite(r3m_med)
    ax2.plot(ctrs[ok2mr], r2m_med[ok2mr], "--", lw=1.4, color="#1d91c0", alpha=0.85,
             label="P2 distance-matched 20-35 km median (N=%d)" % len(r2m), zorder=4)
    ax2.plot(ctrs[ok3mr], r3m_med[ok3mr], "--", lw=1.6, color=C["accent"], alpha=0.90,
             label="P3 distance-matched 20-35 km median (N=%d)" % len(r3m), zorder=6)
    allr = (np.concatenate([r2[np.isfinite(r2)], r3[np.isfinite(r3)]])
            if len(r2) + len(r3) else np.array([0.0, 5.0]))
    ax2.set_xlim(0, 405)
    ax2.set_ylim(0, max(1.0, np.percentile(allr, 98) * 1.15))
    ax2.text(365, 0.010 * 365 + 0.12, "10 km/s", fontsize=8.6, color="#555555",
             rotation=22, ha="center")
    ax2.text(250, 0.020 * 250 + 0.12, "20 km/s", fontsize=8.6, color="#555555",
             rotation=39, ha="center")
    ax2.set_xlabel("Time after initiation $t$ (ms)", fontsize=10.6)
    ax2.set_ylabel("Horizontal spread from initiation point $r_{\\mathrm{horiz}}(t)$ (km)",
                   fontsize=10.6)
    tit_b = ax2.set_title(
        "(b) Horizontal expansion is identical: 2-3 km within the first 200 ms "
        "(~10-17 km/s)", fontsize=9.6, loc="left")
    ax2.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white",
               framealpha=0.93, edgecolor="#dddddd")
    EC.despine(ax2)
    EC.grid(ax2)

    supt = fig.suptitle(
        "Physical growth curves of single flashes (aligned at initiation $t$ = 0; "
        "faint thin lines = 50 randomly sampled real flash tracks)\n"
        "%s: near-field high-quality sample ($\\rho$ < 35 km, $\\chi^2$ < 5, "
        "n$_{du}$ $\\geq$ 8, N $\\geq$ 20, dur $\\geq$ 30 ms)"
        " \u2014 the P2 and P3 envelopes largely coincide, i.e. single-flash physics "
        "is conserved across phases" % EC.DATASET_TAG,
        fontsize=12.4, y=0.958)
    foot = fig.text(
        0.5, 0.020,
        "Note: only 20 ms bins with $\\geq$ 10 active flashes are drawn "
        "(P2 active count %d\u2192%d\u2192%d; P3 %d\u2192%d\u2192%d); "
        "P1/P4 have too few clean near-field flashes inside the 35 km gate (0 / 9), "
        "hence the P2 vs P3 comparison."
        % (z2_n[0], z2_n[10], z2_n[-1], z3_n[0], z3_n[10], z3_n[-1]),
        ha="center", va="bottom", fontsize=8.5, color="#555555")

    # ---- collision guard: big callouts must stay clear of the panel titles --
    fig.canvas.draw()
    print("[layout] panel title widths (px): (a) %.0f, (b) %.0f; axes widths: "
          "(a) %.0f, (b) %.0f" % (tit_a.get_window_extent().width,
                                  tit_b.get_window_extent().width,
                                  ax1.get_window_extent().width,
                                  ax2.get_window_extent().width))
    overlap_report([
        ("(a) layer label", txt_layer, "(a) panel title", tit_a),
        ("(a) panel title", tit_a, "(a) legend", ax1.get_legend()),
        ("(b) panel title", tit_b, "(b) legend", ax2.get_legend()),
        ("(a) panel title", tit_a, "(b) panel title", tit_b),
        ("suptitle", supt, "(a) panel title", tit_a),
        ("footnote", foot, "(a) xlabel", ax1.xaxis.label),
    ])
    for ax in (ax1, ax2):
        for t in ax.texts:
            if t.get_window_extent().x1 > fig.get_window_extent().x1:
                print("  [bbox] WARNING text outside figure: %r" % t.get_text())
    return EC.report("05_flash_growth_curves.png", fig, dpi=240,
                     bbox_inches="tight", pad_inches=0.14)


if __name__ == "__main__":
    main()
