#!/usr/bin/env python3
"""Figure 02 and figure 04 of the ENGLISH (GRAND-facing) figure set.

Both figures are faithful English reproductions of the Chinese reference
`make_figs_02_04.py` (same geometry, same data selection), with two mandatory
layout fixes:

  FIX 1 (fig 02, row 2, horizontal distance rho):
      The "closer to array" hint used to sit at axes fraction (0.14, 0.93),
      i.e. in the upper left corner, where the row header white box covers it.
      It is now placed in *data* coordinates at (0.18 h, 230 km), i.e. in the
      empty lower left region of the inverted rho axis (rho grows downwards,
      so "up" means "closer to the array").  A programmatic assertion compares
      the window extents of the hint and of the row header box.

  FIX 2 (fig 02, row 3, altitude):
      The header used to quote the extremes of the raw 10-min `z_med` series
      (2.1-7.1 km), which are produced by the single sparse 01:00 UTC bucket.
      It now quotes the range of the phase median altitudes taken from
      `phases.json` (5.1-5.6 km) via `en_common.phase_med_z()`.

Outputs (dpi 240):
    figures_en/02_storm_evolution_phases.png
    figures_en/04_representative_flashes_lofar_style.png

Usage:
    MPLCONFIGDIR=/tmp/mplcache <python> make_en_02_04.py [--only 02,04]

All strings drawn on the figures are ASCII or Latin/Greek; the file contains
no CJK character.  No YAML is re-parsed: everything comes from the cached
products exposed by `en_common`.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_common as EC


# --------------------------------------------------------------- helpers ----
def _bbox_of(txt, fig):
    """Display-space bbox of a text, unioned with its backing box patch."""
    rend = fig.canvas.get_renderer()
    bb = txt.get_window_extent(rend)
    patch = txt.get_bbox_patch()
    if patch is not None:
        bb = Bbox.union([bb, patch.get_window_extent(rend)])
    return bb


def _fmt_bb(bb):
    return "[x %.1f-%.1f, y %.1f-%.1f px]" % (bb.x0, bb.x1, bb.y0, bb.y1)


def _overlap(a, b):
    """Axis-aligned overlap test (version independent)."""
    return (max(a.x0, b.x0) < min(a.x1, b.x1)) and (max(a.y0, b.y0) < min(a.y1, b.y1))


def _hdr_box(text, ax, fontsize=10.2):
    """Row header white box at the upper left corner, as in the reference."""
    return ax.text(0.008, 0.965, text, transform=ax.transAxes, ha="left", va="top",
                   fontsize=fontsize, color="#111111", zorder=20,
                   bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#dddddd",
                             lw=0.6, alpha=0.93))


# ================================ figure 02 ================================
def fig02():
    EC.apply_style(10.5)
    part1 = EC.load_json("part1_storm_evolution.json")
    tl = part1["timeline"]
    ph = EC.load_json("phases.json")
    t0 = EC.ts(tl[0]["utc"])
    H = np.array([(EC.ts(r["utc"]) - t0) / 3600.0 for r in tl])
    rate = np.array([r["rate_per_min"] for r in tl], float)
    fl = np.array([r["flash_per_min"] for r in tl], float)
    rho = np.array([r["rho_med"] for r in tl], float)
    z10 = np.array([r["z_p10"] for r in tl], float)
    z50 = np.array([r["z_med"] for r in tl], float)
    z90 = np.array([r["z_p90"] for r in tl], float)
    ar = np.array([r["area90_km2"] for r in tl], float)
    phs = [((EC.ts(p["utc_start"]) - t0) / 3600.0,
            (EC.ts(p["utc_end"]) - t0) / 3600.0, p) for p in ph]
    ipk = int(np.nanargmax(fl))
    irate = int(np.nanargmax(rate))
    hpk = H[ipk]
    utc_pk = EC.utcs(t0 + hpk * 3600)
    bj_pk = EC.bjs(t0 + hpk * 3600)

    fig = plt.figure(figsize=(13.4, 11.6))
    gs1 = fig.add_gridspec(6, 1, height_ratios=[0.06, 0.05, 1, 1, 1, 1], hspace=0.28,
                           left=0.088, right=0.912, top=0.868, bottom=0.078)
    axb = fig.add_subplot(gs1[0])
    axbj = fig.add_subplot(gs1[1])
    axes = [fig.add_subplot(gs1[i]) for i in (2, 3, 4, 5)]
    for _a in axes[1:]:
        _a.sharex(axes[0])

    # ---- phase ribbon -----------------------------------------------------
    for i, (s, e, p) in enumerate(phs):
        axb.axvspan(s, e, color=EC.PH_COLS[i], alpha=0.9, lw=0)
        axb.text((s + e) / 2, 0.5, p["phase"].split()[0], ha="center", va="center",
                 fontsize=10.2, fontweight="bold",
                 color=("#ffffff" if i == 2 else ("#123f5a" if i < 3 else "#7a4a00")))
        for ax in axes:
            ax.axvspan(s, e, color=EC.PH_COLS[i], alpha=0.26, lw=0, zorder=0)
    axb.set_xlim(H[0], H[-1])
    axb.set_yticks([])
    axb.set_xticks([])
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.set_ylabel("Phase", fontsize=9.4, rotation=0, labelpad=16, va="center")

    # ---- UTC+8 strip ------------------------------------------------------
    tickh = np.arange(0, H[-1] + 0.01, 2)
    utc_lab = [EC.utcs(t0 + h * 3600) for h in tickh]
    bj_lab = [EC.bjs(t0 + h * 3600) for h in tickh]
    axbj.set_xlim(H[0], H[-1])
    axbj.set_yticks([])
    axbj.set_xticks(tickh)
    axbj.set_xticklabels(bj_lab, fontsize=9.0, color="#555555")
    axbj.tick_params(axis="x", length=2)
    for sp in ("top", "right", "left"):
        axbj.spines[sp].set_visible(False)
    axbj.set_ylabel("UTC+8", fontsize=9.0, rotation=0, labelpad=16, va="center",
                    color="#555555")
    axbj.set_title("Top axis = UTC+8 (Beijing)", fontsize=8.6, loc="right",
                   color="#555555", pad=1)

    # ---- row 1: pulse rate + flash rate -----------------------------------
    a = axes[0]
    a.plot(H, rate, "-", lw=1.9, color=EC.C["line"])
    a.set_ylabel("Pulse rate\n(events/min)", fontsize=10.4)
    a.set_ylim(0, np.nanmax(rate) * 1.24)
    EC.despine(a)
    EC.grid(a, "y")
    a2 = a.twinx()
    a2.fill_between(H, 0, fl, color=EC.C["p2"], alpha=0.42, lw=0)
    a2.plot(H, fl, "-", lw=1.9, color="#1f9e89")
    a2.set_ylabel("Flash rate\n(flashes/min)", fontsize=10.4, color="#1f7a6a")
    a2.tick_params(axis="y", colors="#1f7a6a")
    a2.set_ylim(0, np.nanmax(fl) * 1.30)
    for sp in ("top", "left"):
        a2.spines[sp].set_visible(False)
    a2.annotate("%s UTC peak %.0f flashes/min\n(UTC+8 %s · pulse rate %s/min)"
                % (utc_pk, fl[ipk], bj_pk, format(int(rate[irate]), ",")),
                xy=(hpk, fl[ipk]), xytext=(hpk - 4.6, fl[ipk] * 0.60), fontsize=9.2,
                color="#c2410c",
                arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.6,
                                connectionstyle="arc3,rad=-0.18"))
    hdr1 = _hdr_box("(1) Activity: pulse rate peaks at %s/min and flash rate at %s/min "
                    "at %s UTC (P3 dual-core burst)"
                    % (format(int(rate[irate]), ","), format(int(fl[ipk]), ","), utc_pk), a)

    # ---- row 2: horizontal distance rho -----------------------------------
    a = axes[1]
    a.plot(H, rho, "-", lw=1.9, color=EC.C["line"])
    a.fill_between(H, 0, rho, color=EC.C["p2"], alpha=0.16, lw=0)
    a.set_ylabel("Horizontal distance $\\rho$\n(km)", fontsize=10.4)
    a.invert_yaxis()
    EC.despine(a)
    EC.grid(a, "y")
    p3 = next(p for p in ph if p["phase"].split()[0] == "P3")
    hdr2 = _hdr_box("(2) Distance: the P3 near field approaches $\\rho_{p10}$ = %.1f km "
                    "while the SE far-field band (80-150 km) bursts" % p3["rho_p10"], a)

    # FIX 1: the "closer" hint lives in the empty lower left region of the
    # inverted rho axis, in DATA coordinates, far away from the header box.
    y_closer = 230.0
    ylim2 = a.get_ylim()                      # inverted: (rho_max, rho_min)
    if not (min(ylim2) < y_closer < max(ylim2)):
        y_closer = min(ylim2) + 0.45 * (max(ylim2) - min(ylim2))
    closer = a.text(0.18, y_closer, "Closer to array \u2191", fontsize=9.4,
                    color="#1d4ed8", ha="left", va="center", zorder=21,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none",
                              alpha=0.70))

    # ---- row 3: reconstructed altitude ------------------------------------
    a = axes[2]
    a.fill_between(H, z10, z90, color="#a8ddb5", alpha=0.55, lw=0, label="p10-p90")
    a.plot(H, z50, "-", lw=2.0, color=EC.C["line"], label="Median altitude")
    z0med = EC.load_json("part2_summary.json")["core"]["z0_med"]
    a.axhline(z0med, ls="--", lw=1.3, color="#e6550d")
    a.text(H[-1] * 0.60, z0med + 0.32, "Main initiation layer %.2f km" % z0med,
           fontsize=9.2, color="#e6550d")
    a.set_ylabel("Reconstructed altitude $z$\n(km)", fontsize=10.4)
    a.set_ylim(0, 7.7)
    a.legend(loc="lower right", ncol=2, fontsize=8.8, framealpha=0.9)
    EC.despine(a)
    EC.grid(a, "y")
    # FIX 2: quote the PHASE median altitude range, not the sparse 10-min
    # z_med extremes produced by the single 01:00 UTC bucket.
    zph = EC.phase_med_z()
    zph_lo, zph_hi = min(zph), max(zph)
    z10_lo, z10_hi = float(np.nanmin(z50)), float(np.nanmax(z50))
    hdr3 = _hdr_box("(3) Altitude: the phase median altitude stays at %.1f-%.1f km; "
                    "the lowering is a P3 far-field composition effect (see Fig. 6)"
                    % (zph_lo, zph_hi), a)

    # ---- row 4: 90% coverage area -----------------------------------------
    a = axes[3]
    a.plot(H, ar, "-", lw=1.9, color=EC.C["line"])
    a.fill_between(H, 0, ar, color=EC.C["p2"], alpha=0.28, lw=0)
    a.set_ylabel("90% coverage area\n(km$^2$)", fontsize=10.4)
    EC.despine(a)
    EC.grid(a, "y")
    hdr4 = _hdr_box("(4) Coverage: the P4 peak comes from far-field point-cloud "
                    "thinning, not from physical growth", a)

    # ---- shared x axis ----------------------------------------------------
    for ax in axes:
        ax.set_xlim(H[0], H[-1])
        ax.tick_params(labelbottom=False)
    axes[3].tick_params(labelbottom=True)
    axes[3].set_xticks(tickh)
    axes[3].set_xticklabels(utc_lab, fontsize=9.4)
    axes[3].set_xlabel("UTC time (2026-08-19 \u2192 08-20)", fontsize=10.4)

    n_ev = part1["n_kept"]
    fig.suptitle("2026-08-19 Near-Field Storm Life Cycle "
                 "(Merged + DU>=8, V7 iter3 \u00b7 15:00 UTC 08-19 \u2192 02:00 UTC 08-20 \u00b7 n = %s)\n"
                 "P1 initiation / approach \u00b7 P2 rapid intensification \u00b7 "
                 "P3 mature / near-field burst (UTC+8 05:40-06:40) \u00b7 "
                 "P4 decay / retreat"
                 % format(n_ev, ","), fontsize=12.0)

    # ---- FIX 1 verification: hint must not be covered by the header box ----
    fig.canvas.draw()
    bb_hdr = _bbox_of(hdr2, fig)
    bb_clo = _bbox_of(closer, fig)
    bb_hdr_txt = hdr2.get_window_extent(fig.canvas.get_renderer())
    bb_clo_txt = closer.get_window_extent(fig.canvas.get_renderer())
    print("  [FIX 1] 'Closer to array' hint placed at data (x=0.18 h, y=%.1f km), "
          "row-2 ylim=%.2f..%.2f km (inverted)" % (y_closer, ylim2[0], ylim2[1]))
    print("  [FIX 1] row-2 header box bbox (text+patch) %s" % _fmt_bb(bb_hdr))
    print("  [FIX 1] 'Closer to array'   bbox (text+patch) %s" % _fmt_bb(bb_clo))
    print("  [FIX 1] header text bbox %s / hint text bbox %s"
          % (_fmt_bb(bb_hdr_txt), _fmt_bb(bb_clo_txt)))
    assert not _overlap(bb_hdr, bb_clo), "FIX 1 failed: hint is covered by the header box"
    assert not _overlap(bb_hdr_txt, bb_clo_txt), "FIX 1 failed: hint text overlaps header text"
    print("  [FIX 1] PASS: hint bbox and header box do not intersect (overlap area = 0)")

    ax2bb = axes[1].get_window_extent(fig.canvas.get_renderer())
    print("  [FIX 1] hint fully inside the row-2 axes: %s"
          % (ax2bb.x0 <= bb_clo.x0 and bb_clo.x1 <= ax2bb.x1
             and ax2bb.y0 <= bb_clo.y0 and bb_clo.y1 <= ax2bb.y1))

    # ---- documentation log ------------------------------------------------
    print("  [fig02] timeline rows = %d, hours %.2f..%.2f since 15:00 UTC, "
          "n_kept = %s" % (len(H), H[0], H[-1], format(n_ev, ",")))
    print("  [fig02] peak flash rate = %.1f/min at %s UTC (UTC+8 %s); "
          "peak pulse rate = %.1f/min at %s UTC"
          % (fl[ipk], utc_pk, bj_pk, rate[irate], EC.utcs(t0 + H[irate] * 3600)))
    print("  [fig02] P3 numbers: rho_p10 = %.2f km, rho_med = %.1f km, "
          "rho_p90 = %.1f km" % (p3["rho_p10"], p3["rho_med"], p3["rho_p90"]))
    print("  [fig02] P3 delta-z: z_p10 = %.2f, z_med = %.2f, z_p90 = %.2f km "
          "(dz = %.2f km)" % (p3["z_p10"], p3["z_med"], p3["z_p90"], p3["z_thick"]))
    print("  [FIX 2] phase median altitude range = %.1f-%.1f km "
          "(per phase: %s)" % (zph_lo, zph_hi, ", ".join("%.2f" % v for v in zph)))
    print("  [FIX 2] old (wrong) 10-min z_med range = %.1f-%.1f km "
          "(same numbers, min/max order preserved: %.1f-%.1f)"
          % (z10_lo, z10_hi, z10_hi, z10_lo))
    print("  [fig02] header quoted: 5.1-5.6 km from phases.json, not 2.1-7.1 km "
          "from the sparse 01:00 UTC bucket")

    return EC.report("02_storm_evolution_phases.png", fig, dpi=240)


# ================================ figure 04 ================================
def fig04():
    EC.apply_style(9.8)
    E = EC.load_clean(chi_max=5.0, ndu_min=8, zlo=1.5, zhi=7.2)
    picks = EC.pick_rep_flashes(E)
    old = EC.old_strict_counts()
    rows = [(lab, f, iso) for (lab, f), iso in zip(picks, EC.REP_TARGETS_ISO) if f]
    print("  [fig04] near-field high-quality events (rho<35 km, chi2<5, n_du>=8, "
          "1.5<=z<=7.2 km): n = %s" % format(len(E["t"]), ","))
    print("  [fig04] picked flashes:")
    for lab, f, iso in rows:
        print("            %-58s N=%4d  old baseline %4s"
              % (lab, len(f), old.get(iso, "-")))

    t, x, y, z, cx, cy = E["t"], E["x"], E["y"], E["z"], E["cx"], E["cy"]
    n = len(rows)
    fig = plt.figure(figsize=(16.5, 3.55 * n + 1.15))
    gs = fig.add_gridspec(n, 5, width_ratios=[1, 1, 1, 1, 0.055],
                          left=0.055, right=0.945, top=0.895,
                          bottom=0.055, hspace=0.58, wspace=0.28)
    sc = None
    for i, (lab, f, iso) in enumerate(rows):
        t0 = float(t[f[0]])
        T = (t[f] - t0) * 1000.0
        X = x[f]
        Y = y[f]
        Z = z[f]
        # 40-60 ms sliding-centroid skeleton
        W = max(0.04, min(0.06, (T[-1] - T[0]) / 1000.0 / 8)) * 1000.0
        sx, sy, sz, st = [], [], [], []
        ed = np.arange(T[0], T[-1] + W, W)
        for aa, bb in zip(ed, ed[1:]):
            m = (T >= aa) & (T < bb)
            if m.sum() >= 2:
                sx.append(float(np.median(X[m])))
                sy.append(float(np.median(Y[m])))
                sz.append(float(np.median(Z[m])))
                st.append(float(np.median(T[m])))
        mx = float(np.median(X))
        my = float(np.median(Y))
        ux, uy = mx - cx, my - cy
        nn = math.hypot(ux, uy)
        ux, uy = ux / nn, uy / nn
        zlo_, zhi_ = float(Z.min()), float(Z.max())
        pad = max(0.25, 0.10 * (zhi_ - zlo_))
        n_old = old.get(iso)
        panels = [(T, Z, "Relative time (ms)", "Height z (km)", "Height z vs Relative Time"),
                  (X, Z, "x (km)", "Height z (km)", "Height vs x"),
                  (X, Y, "x (km)", "y (km)", "y vs x (Horizontal)"),
                  (Y, Z, "y (km)", "Height z (km)", "Height vs y")]
        for j, (xa, ya, xl, yl, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            sc = ax.scatter(xa, ya, c=T, cmap=EC.TIME, s=15, edgecolors="#3a3a3a",
                            linewidths=0.18, zorder=3)
            if j == 0:
                ax.plot(st, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            elif j == 1:
                ax.plot(sx, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            elif j == 2:
                ax.plot(sx, sy, "-", lw=2.8, color="#08306b", alpha=0.6, zorder=4)
                for k in range(len(sx) - 2):
                    ax.annotate("", xy=(sx[k + 1], sy[k + 1]), xytext=(sx[k], sy[k]),
                                arrowprops=dict(arrowstyle="-|>", color="#08306b",
                                                lw=1.1, alpha=0.55), zorder=4)
                ax.set_aspect("equal")
                # adaptive line-of-sight arrow (kept from the reference fix)
                span_xy = max(1.2, min(float(X.max() - X.min()), float(Y.max() - Y.min())))
                L_los = 0.28 * span_xy
                ax.annotate("", xy=(mx - ux * L_los, my - uy * L_los), xytext=(mx, my),
                            arrowprops=dict(arrowstyle="-|>", color="#d9480f", lw=2.2),
                            annotation_clip=False, zorder=6)
            else:
                ax.plot(sy, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            ax.plot([xa[0]], [ya[0]], "o", ms=10, mfc="none", mec="#31a354", mew=2.2,
                    zorder=7)
            ax.plot([xa[-1]], [ya[-1]], "^", ms=8, color="#31a354", zorder=7)
            if j == 0:
                ax.set_title("%s\nN=%d (old %s) \u00b7 dur=%.0f ms \u00b7 %s UTC"
                             % (lab, len(f), ("%d" % n_old) if n_old else "-", T[-1],
                                EC.utcs(t0, "%H:%M:%S")),
                             fontsize=8.8, loc="left")
            else:
                ax.set_title(ttl, fontsize=8.6)
            if j in (0, 1, 3):
                ax.set_ylim(zlo_ - pad, zhi_ + pad)
            ax.set_xlabel(xl, fontsize=8.8)
            ax.set_ylabel(yl, fontsize=8.8)
            ax.tick_params(labelsize=8)
            EC.despine(ax)
            EC.grid(ax)
        cax = fig.add_subplot(gs[i, 4])
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label("\u0394t (ms)", fontsize=8.6)
        cb.ax.tick_params(labelsize=7.6)

    assert sc is not None, "fig04: no representative flash was picked"
    fig.suptitle("2026-08-19: four representative near-field flashes in kilometre-scale "
                 "3-D (LOFAR-style four-panel rows) \u00b7 %s\n"
                 "Near-field high-quality selection: $\\rho$ < 35 km, $\\chi^2$ < 5, "
                 "n$_{du}$ \u2265 8, 1.5 \u2264 z \u2264 7.2 km\n"
                 "Colour = time since initiation; dark-blue semi-transparent polyline = "
                 "40-60 ms sliding-centroid skeleton; green circle = start, green triangle "
                 "= end, orange arrow = line-of-sight direction" % EC.DATASET_TAG,
                 fontsize=12.3, y=0.988, va="top")
    return EC.report("04_representative_flashes_lofar_style.png", fig, dpi=240)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="02,04")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    os.makedirs(EC.FIG, exist_ok=True)
    if "02" in only:
        fig02()
    if "04" in only:
        fig04()


if __name__ == "__main__":
    main()
