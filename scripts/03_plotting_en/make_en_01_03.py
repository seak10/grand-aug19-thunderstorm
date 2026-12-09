#!/usr/bin/env python3
"""Figure 01 and figure 03 of the ENGLISH (GRAND-facing) figure set.

English reproduction of the Chinese reference `make_figs_01_03.py` in the parent
directory (same geometry, same cleaning recipe, same numerical content; only the
drawn text is English).  Every string that can reach a figure is ASCII/Latin/
Greek, so the file never emits a CJK glyph.

  01_p1_p4_xy_evolution.png   four-phase x-y density scatter in true ground
                              distance (35/80/120 km rings, GP65 star, per-phase
                              information box, SW-precursor track)
  03_phase_3d_comparison.png  multi-cell horizontal distribution with the real
                              cell motion tracks (a), the four-phase vertical
                              P(z) (b) and the core phase metrics (c)

Usage:
    MPLCONFIGDIR=/tmp/mplcache <python> make_en_01_03.py [--only 01,03]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_common as EC


# common helpers -------------------------------------------------------------
def _track(ulist):
    """Centroid track (cx, cy) in km from the cached 10-min timeline rows."""
    return EC.timeline_tracks(ulist)


P1_TRACK = ["2026-08-19 16:30:00", "2026-08-19 16:40:00", "2026-08-19 17:00:00",
            "2026-08-19 17:10:00", "2026-08-19 17:20:00", "2026-08-19 17:30:00"]


# ================================ figure 01 ================================
def fig01():
    EC.apply_style(10.5)
    E = EC.load_clean()
    ang = np.linspace(0, 2 * math.pi, 260)
    pos, _, _, _, _ = EC.load_positions()
    hull = EC.convex_hull(list(pos.values()))
    xb = np.arange(-65, 115, 2.0)
    yb = np.arange(-155, 75, 2.0)
    vmax_global = 2.7

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 13.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.965, top=0.858, bottom=0.105,
                        hspace=0.22, wspace=0.10)
    rng = np.random.default_rng(19)
    last_sc = None
    t = E["t"]

    for idx, (ax, (p, ta, tb, title_en, time_str)) in enumerate(zip(axes.ravel(), EC.PH)):
        m_all = (t >= EC.ts(ta)) & (t < EC.ts(tb))
        xx = E["x"][m_all]
        yy = E["y"][m_all]
        rh = E["rho"][m_all]
        n_tot = int(m_all.sum())
        frac35 = 100.0 * float((rh < 35.0).mean()) if len(rh) else 0.0
        frac80 = 100.0 * float((rh >= 80.0).mean()) if len(rh) else 0.0
        inb = (xx >= -60) & (xx <= 108) & (yy >= -148) & (yy <= 68)
        frac_in = 100.0 * float(inb.mean()) if len(rh) else 0.0

        H, _, _ = np.histogram2d(xx, yy, bins=[xb, yb])
        xi = np.clip(np.floor((xx - xb[0]) / 2.0).astype(int), 0, H.shape[0] - 1)
        yi = np.clip(np.floor((yy - yb[0]) / 2.0).astype(int), 0, H.shape[1] - 1)
        dens = np.log10(H[xi, yi] + 1.0)
        sel = (rng.choice(len(xx), size=35000, replace=False)
               if len(xx) > 35000 else np.arange(len(xx)))
        o = sel[np.argsort(dens[sel])]
        sc = ax.scatter(xx[o], yy[o], c=dens[o], cmap=EC.GNBU, vmin=0.0, vmax=vmax_global,
                        s=3.2 if len(o) < 12000 else 2.2, alpha=0.85, edgecolors="none",
                        rasterized=True, zorder=3)
        if p == "P3":
            last_sc = sc

        for r_km, ls, col, lw, a_deg in [(35, "--", "#0f766e", 1.35, 138),
                                        (80, ":", "#777777", 1.00, 350),
                                        (120, ":", "#888888", 0.95, 322)]:
            ax.plot(E["cx"] + r_km * np.cos(ang), E["cy"] + r_km * np.sin(ang),
                    ls=ls, lw=lw, color=col, alpha=0.85, zorder=2)
            ar = math.radians(a_deg)
            tx = E["cx"] + r_km * math.cos(ar)
            ty = E["cy"] + r_km * math.sin(ar)
            if -58 < tx < 102 and -146 < ty < 64:
                ax.text(tx, ty, f"{r_km} km", fontsize=8.0, color=col, ha="center",
                        va="center", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none",
                                  alpha=0.82))

        ax.plot(hull[:, 0], hull[:, 1], "-", lw=1.4, color="#e31a1c", zorder=9)
        ax.plot([E["cx"]], [E["cy"]], "*", ms=9.5, color="#e31a1c", mec="white",
                mew=0.5, zorder=10)

        if idx == 0:
            tx, ty = _track(P1_TRACK)
            ax.plot(tx, ty, "-", lw=2.0, color="#c2410c", zorder=11)
            ax.annotate("", xy=(tx[-1], ty[-1]), xytext=(tx[-2], ty[-2]),
                        arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=2.2,
                                        mutation_scale=13), zorder=12)
            ax.text(-24, -100, "Isolated SW precursor cell\nmoves SE ~35 km, then dissipates",
                    ha="center", fontsize=8.4, color="#c2410c",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2410c",
                              lw=0.7, alpha=0.92), zorder=13)
        elif idx == 1:
            ax.annotate("Near-field main band\nenters 35 km\n(<35 km: %.0f%% of events)"
                        % frac35, xy=(20, 8), xytext=(-57, -46),
                        fontsize=8.2, color="#0f766e", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#0f766e",
                                  lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.3),
                        zorder=13)
        elif idx == 2:
            ax.annotate("Near-field core\n$\\rho_{min}$=%.1f km (p1=%.1f)"
                        % (np.min(rh), np.percentile(rh, 1)),
                        xy=(14, -4), xytext=(-57, 46), fontsize=8.0, color="#0f766e",
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#0f766e",
                                  lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.3),
                        zorder=13)
            ax.annotate("SE 80-120 km far-field core\nbursts at the same time (%.0f%% of phase)"
                        % (100.0 * float(((rh >= 80) & (rh < 120)).mean())),
                        xy=(46, -98), xytext=(-54, -112), fontsize=8.2, color="#c2410c",
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2410c",
                                  lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4),
                        zorder=13)
        elif idx == 3:
            ax.annotate("Near field nearly emptied (<35 km: %.0f%%)\n"
                        "bulk retreats SE to 60-150 km" % frac35,
                        xy=(40, -70), xytext=(-54, -110), fontsize=8.2, color="#123f5a",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#41b6c4",
                                  lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0868ac", lw=1.3),
                        zorder=13)

        ax.set_xlim(-60, 108)
        ax.set_ylim(-148, 68)
        ax.set_aspect("equal")
        ax.set_title("(%s) %s\n[%s]" % (chr(97 + idx), title_en, time_str),
                     fontsize=9.6, loc="left", pad=5)
        info = ("N = %s\nmedian $\\rho$ = %.1f km\n"
                "<35 km: %.0f%% | $\\geq$80 km: %.0f%%\nin frame: %.0f%%"
                % (format(n_tot, ","), np.median(rh), frac35, frac80, frac_in))
        ax.text(0.98, 0.98, info, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.2, color="#123f5a",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#a6bddb",
                          lw=0.85, alpha=0.94), zorder=14)
        if idx >= 2:
            ax.set_xlabel("x (km, cw90)", fontsize=10.2)
        if idx % 2 == 0:
            ax.set_ylabel("y (km, cw90)", fontsize=10.2)
        EC.despine(ax)
        EC.grid(ax)

    assert last_sc is not None, "fig01: P3 scatter missing"
    cax = fig.add_axes([0.27, 0.045, 0.46, 0.016])
    cb = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
    cb.set_label("Local event density  log$_{10}$(events per 2x2 km)", fontsize=9.6,
                 labelpad=4)
    cb.ax.tick_params(labelsize=8.5)
    fig.suptitle("2026-08-19 storm: four-phase evolution in true ground distance "
                 "(x-y plane, green-blue density scatter, linear distance)\n"
                 "%s: n = %s cleaned events \u00b7 cyan dashed circle = 35 km near-field "
                 "boundary \u00b7 red star = GP65 array"
                 % (EC.DATASET_TAG, format(len(E["t"]), ",")), fontsize=12.8, y=0.962)
    return EC.report("01_p1_p4_xy_evolution.png", fig, dpi=230)


# ================================ figure 03 ================================
def fig03():
    EC.apply_style(10.4)
    E = EC.load_clean()
    phases_meta = EC.load_json("phases.json")
    t = E["t"]

    fig = plt.figure(figsize=(15.4, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.15, 1.0],
                          left=0.06, right=0.935, top=0.858, bottom=0.085,
                          hspace=0.40, wspace=0.24)

    # ---------- (a) four-phase horizontal distribution + real cell tracks ----
    ax = fig.add_subplot(gs[:, 0])
    m150 = E["rho"] < 155.0
    rng = np.random.default_rng(11)
    ph_lbls = ["P1 (isolated SW precursor)", "P2 (east near-field intensification)",
               "P3 (mature dual-core burst)", "P4 (SE retreat)"]
    for idx, ((p, ta, tb, _, _), col) in enumerate(zip(EC.PH, EC.PH_COLS)):
        m = m150 & (t >= EC.ts(ta)) & (t < EC.ts(tb))
        ii = np.where(m)[0]
        if len(ii) > 16000:
            ii = rng.choice(ii, size=16000, replace=False)
        ax.scatter(E["x"][ii], E["y"][ii], s=3.2, c=col,
                   alpha=0.45 if idx != 3 else 0.35, edgecolors="none",
                   rasterized=True, zorder=2 + idx)

    ang = np.linspace(0, 2 * math.pi, 300)
    for r_km, txt_ang in [(50, 128), (100, 38), (150, 312)]:
        ax.plot(E["cx"] + r_km * np.cos(ang), E["cy"] + r_km * np.sin(ang),
                "--", lw=0.85, color="#888888", alpha=0.7, zorder=1)
        tad = math.radians(txt_ang)
        ax.text(E["cx"] + r_km * math.cos(tad), E["cy"] + r_km * math.sin(tad),
                f"{r_km} km", fontsize=8.3, color="#666666", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.plot([E["cx"]], [E["cy"]], "*", ms=14, color="#e31a1c", mec="white", mew=0.8,
            zorder=15)

    tracks = [
        ("SW precursor cell\n16:30 -> 17:30 (then dissipates)", P1_TRACK,
         "#0f766e", (-55, -52), (-19, -52)),
        ("P2 near-field north core\n20:20 -> 20:50",
         ["2026-08-19 20:20:00", "2026-08-19 20:30:00",
          "2026-08-19 20:40:00", "2026-08-19 20:50:00"],
         "#0868ac", (44, 48), (20, 36)),
        ("P3 -> P4 near-field mid core\n22:10 -> 23:10",
         ["2026-08-19 22:10:00", "2026-08-19 22:20:00", "2026-08-19 22:30:00",
          "2026-08-19 22:40:00", "2026-08-19 22:50:00", "2026-08-19 23:00:00",
          "2026-08-19 23:10:00"],
         "#08306b", (-34, -18), (26, -32)),
        ("SE strong band\n21:30 -> 22:00 (still moving SE)",
         ["2026-08-19 21:30:00", "2026-08-19 21:40:00",
          "2026-08-19 21:50:00", "2026-08-19 22:00:00"],
         "#c2410c", (60, -58), (38, -84)),
    ]
    for label, ulist, col, text_xy, ptr_xy in tracks:
        tx, ty = _track(ulist)
        if len(tx) >= 2:
            ax.plot(tx, ty, "-", lw=2.3, color=col, zorder=12)
            ax.scatter(tx[:-1], ty[:-1], s=18, color=col, edgecolor="white", lw=0.6,
                       zorder=13)
            ax.annotate("", xy=(tx[-1], ty[-1]), xytext=(tx[-2], ty[-2]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6,
                                        mutation_scale=15), zorder=14)
            ax.annotate(label, xy=ptr_xy, xytext=text_xy, fontsize=8.4, color=col,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col,
                                  lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.8),
                        zorder=16)

    mv = [p["move_speed_kmh"] for p in phases_meta
          if p["move_speed_kmh"] == p["move_speed_kmh"]]
    ax.annotate("All cells propagate consistently S / SE\n(~%.0f-%.0f km/h)"
                % (min(mv), max(mv)), xy=(74, -128), xytext=(50, -144), fontsize=8.6,
                color="#123f5a", ha="center",
                bbox=dict(boxstyle="round,pad=0.24", fc="#eef7f6", ec="#41b6c4", lw=0.9),
                zorder=16)

    ax.set_xlim(-78, 108)
    ax.set_ylim(-152, 72)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km, cw90)", fontsize=10.4)
    ax.set_ylabel("y (km, cw90)", fontsize=10.4)
    ax.set_title("(a) Multi-cell horizontal distribution and true motion tracks: "
                 "all cells advance consistently SE", fontsize=11.0, loc="left")
    handles = [Line2D([0], [0], marker="o", ls="none", ms=7, color=c, label=l)
               for c, l in zip(EC.PH_COLS, ph_lbls)]
    handles.append(Line2D([0], [0], marker="*", ls="none", ms=10, color="#e31a1c",
                          label="GP65 array"))
    ax.legend(handles=handles, fontsize=8.2, loc="lower left", frameon=True,
              facecolor="white", framealpha=0.93, edgecolor="#cccccc")
    EC.despine(ax)
    EC.grid(ax)

    # ---------- (b) four-phase vertical distribution P(z) -------------------
    axb = fig.add_subplot(gs[0, 1])
    zb = np.arange(0.5, 7.5, 0.25)
    zc = 0.5 * (zb[:-1] + zb[1:])
    axb.axvspan(3.0, 4.5, color="#f4c77b", alpha=0.28, lw=0)
    hmax = 0.0
    curves = []
    for (p, ta, tb, _, _), col, lw in zip(EC.PH, EC.PH_COLS, [1.8, 2.6, 2.8, 2.0]):
        m = (t >= EC.ts(ta)) & (t < EC.ts(tb))
        h, _ = np.histogram(E["z"][m], bins=zb, density=True)
        curves.append((p, col, lw, h))
        hmax = max(hmax, float(h.max()))
    for p, col, lw, h in curves:
        axb.plot(zc, h, "-", lw=lw, color=col, label=p)
    axb.set_xlim(0.5, 7.4)
    axb.set_ylim(0, hmax * 1.18)
    axb.text(3.75, hmax * 0.99, "P3 lower-level tail\n3.0-4.5 km", ha="center",
             fontsize=8.4, color="#9a6700")
    axb.set_xlabel("Reconstruction height $z$ (km)", fontsize=10.2)
    axb.set_ylabel("Probability density P(z) (1/km)", fontsize=10.2)
    axb.set_title("(b) Vertical P(z): peak steady at 5.5-5.8 km; P3 lower tail thickens",
                  fontsize=10.2, loc="left")
    axb.legend(fontsize=8.6, ncol=2, loc="upper left", frameon=False)
    EC.despine(axb)
    EC.grid(axb)

    # ---------- (c) four-phase core metrics ---------------------------------
    axc = fig.add_subplot(gs[1, 1])
    x = np.arange(4)
    fl_rate = [p["flash_per_min"] for p in phases_meta]
    z_med = [p["z_med"] for p in phases_meta]
    axc.bar(x, fl_rate, width=0.48, color=EC.PH_COLS, edgecolor="#555555", lw=0.7,
            label="Flash rate (fl/min)")
    for i, v in enumerate(fl_rate):
        axc.text(i, v + max(fl_rate) * 0.02, f"{v:.0f}", ha="center", fontsize=9.2,
                 fontweight="bold", color="#222222")
    axc.set_xticks(x)
    axc.set_xticklabels(["P1\n(initiation)", "P2\n(intensif.)", "P3\n(burst)",
                         "P4\n(decay)"], fontsize=9.4)
    axc.set_ylabel("Flash rate (fl/min)", fontsize=10.2)
    axc.set_ylim(0, max(fl_rate) * 1.20)
    axc2 = axc.twinx()
    axc2.plot(x, z_med, "-o", ms=7, lw=2.3, color="#084081", label="Median altitude (km)")
    axc2.set_ylabel("Median altitude (km)", fontsize=10.2, color="#084081", labelpad=8)
    axc2.tick_params(axis="y", colors="#084081")
    axc2.set_ylim(4.0, 7.0)
    EC.despine(axc, keep=("left", "bottom"))
    EC.despine(axc2, keep=("right",))
    EC.grid(axc, "y")
    h1, l1 = axc.get_legend_handles_labels()
    h2, l2 = axc2.get_legend_handles_labels()
    axc.legend(h1 + h2, l1 + l2, fontsize=8.4, loc="upper left", frameon=True,
               facecolor="white", edgecolor="#dddddd")
    axc.set_title("(c) Phase metrics: flash rate jumps %.0f times, median altitude "
                  "nearly unchanged" % (fl_rate[2] / fl_rate[0]),
                  fontsize=10.5, loc="left")

    n_ev = len(E["t"])
    fig.suptitle("2026-08-19 storm: four-phase 3-D spatial distribution and multi-cell "
                 "evolution (%s \u00b7 n = %s cleaned events)\n"
                 "P1 is an isolated SW precursor cell (dissipates at 17:30); from 18:50 "
                 "the east main corridor spawns cells in turn, all advancing SE"
                 % (EC.DATASET_TAG, format(n_ev, ",")), fontsize=12.6, y=0.960)
    return EC.report("03_phase_3d_comparison.png", fig, dpi=230)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="01,03")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    os.makedirs(EC.FIG, exist_ok=True)
    if "01" in only:
        fig01()
    if "03" in only:
        fig03()


if __name__ == "__main__":
    main()
