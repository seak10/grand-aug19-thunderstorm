#!/usr/bin/env python3
"""Figure 06 of the ENGLISH (GRAND-facing) figure set.

English reproduction of scheme 1 ("make_opt1") of the Chinese reference
`make_fig_06_opt1_opt2.py`, without the scheme prefix in the title.

Content
-------
(a1) horizontal distance rho(t) density, coloured by the FOUR real geographic
     cloud regions;
(a2) a thin approach-azimuth strip sharing the same time axis, with compass
     bearing 0 deg = N at the top and 225 deg = SW at the bottom
     (0 deg N / 45 deg NE / 90 deg E / 135 deg SE / 180 deg S / 225 deg SW);
     a small (x, y) geographic inset in the empty upper-left corner of (a1);
(b)  P2 east-corridor vertical section (x >= 0);
(c)  P3 east-corridor vertical section (x >= 0, new low core at 80-120 km SE);
(d)  per-cloud-region P(z), showing that the altitude drop comes from the new
     SE far-field core and not from a lowering of the near-field core.

Everything comes from the cached products exposed by `en_common`; the file
contains no CJK character.

Usage:
    MPLCONFIGDIR=/tmp/mplcache <python> make_en_06.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_common as EC

PH = EC.PH
COL_SW, COL_NEAR, COL_MID, COL_FAR = EC.COL_SW, EC.COL_NEAR, EC.COL_MID, EC.COL_FAR
Z_MAIN = 5.65          # main initiation layer, km (part2_summary core z0_med)


# --------------------------------------------------------------- subpanels ---
def add_bottom_bcd(fig, gs_row, S, reg):
    """Reuse the reference lower row: (b)(c) vertical sections and (d) P(z)."""
    t, rho, z, x = S["t"], S["rho"], S["z"], S["x"]
    rb2 = np.arange(0.0, 152.0, 1.5)
    zb2 = np.arange(1.0, 7.45, 0.10)
    med2 = float(np.median(z[(t >= EC.ts("2026-08-19T19:00")) &
                            (t < EC.ts("2026-08-19T21:40")) & (reg == 1) & (rho >= 20)]))
    med3 = float(np.median(z[(t >= EC.ts("2026-08-19T21:40")) &
                            (t < EC.ts("2026-08-19T22:40")) & (reg == 1) & (rho >= 20)]))
    panes = []
    for k, (ta, tb_s, ttl) in enumerate([
            ("2026-08-19T19:00", "2026-08-19T21:40",
             "(b) P2 east corridor (x $\\geq$ 0):\nmain body at 20-60 km, ~5.7 km altitude"),
            ("2026-08-19T21:40", "2026-08-19T22:40",
             "(c) P3 east corridor (x $\\geq$ 0):\nnear-field steady; low core bursts 80-120 km SE")]):
        ax = fig.add_subplot(gs_row[k])
        m_east = (t >= EC.ts(ta)) & (t < EC.ts(tb_s)) & (x >= 0.0)
        EC.density_scatter_by_region(ax, rho[m_east], z[m_east], reg[m_east], rb2, zb2,
                                     vmax=2.2, max_per_reg=15000, s_base=2.8, alpha=0.86,
                                     rng_seed=30 + k, order=(2, 3, 1))
        cs, zs = [], []
        for lo_ in np.arange(0, 150, 6):
            mm = m_east & (rho >= lo_) & (rho < lo_ + 6)
            if mm.sum() >= 50:
                cs.append(lo_ + 3)
                zs.append(float(np.median(z[mm])))
            else:
                cs.append(np.nan)
                zs.append(np.nan)
        ax.plot(cs, zs, "-", lw=2.3, color="#ea580c", zorder=10,
                label="East corridor median $z$")
        ax.axhline(Z_MAIN, ls="--", lw=1.25, color="#333333", alpha=0.75, zorder=6)
        ax.axvline(45, ls=":", lw=1.05, color=COL_NEAR, alpha=0.65, zorder=5)
        ax.axvline(75, ls=":", lw=1.05, color=COL_FAR, alpha=0.65, zorder=5)
        ax.text(147, 5.82, "main initiation layer %.2f km" % Z_MAIN, ha="right",
                fontsize=8.0, color="#222222",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                zorder=12)
        ax.set_ylim(1.0, 7.4)
        ax.set_xlim(0, 150)
        ax.set_xlabel("Horizontal distance $\\rho$ (km, east corridor $x \\geq 0$ only)",
                      fontsize=9.8)
        if k == 0:
            ax.set_ylabel("Reconstruction height $z$ (km)", fontsize=10.3)
        else:
            ax.tick_params(labelleft=False)
        EC.despine(ax)
        EC.grid(ax, axis="y")
        ax.legend(fontsize=8.2, loc="upper right", framealpha=0.94)
        ax.set_title(ttl, fontsize=9.6, loc="left", pad=6)
        panes.append(ax)

    panes[0].add_patch(plt.Rectangle((18, 4.4), 27, 2.3, fill=False, ec=COL_NEAR,
                                     ls="--", lw=1.4, zorder=11))
    panes[0].text(20, 3.92, "P2 near-field main core (~%.1f km)" % med2, fontsize=8.1,
                  color=COL_NEAR, fontweight="bold", zorder=12,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.86))
    panes[1].add_patch(plt.Rectangle((12, 4.4), 33, 2.3, fill=False, ec=COL_NEAR,
                                     ls="--", lw=1.4, zorder=11))
    panes[1].text(12.5, 3.92, "P3 near-field core altitude unchanged (~%.1f km)" % med3,
                  fontsize=8.0, color=COL_NEAR, fontweight="bold", zorder=12,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))
    panes[1].add_patch(plt.Rectangle((78, 2.4), 44, 3.4, fill=False, ec=COL_FAR,
                                     ls="--", lw=1.5, zorder=11))
    panes[1].text(80, 1.98, "new low core bursting at 80-120 km SE", fontsize=8.1,
                  color="#0c2c84", fontweight="bold", zorder=12,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

    axd = fig.add_subplot(gs_row[2])
    axd.sharey(panes[0])
    bins = np.arange(1.0, 7.45, 0.2)
    ctr = bins[:-1] + np.diff(bins) / 2.0

    def plot_pz(mask, lab, col, ls, lw, alpha=1.0):
        h, _ = np.histogram(z[mask], bins=bins, density=True)
        zmed = float(np.median(z[mask]))
        axd.plot(h, ctr, ls=ls, lw=lw, color=col, alpha=alpha,
                 label="%s (%.2f km)" % (lab, zmed))

    mP1 = (t >= EC.ts(PH[0][1])) & (t < EC.ts(PH[0][2]))
    mP2 = (t >= EC.ts(PH[1][1])) & (t < EC.ts(PH[1][2]))
    mP3 = (t >= EC.ts(PH[2][1])) & (t < EC.ts(PH[2][2]))
    plot_pz(mP2 & (reg == 1) & (rho >= 20), "P2 east near-field core (20-45 km)",
            "#14b8a6", "--", 2.4)
    plot_pz(mP3 & (reg == 1) & (rho >= 20), "P3 east near-field core (20-45 km)",
            "#0f766e", "-", 2.6)
    plot_pz(mP3 & (reg == 3) & (rho <= 135), "P3 SE far-field core (75-135 km)",
            COL_FAR, "-", 2.7)
    plot_pz(mP1 & (reg == 0), "P1 SW precursor core", COL_SW, ":", 2.1, alpha=0.92)

    axd.axhline(Z_MAIN, ls="--", lw=1.1, color="#444444", alpha=0.65)
    hh = [np.histogram(z[m], bins=bins, density=True)[0].max() for m in
          (mP2 & (reg == 1) & (rho >= 20), mP3 & (reg == 1) & (rho >= 20),
           mP3 & (reg == 3) & (rho <= 135), mP1 & (reg == 0)) if m.sum() > 10]
    hmax = max(hh) if hh else 0.7
    axd.set_xlabel("Height probability density $P(z)$  (1/km)", fontsize=9.8)
    axd.set_xlim(0, hmax * 1.35)
    axd.tick_params(labelleft=False)
    EC.despine(axd)
    EC.grid(axd, axis="x")
    axd.legend(fontsize=7.7, loc="lower right", frameon=True, facecolor="white",
               edgecolor="#cccccc", framealpha=0.95)
    axd.set_title("(d) Altitude P(z) by cloud region:\nnear-field identical; SE core lower",
                  fontsize=9.4, loc="left", pad=6)


def add_xy_inset(ax_parent, rect, S, reg):
    ax_in = ax_parent.inset_axes(rect)
    xb_in = np.arange(-55, 110, 3.0)
    yb_in = np.arange(-145, 65, 3.0)
    EC.density_scatter_by_region(ax_in, S["x"], S["y"], reg, xb_in, yb_in, vmax=2.6,
                                 max_per_reg=3500, s_base=1.5, alpha=0.80, rng_seed=99,
                                 order=(2, 0, 3, 1))
    ang = np.linspace(0, 2 * np.pi, 180)
    ax_in.plot(S["cx"] + 45 * np.cos(ang), S["cy"] + 45 * np.sin(ang), ":", lw=0.85,
               color=COL_NEAR, alpha=0.8)
    ax_in.plot(S["cx"] + 75 * np.cos(ang), S["cy"] + 75 * np.sin(ang), ":", lw=0.85,
               color=COL_FAR, alpha=0.75)
    ax_in.axvline(0, ls="--", lw=0.65, color="#999999", alpha=0.7)
    ax_in.axhline(0, ls="--", lw=0.60, color="#e31a1c", alpha=0.45)
    ax_in.plot([S["cx"]], [S["cy"]], "*", ms=6.5, color="#e31a1c", mec="white", mew=0.4,
               zorder=10)
    ax_in.set_xlim(-52, 108)
    ax_in.set_ylim(-142, 62)
    ax_in.set_aspect("equal")
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_color("#aaaaaa")
        sp.set_linewidth(0.8)
    ax_in.set_title("Geographic context (x, y)", fontsize=7.8, color="#222222", pad=2.5)
    ax_in.text(-46, -125, "SW\nprecursor", fontsize=6.7, color="#b45309",
               fontweight="bold")
    ax_in.text(52, 24, "east\nnear-field", fontsize=6.7, color=COL_NEAR,
               fontweight="bold")
    ax_in.text(62, -55, "SE\nfar-field", fontsize=6.7, color="#0c2c84",
               fontweight="bold")


# ================================ figure 06 ================================
def make_fig06(S, reg, H, p3_frac_far):
    rho, x, y, t = S["rho"], S["x"], S["y"], S["t"]
    # map bearing: +y = N (0 deg), +x = E (90 deg), -y = S (180 deg), -x = W (270 deg)
    bearing = np.degrees(np.arctan2(x - S["cx"], y - S["cy"])) % 360.0

    fig = plt.figure(figsize=(16.0, 11.8))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.48, 1.0], left=0.072,
                                right=0.968, top=0.832, bottom=0.062, hspace=0.28)
    gs_top = gs_outer[0].subgridspec(2, 1, height_ratios=[1.0, 0.50], hspace=0.07)
    gs_bot = gs_outer[1].subgridspec(1, 3, width_ratios=[1.22, 1.22, 0.84], wspace=0.19)

    axa = fig.add_subplot(gs_top[0])
    axz = fig.add_subplot(gs_top[1], sharex=axa)

    rho_max_plot = 220.0
    tb = np.arange(0.0, 11.05, 3.0 / 60.0)
    rb = np.arange(0.0, rho_max_plot + 2.0, 1.5)
    EC.density_scatter_by_region(axa, H, rho, reg, tb, rb, vmax=2.2, max_per_reg=22000,
                                 s_base=2.5, alpha=0.86, rng_seed=21, order=(2, 0, 3, 1))
    axa.set_ylim(0, rho_max_plot)
    axa.set_xlim(0, 11)
    axa.axhline(45, ls=":", lw=1.1, color=COL_NEAR, alpha=0.75, zorder=5)
    axa.axhline(75, ls=":", lw=1.1, color=COL_FAR, alpha=0.70, zorder=5)
    axa.text(10.88, 47.0, "45 km near-field core boundary", ha="right", va="bottom",
             fontsize=7.9, color=COL_NEAR, zorder=8,
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
    axa.text(10.88, 77.0, "75 km far-field band boundary", ha="right", va="bottom",
             fontsize=7.9, color=COL_FAR, zorder=8,
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))

    for i, (n, a, b, _, _) in enumerate(PH):
        s_h = (EC.ts(a) - EC.ts(EC.T_START)) / 3600.0
        e_h = (EC.ts(b) - EC.ts(EC.T_START)) / 3600.0
        if 0 < s_h < 11:
            axa.axvline(s_h, ls="--", lw=0.95, color="#888888", alpha=0.85, zorder=6)
            axz.axvline(s_h, ls="--", lw=0.95, color="#888888", alpha=0.85, zorder=6)
        xc = 2.65 if i == 0 else (s_h + e_h) / 2.0
        axa.text(xc, rho_max_plot * 0.935, n, ha="center", va="center", fontsize=9.6,
                 fontweight="bold",
                 color="#ffffff" if i == 2 else "#123f5a",
                 bbox=dict(boxstyle="round,pad=0.17", fc=EC.PH_COLS[i], ec="none"),
                 zorder=10)

    axa.annotate("isolated SW precursor cell", xy=(2.25, 66), xytext=(2.55, 145),
                 fontsize=8.3, color="#b45309", fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#f59e0b", lw=0.75,
                           alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=1.3), zorder=11)
    axa.annotate("east near-field main core\napproaches to %.1f km" % np.min(rho),
                 xy=(7.05, 18), xytext=(7.95, 12), fontsize=8.3, color=COL_NEAR,
                 fontweight="bold", ha="left",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_NEAR, lw=0.75,
                           alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color=COL_NEAR, lw=1.3), zorder=11)
    axa.annotate("SE 80-120 km far-field core\nbursts concentrated in P3 (%.0f%% of phase)"
                 % p3_frac_far, xy=(6.85, 102), xytext=(7.75, 108), fontsize=8.4,
                 color="#0c2c84", fontweight="bold", ha="left",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_FAR, lw=0.75,
                           alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color=COL_FAR, lw=1.35,
                                 connectionstyle="arc3,rad=0.10"), zorder=11)

    axa.set_ylabel("Horizontal distance $\\rho$ (km)", fontsize=10.3)
    axa.tick_params(labelbottom=False)
    EC.despine(axa)
    EC.grid(axa, axis="x")
    axa.set_title("(a1) horizontal distance $\\rho(t)$ and (a2) approach azimuth "
                  "(shared time axis, same colour = same cloud region)",
                  fontsize=10.5, loc="left", pad=8)

    leg_elems = [
        Line2D([0], [0], marker="o", color="w", mfc=COL_SW, ms=6.2,
               label="SW precursor (x<0)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_NEAR, ms=6.2,
               label="East near-field ($\\rho$<45 km)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_MID, ms=6.2,
               label="East mid-range (45-75 km)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_FAR, ms=6.2,
               label="SE far-field ($\\rho \\geq$75 km)"),
    ]
    axa.legend(handles=leg_elems, loc="upper right", fontsize=7.9, frameon=True,
               facecolor="white", edgecolor="#cccccc", framealpha=0.95,
               handletextpad=0.32, borderpad=0.32)

    add_xy_inset(axa, [0.010, 0.20, 0.135, 0.66], S, reg)

    # ---- (a2) approach-azimuth strip: 0 deg = N on top, 225 deg = SW below ----
    ab = np.arange(0.0, 255.0, 2.5)
    EC.density_scatter_by_region(axz, H, bearing, reg, tb, ab, vmax=2.1, max_per_reg=22000,
                                 s_base=2.2, alpha=0.84, rng_seed=27, order=(2, 0, 3, 1))
    axz.set_ylim(245, 0)                     # N at the top, S / SW at the bottom
    axz.set_yticks([0, 45, 90, 135, 180, 225])
    axz.set_yticklabels(["0\u00b0 N", "45\u00b0 NE", "90\u00b0 E",
                         "135\u00b0 SE", "180\u00b0 S", "225\u00b0 SW"], fontsize=8.6)
    for yref in (45, 90, 135, 180, 225):
        axz.axhline(yref, ls=":", lw=0.7, color="#bbbbbb", alpha=0.75, zorder=1)
    axz.text(2.45, 222, "P1 isolated SW approach (~200\u00b0)", fontsize=8.0,
             color="#b45309", fontweight="bold", va="center", zorder=9,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    axz.annotate("P2 -> P3 near field sweeps from NE through E to ESE", xy=(5.6, 85),
                 xytext=(2.85, 52), fontsize=8.1, color=COL_NEAR, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COL_NEAR, lw=0.65,
                           alpha=0.90),
                 arrowprops=dict(arrowstyle="-|>", color=COL_NEAR, lw=1.2), zorder=10)
    axz.text(7.72, 162, "far-field core steady at 145-165\u00b0 SE", fontsize=8.1,
             color="#0c2c84", fontweight="bold", zorder=9,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    th = np.arange(0, 11.01, 2)
    utc_lab = [EC.utcs(EC.ts(EC.T_START) + h * 3600) for h in th]
    bj_lab = [EC.bjs(EC.ts(EC.T_START) + h * 3600) for h in th]
    axz.set_xticks(th)
    axz.set_xticklabels(utc_lab, fontsize=9.3)
    axz.set_xlabel("UTC time (2026-08-19 \u2192 08-20)", fontsize=10.1)
    axz.set_ylabel("Approach azimuth", fontsize=10.0)
    EC.despine(axz)
    EC.grid(axz, axis="x")

    axbj = fig.add_axes([0.072, 0.880, 0.896, 0.017])
    axbj.set_ylim(0, 1)
    axbj.set_xlim(0, 11)
    axbj.set_xticks(th)
    axbj.set_xticklabels(bj_lab, fontsize=9.1, color="#555555")
    axbj.set_yticks([])
    for sp in axbj.spines.values():
        sp.set_visible(False)
    axbj.xaxis.set_ticks_position("top")
    axbj.tick_params(axis="x", length=2.5, labelsize=9.1, colors="#555555", pad=1)
    axbj.set_ylabel("UTC+8", fontsize=8.9, rotation=0, labelpad=15, va="center",
                    color="#555555")

    add_bottom_bcd(fig, gs_bot, S, reg)

    fig.suptitle("2026-08-19 storm by cloud region: joint horizontal distance $\\rho(t)$ "
                 "+ approach-azimuth tracks with east-corridor sections\n"
                 "%s: n = %s cleaned events \u00b7 $\\chi^2$<5 \u00b7 "
                 "n$_{du}$ $\\geq$ 8" % (EC.DATASET_TAG, format(len(t), ",")),
                 fontsize=12.8, y=0.973)
    return EC.report("06_storm_physical_sections_clusters.png", fig, dpi=230)


def main():
    EC.apply_style(10.2)
    S = EC.load_clean()
    reg = EC.classify_regions(S)
    H = (S["t"] - EC.ts(EC.T_START)) / 3600.0
    mp3 = (S["t"] >= EC.ts(PH[2][1])) & (S["t"] < EC.ts(PH[2][2]))
    p3_frac_far = 100.0 * float((reg[mp3] == 3).mean())
    make_fig06(S, reg, H, p3_frac_far)


if __name__ == "__main__":
    main()
