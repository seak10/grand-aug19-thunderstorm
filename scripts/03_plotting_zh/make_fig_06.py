#!/usr/bin/env python3
"""图 06：按 4 个真实地理云区着色的精细散点时空图 + (ρ, z) 纵剖面 + 分云团 P(z)
（完整互补 + DU≥8 / V7 iter3 重算版）。

参考定稿脚本：aug19_storm_physics_20261206/make_fig6_cloud_clusters.py
  figures/06_storm_physical_sections_clusters.png
    (a) 按真实地理云区着色的 (t, ρ) 时空精细散点 + 左上 (x, y) 地理分区小图
    (b) P2 东侧主走廊 x≥0 的 (ρ, z) 纵剖面
    (c) P3 东侧主走廊 x≥0 的 (ρ, z) 纵剖面
    (d) 按云团拆分的 P(z)
  全部沿用已修好的无遮挡布局（独立顶部北京时轴、inset 不压主图标注）。

用法：MPLCONFIGDIR=/tmp/mplcache <python> make_fig_06.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storm_data as SD

PH = SD.PH

CM_SW = LinearSegmentedColormap.from_list("cm_sw", ["#fef0c7", "#f59e0b", "#b45309"])
CM_NEAR = LinearSegmentedColormap.from_list("cm_near", ["#ccfbf1", "#14b8a6", "#115e59"])
CM_MID = LinearSegmentedColormap.from_list("cm_mid", ["#e2e8f0", "#94a3b8", "#475569"])
CM_FAR = LinearSegmentedColormap.from_list("cm_far", ["#dbeafe", "#2563eb", "#0c2c84"])

COL_SW, COL_NEAR, COL_MID, COL_FAR = "#d97706", "#0f766e", "#64748b", "#1d4ed8"


def classify_regions(S):
    """按真实三维地理空间划分 4 个云区（与旧脚本阈值完全一致）：
    0 西南独立前驱单体 (x<0 & y<-15)
    1 东侧近场主核 (x>=0 & rho<45 km)
    2 东侧中距过渡/退散带 (x>=0 & 45<=rho<75 km)
    3 东南远场爆发带 (x>=0 & rho>=75 km)
    """
    x, y, rho = S["x"], S["y"], S["rho"]
    reg = np.full(len(x), -1, dtype=np.int8)
    reg[(x < 0.0) & (y < -15.0)] = 0
    reg[(x >= 0.0) & (rho < 45.0)] = 1
    reg[(x >= 0.0) & (rho >= 45.0) & (rho < 75.0)] = 2
    reg[(x >= 0.0) & (rho >= 75.0)] = 3
    return reg


def density_scatter_by_region(ax, xv, yv, reg, xb, yb, vmax, max_per_reg, s_base=2.2,
                              alpha=0.86, rng_seed=42, order=(2, 0, 3, 1)):
    rng = np.random.default_rng(rng_seed)
    cmaps = {0: CM_SW, 1: CM_NEAR, 2: CM_MID, 3: CM_FAR}
    for r_id in order:
        m = (reg == r_id) & (xv >= xb[0]) & (xv <= xb[-1]) & (yv >= yb[0]) & (yv <= yb[-1])
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        xx = xv[idx]; yy = yv[idx]
        H, _, _ = np.histogram2d(xx, yy, bins=[xb, yb])
        xi = np.clip(np.searchsorted(xb, xx, side="right") - 1, 0, H.shape[0] - 1)
        yi = np.clip(np.searchsorted(yb, yy, side="right") - 1, 0, H.shape[1] - 1)
        dens = np.log10(H[xi, yi] + 1.0)
        sel = rng.choice(len(idx), size=max_per_reg, replace=False) if len(idx) > max_per_reg else np.arange(len(idx))
        o = sel[np.argsort(dens[sel])]
        c_norm = np.clip(dens[o] / vmax, 0.0, 1.0)
        ax.scatter(xx[o], yy[o], c=c_norm, cmap=cmaps[r_id], vmin=0.0, vmax=1.0,
                   s=s_base if r_id != 2 else s_base * 0.85,
                   alpha=alpha if r_id != 2 else 0.55,
                   edgecolors="none", rasterized=True, zorder=3 + (1 if r_id in (0, 1, 3) else 0))


def main():
    SD.apply_style(10.2)
    S = SD.load_clean()
    reg = classify_regions(S)
    H = (S["t"] - SD.ts(SD.T_START)) / 3600.0
    rho, z, x, y = S["rho"], S["z"], S["x"], S["y"]
    t = S["t"]

    names = {0: "SW_precursor", 1: "East_near(<45)", 2: "East_mid(45-75)", 3: "SE_far(>=75)", -1: "Other"}
    print("=== Spatial Cluster Summary (%s → %s UTC) ===" % (SD.T_START[11:], SD.T_END[11:]))
    for k, nm in names.items():
        m = reg == k
        if m.sum() == 0:
            continue
        print("  %-16s: N=%6d (%5.1f%%), rho_med=%5.1f km, z_med=%4.2f km"
              % (nm, m.sum(), 100 * m.mean(), np.median(rho[m]), np.median(z[m])))
    p3_frac_far = None
    for p_name, ta, tb, _, _ in PH:
        mp = (t >= SD.ts(ta)) & (t < SD.ts(tb))
        parts = [f"{names[k]}:{100*(reg[mp]==k).mean():.1f}%" for k in (0, 1, 2, 3)]
        print(f"  {p_name} (N={int(mp.sum()):6d}): " + ", ".join(parts))
        if p_name == "P3":
            p3_frac_far = 100.0 * float((reg[mp] == 3).mean())

    rho_max_plot = 220.0
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.16, 1.0], width_ratios=[1.22, 1.22, 0.84],
                          left=0.060, right=0.968, top=0.812, bottom=0.070,
                          hspace=0.38, wspace=0.19)

    # ==================== (a) 分云区时空演化 (t, rho) ====================
    axa = fig.add_subplot(gs[0, :])
    tb = np.arange(0.0, 11.05, 3.0 / 60.0)
    rb = np.arange(0.0, rho_max_plot + 2.0, 1.5)
    density_scatter_by_region(axa, H, rho, reg, tb, rb, vmax=2.2, max_per_reg=22000,
                              s_base=2.6, alpha=0.86, rng_seed=21, order=(2, 0, 3, 1))
    axa.set_ylim(0, rho_max_plot)
    axa.set_xlim(0, 11)
    for _, a, _, _, _ in PH:
        xv = (SD.ts(a) - SD.ts(SD.T_START)) / 3600.0
        if 0 < xv < 11:
            axa.axvline(xv, ls="--", lw=0.95, color="#888888", alpha=0.85, zorder=6)
    axa.axhline(45, ls=":", lw=1.15, color=COL_NEAR, alpha=0.75, zorder=5)
    axa.axhline(75, ls=":", lw=1.15, color=COL_FAR, alpha=0.70, zorder=5)
    axa.text(10.88, 47.0, "45 km 近场核界", ha="right", va="bottom", fontsize=8.1, color=COL_NEAR,
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=8)
    axa.text(10.88, 77.0, "75 km 远场带界", ha="right", va="bottom", fontsize=8.1, color=COL_FAR,
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=8)
    for i, (n, a, b, _, _) in enumerate(PH):
        s_h = (SD.ts(a) - SD.ts(SD.T_START)) / 3600.0
        e_h = (SD.ts(b) - SD.ts(SD.T_START)) / 3600.0
        xc = 2.65 if i == 0 else (s_h + e_h) / 2.0
        axa.text(xc, rho_max_plot * 0.945, n, ha="center", va="center", fontsize=9.8, fontweight="bold",
                 color="#ffffff" if i == 2 else "#123f5a",
                 bbox=dict(boxstyle="round,pad=0.18", fc=SD.PH_COLS[i], ec="none"), zorder=10)

    yb_ann = rho_max_plot
    axa.annotate("西南独立前驱单体\n（与东侧主带不同方位）", xy=(2.25, 66), xytext=(2.50, yb_ann * 0.71),
                 fontsize=8.5, color="#b45309", fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#f59e0b", lw=0.8, alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=1.35), zorder=11)
    axa.annotate("东侧近场主核\n逼近至 ρ_min=%.1f km" % np.min(rho), xy=(7.05, 18), xytext=(7.95, 11),
                 fontsize=8.5, color=COL_NEAR, fontweight="bold", ha="left",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=COL_NEAR, lw=0.8, alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color=COL_NEAR, lw=1.35), zorder=11)
    axa.annotate("东南 80–120 km 远场核\nP3 集中爆发（占 P3 总量 %.0f%%）" % p3_frac_far,
                 xy=(6.85, 102), xytext=(7.72, 106), fontsize=8.6, color="#0c2c84", fontweight="bold",
                 ha="left",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=COL_FAR, lw=0.8, alpha=0.94),
                 arrowprops=dict(arrowstyle="-|>", color=COL_FAR, lw=1.4, connectionstyle="arc3,rad=0.10"),
                 zorder=11)

    th = np.arange(0, 11.01, 2)
    utc_lab = [SD.utcs(SD.ts(SD.T_START) + h * 3600) for h in th]
    bj_lab = [SD.bjs(SD.ts(SD.T_START) + h * 3600) for h in th]
    axa.set_xticks(th); axa.set_xticklabels(utc_lab, fontsize=9.3)
    axa.set_ylabel("水平距离 $\\rho$ (km)", fontsize=10.5)
    axa.set_xlabel("UTC 时间（2026-08-19 → 08-20）", fontsize=10.2)
    SD.despine(axa); SD.grid(axa, axis="x")

    axbj = fig.add_axes([0.060, 0.866, 0.908, 0.018])
    axbj.set_ylim(0, 1); axbj.set_xlim(0, 11)
    axbj.set_xticks(th); axbj.set_xticklabels(bj_lab, fontsize=9.1, color="#555555")
    axbj.set_yticks([])
    for sp in axbj.spines.values():
        sp.set_visible(False)
    axbj.xaxis.set_ticks_position("top")
    axbj.tick_params(axis="x", length=2.5, labelsize=9.1, colors="#555555", pad=1)
    axbj.set_ylabel("北京", fontsize=8.9, rotation=0, labelpad=15, va="center", color="#555555")

    axa.set_title("(a) 按真实地理云区着色的时空演化：西南前驱单体、东侧近场核与东南远场爆发带各自独立演化"
                  "（ρ 轴裁到 %.0f km，覆盖 %.1f%%）"
                  % (rho_max_plot, 100.0 * float((rho <= rho_max_plot).mean())),
                  fontsize=10.4, loc="left", pad=8)

    leg_elems = [
        Line2D([0], [0], marker="o", color="w", mfc=COL_SW, ms=6.5, label="西南独立前驱单体 (x<0)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_NEAR, ms=6.5, label="东侧近场主核 (x≥0, ρ<45 km)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_MID, ms=6.5, label="东侧中距过渡/退散 (45–75 km)"),
        Line2D([0], [0], marker="o", color="w", mfc=COL_FAR, ms=6.5, label="东南远场爆发带 (x≥0, ρ≥75 km)"),
    ]
    axa.legend(handles=leg_elems, loc="upper right", fontsize=8.0, frameon=True,
               facecolor="white", edgecolor="#cccccc", framealpha=0.95,
               handletextpad=0.35, borderpad=0.35)

    ax_in = axa.inset_axes([0.012, 0.28, 0.140, 0.59])
    xb_in = np.arange(-55, 110, 3.0); yb_in = np.arange(-145, 65, 3.0)
    density_scatter_by_region(ax_in, x, y, reg, xb_in, yb_in, vmax=2.6, max_per_reg=3500,
                              s_base=1.5, alpha=0.80, rng_seed=99, order=(2, 0, 3, 1))
    ang = np.linspace(0, 2 * np.pi, 180)
    ax_in.plot(S["cx"] + 45 * np.cos(ang), S["cy"] + 45 * np.sin(ang), ":", lw=0.85, color=COL_NEAR, alpha=0.8)
    ax_in.plot(S["cx"] + 75 * np.cos(ang), S["cy"] + 75 * np.sin(ang), ":", lw=0.85, color=COL_FAR, alpha=0.75)
    ax_in.axvline(0, ls="--", lw=0.65, color="#999999", alpha=0.7)
    ax_in.plot([S["cx"]], [S["cy"]], "*", ms=6.5, color="#e31a1c", mec="white", mew=0.4, zorder=10)
    ax_in.set_xlim(-52, 108); ax_in.set_ylim(-142, 62); ax_in.set_aspect("equal")
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_color("#aaaaaa"); sp.set_linewidth(0.8)
    ax_in.set_title("地理分区对照 (x, y)", fontsize=7.9, color="#222222", pad=3.0)
    ax_in.text(-46, -125, "西南\n前驱", fontsize=6.9, color="#b45309", fontweight="bold")
    ax_in.text(52, 24, "东侧\n近场", fontsize=6.9, color=COL_NEAR, fontweight="bold")
    ax_in.text(62, -55, "东南\n远场", fontsize=6.9, color="#0c2c84", fontweight="bold")

    # ==================== (b)(c) 东侧主走廊 (x>=0) 纵剖面 (rho, z) ====================
    rb2 = np.arange(0.0, 152.0, 1.5)
    zb2 = np.arange(1.0, 7.45, 0.10)
    med2 = float(np.median(z[(t >= SD.ts("2026-08-19T19:00")) & (t < SD.ts("2026-08-19T21:40")) &
                             (reg == 1) & (rho >= 20)]))
    med3 = float(np.median(z[(t >= SD.ts("2026-08-19T21:40")) & (t < SD.ts("2026-08-19T22:40")) &
                             (reg == 1) & (rho >= 20)]))
    panes = []
    for k, (ta, tb_s, ttl) in enumerate([
            ("2026-08-19T19:00", "2026-08-19T21:40",
             "(b) P2 东侧主走廊纵剖面 (x≥0)：主体集中在 20–60 km 高空主层"),
            ("2026-08-19T21:40", "2026-08-19T22:40",
             "(c) P3 东侧主走廊纵剖面 (x≥0)：近场核高度未降，东南 80–120 km 新爆低核")]):
        ax = fig.add_subplot(gs[1, k])
        m_east = (t >= SD.ts(ta)) & (t < SD.ts(tb_s)) & (x >= 0.0)
        density_scatter_by_region(ax, rho[m_east], z[m_east], reg[m_east], rb2, zb2,
                                  vmax=2.2, max_per_reg=15000, s_base=2.8, alpha=0.86,
                                  rng_seed=30 + k, order=(2, 3, 1))
        cs, zs = [], []
        for lo_ in np.arange(0, 150, 6):
            mm = m_east & (rho >= lo_) & (rho < lo_ + 6)
            if mm.sum() >= 50:
                cs.append(lo_ + 3); zs.append(float(np.median(z[mm])))
            else:
                cs.append(np.nan); zs.append(np.nan)
        ax.plot(cs, zs, "-", lw=2.3, color="#ea580c", zorder=10, label="东侧主走廊 $z$ 中位")
        ax.axhline(5.65, ls="--", lw=1.25, color="#333333", alpha=0.75, zorder=6)
        ax.axvline(45, ls=":", lw=1.05, color=COL_NEAR, alpha=0.65, zorder=5)
        ax.axvline(75, ls=":", lw=1.05, color=COL_FAR, alpha=0.65, zorder=5)
        ax.text(147, 5.82, "主起始层 5.65 km", ha="right", fontsize=8.0, color="#222222",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84), zorder=12)
        ax.set_ylim(1.0, 7.4); ax.set_xlim(0, 150)
        ax.set_xlabel("水平距离 $\\rho$ (km，仅东侧主走廊 $x \\geq 0$)", fontsize=9.8)
        if k == 0:
            ax.set_ylabel("重建高度 $z$ (km)", fontsize=10.3)
        else:
            ax.tick_params(labelleft=False)
        SD.despine(ax); SD.grid(ax, axis="y")
        ax.legend(fontsize=8.2, loc="upper right", framealpha=0.94)
        ax.set_title(ttl, fontsize=9.6, loc="left", pad=6)
        panes.append(ax)

    panes[0].add_patch(plt.Rectangle((18, 4.4), 27, 2.3, fill=False, ec=COL_NEAR, ls="--", lw=1.4, zorder=11))
    panes[0].text(20, 3.92, "P2 近场主核 (~%.1f km)" % med2, fontsize=8.1, color=COL_NEAR, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.86), zorder=12)
    panes[1].add_patch(plt.Rectangle((12, 4.4), 33, 2.3, fill=False, ec=COL_NEAR, ls="--", lw=1.4, zorder=11))
    panes[1].text(12.5, 3.92, "P3 近场核高度不变 (~%.1f km)" % med3, fontsize=8.0, color=COL_NEAR,
                  fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                  zorder=12)
    panes[1].add_patch(plt.Rectangle((78, 2.4), 44, 3.4, fill=False, ec=COL_FAR, ls="--", lw=1.5, zorder=11))
    panes[1].text(80, 1.98, "东南 80–120 km 新爆发低核", fontsize=8.1, color="#0c2c84", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88), zorder=12)

    # ==================== (d) 分云团 P(z) ====================
    axd = fig.add_subplot(gs[1, 2])
    axd.sharey(panes[0])
    bins = np.arange(1.0, 7.45, 0.2)
    ctr = bins[:-1] + np.diff(bins) / 2.0

    def plot_pz(mask, lab, col, ls, lw, alpha=1.0):
        h, _ = np.histogram(z[mask], bins=bins, density=True)
        zmed = float(np.median(z[mask]))
        axd.plot(h, ctr, ls=ls, lw=lw, color=col, alpha=alpha, label=f"{lab} ({zmed:.2f} km)")

    mP1 = (t >= SD.ts(PH[0][1])) & (t < SD.ts(PH[0][2]))
    mP2 = (t >= SD.ts(PH[1][1])) & (t < SD.ts(PH[1][2]))
    mP3 = (t >= SD.ts(PH[2][1])) & (t < SD.ts(PH[2][2]))
    plot_pz(mP2 & (reg == 1) & (rho >= 20), "P2 东侧近场核 (20–45 km)", "#14b8a6", "--", 2.4)
    plot_pz(mP3 & (reg == 1) & (rho >= 20), "P3 东侧近场核 (20–45 km)", "#0f766e", "-", 2.6)
    plot_pz(mP3 & (reg == 3) & (rho <= 135), "P3 东南远场核 (75–135 km)", COL_FAR, "-", 2.7)
    plot_pz(mP1 & (reg == 0), "P1 西南前驱核", COL_SW, ":", 2.1, alpha=0.92)

    axd.axhline(5.65, ls="--", lw=1.1, color="#444444", alpha=0.65)
    hh = [np.histogram(z[m], bins=bins, density=True)[0].max() for m in
          (mP2 & (reg == 1) & (rho >= 20), mP3 & (reg == 1) & (rho >= 20),
           mP3 & (reg == 3) & (rho <= 135), mP1 & (reg == 0)) if m.sum() > 10]
    hmax = max(hh) if hh else 0.7
    axd.set_xlabel("高度概率密度 $P(z)$  (1/km)", fontsize=9.8)
    axd.set_xlim(0, hmax * 1.35)
    axd.tick_params(labelleft=False)
    SD.despine(axd); SD.grid(axd, axis="x")
    axd.legend(fontsize=7.7, loc="lower right", frameon=True, facecolor="white",
               edgecolor="#cccccc", framealpha=0.95)
    axd.set_title("(d) 按真实云团拆分高度 P(z)：\n近场核几乎重合，变低来自东南远场核", fontsize=9.5, loc="left", pad=6)

    fig.suptitle("2026-08-19 雷暴分云区三维时空演化：区分西南前驱、东侧近场核与东南远场爆发带\n"
                 "%s：n = %s 清洗事例 · χ²<5 · n$_{du}$≥8" % (SD.DATASET_TAG, format(len(t), ",")),
                 fontsize=12.8, y=0.972)
    return SD.report("06_storm_physical_sections_clusters.png", fig, dpi=230)


if __name__ == "__main__":
    main()
