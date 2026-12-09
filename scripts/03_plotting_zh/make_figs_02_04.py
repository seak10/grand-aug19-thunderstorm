#!/usr/bin/env python3
"""图 02 + 图 04（完整互补 + DU≥8 / V7 iter3 重算版）。

参考定稿脚本：aug19_storm_physics_20261206/make_presentation_figures.py
  fig1  → figures/02_storm_evolution_phases.png   （4 行生命史 + 顶部北京时间轴 + 底部 UTC 轴）
  fig4  → figures/04_representative_flashes_lofar_style.png
          （LOFAR 同款四联图；保留自适应橙色视线箭头修复：
            L_los = 0.28 * span_xy, annotation_clip=False）

图 04 闪电选择口径（与 probe_rep_flash_points.py --strict 完全一致，保证新旧可比）：
  近场高质量：rho < 35 km、chi2 < 5、n_du >= 8、1.5 <= z <= 7.2 km
  时间窗 = 目标时刻 [−1.0 s, +2.0 s]；聚类 dt <= 0.4 s & 5 km；
  在窗内取 |t0 − 目标| <= 2 s 且 N >= 20 的最大簇。

用法：MPLCONFIGDIR=/tmp/mplcache <python> make_figs_02_04.py [--only 02,04]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storm_data as SD

RES, FIG, CACHE = SD.RES, SD.FIG, SD.CACHE
C = SD.C
TIME = SD.TIME
PH = SD.PH

REP_TARGETS = SD.REP_TARGETS


# ============================ 图 02 ============================
def fig02():
    SD.apply_style(10.5)
    tl = SD.load_json("part1_storm_evolution.json")["timeline"]
    ph = SD.load_json("phases.json")
    t0 = SD.ts(tl[0]["utc"])
    H = np.array([(SD.ts(r["utc"]) - t0) / 3600.0 for r in tl])
    rate = np.array([r["rate_per_min"] for r in tl], float)
    fl = np.array([r["flash_per_min"] for r in tl], float)
    rho = np.array([r["rho_med"] for r in tl], float)
    z10 = np.array([r["z_p10"] for r in tl], float)
    z50 = np.array([r["z_med"] for r in tl], float)
    z90 = np.array([r["z_p90"] for r in tl], float)
    ar = np.array([r["area90_km2"] for r in tl], float)
    phs = [((SD.ts(p["utc_start"]) - t0) / 3600.0, (SD.ts(p["utc_end"]) - t0) / 3600.0, p) for p in ph]

    fig = plt.figure(figsize=(13.4, 11.6))
    gs1 = fig.add_gridspec(6, 1, height_ratios=[0.06, 0.05, 1, 1, 1, 1], hspace=0.28,
                           left=0.088, right=0.912, top=0.868, bottom=0.078)
    axb = fig.add_subplot(gs1[0]); axbj = fig.add_subplot(gs1[1])
    axes = [fig.add_subplot(gs1[i]) for i in (2, 3, 4, 5)]
    for _a in axes[1:]:
        _a.sharex(axes[0])
    for i, (s, e, p) in enumerate(phs):
        axb.axvspan(s, e, color=SD.PH_COLS[i], alpha=0.9, lw=0)
        axb.text((s + e) / 2, 0.5, p["phase"].split()[0], ha="center", va="center", fontsize=10.2,
                 fontweight="bold", color=("#ffffff" if i == 2 else ("#123f5a" if i < 3 else "#7a4a00")))
        for ax in axes:
            ax.axvspan(s, e, color=SD.PH_COLS[i], alpha=0.26, lw=0, zorder=0)
    axb.set_xlim(H[0], H[-1]); axb.set_yticks([]); axb.set_xticks([])
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.set_ylabel("阶段", fontsize=9.4, rotation=0, labelpad=16, va="center")

    tickh = np.arange(0, H[-1] + 0.01, 2)
    utc_lab = [SD.utcs(t0 + h * 3600) for h in tickh]
    bj_lab = [SD.bjs(t0 + h * 3600) for h in tickh]
    axbj.set_xlim(H[0], H[-1]); axbj.set_yticks([])
    axbj.set_xticks(tickh); axbj.set_xticklabels(bj_lab, fontsize=9.0, color="#555555")
    axbj.tick_params(axis="x", length=2)
    for sp in ("top", "right", "left"):
        axbj.spines[sp].set_visible(False)
    axbj.set_ylabel("北京", fontsize=9.0, rotation=0, labelpad=16, va="center", color="#555555")
    axbj.set_title("上排 = 北京时间 (UTC+8)", fontsize=8.6, loc="right", color="#555555", pad=1)

    # (1) 脉冲率 + 闪电频次
    a = axes[0]
    a.plot(H, rate, "-", lw=1.9, color=C["line"])
    a.set_ylabel("脉冲率\n(events/min)", fontsize=10.4)
    a.set_ylim(0, np.nanmax(rate) * 1.24)
    SD.despine(a); SD.grid(a, "y")
    a2 = a.twinx()
    a2.fill_between(H, 0, fl, color=C["p2"], alpha=0.42, lw=0)
    a2.plot(H, fl, "-", lw=1.9, color="#1f9e89")
    a2.set_ylabel("闪电频次\n(flashes/min)", fontsize=10.4, color="#1f7a6a")
    a2.tick_params(axis="y", colors="#1f7a6a"); a2.set_ylim(0, np.nanmax(fl) * 1.30)
    for sp in ("top", "left"):
        a2.spines[sp].set_visible(False)
    ipk = int(np.nanargmax(fl)); irate = int(np.nanargmax(rate))
    a2.annotate("%s UTC 峰值 %.0f fl/min\n（北京 %s；脉冲率 %.0f/min）"
                % (SD.utcs(t0 + H[ipk] * 3600), fl[ipk],
                   SD.bjs(t0 + H[ipk] * 3600), rate[irate]),
                xy=(H[ipk], fl[ipk]), xytext=(H[ipk] - 4.6, fl[ipk] * 0.60), fontsize=9.2,
                color="#c2410c", arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.6,
                                                 connectionstyle="arc3,rad=-0.18"))
    a.text(0.008, 0.965, "(1) 活动强度：%s UTC 脉冲率约 %s/min、闪电频次 %s/min（P3 近远双核爆发）"
           % (SD.utcs(t0 + H[ipk] * 3600), format(int(rate[irate]), ","), format(int(fl[ipk]), ",")),
           transform=a.transAxes, ha="left", va="top", fontsize=10.2, color="#111111", zorder=20,
           bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#dddddd", lw=0.6, alpha=0.93))

    # (2) 水平距离
    a = axes[1]
    a.plot(H, rho, "-", lw=1.9, color=C["line"])
    a.fill_between(H, 0, rho, color=C["p2"], alpha=0.16, lw=0)
    a.set_ylabel("水平距离 $\\rho$\n(km)", fontsize=10.4); a.invert_yaxis()
    SD.despine(a); SD.grid(a, "y")
    a.text(0.14, 0.93, "↑ 靠近阵列", transform=a.transAxes, fontsize=9.4, color="#1d4ed8")
    p3 = next(p for p in ph if p["phase"].startswith("P3"))
    a.text(0.008, 0.965, "(2) 距离：P3 近场逼近至 $\\rho_{p10}$=%.1f km，同时东南远场带（80–150 km）爆发"
           % p3["rho_p10"], transform=a.transAxes, ha="left", va="top", fontsize=10.2,
           color="#111111", zorder=20,
           bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#dddddd", lw=0.6, alpha=0.93))

    # (3) 垂直
    a = axes[2]
    a.fill_between(H, z10, z90, color="#a8ddb5", alpha=0.55, lw=0, label="p10–p90")
    a.plot(H, z50, "-", lw=2.0, color=C["line"], label="中位高度")
    z0med = SD.load_json("part2_summary.json")["core"]["z0_med"]
    a.axhline(z0med, ls="--", lw=1.3, color="#e6550d")
    a.text(H[-1] * 0.60, z0med + 0.32, "单闪主起始高度层 %.2f km" % z0med, fontsize=9.2, color="#e6550d")
    a.set_ylabel("重建高度 $z$\n(km)", fontsize=10.4); a.set_ylim(0, 7.7)
    a.legend(loc="lower right", ncol=2, fontsize=8.8, framealpha=0.9)
    SD.despine(a); SD.grid(a, "y")
    a.text(0.008, 0.965, "(3) 垂直：中位高度全程稳定在 %.1f–%.1f km；下探仅为 P3 远场组成变化（见图 6）"
           % (np.nanmin(z50), np.nanmax(z50)), transform=a.transAxes, ha="left", va="top",
           fontsize=10.2, color="#111111", zorder=20,
           bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#dddddd", lw=0.6, alpha=0.93))

    # (4) 覆盖面积
    a = axes[3]
    a.plot(H, ar, "-", lw=1.9, color=C["line"])
    a.fill_between(H, 0, ar, color=C["p2"], alpha=0.28, lw=0)
    a.set_ylabel("90% 覆盖面积\n(km$^2$)", fontsize=10.4)
    SD.despine(a); SD.grid(a, "y")
    a.text(0.008, 0.965, "(4) 覆盖面积：P4 峰值来自远场点云稀疏化（非物理扩张）",
           transform=a.transAxes, ha="left", va="top", fontsize=10.2, color="#111111", zorder=20,
           bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#dddddd", lw=0.6, alpha=0.93))

    for ax in axes:
        ax.set_xlim(H[0], H[-1])
        ax.tick_params(labelbottom=False)
    axes[3].tick_params(labelbottom=True)
    axes[3].set_xticks(tickh); axes[3].set_xticklabels(utc_lab, fontsize=9.4)
    axes[3].set_xlabel("UTC 时间（2026-08-19 → 08-20）", fontsize=10.4)

    n_ev = SD.load_json("part1_storm_evolution.json")["n_kept"]
    fig.suptitle("2026-08-19 近场雷暴完整生命史（%s · 15:00 UTC 08-19 → 02:00 UTC 08-20 · n = %s）\n"
                 "P1 初生/逼近 · P2 快速增强 · P3 成熟/近场爆发（北京 05:40–06:40）· P4 减弱/远离"
                 % (SD.DATASET_TAG, format(n_ev, ",")), fontsize=13.0)
    return SD.report("02_storm_evolution_phases.png", fig, dpi=230)


# ============================ 图 04 ============================
def pick_rep_flashes():
    """按与 probe_rep_flash_points.py --strict-full 完全相同的口径挑选 4 次代表性闪电。"""
    E = SD.load_clean(chi_max=5.0, ndu_min=8, zlo=1.5, zhi=7.2)
    return E, SD.pick_rep_flashes(E)


def fig04():
    SD.apply_style(9.8)
    E, picks = pick_rep_flashes()
    old = {}
    p_old = os.path.join(CACHE, "rep_flash_points_old_strict.json")
    if os.path.exists(p_old):
        for r in json.load(open(p_old))["targets"]:
            if r.get("match"):
                old[r["label"]] = r["n"]
    print("  fig04 picked:", [(lab.split()[0], (len(f) if f else 0), old.get(lab)) for lab, f in picks])
    t, x, y, z, cx, cy = E["t"], E["x"], E["y"], E["z"], E["cx"], E["cy"]

    picks = [(lab, f) for lab, f in picks if f]
    n = len(picks)
    fig = plt.figure(figsize=(16.5, 3.55 * n + 1.15))
    gs = fig.add_gridspec(n, 5, width_ratios=[1, 1, 1, 1, 0.055],
                          left=0.055, right=0.945, top=0.895,
                          bottom=0.055, hspace=0.58, wspace=0.28)
    sc = None
    for i, (lab, f) in enumerate(picks):
        t0 = float(t[f[0]])
        T = (t[f] - t0) * 1000.0
        X = x[f]; Y = y[f]; Z = z[f]
        W = max(0.04, min(0.06, (T[-1] - T[0]) / 1000.0 / 8)) * 1000.0
        sx, sy, sz, st = [], [], [], []
        ed = np.arange(T[0], T[-1] + W, W)
        for aa, bb in zip(ed, ed[1:]):
            m = (T >= aa) & (T < bb)
            if m.sum() >= 2:
                sx.append(float(np.median(X[m]))); sy.append(float(np.median(Y[m])))
                sz.append(float(np.median(Z[m]))); st.append(float(np.median(T[m])))
        mx = float(np.median(X)); my = float(np.median(Y))
        ux, uy = mx - cx, my - cy
        nn = math.hypot(ux, uy)
        ux, uy = ux / nn, uy / nn
        zlo_, zhi_ = float(Z.min()), float(Z.max())
        pad = max(0.25, 0.10 * (zhi_ - zlo_))
        n_old = old.get(lab)
        panels = [(T, Z, "相对时间 (ms)", "高度 z (km)", "Height vs Time"),
                  (X, Z, "x (km)", "高度 z (km)", "Height vs x"),
                  (X, Y, "x (km)", "y (km)", "y vs x（水平通道）"),
                  (Y, Z, "y (km)", "高度 z (km)", "Height vs y")]
        for j, (xa, ya, xl, yl, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            sc = ax.scatter(xa, ya, c=T, cmap=TIME, s=15, edgecolors="#3a3a3a", linewidths=0.18, zorder=3)
            if j == 0:
                ax.plot(st, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            elif j == 1:
                ax.plot(sx, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            elif j == 2:
                ax.plot(sx, sy, "-", lw=2.8, color="#08306b", alpha=0.6, zorder=4)
                for k in range(len(sx) - 2):
                    ax.annotate("", xy=(sx[k + 1], sy[k + 1]), xytext=(sx[k], sy[k]),
                                arrowprops=dict(arrowstyle="-|>", color="#08306b", lw=1.1, alpha=0.55), zorder=4)
                ax.set_aspect("equal")
                # ← 自适应视线箭头（旧版修复保留）
                span_xy = max(1.2, min(float(X.max() - X.min()), float(Y.max() - Y.min())))
                L_los = 0.28 * span_xy
                ax.annotate("", xy=(mx - ux * L_los, my - uy * L_los), xytext=(mx, my),
                            arrowprops=dict(arrowstyle="-|>", color="#d9480f", lw=2.2),
                            annotation_clip=False, zorder=6)
            else:
                ax.plot(sy, sz, "-", lw=2.6, color="#08306b", alpha=0.55, zorder=4)
            ax.plot([xa[0]], [ya[0]], "o", ms=10, mfc="none", mec="#31a354", mew=2.2, zorder=7)
            ax.plot([xa[-1]], [ya[-1]], "^", ms=8, color="#31a354", zorder=7)
            if j == 0:
                ax.set_title("%s\nN=%d（旧基线 %s）  dur=%.0f ms  $t_0$=%s UTC（北京 %s）"
                             % (lab, len(f), ("%d" % n_old) if n_old else "—", T[-1],
                                SD.utcs(t0, "%m-%d %H:%M:%S"), SD.bjs(t0, "%m-%d %H:%M:%S")),
                             fontsize=9.4, loc="left")
            else:
                ax.set_title(ttl, fontsize=8.6)
            if j in (0, 1, 3):
                ax.set_ylim(zlo_ - pad, zhi_ + pad)
            ax.set_xlabel(xl, fontsize=8.8); ax.set_ylabel(yl, fontsize=8.8)
            ax.tick_params(labelsize=8)
            SD.despine(ax); SD.grid(ax)
        cax = fig.add_subplot(gs[i, 4])
        cb = fig.colorbar(sc, cax=cax); cb.set_label("Δt (ms)", fontsize=8.6)
        cb.ax.tick_params(labelsize=7.6)

    fig.suptitle("2026-08-19 四次代表性闪电的公里级三维通道（LOFAR 同款四联图）· %s\n"
                 "近场高质量口径（$\\rho$<35 km, $\\chi^2$<5, n$_{du}$≥8, 1.5≤z≤7.2 km）；"
                 "颜色 = 起爆后时间；深蓝半透明粗折线 = 40–60 ms 滑动质心骨架（含推进箭头）；"
                 "绿圈 = 起点，绿三角 = 终点，橙箭头 = 视线方向" % SD.DATASET_TAG,
                 fontsize=12.3, y=0.988, va="top")
    return SD.report("04_representative_flashes_lofar_style.png", fig, dpi=225)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="02,04")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    os.makedirs(FIG, exist_ok=True)
    if "02" in only:
        fig02()
    if "04" in only:
        fig04()


if __name__ == "__main__":
    main()
