#!/usr/bin/env python3
"""图 01 + 图 03（完整互补 + DU≥8 / V7 iter3 重算版）。

参考定稿脚本：aug19_storm_physics_20261206/make_figs_0_2_3_v3.py
  fig0_p1_p4_xy   → figures/01_p1_p4_xy_evolution.png
  fig2_multicell  → figures/03_phase_3d_comparison.png

视觉规范完全沿用：白底、GnBu 绿蓝密度色阶、去上右框、中文 Noto Sans CJK、
线性真实地面距离 (x, y)、35/80/120 km 同心圆与无遮挡圈标。

用法：MPLCONFIGDIR=/tmp/mplcache <python> make_figs_01_03.py [--only 01,03]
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

RES, FIG = SD.RES, SD.FIG
C = SD.C
GNBU = SD.GNBU
PH = SD.PH


# ============================ 图 01 ============================
def fig01():
    SD.apply_style(10.5)
    E = SD.load_clean()
    rows = SD.timeline_rows()
    by_u = {r["utc"]: r for r in rows}

    def get_track(ulist):
        xs, ys = [], []
        for u in ulist:
            r = by_u.get(u)
            if r and r["cx"] not in ("nan", ""):
                xs.append(float(r["cx"])); ys.append(float(r["cy"]))
        return np.array(xs), np.array(ys)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 13.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.965, top=0.865, bottom=0.105, hspace=0.22, wspace=0.10)
    rng = np.random.default_rng(19)
    ang = np.linspace(0, 2 * math.pi, 260)
    pos, _, _, _, _ = SD.load_positions()
    hull = SD.convex_hull(list(pos.values()))
    xb = np.arange(-65, 115, 2.0); yb = np.arange(-155, 75, 2.0)
    vmax_global = 2.7
    last_sc = None
    t = E["t"]

    for idx, (ax, (p, ta, tb, title_cn, time_str)) in enumerate(zip(axes.ravel(), PH)):
        m_all = (t >= SD.ts(ta)) & (t < SD.ts(tb))
        xx = E["x"][m_all]; yy = E["y"][m_all]; rh = E["rho"][m_all]
        n_tot = int(m_all.sum())
        frac35 = 100.0 * float((rh < 35.0).mean()) if len(rh) else 0.0
        frac80 = 100.0 * float((rh >= 80.0).mean()) if len(rh) else 0.0
        inb = (xx >= -60) & (xx <= 108) & (yy >= -148) & (yy <= 68)
        frac_in = 100.0 * float(inb.mean()) if len(rh) else 0.0

        H, _, _ = np.histogram2d(xx, yy, bins=[xb, yb])
        xi = np.clip(np.floor((xx - xb[0]) / 2.0).astype(int), 0, H.shape[0] - 1)
        yi = np.clip(np.floor((yy - yb[0]) / 2.0).astype(int), 0, H.shape[1] - 1)
        dens = np.log10(H[xi, yi] + 1.0)
        sel = rng.choice(len(xx), size=35000, replace=False) if len(xx) > 35000 else np.arange(len(xx))
        o = sel[np.argsort(dens[sel])]
        sc = ax.scatter(xx[o], yy[o], c=dens[o], cmap=GNBU, vmin=0.0, vmax=vmax_global,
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
            tx = E["cx"] + r_km * np.cos(ar); ty = E["cy"] + r_km * np.sin(ar)
            if -58 < tx < 102 and -146 < ty < 64:
                ax.text(tx, ty, f"{r_km} km", fontsize=8.0, color=col, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82), zorder=5)

        ax.plot(hull[:, 0], hull[:, 1], "-", lw=1.4, color="#e31a1c", zorder=9)
        ax.plot([E["cx"]], [E["cy"]], "*", ms=9.5, color="#e31a1c", mec="white", mew=0.5, zorder=10)

        if idx == 0:
            tx, ty = get_track(["2026-08-19 16:30:00", "2026-08-19 16:40:00", "2026-08-19 17:00:00",
                                "2026-08-19 17:10:00", "2026-08-19 17:20:00", "2026-08-19 17:30:00"])
            ax.plot(tx, ty, "-", lw=2.0, color="#c2410c", zorder=11)
            ax.annotate("", xy=(tx[-1], ty[-1]), xytext=(tx[-2], ty[-2]),
                        arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=2.2, mutation_scale=13), zorder=12)
            ax.text(-24, -100, "独立西南前驱单体\n东南移 ~35 km 后消散", ha="center", fontsize=8.4,
                    color="#c2410c",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2410c", lw=0.7, alpha=0.92), zorder=13)
        elif idx == 1:
            ax.annotate("近场主带\n进入 35 km 内\n（<35 km 占 %.0f%%）" % frac35, xy=(20, 8), xytext=(-57, -46),
                        fontsize=8.2, color="#0f766e", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#0f766e", lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.3), zorder=13)
        elif idx == 2:
            ax.annotate("近场核逼近至\nρ_min=%.1f km（p1=%.1f）" % (np.min(rh), np.percentile(rh, 1)),
                        xy=(14, -4), xytext=(-57, 58), fontsize=8.2, color="#0f766e", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#0f766e", lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.3), zorder=13)
            ax.annotate("东南 80–120 km 远场强核\n同时爆发（占本阶段 %.0f%%）" %
                        (100.0 * float(((rh >= 80) & (rh < 120)).mean())),
                        xy=(46, -98), xytext=(-54, -112), fontsize=8.2, color="#c2410c", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2410c", lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4), zorder=13)
        elif idx == 3:
            ax.annotate("近场基本清空（<35 km 仅 %.0f%%）\n主体向东南 60–150 km 退散" % frac35,
                        xy=(40, -70), xytext=(-54, -110), fontsize=8.2, color="#123f5a",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#41b6c4", lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color="#0868ac", lw=1.3), zorder=13)

        ax.set_xlim(-60, 108); ax.set_ylim(-148, 68)
        ax.set_aspect("equal")
        ax.set_title(f"({chr(97 + idx)}) {title_cn}   [{time_str}]", fontsize=10.3, loc="left", pad=6)
        info = (f"N = {n_tot:,}\nρ 中位 = {np.median(rh):.1f} km\n"
                f"<35 km 占 {frac35:.0f}% | ≥80 km 占 {frac80:.0f}%\n显示框内 {frac_in:.0f}%")
        ax.text(0.98, 0.98, info, transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
                color="#123f5a", bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#a6bddb",
                                           lw=0.85, alpha=0.94), zorder=14)
        if idx >= 2:
            ax.set_xlabel("x (km, cw90)", fontsize=10.2)
        if idx % 2 == 0:
            ax.set_ylabel("y (km, cw90)", fontsize=10.2)
        SD.despine(ax); SD.grid(ax)

    cax = fig.add_axes([0.27, 0.045, 0.46, 0.016])
    cb = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
    cb.set_label("局部事例密度  log$_{10}$(events per 2×2 km)", fontsize=9.6, labelpad=4)
    cb.ax.tick_params(labelsize=8.5)
    fig.suptitle("2026-08-19 雷暴四阶段真实地面距离分布演变（x–y 平面 · 绿蓝密度散点 · 线性距离无仰角压缩）\n"
                 "%s：n = %s 清洗事例 · 青色虚线圆 = 35 km 近场边界 · 红星 = GP65 阵列"
                 % (SD.DATASET_TAG, format(len(E["t"]), ",")),
                 fontsize=12.8, y=0.958)
    return SD.report("01_p1_p4_xy_evolution.png", fig, dpi=230)


# ============================ 图 03 ============================
def fig03():
    SD.apply_style(10.4)
    E = SD.load_clean()
    phases_meta = SD.load_json("phases.json")
    rows = SD.timeline_rows()
    by_u = {r["utc"]: r for r in rows}

    def get_track(ulist):
        xs, ys = [], []
        for u in ulist:
            r = by_u.get(u)
            if r and r["cx"] not in ("nan", ""):
                xs.append(float(r["cx"])); ys.append(float(r["cy"]))
        return np.array(xs), np.array(ys)

    t = E["t"]
    fig = plt.figure(figsize=(15.4, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.15, 1.0],
                          left=0.06, right=0.935, top=0.855, bottom=0.085, hspace=0.40, wspace=0.24)

    # ---------- (a) 四阶段水平分布 + 真实单体东南向轨迹 ----------
    ax = fig.add_subplot(gs[:, 0])
    m150 = E["rho"] < 155.0
    rng = np.random.default_rng(11)
    ph_lbls = ["P1（独立西南前驱单体）", "P2（东侧近场增强）", "P3（成熟/近远双核爆发）", "P4（向东南退散）"]
    for idx, ((p, ta, tb, _, _), col, lbl) in enumerate(zip(PH, SD.PH_COLS, ph_lbls)):
        m = m150 & (t >= SD.ts(ta)) & (t < SD.ts(tb))
        ii = np.where(m)[0]
        if len(ii) > 16000:
            ii = rng.choice(ii, size=16000, replace=False)
        ax.scatter(E["x"][ii], E["y"][ii], s=3.2, c=col, alpha=0.45 if idx != 3 else 0.35,
                   edgecolors="none", rasterized=True, zorder=2 + idx)

    ang = np.linspace(0, 2 * math.pi, 300)
    for r_km, txt_ang in [(50, 128), (100, 38), (150, 312)]:
        ax.plot(E["cx"] + r_km * np.cos(ang), E["cy"] + r_km * np.sin(ang),
                "--", lw=0.85, color="#888888", alpha=0.7, zorder=1)
        tad = math.radians(txt_ang)
        ax.text(E["cx"] + r_km * math.cos(tad), E["cy"] + r_km * math.sin(tad),
                f"{r_km} km", fontsize=8.3, color="#666666", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.plot([E["cx"]], [E["cy"]], "*", ms=14, color="#e31a1c", mec="white", mew=0.8, zorder=15)

    tracks = [
        ("西南前驱单体\n16:30→17:30（后消散）",
         ["2026-08-19 16:30:00", "2026-08-19 16:40:00", "2026-08-19 17:00:00",
          "2026-08-19 17:10:00", "2026-08-19 17:20:00", "2026-08-19 17:30:00"],
         "#0f766e", (-55, -52), (-19, -52)),
        ("P2 近场北核\n20:20→20:50",
         ["2026-08-19 20:20:00", "2026-08-19 20:30:00", "2026-08-19 20:40:00", "2026-08-19 20:50:00"],
         "#0868ac", (44, 48), (20, 36)),
        ("P3→P4 近场中核\n22:10→23:10",
         ["2026-08-19 22:10:00", "2026-08-19 22:20:00", "2026-08-19 22:30:00",
          "2026-08-19 22:40:00", "2026-08-19 22:50:00", "2026-08-19 23:00:00", "2026-08-19 23:10:00"],
         "#08306b", (-34, -18), (26, -32)),
        ("东南强带\n21:30→22:00（继续东南移）",
         ["2026-08-19 21:30:00", "2026-08-19 21:40:00", "2026-08-19 21:50:00", "2026-08-19 22:00:00"],
         "#c2410c", (60, -58), (38, -84)),
    ]
    for label, ulist, col, text_xy, ptr_xy in tracks:
        tx, ty = get_track(ulist)
        if len(tx) >= 2:
            ax.plot(tx, ty, "-", lw=2.3, color=col, zorder=12)
            ax.scatter(tx[:-1], ty[:-1], s=18, color=col, edgecolor="white", lw=0.6, zorder=13)
            ax.annotate("", xy=(tx[-1], ty[-1]), xytext=(tx[-2], ty[-2]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=15), zorder=14)
            ax.annotate(label, xy=ptr_xy, xytext=text_xy, fontsize=8.4, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=0.8, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.8), zorder=16)

    mv = [p["move_speed_kmh"] for p in phases_meta if p["move_speed_kmh"] == p["move_speed_kmh"]]
    ax.annotate("所有单体一致朝南/东南推进\n（~%.0f–%.0f km/h）" % (min(mv), max(mv)),
                xy=(74, -128), xytext=(50, -144), fontsize=8.6, color="#123f5a", ha="center",
                bbox=dict(boxstyle="round,pad=0.24", fc="#eef7f6", ec="#41b6c4", lw=0.9), zorder=16)

    ax.set_xlim(-78, 108); ax.set_ylim(-152, 72)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km, cw90)", fontsize=10.4); ax.set_ylabel("y (km, cw90)", fontsize=10.4)
    ax.set_title("(a) 多单体水平分布与真实移动轨迹：各单体一致朝东南推进", fontsize=11.0, loc="left")
    handles = [Line2D([0], [0], marker="o", ls="none", ms=7, color=c, label=l)
               for c, l in zip(SD.PH_COLS, ph_lbls)]
    handles.append(Line2D([0], [0], marker="*", ls="none", ms=10, color="#e31a1c", label="GP65 阵列"))
    ax.legend(handles=handles, fontsize=8.2, loc="lower left", frameon=True, facecolor="white",
              framealpha=0.93, edgecolor="#cccccc")
    SD.despine(ax); SD.grid(ax)

    # ---------- (b) 四阶段垂直分布 P(z) ----------
    axb = fig.add_subplot(gs[0, 1])
    zb = np.arange(0.5, 7.5, 0.25)
    zc = 0.5 * (zb[:-1] + zb[1:])
    axb.axvspan(3.0, 4.5, color="#f4c77b", alpha=0.28, lw=0)
    hmax = 0.0
    curves = []
    for (p, ta, tb, _, _), col, lw in zip(PH, SD.PH_COLS, [1.8, 2.6, 2.8, 2.0]):
        m = (t >= SD.ts(ta)) & (t < SD.ts(tb))
        h, _ = np.histogram(E["z"][m], bins=zb, density=True)
        curves.append((p, col, lw, h))
        hmax = max(hmax, float(h.max()))
    for p, col, lw, h in curves:
        axb.plot(zc, h, "-", lw=lw, color=col, label=p)
    axb.set_xlim(0.5, 7.4); axb.set_ylim(0, hmax * 1.18)
    axb.text(3.75, hmax * 0.99, "P3 中下层尾翼\n3.0–4.5 km", ha="center", fontsize=8.4, color="#9a6700")
    axb.set_xlabel("重建高度 $z$ (km)", fontsize=10.2); axb.set_ylabel("概率密度 P(z) (1/km)", fontsize=10.2)
    axb.set_title("(b) 垂直分布：单峰稳在 5.5–5.8 km；P3 尾翼增厚来自东南远场新核", fontsize=10.5, loc="left")
    axb.legend(fontsize=8.6, ncol=2, loc="upper left", frameon=False)
    SD.despine(axb); SD.grid(axb)

    # ---------- (c) 四阶段核心指标 ----------
    axc = fig.add_subplot(gs[1, 1])
    x = np.arange(4)
    fl_rate = [p["flash_per_min"] for p in phases_meta]
    z_med = [p["z_med"] for p in phases_meta]
    axc.bar(x, fl_rate, width=0.48, color=SD.PH_COLS, edgecolor="#555555", lw=0.7, label="闪电频次 (fl/min)")
    for i, v in enumerate(fl_rate):
        axc.text(i, v + max(fl_rate) * 0.02, f"{v:.0f}", ha="center", fontsize=9.2,
                 fontweight="bold", color="#222222")
    axc.set_xticks(x); axc.set_xticklabels(["P1\n(前驱)", "P2\n(增强)", "P3\n(爆发)", "P4\n(消散)"], fontsize=9.4)
    axc.set_ylabel("闪电频次 (fl/min)", fontsize=10.2); axc.set_ylim(0, max(fl_rate) * 1.20)
    axc2 = axc.twinx()
    axc2.plot(x, z_med, "-o", ms=7, lw=2.3, color="#084081", label="中位高度 (km)")
    axc2.set_ylabel("中位高度 (km)", fontsize=10.2, color="#084081", labelpad=8)
    axc2.tick_params(axis="y", colors="#084081")
    axc2.set_ylim(4.0, 7.0)
    SD.despine(axc, keep=("left", "bottom")); SD.despine(axc2, keep=("right",))
    SD.grid(axc, "y")
    h1, l1 = axc.get_legend_handles_labels(); h2, l2 = axc2.get_legend_handles_labels()
    axc.legend(h1 + h2, l1 + l2, fontsize=8.4, loc="upper left", frameon=True, facecolor="white",
               edgecolor="#dddddd")
    axc.set_title("(c) 阶段指标：闪电率跃升 %.0f×，中位高度近似不变" % (fl_rate[2] / fl_rate[0]),
                  fontsize=10.5, loc="left")

    n_ev = len(E["t"])
    fig.suptitle("2026-08-19 雷暴四阶段三维空间分布与多单体演变（%s · n = %s 清洗事例）\n"
                 "P1 为独立西南前驱单体（17:30 消散）；18:50 起东侧主走廊多单体依次生成并一致向东南推进"
                 % (SD.DATASET_TAG, format(n_ev, ",")),
                 fontsize=12.6, y=0.955)
    return SD.report("03_phase_3d_comparison.png", fig, dpi=230)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="01,03")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    os.makedirs(FIG, exist_ok=True)
    if "01" in only:
        fig01()
    if "03" in only:
        fig03()


if __name__ == "__main__":
    main()
