#!/usr/bin/env python3
"""图 05：单次闪电起爆对齐的物理生长曲线（完整互补 + DU≥8 / V7 iter3 重算版）。

参考定稿脚本：aug19_storm_physics_20261206/make_physics_figs_5_6.py 的 fig6
  figures/05_flash_growth_curves.png
    (a) 垂直生长 z(t)     (b) 水平扩展 r_horiz(t)
  两联均含：P2 / P3 中位 + IQR、同距离（20–35 km）中位虚线、50 条真实单闪背景细线、
            10 / 20 km/s 等速参考线；起爆时刻 t=0 对齐。

口径：近场高质量单闪（rho<35 km, chi2<5, n_du>=8, 1.5<=z<=7.2 km, N>=20, dur>=30 ms）
      每 20 ms 桶仅绘制活跃闪数 >= 10 的时段。

用法：MPLCONFIGDIR=/tmp/mplcache <python> make_fig_05.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storm_data as SD

C = SD.C


def build_catalog():
    E = SD.load_clean(chi_max=5.0, ndu_min=8, zlo=1.5, zhi=7.2)
    near = E["rho"] < 35.0
    i = np.where(near)[0]
    sub = {k: E[k][i] for k in ("t", "x", "y", "z", "rho")}
    fl = SD.make_flashes(sub, dtmax=0.4, dmax_km=5.0)
    big = [f for f in fl if len(f) >= 20 and (sub["t"][f[-1]] - sub["t"][f[0]]) >= 0.03]
    return sub, big


def main():
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    SD.apply_style(10.5)

    S, flashes = build_catalog()
    T, X, Y, Z, RHO = S["t"], S["x"], S["y"], S["z"], S["rho"]
    print("近场高质量单闪 N>=20 & dur>=30ms : %d" % len(flashes))

    t_p2 = (SD.ts("2026-08-19T19:00"), SD.ts("2026-08-19T21:40"))
    t_p3 = (SD.ts("2026-08-19T21:40"), SD.ts("2026-08-19T22:40"))
    edges = np.arange(0.0, 420.0, 20.0)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    nb = len(ctrs)

    def collect(t_a, t_b, rho_min=0.0, rho_max=1e9):
        z_mat, r_mat = [], []
        for f in flashes:
            t0 = T[f[0]]
            if not (t_a <= t0 < t_b):
                continue
            rmed = float(np.median(RHO[f]))
            if not (rho_min <= rmed < rho_max):
                continue
            k0 = min(5, len(f))
            x0 = float(np.median(X[f[:k0]])); y0 = float(np.median(Y[f[:k0]]))
            dt = (T[f] - t0) * 1000.0
            zf = Z[f]; rf = np.hypot(X[f] - x0, Y[f] - y0)
            zb = np.full(nb, np.nan); rb = np.full(nb, np.nan)
            for b in range(nb):
                mb = (dt >= edges[b]) & (dt < edges[b + 1])
                if mb.any():
                    zb[b] = float(np.median(zf[mb])); rb[b] = float(np.median(rf[mb]))
            z_mat.append(zb); r_mat.append(rb)
        return np.array(z_mat), np.array(r_mat)

    z2, r2 = collect(*t_p2)
    z3, r3 = collect(*t_p3)
    z2m, r2m = collect(*t_p2, rho_min=20.0, rho_max=35.0)
    z3m, r3m = collect(*t_p3, rho_min=20.0, rho_max=35.0)
    print("  闪数：P2=%d（同距离 20–35 km %d）; P3=%d（同距离 %d）" % (len(z2), len(z2m), len(z3), len(z3m)))

    def summarize(mat, min_n=10):
        med = np.full(nb, np.nan); q25 = np.full(nb, np.nan); q75 = np.full(nb, np.nan)
        cnt = np.zeros(nb, int)
        for b in range(nb):
            v = mat[:, b]; v = v[np.isfinite(v)]
            cnt[b] = len(v)
            if len(v) >= min_n:
                med[b], q25[b], q75[b] = np.percentile(v, [50, 25, 75])
        return med, q25, q75, cnt

    z2_med, z2_25, z2_75, z2_n = summarize(z2)
    z3_med, z3_25, z3_75, z3_n = summarize(z3)
    z2m_med = summarize(z2m)[0]; z3m_med = summarize(z3m)[0]
    r2_med, r2_25, r2_75, _ = summarize(r2)
    r3_med, r3_25, r3_75, _ = summarize(r3)
    r2m_med = summarize(r2m)[0]; r3m_med = summarize(r3m)[0]

    rng = np.random.default_rng(42)
    pick2 = rng.choice(len(z2), size=min(50, len(z2)), replace=False) if len(z2) else np.array([], int)
    pick3 = rng.choice(len(z3), size=min(50, len(z3)), replace=False) if len(z3) else np.array([], int)

    z0med = SD.load_json("part2_summary.json")["core"]["z0_med"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.828, bottom=0.155, wspace=0.18)

    # ---------- (a) 垂直生长 z(t) ----------
    for idx in pick2:
        ok = np.isfinite(z2[idx]); ax1.plot(ctrs[ok], z2[idx, ok], "-", lw=0.8, color=C["p2"], alpha=0.13, zorder=1)
    for idx in pick3:
        ok = np.isfinite(z3[idx]); ax1.plot(ctrs[ok], z3[idx, ok], "-", lw=0.8, color=C["p3"], alpha=0.13, zorder=1)
    ok2 = np.isfinite(z2_med); ok3 = np.isfinite(z3_med)
    ax1.fill_between(ctrs[ok2], z2_25[ok2], z2_75[ok2], color=C["p2"], alpha=0.25, zorder=2)
    ax1.fill_between(ctrs[ok3], z3_25[ok3], z3_75[ok3], color=C["p3"], alpha=0.18, zorder=2)
    ax1.plot(ctrs[ok2], z2_med[ok2], "-o", ms=4.0, lw=2.6, color="#1d91c0",
             label="P2 快速增强期（N=%d，中位+IQR）" % len(z2), zorder=4)
    ax1.plot(ctrs[ok3], z3_med[ok3], "-s", ms=4.0, lw=2.6, color=C["p3"],
             label="P3 成熟爆发期（N=%d，中位+IQR）" % len(z3), zorder=5)
    ok2m = np.isfinite(z2m_med); ok3m = np.isfinite(z3m_med)
    ax1.plot(ctrs[ok2m], z2m_med[ok2m], "--", lw=1.4, color="#1d91c0", alpha=0.85,
             label="P2 同距离 20–35 km 中位（N=%d）" % len(z2m), zorder=4)
    ax1.plot(ctrs[ok3m], z3m_med[ok3m], "--", lw=1.6, color=C["accent"], alpha=0.90,
             label="P3 同距离 20–35 km 中位（N=%d）" % len(z3m), zorder=6)
    ax1.axhline(z0med, ls=":", lw=1.3, color="#444444", zorder=3)
    ax1.text(14, z0med - 0.10, "主起始层 %.2f km" % z0med, ha="left", va="top", fontsize=8.8,
             color="#333333", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.8))
    allz = np.concatenate([z2[np.isfinite(z2)], z3[np.isfinite(z3)]]) if len(z2) + len(z3) else np.array([4.0, 6.5])
    zlo_, zhi_ = np.percentile(allz, 1), np.percentile(allz, 99)
    ax1.set_xlim(0, 405); ax1.set_ylim(zlo_ - 0.15, zhi_ + 0.25)
    ax1.set_xlabel("起爆后时间 $t$ (ms)", fontsize=10.6)
    ax1.set_ylabel("通道高度 $z(t)$ (km)", fontsize=10.6)
    ax1.set_title("(a) 垂直生长过程一致：两阶段均在 ~%.1f km 起跳、微上行演化" % z0med, fontsize=11.0, loc="left")
    ax1.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white", framealpha=0.93,
               edgecolor="#dddddd")
    SD.despine(ax1); SD.grid(ax1)

    # ---------- (b) 水平扩展 r_horiz(t) ----------
    for idx in pick2:
        ok = np.isfinite(r2[idx]); ax2.plot(ctrs[ok], r2[idx, ok], "-", lw=0.8, color=C["p2"], alpha=0.13, zorder=1)
    for idx in pick3:
        ok = np.isfinite(r3[idx]); ax2.plot(ctrs[ok], r3[idx, ok], "-", lw=0.8, color=C["p3"], alpha=0.13, zorder=1)
    t_ref = np.linspace(0, 400, 100)
    ax2.plot(t_ref, 0.010 * t_ref, ":", lw=1.3, color="#666666", zorder=2)
    ax2.plot(t_ref, 0.020 * t_ref, ":", lw=1.3, color="#666666", zorder=2)
    ok2r = np.isfinite(r2_med); ok3r = np.isfinite(r3_med)
    ax2.fill_between(ctrs[ok2r], r2_25[ok2r], r2_75[ok2r], color=C["p2"], alpha=0.25, zorder=2)
    ax2.fill_between(ctrs[ok3r], r3_25[ok3r], r3_75[ok3r], color=C["p3"], alpha=0.18, zorder=2)
    ax2.plot(ctrs[ok2r], r2_med[ok2r], "-o", ms=4.0, lw=2.6, color="#1d91c0",
             label="P2 快速增强期（N=%d，中位+IQR）" % len(r2), zorder=4)
    ax2.plot(ctrs[ok3r], r3_med[ok3r], "-s", ms=4.0, lw=2.6, color=C["p3"],
             label="P3 成熟爆发期（N=%d，中位+IQR）" % len(r3), zorder=5)
    ok2mr = np.isfinite(r2m_med); ok3mr = np.isfinite(r3m_med)
    ax2.plot(ctrs[ok2mr], r2m_med[ok2mr], "--", lw=1.4, color="#1d91c0", alpha=0.85,
             label="P2 同距离 20–35 km 中位（N=%d）" % len(r2m), zorder=4)
    ax2.plot(ctrs[ok3mr], r3m_med[ok3mr], "--", lw=1.6, color=C["accent"], alpha=0.90,
             label="P3 同距离 20–35 km 中位（N=%d）" % len(r3m), zorder=6)
    allr = np.concatenate([r2[np.isfinite(r2)], r3[np.isfinite(r3)]]) if len(r2) + len(r3) else np.array([0.0, 5.0])
    ax2.set_xlim(0, 405); ax2.set_ylim(0, max(1.0, np.percentile(allr, 98) * 1.15))
    ax2.text(365, 0.010 * 365 + 0.12, "10 km/s", fontsize=8.6, color="#555555", rotation=22, ha="center")
    ax2.text(250, 0.020 * 250 + 0.12, "20 km/s", fontsize=8.6, color="#555555", rotation=39, ha="center")
    ax2.set_xlabel("起爆后时间 $t$ (ms)", fontsize=10.6)
    ax2.set_ylabel("距起爆点水平扩展距离 $r_{\\mathrm{horiz}}(t)$ (km)", fontsize=10.6)
    ax2.set_title("(b) 水平扩张规律一致：前 200 ms 按 ~10–17 km/s 展开至 2–3 km", fontsize=11.0, loc="left")
    ax2.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white", framealpha=0.93,
               edgecolor="#dddddd")
    SD.despine(ax2); SD.grid(ax2)

    ph = {p["phase"].split()[0]: p for p in SD.load_json("phases.json")}
    fig.suptitle(
        "单次闪电的物理生长曲线（起爆时刻 $t=0$ 对齐；浅细线 = 随机抽样 50 条真实单闪轨迹）\n"
        "%s：近场高质量样本（$\\rho$<35 km, $\\chi^2$<5, n$_{du}$≥8, N≥20, dur≥30 ms）"
        "——P2 与 P3 演化带高度重合，说明单闪物理机制跨阶段守恒" % SD.DATASET_TAG,
        fontsize=12.4, y=0.958)
    fig.text(0.5, 0.020,
             "注：每 20 ms 桶仅绘制活跃闪数 ≥10 的时段（P2 活跃数 %d→%d→%d；P3 活跃数 %d→%d→%d）；"
             "P1/P4 在近场 35 km 门内清晰单闪不足（0 / 9 次），故主比较 P2 vs P3。"
             % (z2_n[0], z2_n[10], z2_n[-1], z3_n[0], z3_n[10], z3_n[-1]),
             ha="center", va="bottom", fontsize=8.5, color="#555555")
    return SD.report("05_flash_growth_curves.png", fig, dpi=230, bbox_inches="tight", pad_inches=0.14)


if __name__ == "__main__":
    main()
