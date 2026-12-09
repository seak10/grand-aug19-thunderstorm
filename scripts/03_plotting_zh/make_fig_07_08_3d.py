#!/usr/bin/env python3
"""生成多视角三维散点图（按时间着色，完整互补 + DU≥8 / V7 iter3）：
  1. figures/07_storm_3d_multi_angle.png
     整场 2026-08-19 雷暴 2×2 四个互补视角 3D 散点 (x, y, z)，颜色 = UTC/北京时间，
     地面 z=0 绘出 GP65 阵列红星与 35 / 80 / 120 km 同心距离圈。
  2. figures/08_flash_3d_multi_angle.png
     两次最具代表性的近场闪电（① 19:52:23 281点 12km 阶跃主通道；② 21:00:10 垂直双层三维分叉）
     各自 3 个互补立体视角 3D 散点 + 地面投影 + 滑动质心骨架，颜色 = 起爆后相对时间 Δt (ms)。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storm_data as SD

# 整场雷暴时间色谱：P1 琥珀金 -> P2 青绿 -> P3 海蓝 -> P4 深靛蓝（白底高对比且延续绿蓝主调）
CM_STORM_T = LinearSegmentedColormap.from_list(
    "storm_time",
    ["#d97706", "#84cc16", "#14b8a6", "#0284c7", "#1e3a8a", "#4c1d95"],
)
# 单闪相对时间色谱：浅黄绿 -> 青绿 -> 深海蓝（与图 04 保持一致）
CM_FLASH_T = LinearSegmentedColormap.from_list(
    "flash_time",
    plt.get_cmap("YlGnBu")(np.linspace(0.22, 0.98, 256)),
)


def style_3d_axis(ax):
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.982, 0.990, 0.72))
        axis.pane.set_edgecolor((0.82, 0.85, 0.88, 0.9))
        axis._axinfo["grid"]["color"] = (0.80, 0.83, 0.86, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.55
    ax.tick_params(axis="both", which="major", labelsize=8.3, pad=1.5)
    ax.tick_params(axis="z", which="major", labelsize=8.3, pad=2.5)


def make_storm_3d(S):
    x, y, z, t, rho = S["x"], S["y"], S["z"], S["t"], S["rho"]
    t0 = SD.ts(SD.T_START)
    H = (t - t0) / 3600.0  # 0 .. 11 hours (15:00 -> 02:00 UTC)

    # 裁剪到核心三维盒 [-55, 105] × [-145, 65] × [0, 7.5]
    m_box = (x >= -55) & (x <= 105) & (y >= -145) & (y <= 65) & (z >= 0.2) & (z <= 7.3)
    idx_all = np.where(m_box)[0]

    # 按阶段分层抽样，确保 P1(前驱) 和 P4(消散) 同样清晰可见，总数约 26,000 点
    rng = np.random.default_rng(2026)
    caps = [("P1", 5500), ("P2", 8500), ("P3", 8500), ("P4", 4500)]
    chosen = []
    for (p_name, ta, tb, _, _), cap in zip(SD.PH, caps):
        mp = m_box & (t >= SD.ts(ta)) & (t < SD.ts(tb))
        ii = np.where(mp)[0]
        if len(ii) > cap:
            ii = rng.choice(ii, size=cap, replace=False)
        chosen.append(ii)
    sel = np.concatenate(chosen)
    # 按时间排序，保证后发主体清晰叠加且可复现
    sel = sel[np.argsort(H[sel])]
    xs, ys, zs, hs = x[sel], y[sel], z[sel], H[sel]

    # 地面投影用的稀疏灰影（4000 点）
    sel_sh = rng.choice(sel, size=min(4500, len(sel)), replace=False)

    ang = np.linspace(0, 2 * np.pi, 200)
    cx, cy = S["cx"], S["cy"]

    views = [
        ("(a) 西南高空俯斜视（全景总览）", 26, -128),
        ("(b) 正西侧低仰角平视（垂直高度层结构）", 10, -174),
        ("(c) 东南侧回望（沿走廊纵深望向阵列）", 19, -42),
        ("(d) 东北高空俯斜视（反向立体对照）", 33, 38),
    ]

    fig = plt.figure(figsize=(15.8, 12.6))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.895, bottom=0.095, wspace=0.04, hspace=0.10)

    last_sc = None
    for idx, (ttl, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, idx + 1, projection="3d")
        style_3d_axis(ax)

        # 地面 z=0 稀疏灰影 + 距离参考圈 + GP65 红星
        ax.scatter(x[sel_sh], y[sel_sh], np.zeros_like(x[sel_sh]),
                   c="#94a3b8", s=1.0, alpha=0.08, depthshade=False, rasterized=True, zorder=1)
        for r_km, ls, col, lw in [(35, "--", "#0f766e", 1.25), (80, ":", "#64748b", 0.95), (120, ":", "#94a3b8", 0.80)]:
            rx = cx + r_km * np.cos(ang)
            ry = cy + r_km * np.sin(ang)
            ok = (rx >= -55) & (rx <= 105) & (ry >= -145) & (ry <= 65)
            rx_m = np.where(ok, rx, np.nan); ry_m = np.where(ok, ry, np.nan)
            ax.plot(rx_m, ry_m, np.zeros_like(rx_m), ls=ls, lw=lw, color=col, alpha=0.75, zorder=2)
        ax.plot([cx, cx], [cy, cy], [0, 1.0], "-", lw=1.3, color="#e31a1c", alpha=0.8, zorder=10)
        ax.scatter([cx], [cy], [0.05], marker="*", s=120, color="#e31a1c",
                   edgecolors="white", linewidths=0.6, depthshade=False, zorder=12)

        # 3D 雷暴散点（按时间着色）
        last_sc = ax.scatter(xs, ys, zs, c=hs, cmap=CM_STORM_T, vmin=0.5, vmax=10.0,
                             s=2.6, alpha=0.62, edgecolors="none", depthshade=False,
                             rasterized=True, zorder=5)

        ax.set_xlim(-55, 105); ax.set_ylim(-145, 65); ax.set_zlim(0.0, 7.6)
        ax.set_box_aspect((1.15, 1.50, 0.58))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x (km, 东正)", fontsize=9.2, labelpad=6)
        ax.set_ylabel("y (km, 北正)", fontsize=9.2, labelpad=8)
        ax.set_zlabel("高度 z (km)", fontsize=9.2, labelpad=5)
        ax.set_title(ttl, fontsize=11.0, pad=4, color="#111111")

        # 仅在视角 (a) 标一次简洁空间指引，保持四个 3D 视图清爽不遮挡
        if idx == 0:
            ax.text(cx - 2, cy + 8, 1.35, "GP65 阵列", color="#b91c1c", fontsize=8.4, fontweight="bold")
            ax.text(-35, -75, 6.8, "P1 西南前驱", color="#b45309", fontsize=8.3, fontweight="bold")
            ax.text(28, 35, 7.1, "P2/P3 近场核", color="#0f766e", fontsize=8.3, fontweight="bold")
            ax.text(50, -118, 6.6, "P3 东南远场爆发核", color="#1e3a8a", fontsize=8.3, fontweight="bold")

    # 底部共享双时间色标（UTC + 北京时间 + 阶段刻度）
    cax = fig.add_axes([0.16, 0.042, 0.68, 0.020])
    cb = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
    ticks = [1.0, 2.0, 4.0, 6.0, 6.67, 7.67, 9.0, 10.0]
    labels = [
        "16:00\n(京00:00·P1)", "17:00\n(京01:00)", "19:00\n(京03:00·P2)",
        "21:00\n(京05:00)", "21:40\n(P3始)", "22:40\n(P4始)", "00:00\n(京08:00)", "01:00\n(京09:00)"
    ]
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=8.2)
    cb.set_label("雷暴演化时间  UTC（括号内为北京时间及阶段界线）", fontsize=9.8, labelpad=5)

    fig.suptitle(
        "2026-08-19 近场雷暴四视角三维时空演变（x–y–z 立体散点 · 颜色 = 时间）\n"
        "%s：展示核心框内分层抽样 26,000 / %s 清洗事例；地面 z=0 标出 GP65 阵列红星与 35 / 80 / 120 km 圈（z 轴适度拉伸）"
        % (SD.DATASET_TAG, format(int(m_box.sum()), ",")),
        fontsize=12.6, y=0.968,
    )
    return SD.report("07_storm_3d_multi_angle.png", fig, dpi=220)


def extract_flash_window(S, t_center_iso, win_before=0.5, win_after=1.8):
    """按与 part2 完全一致的近场高质量口径（rho<35, chi<5, ndu>=8, 1.0<=z<=7.2）切出目标单次闪电。"""
    tc = SD.ts(t_center_iso)
    m = ((S["rho"] < 35.0) & (S["chi"] < 5.0) & (S["ndu"] >= 8) &
         (S["z"] >= 1.0) & (S["z"] <= 7.2) &
         (S["t"] >= tc - win_before) & (S["t"] <= tc + win_after))
    idx = np.where(m)[0]
    idx = idx[np.argsort(S["t"][idx])]
    # 聚类 dt<=0.4s & dist<=5km
    flashes = []
    for i in idx:
        if flashes:
            j = flashes[-1][-1]
            if (S["t"][i] - S["t"][j]) <= 0.4 and np.hypot(S["x"][i] - S["x"][j], S["y"][i] - S["y"][j]) <= 5.0:
                flashes[-1].append(i)
                continue
        flashes.append([i])
    # 挑点数最多且起始在 tc ± 1.5s 内的闪电
    best = max((f for f in flashes if abs(S["t"][f[0]] - tc) <= 1.5), key=len)
    return np.array(best, dtype=int)


def make_flash_3d(S):
    cases = [
        ("① 19:52:23 UTC（北京 03:52）· 12 km 三段阶跃三维主通道", "2026-08-19T19:52:23",
         [("斜上方俯视 (elev=26°, azim=-128°)", 26, -128),
          ("正西侧平视 (elev=10°, azim=-175°)", 10, -175),
          ("东南侧回望 (elev=22°, azim=-40°)", 22, -40)]),
        ("② 21:00:10 UTC（北京 05:00）· 垂直双层云内放电 + 三维分叉 (Δz=2.47 km)", "2026-08-19T21:00:10",
         [("斜上方俯视 (elev=24°, azim=-130°)", 24, -130),
          ("正南侧平视 x–z (elev=8°, azim=-92°)", 8, -92),
          ("正东侧平视 y–z (elev=10°, azim=-5°)", 10, -5)]),
    ]

    fig = plt.figure(figsize=(16.0, 10.6))
    fig.subplots_adjust(left=0.025, right=0.925, top=0.875, bottom=0.045, wspace=0.05, hspace=0.20)

    for row, (row_title, t_iso, views) in enumerate(cases):
        f = extract_flash_window(S, t_iso)
        X, Y, Z = S["x"][f], S["y"][f], S["z"][f]
        T = (S["t"][f] - S["t"][f[0]]) * 1000.0
        strict = (S["chi"][f] < 2.0) & (S["ndu"][f] >= 12)
        dur = float(T[-1])

        # 滑动质心骨架（仅对第 1 行连续单主干绘制；第 2 行是双层结构，不画跨层假连线！）
        W = max(45.0, min(65.0, dur / 10.0))
        ed = np.arange(0.0, dur + W, W)
        sx, sy, sz = [], [], []
        for a, b in zip(ed, ed[1:]):
            mm = (T >= a) & (T < b)
            if mm.sum() >= 2:
                sx.append(np.median(X[mm])); sy.append(np.median(Y[mm])); sz.append(np.median(Z[mm]))

        xlo, xhi = float(X.min()) - 0.6, float(X.max()) + 0.6
        ylo, yhi = float(Y.min()) - 0.6, float(Y.max()) + 0.6
        zlo, zhi = max(2.0, float(Z.min()) - 0.45), min(7.2, float(Z.max()) + 0.35)

        last_sc = None
        for col, (v_ttl, elev, azim) in enumerate(views):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            style_3d_axis(ax)

            # 底面 z=zlo 浅灰投影，增强三维纵深感
            ax.scatter(X, Y, np.full_like(Z, zlo), c="#94a3b8", s=7, alpha=0.20,
                       edgecolors="none", depthshade=False, zorder=1)
            # 侧壁投影（仅给第 2 行垂直双层增加轻微立体参照）
            if row == 1:
                ax.scatter(X, np.full_like(Y, yhi), Z, c="#cbd5e1", s=6, alpha=0.22,
                           edgecolors="none", depthshade=False, zorder=1)

            # 先画普通 χ²<5 淡点，再画 χ²<2 & ndu>=12 实心高精度点
            if (~strict).any():
                ax.scatter(X[~strict], Y[~strict], Z[~strict], c=T[~strict], cmap=CM_FLASH_T,
                           vmin=0, vmax=dur, s=14, alpha=0.45, edgecolors="none",
                           depthshade=False, zorder=3)
            last_sc = ax.scatter(X[strict], Y[strict], Z[strict], c=T[strict], cmap=CM_FLASH_T,
                                 vmin=0, vmax=dur, s=30, alpha=0.95, edgecolors="#222222",
                                 linewidths=0.28, depthshade=False, zorder=5)

            if row == 0 and len(sx) >= 2:
                ax.plot(sx, sy, sz, "-", lw=2.3, color="#08306b", alpha=0.65, zorder=6)

            # 起点绿圈 / 终点绿三角
            ax.scatter([X[0]], [Y[0]], [Z[0]], marker="o", s=95, facecolors="none",
                       edgecolors="#16a34a", linewidths=2.1, depthshade=False, zorder=8)
            ax.scatter([X[-1]], [Y[-1]], [Z[-1]], marker="^", s=75, color="#16a34a",
                       edgecolors="white", linewidths=0.4, depthshade=False, zorder=8)

            ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_zlim(zlo, zhi)
            ax.set_box_aspect((1.15, 1.15, 0.72))
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel("x (km)", fontsize=8.8, labelpad=4)
            ax.set_ylabel("y (km)", fontsize=8.8, labelpad=5)
            ax.set_zlabel("z (km)", fontsize=8.8, labelpad=4)
            ax.set_title(v_ttl, fontsize=9.6, pad=2, color="#222222")

        # 每行右侧独立 Δt 色标 + 行标题
        y_top = 0.875 if row == 0 else 0.425
        fig.text(0.030, y_top + 0.012,
                 f"{row_title}   [N={len(f)}, 高精度 χ²<2 & n_du≥12: {int(strict.sum())}, dur={dur:.0f} ms]",
                 fontsize=11.0, fontweight="bold", color="#0f172a")
        cax = fig.add_axes([0.938, 0.505 if row == 0 else 0.075, 0.014, 0.32])
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label("起爆后时间 Δt (ms)", fontsize=8.8)
        cb.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "2026-08-19 典型近场闪电多视角三维通道结构（颜色 = 起爆后时间 Δt；黑边大点 = χ²<2 & n$_{du}$≥12）\n"
        "绿圈 = 起点，绿三角 = 终点，底面灰点 = 水平投影；立体展现 12 km 阶跃通道与 Δz=2.47 km 垂直双层分叉",
        fontsize=12.4, y=0.968,
    )
    return SD.report("08_flash_3d_multi_angle.png", fig, dpi=220)


def main():
    SD.apply_style(10.0)
    S = SD.load_clean()
    make_storm_3d(S)
    make_flash_3d(S)


if __name__ == "__main__":
    main()
