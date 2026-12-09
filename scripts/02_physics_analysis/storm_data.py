#!/usr/bin/env python3
"""全套重算共用数据/样式层（完整互补 + DU≥8 / V7 iter3）。

把所有与「口径」有关的东西集中在这里，保证 6 张图与 3 份统计输出用的是
**同一套时间窗、同一套清洗门、同一套阵列几何**，避免各脚本各写一份。

口径（与 aug19_storm_physics_20261206 基线一致，仅 n_du 门由 ≥10 放宽到 ≥8）：
  数据：data/20261207_aug19_storm_merged_du8/run_001/results/v7_merged/iter3/SWM_merged_iter3.yaml
        → results/_cache/merged_iter3.npz（parse_merged_cache.py，基础门 chi2<20 & 2050<R<499000）
  时间：UTC = GPS − 18 s；主研究窗 2026-08-19 15:00 → 2026-08-20 02:00 UTC
  清洗：chi2 < 5、z > 0、z <= 7.2 km、~(290<=az<=325 & ze>=88.5)、n_du >= 8
  几何：cw90，(x, y) ← (y_orig, −x_orig)；源位 = R·(sin ze cos az, sin ze sin az, cos ze)
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

ROOT = "/sharegp/home/wangyb/grand_works/grands_Calibration"
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
RES = os.path.join(BASE, "results")
CACHE = os.path.join(RES, "_cache")
FIG = os.path.join(BASE, "figures")
RUN = os.path.join(ROOT, "data/20261207_aug19_storm_merged_du8/run_001")
NPZ = os.path.join(CACHE, "merged_iter3.npz")

GPS_UTC_OFFSET = 18.0
T_START = "2026-08-19T15:00"
T_END = "2026-08-20T02:00"

PH = [("P1", "2026-08-19T15:00", "2026-08-19T19:00", "P1 初生/西南前驱单体", "UTC 15:00–19:00 · 北京 23:00–03:00"),
      ("P2", "2026-08-19T19:00", "2026-08-19T21:40", "P2 东侧近场主带增强", "UTC 19:00–21:40 · 北京 03:00–05:40"),
      ("P3", "2026-08-19T21:40", "2026-08-19T22:40", "P3 成熟/近远双核爆发", "UTC 21:40–22:40 · 北京 05:40–06:40"),
      ("P4", "2026-08-19T22:40", "2026-08-20T02:00", "P4 减弱/向东南退散", "UTC 22:40–02:00 · 北京 06:40–10:00")]

DATASET_TAG = "完整互补 + DU≥8 (V7 iter3)"
FIG_DIRNAME = "aug19_storm_merged_du8_20261207"

# 统一配色（沿用 aug19_storm_physics_20261206 定稿）
GNBU = LinearSegmentedColormap.from_list("gnbu_t", plt.get_cmap("GnBu")(np.linspace(0.18, 1.0, 256)))
GB = LinearSegmentedColormap.from_list("gb", ["#c7eae5", "#5ab4ac", "#2b8cbe", "#084081"])
TIME = LinearSegmentedColormap.from_list("t", ["#f7fcb9", "#7fcdbb", "#41b6c4", "#225ea8", "#081d58"])
C = {"p1": "#c7eae5", "p2": "#41b6c4", "p3": "#084081", "p4": "#f4c77b",
     "line": "#0868ac", "accent": "#e6550d", "grid": "#bdbdbd",
     "up": "#2ca25f", "flat": "#2b8cbe", "down": "#e05a3f"}
PH_COLS = [C["p1"], C["p2"], C["p3"], C["p4"]]


def cjk_font():
    names = {f.name for f in fm.fontManager.ttflist}
    for c in ("Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Sans CJK TC"):
        if c in names:
            return c
    return "DejaVu Sans"


def apply_style(size=10.5):
    plt.rcParams.update({
        "font.family": cjk_font(), "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#666666", "axes.linewidth": 0.9,
        "xtick.color": "#333333", "ytick.color": "#333333",
        "axes.labelcolor": "#222222", "text.color": "#222222",
        "font.size": size, "axes.titlesize": size + 0.5, "axes.labelsize": size,
        "xtick.labelsize": size - 1.0, "ytick.labelsize": size - 1.0,
        "figure.titlesize": size + 3.0,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "legend.fontsize": size - 1.5, "legend.frameon": True,
        "legend.framealpha": 0.92, "legend.edgecolor": "#cccccc",
    })


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def grid(ax, axis="both"):
    ax.grid(alpha=0.25, lw=0.6, color="#bdbdbd", axis=axis)
    ax.set_axisbelow(True)


def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def hhmm(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M")


def utcs(t, fmt="%H:%M"):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime(fmt)


def bjs(t, fmt="%H:%M"):
    return datetime.fromtimestamp(t + 8 * 3600, tz=timezone.utc).strftime(fmt)


def q(v, p):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.percentile(v, p)) if len(v) else float("nan")


def load_positions(run=RUN):
    """返回 {du: (x_km, y_km)}、质心 (cx, cy) 与孔径。cw90: (x, y) = (y_orig, −x_orig)。"""
    pos = {}
    for line in open(os.path.join(run, "inputs/detpos_rtksort_since24May2026.txt")):
        s = line.split()
        if len(s) < 4:
            continue
        try:
            du = int(s[0]); x, y = float(s[1]), float(s[2])
        except ValueError:
            continue
        pos[du] = (y / 1000.0, -x / 1000.0)
    ids = sorted(pos)
    cx = sum(pos[d][0] for d in ids) / len(ids)
    cy = sum(pos[d][1] for d in ids) / len(ids)
    xs = [pos[d][0] for d in ids]; ys = [pos[d][1] for d in ids]
    aperture = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return pos, ids, cx, cy, aperture


def _geo(cx, cy):
    d = np.load(NPZ)
    tt = d["t"]; az = d["az"].astype(np.float64); ze = d["ze"].astype(np.float64)
    rr = d["rho"].astype(np.float64)
    zr = np.radians(ze); ar = np.radians(az)
    z = rr * np.cos(zr) / 1000.0
    x = rr * np.sin(zr) * np.cos(ar) / 1000.0
    y = rr * np.sin(zr) * np.sin(ar) / 1000.0
    rho = np.hypot(x - cx, y - cy)
    return {"t": tt, "az": az, "ze": ze, "rho_r": rr, "chi": d["chi"].astype(np.float64),
            "ndu": d["ndu"].astype(np.int32), "x": x, "y": y, "z": z, "rho": rho,
            "cx": cx, "cy": cy}


def load_clean(t_lo=None, t_hi=None, chi_max=5.0, ndu_min=8, zlo=0.0, zhi=7.2):
    """主清洗口径（Part1/2/3 与图 01/02/03/06 共用）。"""
    _, _, cx, cy, _ = load_positions()
    G = _geo(cx, cy)
    t_lo = ts(T_START) if t_lo is None else t_lo
    t_hi = ts(T_END) if t_hi is None else t_hi
    m = (G["t"] >= t_lo) & (G["t"] < t_hi) & (G["chi"] < chi_max) & \
        (G["z"] > 0.0) & (G["z"] <= zhi) & (G["z"] >= zlo) & \
        ~((G["az"] >= 290.0) & (G["az"] <= 325.0) & (G["ze"] >= 88.5)) & (G["ndu"] >= ndu_min)
    i = np.where(m)[0]
    out = {k: G[k][i] for k in ("t", "az", "ze", "rho_r", "chi", "ndu", "x", "y", "z", "rho")}
    out["cx"] = cx; out["cy"] = cy
    return out


def load_loose(t_lo, t_hi):
    """宽松口径（= 旧 fig4）：仅基础门 chi2<20 & 2050<R<499000，不切 chi2/z/固定源。"""
    _, _, cx, cy, _ = load_positions()
    G = _geo(cx, cy)
    m = (G["t"] >= t_lo) & (G["t"] < t_hi)
    i = np.where(m)[0]
    out = {k: G[k][i] for k in ("t", "az", "ze", "rho_r", "chi", "ndu", "x", "y", "z", "rho")}
    out["cx"] = cx; out["cy"] = cy
    return out


def make_flashes(E, dtmax=0.4, dmax_km=5.0):
    """按时间 + 空间连通切单闪，返回索引列表。"""
    t, x, y = E["t"], E["x"], E["y"]
    fl = []
    for i in range(len(t)):
        if fl:
            j = fl[-1][-1]
            if (t[i] - t[j]) <= dtmax and math.hypot(x[i] - x[j], y[i] - y[j]) <= dmax_km:
                fl[-1].append(i); continue
        fl.append([i])
    return fl


def convex_hull(pts):
    p = sorted(set((float(a), float(b)) for a, b in pts))
    if len(p) <= 2:
        return np.array(p).reshape(-1, 2)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for x in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], x) <= 0:
            lo.pop()
        lo.append(x)
    for x in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], x) <= 0:
            hi.pop()
        hi.append(x)
    hull = lo[:-1] + hi[:-1]
    hull.append(hull[0])
    return np.array(hull)


REP_TARGETS = [("① 20:21:13  C 形大拐弯横切", "2026-08-19T20:21:13"),
               ("② 19:52:23  11 km 三段阶跃横切", "2026-08-19T19:52:23"),
               ("③ 21:48:19  8 km 细长主干 + 末端分裂", "2026-08-19T21:48:19"),
               ("④ 22:16:12  12 km 长距离缓降", "2026-08-19T22:16:12")]


def pick_rep_flashes(E, targets=None, win=(-1.0, 2.0), nmin=20, tol=2.0):
    """在近场事件集 E（已含 t/x/y/rho）里，围绕给定时刻挑「同款」代表性闪电。

    窗口 [tc+win0, tc+win1] 内按 dt<=0.4 s & 5 km 链式聚类，取 |t0-tc|<=tol 且 N>=nmin 的最大簇。
    这是图 04 与 probe_rep_flash_points.py 共用的唯一实现，保证新旧口径完全一致。
    """
    targets = REP_TARGETS if targets is None else targets
    t, x, y = E["t"], E["x"], E["y"]
    idx_all = np.where(E["rho"] < 35.0)[0]
    idx_all = idx_all[np.argsort(t[idx_all], kind="stable")]
    picks = []
    for lab, tsx in targets:
        tc = ts(tsx)
        ii = idx_all[(t[idx_all] >= tc + win[0]) & (t[idx_all] < tc + win[1])]
        fl = []
        for k in ii:
            if fl:
                j = fl[-1][-1]
                if (t[k] - t[j]) <= 0.4 and math.hypot(x[k] - x[j], y[k] - y[j]) <= 5.0:
                    fl[-1].append(int(k)); continue
            fl.append([int(k)])
        best = None
        for f in fl:
            if abs(t[f[0]] - tc) <= tol and len(f) >= nmin:
                if best is None or len(f) > len(best):
                    best = f
        picks.append((lab, best))
    return picks


def load_json(name):
    import json
    return json.load(open(os.path.join(RES, name)))


def timeline_rows():
    import csv
    with open(os.path.join(RES, "timeline_10min.csv")) as f:
        return list(csv.DictReader(f))


def fig_path(name):
    os.makedirs(FIG, exist_ok=True)
    return os.path.join(FIG, name)


def report(name, fig, dpi=230, **kw):
    p = fig_path(name)
    fig.savefig(p, dpi=dpi, **kw)
    plt.close(fig)
    print("wrote %s (%.1f KB)" % (p, os.path.getsize(p) / 1024.0))
    return p
