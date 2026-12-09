#!/usr/bin/env python3
"""2026-08-19 近场雷暴：单次闪电起始位置 / 初始高度 / 传播方向速度 / 分支形成
（完整互补 + DU≥8 / V7 iter3 重算版）。

近场高质量区：rho < 35 km、chi2 < 5、n_du >= 8、1.5 <= z <= 7.2 km
聚类口径：dt <= 0.4 s & 水平距离 <= 5 km（与旧基线完全相同）
清晰单闪：N >= 20 且 dur >= 30 ms

分支检验：对 N >= 60 的大闪，按 20 ms 切片做 3D 连通分量（阈值 1.5 km），
          并跑同 3D 协方差随机点云零假设检验（结果写入 branching_null_test.json）。

输出：results/part2_flashes.csv, results/part2_summary.json, results/branching_null_test.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import statistics
from datetime import datetime, timezone

import numpy as np

ROOT = "/sharegp/home/wangyb/grand_works/grands_Calibration"
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
RES = os.path.join(BASE, "results")
CACHE = os.path.join(RES, "_cache")
RUN = os.path.join(ROOT, "data/20261207_aug19_storm_merged_du8/run_001")
NPZ = os.path.join(CACHE, "merged_iter3.npz")

T_LO = "2026-08-19T15:00"
T_HI = "2026-08-20T02:00"

REP_TARGETS = [("① 20:21:13  C 形大拐弯横切", "2026-08-19T20:21:13"),
               ("② 19:52:23  11 km 三段阶跃横切", "2026-08-19T19:52:23"),
               ("③ 21:48:19  8 km 细长主干 + 末端分裂", "2026-08-19T21:48:19"),
               ("④ 22:16:12  12 km 长距离缓降", "2026-08-19T22:16:12")]


def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def bj(t):
    return datetime.fromtimestamp(t + 8 * 3600, tz=timezone.utc).strftime("%m-%d %H:%M:%S")


def q(v, p):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.percentile(v, p)) if v else float("nan")


def load_positions():
    pos = {}
    for line in open(os.path.join(RUN, "inputs/detpos_rtksort_since24May2026.txt")):
        s = line.split()
        if len(s) < 4:
            continue
        try:
            du = int(s[0]); x, y, z = float(s[1]), float(s[2]), float(s[3])
        except ValueError:
            continue
        pos[du] = (y, -x, z)
    ids = sorted(pos)
    return pos, sum(pos[d][0] for d in ids) / len(ids), sum(pos[d][1] for d in ids) / len(ids)


def load_events(cx, cy, t_lo, t_hi, chi_max=5.0):
    d = np.load(NPZ)
    tt, az, ze, rr, chi, ndu = d["t"], d["az"], d["ze"], d["rho"], d["chi"], d["ndu"]
    zr = np.radians(ze.astype(np.float64)); ar = np.radians(az.astype(np.float64))
    z = rr.astype(np.float64) * np.cos(zr) / 1000.0
    x = rr.astype(np.float64) * np.sin(zr) * np.cos(ar) / 1000.0
    y = rr.astype(np.float64) * np.sin(zr) * np.sin(ar) / 1000.0
    rho = np.hypot(x - cx / 1000.0, y - cy / 1000.0)
    m = (tt >= t_lo) & (tt < t_hi) & (chi < chi_max) & (z > 0.0) & (z <= 7.2) & \
        ~((az >= 290.0) & (az <= 325.0) & (ze >= 88.5)) & (ndu >= 8)
    i = np.where(m)[0]
    order = i[np.argsort(tt[i], kind="stable")]
    return {"t": tt[order], "x": x[order], "y": y[order], "z": z[order], "rho": rho[order],
            "chi": chi[order].astype(np.float64), "ndu": ndu[order].astype(np.int32),
            "ze": ze[order].astype(np.float64)}


def make_flashes(t, x, y, dtmax=0.4, dmax_km=5.0):
    fl = []
    for i in range(len(t)):
        if fl:
            j = fl[-1][-1]
            if (t[i] - t[j]) <= dtmax and math.hypot(x[i] - x[j], y[i] - y[j]) <= dmax_km:
                fl[-1].append(i); continue
        fl.append([i])
    return fl


def angdiff_mod180(a, b):
    d = abs(a - b) % 360.0
    d = min(d, 360.0 - d)
    return min(d, 180.0 - d)


def rayleigh(angs):
    n = len(angs)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    c = sum(math.cos(math.radians(a)) for a in angs) / n
    s = sum(math.sin(math.radians(a)) for a in angs) / n
    R = math.hypot(c, s)
    mu = math.degrees(math.atan2(s, c)) % 360.0
    p = math.exp(-n * R * R) * (1 + (2 * R * R - R ** 4) / (4 * n))
    return R, mu, min(1.0, p)


def metrics(E, f, cx, cy, storm_dir):
    t = E["t"]; x = E["x"]; y = E["y"]; z = E["z"]
    n = len(f)
    t0 = t[f[0]]; dur = t[f[-1]] - t0
    k = max(3, min(5, n // 3))
    x0 = float(np.median(x[f[:k]])); y0 = float(np.median(y[f[:k]])); z0 = float(np.median(z[f[:k]]))
    x1 = float(np.median(x[f[-k:]])); y1 = float(np.median(y[f[-k:]])); z1 = float(np.median(z[f[-k:]]))
    dx, dy = x1 - x0, y1 - y0
    L_net = math.hypot(dx, dy)
    xs, ys = x[f], y[f]
    L_path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    mx = float(np.median(xs)); my = float(np.median(ys))
    phi = math.degrees(math.atan2(dy, dx)) % 360.0 if L_net > 1e-6 else float("nan")
    los = math.degrees(math.atan2(my - cy / 1000.0, mx - cx / 1000.0)) % 360.0
    rho = math.hypot(mx - cx / 1000.0, my - cy / 1000.0)
    tt = t[f]
    dts = np.diff(tt)
    ok = dts > 0
    sp = np.hypot(np.diff(xs), np.diff(ys))[ok] / dts[ok]
    v_slide = float("nan")
    if dur >= 0.05:
        w = min(0.05, max(0.02, dur / 4))
        cs = []
        for ii in range(int(dur / w) + 1):
            tb = t0 + ii * w
            mm = (tt >= tb) & (tt < tb + w)
            if mm.sum() >= 2:
                cs.append((float(np.median(xs[mm])), float(np.median(ys[mm])), float(np.median(tt[mm]))))
        if len(cs) >= 2:
            dd = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cs, cs[1:]))
            dtt = cs[-1][2] - cs[0][2]
            v_slide = dd / dtt * 3600.0 if dtt > 0 else float("nan")
    zs = z[f]
    return {
        "t0": float(t0), "utc": utc(t0), "bj": bj(t0), "n": n, "dur_ms": dur * 1000.0,
        "x0": x0, "y0": y0, "z0": z0, "x1": x1, "y1": y1, "z1": z1,
        "x_med": mx, "y_med": my, "rho": rho,
        "dx": dx, "dy": dy, "phi_prop": phi, "L_net": L_net, "L_path": L_path,
        "z_min": float(zs.min()), "z_max": float(zs.max()),
        "z_iqr": q(zs, 75) - q(zs, 25),
        "v_macro_kmh": L_net / (dur / 3600.0) if dur > 0 else float("nan"),
        "v_slide_kmh": v_slide,
        "v_pt_med_mps": float(np.median(sp)) if len(sp) else float("nan"),
        "los_dir": los,
        "dphi_los": angdiff_mod180(phi, los) if not math.isnan(phi) else float("nan"),
        "dphi_storm": angdiff_mod180(phi, storm_dir) if (not math.isnan(phi) and not math.isnan(storm_dir)) else float("nan"),
        "dz": z1 - z0,
        "ze_med": q(E["ze"][f], 50),
        "chi2_med": q(E["chi"][f], 50),
        "ndu_med": q(E["ndu"][f], 50),
    }


def subclusters(P, thr=1500.0):
    n = len(P)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for i in range(n):
        pi = P[i]
        for j in range(i + 1, n):
            if math.dist(pi, P[j]) < thr:
                a, b = find(i), find(j)
                if a != b:
                    par[a] = b
    return len({find(i) for i in range(n)})


def slice_max_subclusters(xs, ys, zs, tt, t0, SL=0.02):
    """按 SL 秒切片，取各切片 3D 连通子簇数的最大值（legacy 口径，与旧基线完全一致）。

    legacy 坐标 = (x_km, y_km, z_m)：与 aug19_storm_physics_20261206 的
    make_figures.py / analyze_part2.py 完全相同的混合单位写法（阈值 1500），
    因此实际等效于「垂直方向 1.5 km 连通」判据。保留它以做严格同口径新旧对比。
    单位一致的 km 版见 slice_max_subclusters_km。
    """
    nb = int((tt[-1] - t0) / SL) + 1
    mx = 0
    first2 = -1
    for i in range(nb):
        a = t0 + i * SL
        m = (tt >= a) & (tt < a + SL)
        if int(m.sum()) < 3:
            continue
        P = list(zip(xs[m].tolist(), ys[m].tolist(), (zs[m] * 1000.0).tolist()))
        c = subclusters(P)
        mx = max(mx, c)
        if c >= 2 and first2 < 0:
            first2 = i * int(SL * 1000)
    return mx, first2


def slice_max_subclusters_km(xs, ys, zs, tt, t0, SL=0.02, thr_km=1.5):
    """单位一致的 km 版 3D 连通（x, y, z 全部用 km，阈值 thr_km）。"""
    nb = int((tt[-1] - t0) / SL) + 1
    mx = 0
    first2 = -1
    for i in range(nb):
        a = t0 + i * SL
        m = (tt >= a) & (tt < a + SL)
        if int(m.sum()) < 3:
            continue
        P = list(zip(xs[m].tolist(), ys[m].tolist(), zs[m].tolist()))
        c = subclusters(P, thr=thr_km)
        mx = max(mx, c)
        if c >= 2 and first2 < 0:
            first2 = i * int(SL * 1000)
    return mx, first2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=RES)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    pos, cx, cy = load_positions()
    t_lo, t_hi = ts(T_LO), ts(T_HI)
    E = load_events(cx, cy, t_lo, t_hi, chi_max=5.0)
    print("清洗后事件 n = %d（窗口 %s → %s，chi2<5, n_du>=8）" % (len(E["t"]), T_LO, T_HI))

    # 风暴整体移向：19:00–19:40 与 21:40–22:20 质心（rho<60 km）
    def cen(s, e):
        m = (E["t"] >= ts(s)) & (E["t"] < ts(e)) & (E["rho"] < 60)
        if m.sum() < 20:
            return None
        return float(np.median(E["x"][m])), float(np.median(E["y"][m]))
    c1 = cen("2026-08-19T19:00", "2026-08-19T19:40")
    c2 = cen("2026-08-19T21:40", "2026-08-19T22:20")
    storm_dir = float("nan")
    if c1 and c2:
        storm_dir = math.degrees(math.atan2(c2[1] - c1[1], c2[0] - c1[0])) % 360.0
        print("风暴整体移向（19:20 → 22:00 质心）= %.0f°  位移 %.1f km" %
              (storm_dir, math.hypot(c2[0] - c1[0], c2[1] - c1[1])))

    out = {"dataset": "merged_complementary_DU8_V7iter3", "storm_dir_deg": storm_dir,
           "array_center": [cx, cy], "n_events": int(len(E["t"])),
           "window_utc": [T_LO, T_HI],
           "spec": {"rho_max_km": 35, "chi2_max": 5, "ndu_min": 8, "z_range_km": [1.5, 7.2],
                    "cluster": "dt<=0.4s & dist<=5km", "big_flash": "N>=20 & dur>=30ms"},
           "variants": {}}

    variants = [("core", 35.0, 5.0, 8, 0.4), ("rho25", 25.0, 5.0, 8, 0.4),
                ("chi10", 35.0, 10.0, 8, 0.4), ("ndu15", 35.0, 5.0, 15, 0.4),
                ("dt02", 35.0, 5.0, 8, 0.2), ("dt06", 35.0, 5.0, 8, 0.6)]
    cat_core = []
    fl_core_idx = None
    for name, rmax, chi, nd, dtm in variants:
        # chi2 变体需要更宽事件集，直接用同一 E（core 的 chi<5）会失效 → 单独重建
        if chi > 5.0:
            Ev = load_events(cx, cy, t_lo, t_hi, chi_max=chi)
        else:
            Ev = E
        m = (Ev["rho"] < rmax) & (Ev["chi"] < chi) & (Ev["ndu"] >= nd) & \
            (Ev["z"] >= 1.5) & (Ev["z"] <= 7.2)
        i = np.where(m)[0]
        sub = {k: Ev[k][i] for k in Ev}
        fl = make_flashes(sub["t"], sub["x"], sub["y"], dtm, 5.0)
        big = [f for f in fl if len(f) >= 20 and (sub["t"][f[-1]] - sub["t"][f[0]]) >= 0.03]
        sizes = [len(f) for f in fl]
        out["variants"][name] = {
            "rho_max": rmax, "chi2_max": chi, "ndu_min": int(nd), "dt_max": dtm,
            "n_events": int(len(i)), "n_flash": len(fl), "n_flash_big": len(big),
            "size_med": float(np.median(sizes)) if sizes else float("nan"),
            "size_p90": q(sizes, 90), "size_max": max(sizes) if sizes else 0,
        }
        print("\n[%s] rho<%g chi2<%g ndu>=%d dt<%.1fs : ev=%d flash=%d (N>=20&dur>=30ms: %d) "
              "单闪点数中位 %.0f p90 %.0f max %d" %
              (name, rmax, chi, nd, dtm, len(i), len(fl), len(big),
               out["variants"][name]["size_med"], out["variants"][name]["size_p90"],
               out["variants"][name]["size_max"]))
        if name == "core":
            fl_core_idx = (sub, fl, big)

    sub, fl, big = fl_core_idx
    M = [metrics(sub, f, cx, cy, storm_dir) for f in big]

    Rr, mu, p = rayleigh([m["phi_prop"] for m in M if not math.isnan(m["phi_prop"])])
    z0 = [m["z0"] for m in M]; dz = [m["dz"] for m in M]
    vm = [m["v_macro_kmh"] for m in M if not math.isnan(m["v_macro_kmh"])]
    vs = [m["v_slide_kmh"] for m in M if not math.isnan(m["v_slide_kmh"])]
    dphiL = [m["dphi_los"] for m in M if not math.isnan(m["dphi_los"])]
    dphiS = [m["dphi_storm"] for m in M if not math.isnan(m["dphi_storm"])]
    print("\n=== 近场核心 %d 次清晰单闪（rho<35, chi2<5, n_du>=8, 1.5<=z<=7.2, N>=20, dur>=30ms）===" % len(M))
    print("  初始高度 z0: 中位 %.2f 均值 %.2f IQR %.2f-%.2f km" %
          (statistics.median(z0), statistics.mean(z0), q(z0, 25), q(z0, 75)))
    print("  z0 直方(0.5km): %s" % dict(sorted(collections.Counter(round(v * 2) / 2 for v in z0).items())))
    print("  Δz=z_end-z0: 中位 %+.2f km ; 向上 %d / 向下 %d / 近水平(|Δz|<0.5) %d" %
          (statistics.median(dz), sum(1 for d in dz if d > 0.5), sum(1 for d in dz if d < -0.5),
           sum(1 for d in dz if abs(d) <= 0.5)))
    print("  z_min/z_max 中位 %.2f / %.2f km ; 垂直延伸 中位 %.2f" %
          (statistics.median([m["z_min"] for m in M]), statistics.median([m["z_max"] for m in M]),
           statistics.median([m["z_max"] - m["z_min"] for m in M])))
    print("  传播方位 Rayleigh: R_bar=%.3f  平均方向=%.0f°  p=%.3e  (N=%d)" % (Rr, mu, p, len(M)))
    print("  v_macro 中位 %.0f km/h (p10 %.0f, p90 %.0f)" % (statistics.median(vm), q(vm, 10), q(vm, 90)))
    print("  v_slide 中位 %.0f km/h (p10 %.0f, p90 %.0f)" % (statistics.median(vs), q(vs, 10), q(vs, 90)))
    print("  |φ_prop - 视线| 中位 %.0f°  (p10 %.0f, p90 %.0f)" % (statistics.median(dphiL), q(dphiL, 10), q(dphiL, 90)))
    print("  |φ_prop - 风暴移向| 中位 %.0f°  (p10 %.0f, p90 %.0f)" % (statistics.median(dphiS), q(dphiS, 10), q(dphiS, 90)))
    ln = [m["L_net"] for m in M]; lp = [m["L_path"] for m in M]
    print("  L_net 中位 %.2f km ; L_path 中位 %.2f km ; L_path/L_net 中位 %.2f" %
          (statistics.median(ln), statistics.median(lp),
           statistics.median([b / a for a, b in zip(ln, lp) if a > 0.01])))
    out["core"] = {
        "n_flash_big": len(M),
        "z0_med": statistics.median(z0), "z0_mean": statistics.mean(z0),
        "z0_iqr": [q(z0, 25), q(z0, 75)],
        "dz_med": statistics.median(dz),
        "up": sum(1 for d in dz if d > 0.5), "down": sum(1 for d in dz if d < -0.5),
        "flat": sum(1 for d in dz if abs(d) <= 0.5),
        "rayleigh_R": Rr, "rayleigh_mu": mu, "rayleigh_p": p,
        "v_macro_med": statistics.median(vm), "v_slide_med": statistics.median(vs),
        "v_macro_p10": q(vm, 10), "v_macro_p90": q(vm, 90),
        "dphi_los_med": statistics.median(dphiL), "dphi_storm_med": statistics.median(dphiS),
        "L_net_med": statistics.median(ln), "L_path_med": statistics.median(lp),
        "dur_ms_med": statistics.median([m["dur_ms"] for m in M]),
        "L_path_over_Lnet_med": statistics.median([b / a for a, b in zip(ln, lp) if a > 0.01]),
    }
    with open(os.path.join(a.outdir, "part2_flashes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(M[0].keys()))
        w.writeheader()
        for m in M:
            w.writerow(m)
    print("  wrote part2_flashes.csv (N=%d)" % len(M))

    # ---------------- 分支形成（N>=60，20 ms 3D 连通分量） ----------------
    print("\n=== 分支形成检验（N>=60，20 ms 切片，3D 连通阈值 1.5 km）===")
    t = sub["t"]; x = sub["x"]; y = sub["y"]; z = sub["z"]
    fl60 = [f for f in fl if len(f) >= 60]
    print("N>=60 的闪电数 = %d（最大点数 %d）" % (len(fl60), max((len(f) for f in fl60), default=0)))
    pat = collections.Counter()
    branch_rows = []
    for f in fl60:
        t0 = float(t[f[0]])
        xs, ys, zs, tts = x[f], y[f], z[f], t[f]
        mx, first2 = slice_max_subclusters(xs, ys, zs, tts, t0, 0.02)
        if mx >= 3:
            cls = "多支路分裂(>=3)"
        elif mx == 2:
            cls = "二分叉"
        else:
            cls = "单向单主干"
        pat[cls] += 1
        branch_rows.append({"utc": utc(t0), "n": len(f),
                            "dur_ms": float((tts[-1] - t0) * 1000.0),
                            "max_subclusters": int(mx), "class": cls,
                            "dz_total": float(zs.max() - zs.min()),
                            "first_branch_ms": int(first2)})
    print("模式分布:", dict(pat))
    for r in sorted(branch_rows, key=lambda r: -r["n"])[:10]:
        print("  %s n=%3d dur=%5.0fms 最大子簇=%d  %s  Δz=%.2fkm 首次分叉@%dms" %
              (r["utc"][5:], r["n"], r["dur_ms"], r["max_subclusters"], r["class"],
               r["dz_total"], r["first_branch_ms"]))
    out["branching"] = {"n_flash_ge60": len(fl60), "pattern_counts": dict(pat), "rows": branch_rows}

    # ---------------- 零检验：同 3D 协方差随机点云 ----------------
    print("\n=== 分支零检验（同 3D 协方差随机点云，20 ms 切片）===")
    rng = np.random.default_rng(2026)
    obs_ge3, nul_ge3 = 0, 0
    for f in fl60:
        t0 = float(t[f[0]])
        xs, ys, zs, tts = x[f], y[f], z[f], t[f]
        mx, _ = slice_max_subclusters(xs, ys, zs, tts, t0, 0.02)
        if mx >= 3:
            obs_ge3 += 1
        C = np.cov(np.array([xs, ys, zs * 1000.0]))
        mu3 = np.array([float(np.median(xs)), float(np.median(ys)), float(np.median(zs * 1000.0))])
        nb = int((tts[-1] - t0) / 0.02) + 1
        impn = 0
        for i in range(nb):
            aa = t0 + i * 0.02
            g = (tts >= aa) & (tts < aa + 0.02)
            cnt = int(g.sum())
            if cnt < 3:
                continue
            G = rng.multivariate_normal(mu3, C, cnt)
            impn = max(impn, subclusters([tuple(v) for v in G]))
        if impn >= 3:
            nul_ge3 += 1
    null_frac = 100.0 * nul_ge3 / max(len(fl60), 1)
    obs_frac = 100.0 * obs_ge3 / max(len(fl60), 1)
    print("  [legacy 混合单位] 实测 >=3 子簇: %.0f%% (%d/%d) ; 同协方差随机: %.0f%% (%d/%d)" %
          (obs_frac, obs_ge3, len(fl60), null_frac, nul_ge3, len(fl60)))

    # ---- 单位一致（x, y, z 全 km，thr 1.5 km）版本，作为稳健性对照 ----
    print("\n=== 分支零检验 v2（单位一致 km 版，thr = 1.5 km）===")
    rng2 = np.random.default_rng(2027)
    pat2 = collections.Counter()
    obs2_ge3, nul2_ge3 = 0, 0
    obs2_ge2 = 0
    for f in fl60:
        t0 = float(t[f[0]])
        xs, ys, zs, tts = x[f], y[f], z[f], t[f]
        mx, _ = slice_max_subclusters_km(xs, ys, zs, tts, t0, 0.02, 1.5)
        pat2["多支路分裂(>=3)" if mx >= 3 else ("二分叉" if mx == 2 else "单向单主干")] += 1
        if mx >= 3:
            obs2_ge3 += 1
        if mx >= 2:
            obs2_ge2 += 1
        C = np.cov(np.array([xs, ys, zs]))
        mu3 = np.array([float(np.median(xs)), float(np.median(ys)), float(np.median(zs))])
        nb = int((tts[-1] - t0) / 0.02) + 1
        impn = 0
        for i in range(nb):
            aa = t0 + i * 0.02
            g = (tts >= aa) & (tts < aa + 0.02)
            cnt = int(g.sum())
            if cnt < 3:
                continue
            G = rng2.multivariate_normal(mu3, C, cnt)
            impn = max(impn, subclusters([tuple(v) for v in G], thr=1.5))
        if impn >= 3:
            nul2_ge3 += 1
    print("  模式分布:", dict(pat2))
    print("  实测 >=3 子簇: %.0f%% (%d/%d) ; >=2 子簇: %.0f%% ; 同协方差随机 >=3: %.0f%% (%d/%d)" %
          (100.0 * obs2_ge3 / len(fl60), obs2_ge3, len(fl60), 100.0 * obs2_ge2 / len(fl60),
           100.0 * nul2_ge3 / len(fl60), nul2_ge3, len(fl60)))
    json.dump({"dataset": "merged_complementary_DU8_V7iter3",
               "spec": {"ndu_min": 8, "rho_max_km": 35, "chi2_max": 5, "N_min": 60,
                        "slice_ms": 20, "connect_thr_km": 1.5, "null": "same-3D-covariance Gaussian, same timestamps"},
               "n_flash_ge60": len(fl60), "obs_frac_ge3": obs_frac, "null_frac_ge3": null_frac,
               "obs_n": obs_ge3, "null_n": nul_ge3,
               "pattern_counts": dict(pat),
               "units_note": "legacy 口径坐标=(x_km, y_km, z_m)、thr=1500 —— 与旧基线脚本逐字相同，等效于垂直 1.5 km 连通",
               "unit_consistent_km": {
                   "thr_km": 1.5, "pattern_counts": dict(pat2),
                   "obs_frac_ge3": 100.0 * obs2_ge3 / len(fl60), "obs_frac_ge2": 100.0 * obs2_ge2 / len(fl60),
                   "null_frac_ge3": 100.0 * nul2_ge3 / len(fl60),
                   "obs_n_ge3": obs2_ge3, "null_n_ge3": nul2_ge3}}, 
              open(os.path.join(a.outdir, "branching_null_test.json"), "w"), indent=1, ensure_ascii=False)

    # ---------------- 代表性闪电点数 + 近场前 10 大闪 ----------------
    top = sorted([{"utc": utc(t[f[0]]), "n": len(f),
                   "dur_ms": float((t[f[-1]] - t[f[0]]) * 1000.0),
                   "rho": float(np.median(sub["rho"][f])),
                   "z0": float(np.median(z[f[:max(3, min(5, len(f) // 3))]])),
                   "chi2": float(np.median(sub["chi"][f])),
                   "ndu": float(np.median(sub["ndu"][f]))} for f in fl],
                  key=lambda r: -r["n"])[:10]
    print("\n=== 近场（rho<35 km）点数前 10 大闪 ===")
    print("%-21s %6s %8s %8s %6s %6s %5s" % ("UTC", "N", "dur_ms", "rho_km", "z0_km", "chi2", "ndu"))
    for r in top:
        print("%-21s %6d %8.0f %8.2f %6.2f %6.2f %5.0f" %
              (r["utc"], r["n"], r["dur_ms"], r["rho"], r["z0"], r["chi2"], r["ndu"]))
    out["top10_near_field"] = top

    print("\n=== 4 次代表性闪电在近场目录中的匹配（供图 04 使用）===")
    rep = []
    for lab, tsx in REP_TARGETS:
        tc = ts(tsx)
        best = None
        for f in fl:
            if abs(float(t[f[0]]) - tc) <= 2.0 and len(f) >= 20:
                if best is None or len(f) > len(best):
                    best = f
        if best is None:
            print("  %s : 未在近场目录中匹配到" % lab)
            rep.append({"label": lab, "match": False})
            continue
        r = {"label": lab, "match": True, "t0": utc(float(t[best[0]])), "n": len(best),
             "dur_ms": float((t[best[-1]] - t[best[0]]) * 1000.0),
             "rho": float(np.median(sub["rho"][best]))}
        rep.append(r)
        print("  %s : N=%d dur=%.0fms rho=%.1fkm t0=%s" %
              (lab, r["n"], r["dur_ms"], r["rho"], r["t0"]))
    out["representative_near_field"] = rep

    json.dump(out, open(os.path.join(a.outdir, "part2_summary.json"), "w"),
              indent=1, ensure_ascii=False, default=float)
    print("\nwrote %s/{part2_summary.json, part2_flashes.csv, branching_null_test.json}" % a.outdir)


if __name__ == "__main__":
    main()
