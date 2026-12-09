#!/usr/bin/env python3
"""2026-08-19 近场雷暴：三维时空规律（完整互补 + DU≥8 / V7 iter3 重算版）。

数据源（只读）：
  data/20261207_aug19_storm_merged_du8/run_001/results/v7_merged/iter3/SWM_merged_iter3.yaml
  → 已缓存为 results/_cache/merged_iter3.npz（见 parse_merged_cache.py）
  ＊ 该数据已涵盖 2026-08-19 00:00 → 2026-08-20 03:00 UTC，**无需再拼 aug20rest**

几何口径：cw90，(x,y) <- (y,-x)；源位置 = R*(sin ze cos az, sin ze cos az, cos ze)
时间口径：UTC = GPS 秒 - 18 s

基础门（已在缓存里施加）：2050 < R < 499000 m、chi2 < 20
主研究窗 + 清洗口径（本脚本施加）：
  2026-08-19 15:00 → 2026-08-20 02:00 UTC（11 h）
  chi2 < 5、z > 0、z <= 7.2 km（飞机巡航层）、~(az in [290,325] & ze >= 88.5)（固定地平源）
  并记录 n_du >= 8

输出：results/timeline_10min.csv, results/phases.json, results/part1_storm_evolution.json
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

T_START = "2026-08-19T15:00:00"
T_END = "2026-08-20T02:00:00"

PHASES_META = [("P1 初生/逼近期", "2026-08-19T15:00", "2026-08-19T19:00"),
               ("P2 快速增强期", "2026-08-19T19:00", "2026-08-19T21:40"),
               ("P3 成熟/近场爆发期", "2026-08-19T21:40", "2026-08-19T22:40"),
               ("P4 减弱/远离消散期", "2026-08-19T22:40", "2026-08-20T02:00")]


def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def bj(t):
    return datetime.fromtimestamp(t + 8 * 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def q(v, p):
    if len(v) == 0:
        return float("nan")
    return float(np.percentile(np.asarray(v, float), p))


def load_positions():
    pos = {}
    for line in open(os.path.join(RUN, "inputs/detpos_rtksort_since24May2026.txt")):
        p = line.split()
        if len(p) < 4:
            continue
        try:
            du = int(p[0]); x, y, z = float(p[1]), float(p[2]), float(p[3])
        except ValueError:
            continue
        pos[du] = (y, -x, z)          # cw90
    ids = sorted(pos)
    cx = sum(pos[d][0] for d in ids) / len(ids)
    cy = sum(pos[d][1] for d in ids) / len(ids)
    xs = [pos[d][0] for d in ids]; ys = [pos[d][1] for d in ids]
    aperture = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return pos, ids, cx, cy, aperture


def load_clean(cx, cy, t0, t1, chi_max=5.0, ndu_min=8):
    """从缓存数组重建清洗后事件表（含 rho / x / y / z / ndu）。"""
    d = np.load(NPZ)
    tt, az, ze, rr, chi, ndu = d["t"], d["az"], d["ze"], d["rho"], d["chi"], d["ndu"]
    zr = np.radians(ze.astype(np.float64)); ar = np.radians(az.astype(np.float64))
    z = rr.astype(np.float64) * np.cos(zr) / 1000.0
    x = rr.astype(np.float64) * np.sin(zr) * np.cos(ar) / 1000.0
    y = rr.astype(np.float64) * np.sin(zr) * np.sin(ar) / 1000.0
    rho = np.hypot(x - cx / 1000.0, y - cy / 1000.0)
    inwin = (tt >= t0) & (tt < t1)
    m_chi = chi < chi_max
    m_zlo = z > 0.0
    m_zhi = z <= 7.2
    m_fix = (az >= 290.0) & (az <= 325.0) & (ze >= 88.5)
    m_ndu = ndu >= ndu_min
    keep = inwin & m_chi & m_zlo & m_zhi & ~m_fix & m_ndu
    drop = {
        "n_baseline_gated_cache": int(len(tt)),
        "n_in_window_preclean": int(inwin.sum()),
        "drop_chi2_ge5": int((inwin & ~m_chi).sum()),
        "drop_underground_z<=0": int((inwin & m_chi & ~m_zlo).sum()),
        "drop_aircraft_layer_z>7.2km": int((inwin & m_chi & m_zlo & ~m_zhi).sum()),
        "drop_fixed_source_290_325": int((inwin & m_chi & m_zlo & m_zhi & m_fix).sum()),
        "drop_ndu_lt8": int((inwin & m_chi & m_zlo & m_zhi & ~m_fix & ~m_ndu).sum()),
        "n_kept": int(keep.sum()),
    }
    i = np.where(keep)[0]
    return {"t": tt[i], "x": x[i], "y": y[i], "z": z[i], "rho": rho[i],
            "az": az[i].astype(np.float64), "ze": ze[i].astype(np.float64),
            "chi": chi[i].astype(np.float64), "ndu": ndu[i].astype(np.int32)}, drop


def hull_area(P):
    if len(P) < 3:
        return 0.0
    pts = sorted(set(P))

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo = []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    up = []
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    H = lo[:-1] + up[:-1]
    if len(H) < 3:
        return 0.0
    return abs(sum(H[i][0] * H[(i + 1) % len(H)][1] - H[(i + 1) % len(H)][0] * H[i][1]
                   for i in range(len(H)))) / 2.0


def area90(P):
    if len(P) < 10:
        return 0.0
    cx = statistics.median([p[0] for p in P])
    cy = statistics.median([p[1] for p in P])
    idx = sorted(range(len(P)), key=lambda i: math.hypot(P[i][0] - cx, P[i][1] - cy))
    keep = [P[i] for i in idx[:max(10, int(0.9 * len(P)))]]
    return hull_area(keep)


def make_flashes(t, x, y, dtmax=0.4, dmax_km=5.0):
    """按时间 + 空间连通切单次闪电（返回索引列表）。"""
    order = np.argsort(t, kind="stable")
    fl = []
    for i in order:
        if fl:
            j = fl[-1][-1]
            if (t[i] - t[j]) <= dtmax and math.hypot(x[i] - x[j], y[i] - y[j]) <= dmax_km:
                fl[-1].append(int(i)); continue
        fl.append([int(i)])
    return fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=RES)
    ap.add_argument("--dtmax", type=float, default=0.4)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    pos, ids, cx, cy, aperture = load_positions()
    print("阵列质心 (%.1f, %.1f) m ; 孔径对角 D = %.0f m ; 参与 DU = %d" % (cx, cy, aperture, len(ids)))

    t0 = ts(T_START); t1 = ts(T_END)
    E, drop = load_clean(cx, cy, t0, t1)
    print("缓存基础门后 = %d ; 主研究窗内清洗前 = %d" % (drop["n_baseline_gated_cache"], drop["n_in_window_preclean"]))
    print("剔除统计:", {k: v for k, v in drop.items() if k.startswith("drop")})
    print("保留 = %d" % drop["n_kept"])

    t, x, y, z, rho = E["t"], E["x"], E["y"], E["z"], E["rho"]

    # ---------------- 第一部分：10 分钟桶 ----------------
    BIN = 600
    key = (t // BIN).astype(np.int64)
    fl_all = make_flashes(t, x, y, a.dtmax, 5.0)
    flbin = collections.Counter(int(t[f[0]] // BIN) for f in fl_all)
    tl = []
    for k in range(t0 // BIN, t1 // BIN):
        m = key == k
        g = int(m.sum())
        Zl = z[m]; Rl = rho[m]
        P = list(zip(x[m].tolist(), y[m].tolist()))
        tl.append({
            "utc": utc(k * BIN), "bj": bj(k * BIN),
            "n": g, "rate_per_min": g / (BIN / 60.0),
            "n_flash": flbin.get(k, 0), "flash_per_min": flbin.get(k, 0) / (BIN / 60.0),
            "cx": float(np.median(x[m])) if g else float("nan"),
            "cy": float(np.median(y[m])) if g else float("nan"),
            "rho_med": q(Rl, 50),
            "z_p10": q(Zl, 10), "z_med": q(Zl, 50), "z_p90": q(Zl, 90),
            "z_thick": (q(Zl, 90) - q(Zl, 10)) if g else float("nan"),
            "area90_km2": area90(P) if g else 0.0,
            "n_du_ge8": g,                      # 本数据集全部事例已满足 n_du>=8
            "n_du_ge8_frac": 1.0 if g else float("nan"),
        })
    print("\n=== 10 分钟桶（08-19 15:00 -> 08-20 02:00 UTC）===")
    print("%17s %16s %7s %8s %6s %7s %8s %7s %7s %7s %9s" %
          ("UTC", "北京时间", "n", "ev/min", "flash", "fl/min", "rho_km", "z_p10", "z_med", "z_p90", "面积km2"))
    for r in tl:
        print("%17s %16s %7d %8.0f %6d %7.1f %8.1f %7.2f %7.2f %7.2f %9.1f" %
              (r["utc"][5:], r["bj"][5:], r["n"], r["rate_per_min"], r["n_flash"], r["flash_per_min"],
               r["rho_med"], r["z_p10"], r["z_med"], r["z_p90"], r["area90_km2"]))

    with open(os.path.join(a.outdir, "timeline_10min.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tl[0].keys()))
        w.writeheader(); w.writerows(tl)

    # ---------------- 分阶段（沿用旧基线四阶段边界，便于同口径对比） ----------------
    phases = []
    print("\n=== 分阶段三维对比 ===")
    for name, s, e in PHASES_META:
        tsp = ts(s); tep = ts(e)
        m = (t >= tsp) & (t < tep)
        g = int(m.sum())
        if not g:
            continue
        Zl = z[m]; Rl = rho[m]; Pl = list(zip(x[m].tolist(), y[m].tolist()))
        gf = [f for f in fl_all if tsp <= t[f[0]] < tep]
        sizes = [len(f) for f in gf]
        durs = [(t[f[-1]] - t[f[0]]) * 1000 for f in gf]
        h = (tep - tsp) / 3600.0
        a_m = (t >= tsp) & (t < tsp + 600)
        b_m = (t >= tep - 600) & (t < tep)
        mv_dir = float("nan"); mv_spd = float("nan")
        if a_m.sum() > 5 and b_m.sum() > 5:
            cxa, cya = float(np.median(x[a_m])), float(np.median(y[a_m]))
            cxb, cyb = float(np.median(x[b_m])), float(np.median(y[b_m]))
            mv_dir = math.degrees(math.atan2(cyb - cya, cxb - cxa)) % 360.0
            mv_spd = math.hypot(cxb - cxa, cyb - cya) / h
        d = {
            "phase": name, "utc_start": s, "utc_end": e, "bj_start": bj(tsp), "bj_end": bj(tep),
            "dur_h": h, "n_events": g, "n_flash": len(gf),
            "ev_per_min": g / (h * 60.0), "flash_per_min": len(gf) / (h * 60.0),
            "rho_med": q(Rl, 50), "rho_p10": q(Rl, 10), "rho_p90": q(Rl, 90),
            "z_p10": q(Zl, 10), "z_med": q(Zl, 50), "z_p90": q(Zl, 90),
            "z_thick": q(Zl, 90) - q(Zl, 10),
            "cx_med": float(np.median(x[m])), "cy_med": float(np.median(y[m])),
            "area90_km2": area90(Pl),
            "flash_n_med": statistics.median(sizes) if sizes else float("nan"),
            "flash_n_p90": q(sizes, 90) if sizes else float("nan"),
            "flash_dur_ms_med": statistics.median(durs) if durs else float("nan"),
            "move_dir_deg": mv_dir, "move_speed_kmh": mv_spd,
            "n_du_ge8": g, "n_du_ge8_frac": 1.0,
            "ndu_med": float(np.median(E["ndu"][m])),
        }
        phases.append(d)
        print("[%s] %s-%s (北京 %s-%s)  h=%.1f  n=%d  flash=%d  ev/min=%.0f  fl/min=%.1f" %
              (name, s[11:16], e[11:16], d["bj_start"][5:], d["bj_end"][5:], h, g, len(gf),
               d["ev_per_min"], d["flash_per_min"]))
        print("     rho p10/med/p90 = %.1f/%.1f/%.1f km ; z p10/med/p90 = %.2f/%.2f/%.2f km ; 厚度=%.2f km ; area90=%.1f km2" %
              (d["rho_p10"], d["rho_med"], d["rho_p90"], d["z_p10"], d["z_med"], d["z_p90"],
               d["z_thick"], d["area90_km2"]))
        print("     系统移向 %.0f° 移速 %.1f km/h ; 单闪点数中位 %.0f (p90 %.0f), 时长中位 %.0f ms ; n_du 中位 %.0f" %
              (d["move_dir_deg"], d["move_speed_kmh"], d["flash_n_med"], d["flash_n_p90"],
               d["flash_dur_ms_med"], d["ndu_med"]))

    with open(os.path.join(a.outdir, "phases.json"), "w") as f:
        json.dump(phases, f, indent=1, ensure_ascii=False)

    # 峰值
    ipk = int(np.argmax([r["flash_per_min"] for r in tl]))
    irate = int(np.argmax([r["rate_per_min"] for r in tl]))
    print("\n峰值闪电频次 %.1f fl/min @ %s UTC（北京 %s）" %
          (tl[ipk]["flash_per_min"], tl[ipk]["utc"][5:16], tl[ipk]["bj"][5:16]))
    print("峰值脉冲率   %.0f ev/min @ %s UTC（北京 %s）" %
          (tl[irate]["rate_per_min"], tl[irate]["utc"][5:16], tl[irate]["bj"][5:16]))

    # 距离分档的 z 耦合检验
    print("\n=== 距离分档的 z 分布（检查 rho-z 耦合伪影）===")
    band = []
    for lo, hi in ((0, 20), (20, 35), (35, 60), (60, 150)):
        m = (rho >= lo) & (rho < hi)
        if m.sum() == 0:
            continue
        Zb = z[m]
        row = {"band_km": "%d-%d" % (lo, hi), "n": int(m.sum()),
               "z_p10": q(Zb, 10), "z_med": q(Zb, 50), "z_p90": q(Zb, 90),
               "z_thick": q(Zb, 90) - q(Zb, 10), "ze_med": q(E["ze"][m], 50)}
        band.append(row)
        print("  rho %-7s n=%7d  z p10/med/p90 = %.2f/%.2f/%.2f  厚度=%.2f  ze_med=%.2f°" %
              (row["band_km"], row["n"], row["z_p10"], row["z_med"], row["z_p90"],
               row["z_thick"], row["ze_med"]))

    jout = {"timeline": tl, "phases": phases, "z_vs_rho_bands": band,
            "drop_stats": drop, "n_kept": drop["n_kept"], "n_flash": len(fl_all),
            "array_center": [cx, cy], "aperture_m": aperture,
            "source": "data/20261207_aug19_storm_merged_du8/run_001/results/v7_merged/iter3/SWM_merged_iter3.yaml",
            "dataset": "merged_complementary_DU8_V7iter3",
            "clean_spec": {"chi2_max": 5.0, "z_range_km": [0.0, 7.2], "ndu_min": 8,
                           "fixed_source_cut": "~(290<=az<=325 & ze>=88.5)",
                           "window_utc": [T_START, T_END]},
            "peak_flash_per_min": tl[ipk]["flash_per_min"], "peak_flash_utc": tl[ipk]["utc"],
            "peak_rate_per_min": tl[irate]["rate_per_min"], "peak_rate_utc": tl[irate]["utc"]}
    json.dump(jout, open(os.path.join(a.outdir, "part1_storm_evolution.json"), "w"),
              indent=1, ensure_ascii=False)
    print("\nwrote %s/{timeline_10min.csv, phases.json, part1_storm_evolution.json}" % a.outdir)


if __name__ == "__main__":
    main()
