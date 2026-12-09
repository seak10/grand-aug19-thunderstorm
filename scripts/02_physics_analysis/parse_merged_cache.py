#!/usr/bin/env python3
"""一次性解析「完整互补 + DU≥8 (V7 iter3)」重建结果，缓存为 npz。

数据源（只读）：
  data/20261207_aug19_storm_merged_du8/run_001/results/v7_merged/iter3/SWM_merged_iter3.yaml
  （已涵盖 2026-08-19 00:00 → 2026-08-20 03:00 UTC，无需再拼 aug20rest）

输出：
  aug19_storm_merged_du8_20261207/results/_cache/merged_iter3.npz
    t     : float64  事件时间（UNIX 秒，UTC = GPS 秒 − 18 s）
    az    : float32  方位角 az (deg)
    ze    : float32  天顶角 ze (deg)
    rho   : float32  斜距 R (m)
    chi   : float32  chi2
    ndu   : int16    参与 DU 数（du_id 列表长度；本数据集已统一 min-antennas=8）

解析即施加的质量门（与全部分析/出图脚本一致的基础门）：
  2050 < rho < 499000  m      （2 km / 500 km 钳位剔除）
  chi_square < 20             （宽松预设门，后续分析再收紧到 <5）
时间窗口不做过滤 —— 由下游脚本按各自窗口切片。

用法：
  MPLCONFIGDIR=/tmp/mplcache /share02/crrdata/home/wangyb/anaconda3/bin/python \
      aug19_storm_merged_du8_20261207/parse_merged_cache.py
"""
from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np

ROOT = "/sharegp/home/wangyb/grand_works/grands_Calibration"
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
CACHE = os.path.join(BASE, "results", "_cache")
SRC = os.path.join(ROOT, "data/20261207_aug19_storm_merged_du8/run_001/"
                          "results/v7_merged/iter3/SWM_merged_iter3.yaml")

GPS_UTC_OFFSET = 18.0
CHI_MAX = 20.0
RHO_MIN = 2050.0
RHO_MAX = 499000.0

KEY = re.compile(r"^'([0-9.]+)_")
FLD = re.compile(r"^  (rho|zenith|azimuth|chi_square):\s*(\S+)")


def parse(path, chi_max=CHI_MAX, rho_min=RHO_MIN, rho_max=RHO_MAX):
    """流式解析：返回 t, az, ze, rho, chi, ndu（仅保留基础质量门内事件）+ 逐步剔除计数。"""
    az, ze, chi, rr, tt, du = [], [], [], [], [], []
    cur = None
    nd = 0
    in_du = False
    stats = {"n_events_total": 0, "drop_chi2_ge20": 0, "drop_rho_le2050m": 0,
             "drop_rho_ge499km": 0, "drop_incomplete_fields": 0, "n_kept": 0}

    def flush(c, n):
        if c is None:
            return
        if len(c) < 4:
            stats["drop_incomplete_fields"] += 1
            return
        stats["n_events_total"] += 1
        if not chi_max > c["chi_square"]:
            stats["drop_chi2_ge20"] += 1
            return
        if c["rho"] <= rho_min:
            stats["drop_rho_le2050m"] += 1
            return
        if c["rho"] >= rho_max:
            stats["drop_rho_ge499km"] += 1
            return
        az.append(c["azimuth"]); ze.append(c["zenith"]); chi.append(c["chi_square"])
        rr.append(c["rho"]); tt.append(c["t"]); du.append(n)
        stats["n_kept"] += 1

    with open(path, "r", buffering=1 << 23) as f:
        for line in f:
            if line[0] == "'":
                flush(cur, nd)
                cur = {"t": float(KEY.match(line).group(1)) - GPS_UTC_OFFSET}
                nd = 0
                in_du = False
                continue
            if cur is None:
                continue
            c2 = line[2] if len(line) > 2 else ""
            if line.startswith("  du_id:"):
                in_du = True
                continue
            if in_du:
                if line.startswith("  - "):
                    nd += 1
                    continue
                in_du = False
            if c2 in ("r", "z", "a", "c"):
                m = FLD.match(line)
                if m:
                    cur[m.group(1)] = float(m.group(2))
    flush(cur, nd)
    d = {"t": np.asarray(tt, np.float64),
         "az": np.asarray(az, np.float32),
         "ze": np.asarray(ze, np.float32),
         "rho": np.asarray(rr, np.float32),
         "chi": np.asarray(chi, np.float32),
         "ndu": np.asarray(du, np.int16)}
    return d, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=os.path.join(CACHE, "merged_iter3.npz"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out) and not a.force:
        d = np.load(a.out)
        print("cache exists: %s  n=%d" % (a.out, len(d["t"])))
        return

    print("parsing %s (%.1f MB) ..." % (os.path.basename(a.src), os.path.getsize(a.src) / 1e6), flush=True)
    t0 = time.time()
    d, stats = parse(a.src)
    print("  parsed in %.1f s ; kept n = %d" % (time.time() - t0, len(d["t"])), flush=True)
    print("  drop stats:", stats, flush=True)

    order = np.argsort(d["t"], kind="stable")
    d = {k: v[order] for k, v in d.items()}
    np.savez_compressed(a.out, **d)
    print("  wrote %s (%.1f MB)" % (a.out, os.path.getsize(a.out) / 1e6))
    import json
    sp = os.path.join(os.path.dirname(a.out), "merged_iter3.parse_stats.json")
    json.dump({"source": a.src, "source_bytes": os.path.getsize(a.src),
               "time_convention": "UTC = GPS - 18 s",
               "gate": {"chi_max": CHI_MAX, "rho_min": RHO_MIN, "rho_max": RHO_MAX},
               "drop_stats": stats, "elapsed_s": round(time.time() - t0, 2)},
              open(sp, "w"), indent=1, ensure_ascii=False)
    print("  wrote %s" % sp)

    import datetime as _dt

    def u(t):
        return _dt.datetime.fromtimestamp(float(t), tz=_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    print("  time span UTC : %s -> %s" % (u(d["t"].min()), u(d["t"].max())))
    print("  ndu           : min %d / med %d / max %d ; n_du>=8 = %d (%.1f%%)" %
          (d["ndu"].min(), int(np.median(d["ndu"])), d["ndu"].max(),
           int((d["ndu"] >= 8).sum()), 100.0 * float((d["ndu"] >= 8).mean())))
    print("  chi2          : med %.2f (p90 %.2f) ; rho med %.1f km" %
          (float(np.median(d["chi"])), float(np.percentile(d["chi"], 90)), float(np.median(d["rho"])) / 1000.0))


if __name__ == "__main__":
    main()
