#!/usr/bin/env python3
"""对比探针：4 次代表性闪电在「旧基线数据」与「完整互补 + DU≥8」中的点数 N。

两种口径：
  --mode strict-full  （默认，与图 04 / Part 2 主口径完全相同）
      时间窗 2026-08-19 15:00 → 2026-08-20 02:00 UTC
      chi2<5、n_du>=8、1.5<=z<=7.2 km、~(290<=az<=325 & ze>=88.5)、rho<35 km
      选闪：SD.pick_rep_flashes（窗口 [t−1.0, t+2.0] s、dt<=0.4 s/5 km、
            |t0−t|<=2 s 且 N>=20 的最大簇）
  --mode loose        （旧 fig4 的宽松口径，仅作参考）
      仅 chi2<20 & 2050<R<499000；窗口 [t−0.2, t+1.6] s、dt<=0.4 s/5 km、N>=40

用法：
  python probe_rep_flash_points.py --tag old_strict --run <old run_001> \
      --src <w3.yaml> --src <aug20rest.yaml>
  python probe_rep_flash_points.py --tag new_strict --src <merged.yaml>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = "/sharegp/home/wangyb/grand_works/grands_Calibration"
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
sys.path.insert(0, BASE)
import storm_data as SD


def load_parser():
    spec = importlib.util.spec_from_file_location("pmc", os.path.join(BASE, "parse_merged_cache.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.parse


def utc(t):
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def build_events(srcs, run, mode):
    parse = load_parser()
    az, ze, rr, tt, chi, ndu = [], [], [], [], [], []
    for s in srcs:
        d, _ = parse(s)
        for k, acc in (("az", az), ("ze", ze), ("rho", rr), ("t", tt), ("chi", chi), ("ndu", ndu)):
            acc.append(d[k])
        print("  %-64s n=%d" % (os.path.basename(s), len(d["t"])))
    az = np.concatenate(az).astype(np.float64); ze = np.concatenate(ze).astype(np.float64)
    rr = np.concatenate(rr).astype(np.float64); tt = np.concatenate(tt)
    chi = np.concatenate(chi).astype(np.float64); ndu = np.concatenate(ndu).astype(np.int32)

    zr = np.radians(ze); ar = np.radians(az)
    z = rr * np.cos(zr) / 1000.0
    x = rr * np.sin(zr) * np.cos(ar) / 1000.0
    y = rr * np.sin(zr) * np.sin(ar) / 1000.0

    if mode == "loose":
        return {"t": tt, "x": x, "y": y, "z": z, "chi": chi, "ndu": ndu,
                "rho": np.hypot(x, y), "rho_r": rr, "az": az, "ze": ze}

    pos, _, cx, cy, _ = SD.load_positions(run)
    rho = np.hypot(x - cx, y - cy)
    t_lo, t_hi = SD.ts(SD.T_START), SD.ts(SD.T_END)
    m = (tt >= t_lo) & (tt < t_hi) & (chi < 5.0) & (z > 0.0) & (z >= 1.5) & (z <= 7.2) & \
        ~((az >= 290.0) & (az <= 325.0) & (ze >= 88.5)) & (ndu >= 8)
    print("  strict-full gate: %d -> %d events（含 z/chi/ndu/固定源 门，rho 门在选闪时施加）"
          % (len(tt), int(m.sum())))
    i = np.where(m)[0]
    return {"t": tt[i], "x": x[i], "y": y[i], "z": z[i], "chi": chi[i], "ndu": ndu[i],
            "rho": rho[i], "rho_r": rr[i], "az": az[i], "ze": ze[i]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--run", default=SD.RUN, help="detpos 所在 run 目录（strict 口径需要）")
    ap.add_argument("--mode", default="strict-full", choices=["strict-full", "loose"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(BASE, "results", "_cache", "rep_flash_points_%s.json" % a.tag)

    E = build_events(a.src, a.run, a.mode)
    res = {"tag": a.tag, "mode": a.mode, "sources": a.src, "targets": []}
    if a.mode == "strict-full":
        picks = SD.pick_rep_flashes(E)
        for lab, f in picks:
            if not f:
                print("  %s : 未匹配" % lab)
                res["targets"].append({"label": lab, "match": False})
                continue
            t = E["t"]; z = E["z"]; x = E["x"]; y = E["y"]
            r = {"label": lab, "match": True, "t0": utc(t[f[0]]), "n": len(f),
                 "dur_ms": float((t[f[-1]] - t[f[0]]) * 1000.0),
                 "z0": float(np.median(z[f[:max(3, min(5, len(f) // 3))]])),
                 "z_min": float(z[f].min()), "z_max": float(z[f].max()),
                 "rho_med": float(np.median(E["rho"][f]))}
            res["targets"].append(r)
            print("  %s : N=%3d  dur=%5.0f ms  z0=%.2f  z_span=%.2f km  t0=%s"
                  % (lab, r["n"], r["dur_ms"], r["z0"], r["z_max"] - r["z_min"], r["t0"]))
    else:
        t = E["t"]; x = E["x"]; y = E["y"]; z = E["z"]
        order = np.argsort(t, kind="stable")
        t = t[order]; x = x[order]; y = y[order]; z = z[order]
        for lab, tsx in SD.REP_TARGETS:
            tc = SD.ts(tsx)
            ii = np.where((t >= tc - 0.2) & (t < tc + 1.6))[0]
            fl = []
            for k in ii:
                if fl:
                    j = fl[-1][-1]
                    if (t[k] - t[j]) <= 0.4 and math.hypot(x[k] - x[j], y[k] - y[j]) <= 5.0:
                        fl[-1].append(int(k)); continue
                fl.append([int(k)])
            best = None
            for f in fl:
                if abs(t[f[0]] - tc) <= 2.0 and len(f) >= 40:
                    if best is None or len(f) > len(best):
                        best = f
            if best is None:
                res["targets"].append({"label": lab, "match": False, "n_window_events": int(len(ii))})
                print("  %s : 未匹配 N>=40 的簇（窗内 %d 事件）" % (lab, len(ii)))
                continue
            f = best
            r = {"label": lab, "match": True, "t0": utc(t[f[0]]), "n": len(f),
                 "dur_ms": float((t[f[-1]] - t[f[0]]) * 1000.0),
                 "z0": float(np.median(z[f[:max(3, min(5, len(f) // 3))]])),
                 "z_min": float(z[f].min()), "z_max": float(z[f].max()),
                 "n_win_events": int(len(ii))}
            res["targets"].append(r)
            print("  %s : N=%3d  dur=%5.0f ms  z0=%.2f km  z_span=%.2f km  t0=%s"
                  % (lab, r["n"], r["dur_ms"], r["z0"], r["z_max"] - r["z_min"], r["t0"]))
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
