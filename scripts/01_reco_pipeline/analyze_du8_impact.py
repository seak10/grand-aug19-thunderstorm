#!/usr/bin/env python3
"""量化 "合并互补文件 + DU 门限下放到 8" 对 V7 重建事例数的影响。

判据与 2026-12-06 的 ``aug19_storm_physics_20261206/`` 完全一致，便于直接对比：

* 单次闪电（flash）聚类：时间间隔 ``<= 0.4 s`` **且** 相邻点水平距离 ``<= 5 km``
  （``analyze_part1.make_flashes`` / ``analyze_part2.make_flashes`` 的同一口径）
* 近场区：``rho < 35 km``（``analyze_part2`` 的 ``core`` 变体）
* 质量门：``chi_square < 5``（``core``）与 ``< 10``（``chi10`` 变体）
* DU 门：``n_du >= 8 / 10 / 15``

SWM YAML 是流式解析的（单文件 0.4-2 GB），只把 ``R < STORE_KM`` 的事例留在内存里
做聚类，其余只计数。

两种用法：

1. 分析单个 SWM：
   ``analyze_du8_impact.py --yaml SWM.yaml --label merged_du8 --out-json a.json``
2. 两个结果对比：
   ``analyze_du8_impact.py --compare baseline.json candidate.json --out-json cmp.json``
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import statistics
import time

GPS_UTC_OFFSET = 18.0
NS = 1_000_000_000

KEY_RE = re.compile(r"^'([0-9]+)\.([0-9]+)_")
FIELD_RE = re.compile(r"^  (rho|zenith|azimuth|chi_square):\s*(\S+)$")

# 与历史分析一致
FLASH_DTMAX = 0.4      # s
FLASH_DMAX_KM = 5.0    # km
BIG_FLASH = 60         # >= 60 点算大闪

WINDOWS = {
    # 本轮新窗口全程 27 h（基线 w3 只覆盖前 24 h，所以 "all" 只对自身有意义）
    "all": ("2026-08-19T00:00:00", "2026-08-20T03:00:00"),
    # 基线与我方都完整覆盖的整日窗口 —— 整日对比用这个
    "day_00_24": ("2026-08-19T00:00:00", "2026-08-20T00:00:00"),
    # 用户点名的近场爆发时段
    "peak_15_24": ("2026-08-19T15:00:00", "2026-08-20T00:00:00"),
}
RHO_GATES = {"near35": 35.0, "near100": 100.0, "all": None}
NDU_GATES = (8, 10, 15)
CHI2_GATES = {"chi5": 5.0, "chi10": 10.0, "chiinf": None}


def utc_to_epoch(text: str) -> float:
    stamp = _dt.datetime.fromisoformat(text)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=_dt.timezone.utc)
    return stamp.timestamp()


def utc_text(epoch: float) -> str:
    return _dt.datetime.fromtimestamp(epoch, tz=_dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int(p / 100.0 * (len(ordered) - 1))]


def make_flashes(events):
    """时间 <= 0.4 s 且水平距离 <= 5 km 的连通切分（与历史脚本同口径）。"""
    ordered = sorted(events, key=lambda e: e["t"])
    flashes = []
    for event in ordered:
        if flashes:
            last = flashes[-1][-1]
            if (event["t"] - last["t"] <= FLASH_DTMAX
                    and math.hypot(event["x"] - last["x"],
                                   event["y"] - last["y"]) / 1000.0 <= FLASH_DMAX_KM):
                flashes[-1].append(event)
                continue
        flashes.append([event])
    return flashes


def parse_swm(path: str, store_km: float, windows_epoch):
    """流式解析 SWM YAML。

    返回 (totals, stored)：
      totals  = {window: {ndu_min: count}}，不含任何 rho/chi2 门
      stored  = R < store_km 的事例列表（用于聚类）
    """
    totals = {w: {str(n): 0 for n in NDU_GATES} for w in windows_epoch}
    stored = []
    cur = None
    ndu = 0
    in_du = False
    checked = 0

    def flush():
        nonlocal cur
        if cur is None:
            return
        if cur.get("_ok"):
            t = cur["t"]
            # 窗口互相重叠（all ⊃ day_00_24 ⊃ peak_15_24）—— 不能 break
            for wname, (lo, hi) in windows_epoch.items():
                if lo <= t < hi:
                    for n in NDU_GATES:
                        if cur["ndu"] >= n:
                            totals[wname][str(n)] += 1
            if cur["R"] is not None and cur["R"] < store_km:
                stored.append({k: cur[k] for k in
                               ("t", "x", "y", "R", "ndu", "chi_square")})
        cur = None

    with open(path, "r", buffering=1 << 23) as handle:
        for line in handle:
            if line.startswith("'"):
                flush()
                match = KEY_RE.match(line)
                if match is None:
                    continue
                gps = int(match.group(1)) + int((match.group(2) + "0" * 9)[:9]) / NS
                cur = {"t": gps - GPS_UTC_OFFSET, "ndu": 0, "_ok": False}
                ndu = 0
                in_du = False
                continue
            if cur is None:
                continue
            field = FIELD_RE.match(line)
            if field:
                cur[field.group(1)] = float(field.group(2))
                continue
            if line.startswith("  du_id:"):
                rest = line.split(":", 1)[1].strip()
                if rest.startswith("[") and rest.endswith("]"):
                    inner = rest[1:-1].strip()
                    ndu = 0 if not inner else inner.count(",") + 1
                    in_du = False
                else:
                    ndu = 0
                    in_du = True
                continue
            if in_du:
                if line.startswith("  - "):
                    ndu += 1
                    continue
                in_du = False
            # 每收齐 rho/zenith/azimuth/chi_square + du_id 就结算一次
            if all(k in cur for k in ("rho", "zenith", "azimuth", "chi_square")):
                cur["ndu"] = ndu
                if not cur["_ok"]:
                    zenith = math.radians(cur["zenith"])
                    azimuth = math.radians(cur["azimuth"])
                    cur["R"] = cur["rho"] / 1000.0
                    cur["x"] = cur["rho"] * math.sin(zenith) * math.cos(azimuth)
                    cur["y"] = cur["rho"] * math.sin(zenith) * math.sin(azimuth)
                    cur["_ok"] = True
                    checked += 1
        flush()
    return totals, stored, checked


def gate_report(events, totals, windows_epoch):
    """对 3x3x3 门组合出报告；rho=None 的 "all" 门直接用 totals 计数。"""
    report = {}
    near = [e for e in events if e["R"] < 100.0]
    for rname, rmax in RHO_GATES.items():
        for cname, cmax in CHI2_GATES.items():
            for nmin in NDU_GATES:
                key = f"{rname}|{cname}|ndu{nmin}"
                entry = {}
                for wname, (lo, hi) in windows_epoch.items():
                    if rmax is None:
                        # totals 只按时间+ndu 统计，没有 chi2 门；带 chi2 门的组合
                        # 必须从 stored 里取，而 stored 只保留 R < store_km 的事例，
                        # 所以这里不做全空间 + chi2 门的组合，避免给出错误数字。
                        entry[wname] = {
                            "n_events": (totals[wname][str(nmin)]
                                         if cmax is None else None),
                            "flashes": None,
                            "note": ("counts_only_no_chi2_gate" if cmax is None
                                     else "not_computed_full_sky_with_chi2_gate"),
                        }
                        continue
                    pool = [e for e in events
                            if e["R"] < rmax
                            and (cmax is None or e["chi_square"] < cmax)
                            and e["ndu"] >= nmin
                            and lo <= e["t"] < hi]
                    flashes = make_flashes(pool)
                    sizes = [len(f) for f in flashes]
                    entry[wname] = {
                        "n_events": len(pool),
                        "n_flash": len(flashes),
                        "n_flash_multi": sum(1 for s in sizes if s >= 2),
                        "n_flash_big": sum(1 for s in sizes if s >= BIG_FLASH),
                        "size_med": quantile(sizes, 50),
                        "size_p90": quantile(sizes, 90),
                        "size_max": max(sizes) if sizes else 0,
                        "points_per_flash_mean": (round(sum(sizes) / len(sizes), 3)
                                                  if sizes else None),
                    }
                report[key] = entry
    return report


def analyze(path: str, label: str, store_km: float) -> dict:
    windows_epoch = {name: (utc_to_epoch(lo), utc_to_epoch(hi))
                     for name, (lo, hi) in WINDOWS.items()}
    started = time.time()
    print(f"== parsing {path} ...", flush=True)
    totals, stored, checked = parse_swm(path, store_km, windows_epoch)
    parse_seconds = round(time.time() - started, 2)
    print(f"   {checked} events parsed, {len(stored)} stored (R<{store_km} km), "
          f"{parse_seconds}s", flush=True)
    gates = gate_report(stored, totals, windows_epoch)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 22)
            if not chunk:
                break
            digest.update(chunk)
    return {
        "method": "du8_impact_analysis_v1",
        "label": label,
        "yaml": os.path.abspath(path),
        "yaml_bytes": os.path.getsize(path),
        "yaml_sha256": digest.hexdigest(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "time_convention": f"UTC = GPS - {GPS_UTC_OFFSET:.0f} s",
        "flash_rule": {"dt_max_s": FLASH_DTMAX, "d_max_km": FLASH_DMAX_KM,
                       "big_flash_points": BIG_FLASH,
                       "source": "aug19_storm_physics_20261206 make_flashes"},
        "windows": {k: {"utc_start": v[0], "utc_end": v[1]}
                    for k, v in WINDOWS.items()},
        "gates": {"rho_max_km": RHO_GATES, "chi2_max": CHI2_GATES,
                  "ndu_min": list(NDU_GATES)},
        "events_total": checked,
        "events_in_window_ndu": {
            w: {str(n): totals[w][str(n)] for n in NDU_GATES} for w in totals
        },
        "store_km": store_km,
        "parse_seconds": parse_seconds,
        "report": gates,
    }


COMPARE_METRICS = (("n_events", "重建事例数"),
                   ("n_flash", "单闪数"),
                   ("size_med", "单闪点数中位"),
                   ("size_p90", "单闪点数p90"),
                   ("n_flash_big", "大闪数(>=60点)"))


def compare(baseline_path: str, candidate_path: str) -> dict:
    base = json.load(open(baseline_path))
    cand = json.load(open(candidate_path))
    rows = []
    for gate in sorted(cand["report"]):
        if gate not in base["report"]:
            continue
        for window in cand["report"][gate]:
            b = base["report"][gate][window]
            c = cand["report"][gate][window]
            row = {"gate": gate, "window": window}
            for field, _cn in COMPARE_METRICS:
                bv, cv = b.get(field), c.get(field)
                row[field] = {
                    "baseline": bv,
                    "candidate": cv,
                    "delta": (cv - bv) if isinstance(bv, (int, float))
                    and isinstance(cv, (int, float)) else None,
                    "ratio": (round(cv / bv, 4)
                              if isinstance(bv, (int, float)) and isinstance(cv, (int, float))
                              and bv not in (0, None) else None),
                }
            rows.append(row)
    return {
        "method": "du8_impact_compare_v1",
        "baseline": {"label": base.get("label"), "yaml": base.get("yaml")},
        "candidate": {"label": cand.get("label"), "yaml": cand.get("yaml")},
        "metric_names": {f: cn for f, cn in COMPARE_METRICS},
        "rows": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yaml")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--store-km", type=float, default=100.0)
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"))
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    if args.compare:
        result = compare(args.compare[0], args.compare[1])
    else:
        if not args.yaml:
            ap.error("--yaml is required unless --compare is used")
        result = analyze(args.yaml, args.label, args.store_km)
    with open(args.out_json, "w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(f"== wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
