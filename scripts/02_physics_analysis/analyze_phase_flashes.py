#!/usr/bin/env python3
"""审稿式补充检验（完整互补 + DU≥8 / V7 iter3 重算版）：
分阶段单闪指标、P2 vs P3 检验、距离匹配对照、P3 中下层增多的归因分解。

口径说明（务必与 Part1 的总闪电率区分）：
  * 「总体活动率」= Part 1 口径：全清事件集聚出的全部闪电（不做 ρ 限制）/ 阶段时长
  * 「N_core」      = 高质量近场子集（ρ<35 km, chi2<5, n_du>=8, 1.5<=z<=7.2, N>=20, dur>=30 ms）
  * 「放宽目录」    = 同类但 ρ<80 km / ρ<150 km，用于让 P1/P4 有样本

输出：
  results/phase_flash_stats.json   全部统计（表 A / 表 B / 检验 / 分解）
  results/phase_flash_stats.csv    扁平表（每阶段 × 每指标 × 每目录）
  results/decomposition_dist.csv   距离档分解明细
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import statistics
from datetime import datetime, timezone

import numpy as np
from scipy import stats as sps

ROOT = "/sharegp/home/wangyb/grand_works/grands_Calibration"
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
RES = os.path.join(BASE, "results")
CACHE = os.path.join(RES, "_cache")
RUN = os.path.join(ROOT, "data/20261207_aug19_storm_merged_du8/run_001")
NPZ = os.path.join(CACHE, "merged_iter3.npz")

PHASES = [("P1", "2026-08-19T15:00", "2026-08-19T19:00"),
          ("P2", "2026-08-19T19:00", "2026-08-19T21:40"),
          ("P3", "2026-08-19T21:40", "2026-08-19T22:40"),
          ("P4", "2026-08-19T22:40", "2026-08-20T02:00")]
BANDS = [(0, 20), (20, 35), (35, 80), (80, 150), (150, 400)]
SIZE_CLASSES = [("N<5", 0, 4), ("5-19", 5, 19), ("N>=20", 20, 10 ** 9)]
NDU_MIN = 8


def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def nm(x):
    v = [y for y in x if y is not None and not (isinstance(y, float) and math.isnan(y))]
    return float(np.median(v)) if v else float("nan")


def nq(x, p):
    v = [y for y in x if y is not None and not (isinstance(y, float) and math.isnan(y))]
    return float(np.percentile(v, p)) if v else float("nan")


def describe(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {"n": 0, "med": float("nan"), "iqr": [float("nan")] * 2, "mean": float("nan"), "std": float("nan")}
    return {"n": len(v), "med": float(np.median(v)),
            "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))],
            "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}


def upflatdown(dzs, thr=0.5):
    up = sum(1 for d in dzs if d > thr); dn = sum(1 for d in dzs if d < -thr)
    flat = sum(1 for d in dzs if abs(d) <= thr)
    n = len(dzs)
    return {"thr_km": thr, "up": up, "flat": flat, "down": dn, "n": n,
            "frac_up": up / n if n else float("nan"),
            "frac_flat": flat / n if n else float("nan"),
            "frac_down": dn / n if n else float("nan")}


def mwu(a, b):
    a = [x for x in a if not (isinstance(x, float) and math.isnan(x))]
    b = [x for x in b if not (isinstance(x, float) and math.isnan(x))]
    if len(a) < 3 or len(b) < 3:
        return {"U": float("nan"), "p": float("nan"), "n1": len(a), "n2": len(b)}
    r = sps.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(r.statistic), "p": float(r.pvalue), "n1": len(a), "n2": len(b),
            "med1": float(np.median(a)), "med2": float(np.median(b))}


def kw(groups):
    g = [[x for x in v if not (isinstance(x, float) and math.isnan(x))] for v in groups]
    g = [v for v in g if len(v) >= 3]
    if len(g) < 3:
        return {"H": float("nan"), "p": float("nan"), "k": len(g)}
    r = sps.kruskal(*g)
    return {"H": float(r.statistic), "p": float(r.pvalue), "k": len(g), "ns": [len(v) for v in g]}


def fisher_down(a, b):
    t = [[a["down"], a["n"] - a["down"]], [b["down"], b["n"] - b["down"]]]
    if a["n"] == 0 or b["n"] == 0:
        return {"p": float("nan"), "table": t}
    r = sps.fisher_exact(t)
    return {"p": float(r.pvalue), "or_": float(r.statistic), "table": t}


def load_positions():
    px = []
    for line in open(os.path.join(RUN, "inputs/detpos_rtksort_since24May2026.txt")):
        s = line.split()
        if len(s) < 4:
            continue
        try:
            px.append((float(s[2]), -float(s[1])))
        except ValueError:
            pass
    cx = sum(v[0] for v in px) / len(px)
    cy = sum(v[1] for v in px) / len(px)
    return cx, cy


def load_events(cx, cy):
    d = np.load(NPZ)
    tt, az, ze, rr, chi, ndu = d["t"], d["az"], d["ze"], d["rho"], d["chi"], d["ndu"]
    t_lo, t_hi = ts(PHASES[0][1]), ts(PHASES[-1][2])
    zr = np.radians(ze.astype(np.float64)); ar = np.radians(az.astype(np.float64))
    z = rr.astype(np.float64) * np.cos(zr) / 1000.0
    x = rr.astype(np.float64) * np.sin(zr) * np.cos(ar) / 1000.0
    y = rr.astype(np.float64) * np.sin(zr) * np.sin(ar) / 1000.0
    rho = np.hypot(x - cx / 1000.0, y - cy / 1000.0)
    m = (tt >= t_lo) & (tt < t_hi) & (chi < 5.0) & (z > 0.0) & (z <= 7.2) & \
        ~((az >= 290.0) & (az <= 325.0) & (ze >= 88.5)) & (ndu >= NDU_MIN)
    i = np.where(m)[0]
    order = i[np.argsort(tt[i], kind="stable")]
    return {"t": tt[order], "x": x[order], "y": y[order], "z": z[order], "rho": rho[order],
            "chi": chi[order].astype(np.float64), "ndu": ndu[order].astype(np.int32),
            "ze": ze[order].astype(np.float64)}


def make_flashes(E):
    t, x, y = E["t"], E["x"], E["y"]
    fl = []
    for i in range(len(t)):
        if fl:
            j = fl[-1][-1]
            if (t[i] - t[j]) <= 0.4 and math.hypot(x[i] - x[j], y[i] - y[j]) <= 5.0:
                fl[-1].append(i); continue
        fl.append([i])
    return fl


def flash_metrics(E, f, cx, cy):
    t = E["t"]; x = E["x"]; y = E["y"]; z = E["z"]
    n = len(f)
    t0 = float(t[f[0]]); dur = float(t[f[-1]] - t0)
    k = max(3, min(5, n // 3))
    xs, ys, zs = x[f], y[f], z[f]
    z0 = float(np.median(zs[:k])); z1 = float(np.median(zs[-k:]))
    x0 = float(np.median(xs[:k])); y0 = float(np.median(ys[:k]))
    x1 = float(np.median(xs[-k:])); y1 = float(np.median(ys[-k:]))
    L_net = math.hypot(x1 - x0, y1 - y0)
    L_path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    mx = float(np.median(xs)); my = float(np.median(ys))
    rho = math.hypot(mx - cx / 1000.0, my - cy / 1000.0)
    d = np.sort(np.hypot(xs - mx, ys - my))
    r90 = float(d[int(0.9 * (len(d) - 1))])
    v_slide = float("nan")
    if dur >= 0.05:
        w = min(0.05, max(0.02, dur / 4))
        cs = []
        tt = t[f]
        for i in range(int(dur / w) + 1):
            tb = t0 + i * w
            mm = (tt >= tb) & (tt < tb + w)
            if mm.sum() >= 2:
                cs.append((float(np.median(xs[mm])), float(np.median(ys[mm])), float(np.median(tt[mm]))))
        if len(cs) >= 2:
            dd = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cs, cs[1:]))
            dtt = cs[-1][2] - cs[0][2]
            v_slide = dd / dtt * 3600.0 if dtt > 0 else float("nan")
    ts_ = t[f]
    dts = np.diff(ts_); ok = dts > 0
    sp = np.hypot(np.diff(xs), np.diff(ys))[ok] / dts[ok]
    return {"t0": t0, "utc": utc(t0), "n": n, "dur_ms": dur * 1000.0,
            "z0": z0, "z1": z1, "dz": z1 - z0,
            "z_min": float(zs.min()), "z_max": float(zs.max()), "z_span": float(zs.max() - zs.min()),
            "rho": rho, "L_net": L_net, "L_path": L_path, "r90": r90,
            "v_macro_kmh": L_net / (dur / 3600.0) if dur > 0 else float("nan"),
            "v_slide_kmh": v_slide,
            "v_pt_med_mps": float(np.median(sp)) if len(sp) else float("nan")}


def phase_of(t):
    for n, a, b in PHASES:
        if ts(a) <= t < ts(b):
            return n
    return None


def band_of(rho):
    for lo, hi in BANDS:
        if lo <= rho < hi:
            return "%d-%d" % (lo, hi) if hi < 400 else ">150"
    return None


def main():
    os.makedirs(RES, exist_ok=True)
    cx, cy = load_positions()
    E = load_events(cx, cy)
    print("清洗后事件 n = %d（rho<35/chi2<5/ndu>=8 之前）" % len(E["t"]))

    allfl = make_flashes(E)
    for f in allfl:
        for i in f:
            E.setdefault("fl_n", np.zeros(len(E["t"]), np.int32))
            E["fl_n"][i] = len(f)
    print("全局 flash 数 = %d（中位点数 %d）" % (len(allfl), int(np.median([len(f) for f in allfl]))))

    catalogs = {}
    for tag, rmax in (("core_rho35", 35.0), ("relax_rho80", 80.0), ("relax_rho150", 150.0)):
        m = (E["rho"] < rmax) & (E["chi"] < 5.0) & (E["ndu"] >= NDU_MIN) & \
            (E["z"] >= 1.5) & (E["z"] <= 7.2)
        i = np.where(m)[0]
        sub = {k: (v[i] if isinstance(v, np.ndarray) and v.shape[:1] == E["t"].shape else v) for k, v in E.items()}
        fl = [f for f in make_flashes(sub) if len(f) >= 20 and (sub["t"][f[-1]] - sub["t"][f[0]]) >= 0.03]
        M = []
        for f in fl:
            mm = flash_metrics(sub, f, cx, cy)
            mm["phase"] = phase_of(mm["t0"])
            mm["band"] = band_of(mm["rho"])
            M.append(mm)
        catalogs[tag] = M
        cnt = collections.Counter(x["phase"] for x in M if x["phase"])
        print("[%s] rho<%g : %d flashes  %s" % (tag, rmax, len(M), dict(sorted(cnt.items()))))

    ph_json = json.load(open(os.path.join(RES, "phases.json")))
    tl = json.load(open(os.path.join(RES, "part1_storm_evolution.json")))["timeline"]
    Pmeta = {p["phase"].split()[0]: p for p in ph_json}
    act = collections.defaultdict(lambda: {"bins": 0, "ev": 0, "flash": 0})
    for r in tl:
        t = ts(r["utc"])
        ph = phase_of(t)
        if ph is None:
            continue
        act[ph]["ev"] += r["n"]; act[ph]["flash"] += r["n_flash"]
        if r["n_flash"] > 0:
            act[ph]["bins"] += 1

    out = {"dataset": "merged_complementary_DU8_V7iter3",
           "note": "rate_all = Part1 口径（全清事件集全部闪电，无 rho 限制）；N_core = 高质量近场子集",
           "ndu_min": NDU_MIN, "table_A_core": {}, "table_B_relax": {}, "tests": {}, "decomposition": {}}
    print("\n" + "=" * 120)
    print("表 A：高质量近场闪电（rho<35 km, chi2<5, n_du>=8, 1.5<=z<=7.2, N>=20, dur>=30 ms）")
    print("%-4s %7s %9s %8s %10s %9s %10s %8s  %s" %
          ("阶段", "时长h", "活跃min", "N_core", "总闪数", "fl/min总", "fl/min核心", "ev/min", "距 rho 中位[IQR]"))
    for name, s, e in PHASES:
        M = [m for m in catalogs["core_rho35"] if m["phase"] == name]
        p = Pmeta[name]
        h = p["dur_h"]
        rho = [m["rho"] for m in M]
        print("%-4s %7.1f %9d %8d %10d %9.1f %10.1f %8.0f  %s" %
              (name, h, act[name]["bins"] * 10, len(M), act[name]["flash"],
               act[name]["flash"] / (h * 60), (len(M) / (h * 60)) if M else 0.0,
               act[name]["ev"] / (h * 60),
               ("%.1f [%.1f-%.1f]" % (nq(rho, 50), nq(rho, 25), nq(rho, 75))) if M else "-"))
        out["table_A_core"][name] = {
            "dur_h": h, "active_min": act[name]["bins"] * 10,
            "n_core": len(M), "n_flash_all": act[name]["flash"],
            "rate_all_fl_per_min": act[name]["flash"] / (h * 60),
            "rate_core_fl_per_min": (len(M) / (h * 60)) if M else 0.0,
            "ev_per_min": act[name]["ev"] / (h * 60),
            "rho": describe(rho),
            **{k: describe([m[k] for m in M]) for k in
               ("z0", "dz", "L_net", "L_path", "r90", "v_macro_kmh", "v_slide_kmh",
                "dur_ms", "z_span", "z_min", "z_max")},
            "upflatdown_0.5": upflatdown([m["dz"] for m in M], 0.5) if M else {"n": 0},
            "upflatdown_0.3": upflatdown([m["dz"] for m in M], 0.3) if M else {"n": 0},
        }

    for tag in ("relax_rho80", "relax_rho150"):
        for name, _, _ in PHASES:
            M = [m for m in catalogs[tag] if m["phase"] == name]
            out[tag] = out.get(tag, {})
            out[tag][name] = {"n": len(M),
                              **{k: describe([m[k] for m in M]) for k in
                                 ("z0", "dz", "L_net", "L_path", "dur_ms", "z_span",
                                  "v_macro_kmh", "v_slide_kmh", "rho")},
                              "upflatdown_0.5": upflatdown([m["dz"] for m in M], 0.5) if M else {"n": 0},
                              "upflatdown_0.3": upflatdown([m["dz"] for m in M], 0.3) if M else {"n": 0}}

    print("\n表 A 核心指标（中位 [IQR]）：")
    for name, _, _ in PHASES:
        d = out["table_A_core"][name]
        if not d["n_core"]:
            print("  %s: N_core=0（rho<35 km 门内该阶段无 N>=20 & dur>=30ms 的闪电）" % name)
            continue
        f = lambda k: "%.2f [%.2f-%.2f]" % (d[k]["med"], d[k]["iqr"][0], d[k]["iqr"][1])
        print("  %s (N=%d): z0=%s km  Δz=%s km  L_net=%s km  L_path=%s km  v_macro=%s km/h  "
              "v_slide=%s km/h  dur=%s ms  z_span=%s km" %
              (name, d["n_core"], f("z0"), f("dz"), f("L_net"), f("L_path"),
               f("v_macro_kmh"), f("v_slide_kmh"), f("dur_ms"), f("z_span")))
        u5 = d["upflatdown_0.5"]; u3 = d["upflatdown_0.3"]
        if u5.get("n"):
            print("     上/平/下 (±0.5 km) = %d/%d/%d (%.0f%%/%.0f%%/%.0f%%) ; (±0.3 km) = %d/%d/%d" %
                  (u5["up"], u5["flat"], u5["down"], 100 * u5["frac_up"], 100 * u5["frac_flat"],
                   100 * u5["frac_down"], u3["up"], u3["flat"], u3["down"]))

    print("\n" + "=" * 120)
    print("假设检验（rho<35 km 核心）：")
    tests = out["tests"]
    for key in ("z0", "dz", "L_net", "L_path", "v_macro_kmh", "v_slide_kmh", "dur_ms", "z_span", "rho"):
        g = {n: [m[key] for m in catalogs["core_rho35"] if m["phase"] == n] for n, _, _ in PHASES}
        tests["mwu_P2_P3_" + key] = mwu(g["P2"], g["P3"])
        tests["kw_P2_P3_P4_" + key] = kw([g["P2"], g["P3"], g["P4"]])
        tests["kw_all4_" + key] = kw([g["P1"], g["P2"], g["P3"], g["P4"]])
        m_ = tests["mwu_P2_P3_" + key]
        print("  %-13s P2 vs P3: p=%.3g (n=%d/%d, med %.3f vs %.3f)" %
              (key, m_["p"], m_["n1"], m_["n2"], m_.get("med1", float("nan")), m_.get("med2", float("nan"))))
    d5 = {n: out["table_A_core"][n]["upflatdown_0.5"] for n, _, _ in PHASES}
    tests["fisher_down_P2_P3"] = fisher_down(d5["P2"], d5["P3"])
    tests["fisher_down_P2_P4"] = fisher_down(d5["P2"], d5["P4"])
    print("  向下发展比例 P2 vs P3: %.1f%% vs %.1f%%  Fisher p=%.3g" %
          (100 * d5["P2"]["frac_down"], 100 * d5["P3"]["frac_down"], tests["fisher_down_P2_P3"]["p"]))

    print("\n  距离匹配对照（排除距离混杂）：")
    matched = {}
    for lo_b, hi_b, lab in ((20, 35, "rho20_35"), (25, 35, "rho25_35"), (28, 35, "rho28_35")):
        m2 = [m for m in catalogs["core_rho35"] if m["phase"] == "P2" and lo_b <= m["rho"] < hi_b]
        m3 = [m for m in catalogs["core_rho35"] if m["phase"] == "P3" and lo_b <= m["rho"] < hi_b]
        print("    [%s] P2 n=%d (rho 中位 %.1f) ; P3 n=%d (rho 中位 %.1f)" %
              (lab, len(m2), nq([m["rho"] for m in m2], 50), len(m3), nq([m["rho"] for m in m3], 50)))
        sub = {}
        for key in ("z0", "dz", "L_net", "v_macro_kmh", "dur_ms", "z_span"):
            r = mwu([m[key] for m in m2], [m[key] for m in m3])
            sub[key] = r
            print("      %-13s p=%.3g  (med %.3f vs %.3f)" % (key, r["p"],
                  r.get("med1", float("nan")), r.get("med2", float("nan"))))
        sub["rho_p"] = mwu([m["rho"] for m in m2], [m["rho"] for m in m3])
        sub["fisher_down"] = fisher_down(upflatdown([m["dz"] for m in m2]),
                                         upflatdown([m["dz"] for m in m3]))
        print("      rho 本身匹配性检验 p=%.3g（应不显著）" % sub["rho_p"]["p"])
        matched[lab] = sub
    out["tests"]["distance_matched_P2_P3"] = matched

    print("\n" + "=" * 120)
    print("表 B：放宽距离对照（chi2<5, n_du>=8, 1.5<=z<=7.2, N>=20, dur>=30ms）")
    for tag, lab in (("relax_rho80", "rho<80 km"), ("relax_rho150", "rho<150 km")):
        print("\n[%s]" % lab)
        print("%-4s %6s %9s %9s %10s %9s %9s %9s" %
              ("阶段", "N", "z0中位", "Δz中位", "向下%", "L_net", "dur_ms", "z_span"))
        for name, _, _ in PHASES:
            d = out[tag][name]
            if not d["n"]:
                print("%-4s %6d  (无样本)" % (name, 0)); continue
            print("%-4s %6d %9.2f %9.2f %9.0f%% %10.2f %9.0f %9.2f" %
                  (name, d["n"], d["z0"]["med"], d["dz"]["med"],
                   100 * d["upflatdown_0.5"]["frac_down"], d["L_net"]["med"],
                   d["dur_ms"]["med"], d["z_span"]["med"]))
        for key in ("z0", "dz", "L_net", "dur_ms", "z_span"):
            rr = kw([[m[key] for m in catalogs[tag] if m["phase"] == n] for n, _, _ in PHASES])
            print("    KW(4 阶段) %-8s H=%.2f p=%.3g  ns=%s" % (key, rr["H"], rr["p"], rr.get("ns")))
            tests["kw4_%s_%s" % (tag, key)] = rr

    # ---------------- 分解 P2 → P3 的 P(z<4.5) 增量 ----------------
    print("\n" + "=" * 120)
    ph = np.array([phase_of(x) for x in E["t"]], dtype=object)
    E2 = E["t"][ph == "P2"]; R2 = E["rho"][ph == "P2"]; Z2 = E["z"][ph == "P2"]; F2 = E["fl_n"][ph == "P2"]
    E3 = E["t"][ph == "P3"]; R3 = E["rho"][ph == "P3"]; Z3 = E["z"][ph == "P3"]; F3 = E["fl_n"][ph == "P3"]
    print("事件数: P2=%d, P3=%d" % (len(E2), len(E3)))
    dec = out["decomposition"]
    thr = 4.5
    rows = []
    print("\n  【按距离档】z<%.1f km 事件占比：" % thr)
    print("  %-8s %10s %10s %12s %12s %11s" % ("距离档", "P2事件%", "P3事件%", "P2 P(z<4.5)", "P3 P(z<4.5)", "P2/P3 z中位"))
    for lo, hi in BANDS:
        lab = "%d-%d" % (lo, hi) if hi < 400 else ">150"
        a2 = (R2 >= lo) & (R2 < hi); a3 = (R3 >= lo) & (R3 < hi)
        w2 = a2.sum() / len(R2); w3 = a3.sum() / len(R3)
        r2 = float((Z2[a2] < thr).mean()) if a2.sum() else 0.0
        r3 = float((Z3[a3] < thr).mean()) if a3.sum() else 0.0
        rows.append({"band": lab, "w2": float(w2), "w3": float(w3), "r2": r2, "r3": r3,
                     "n2": int(a2.sum()), "n3": int(a3.sum()),
                     "zmed2": nq(Z2[a2], 50), "zmed3": nq(Z3[a3], 50)})
        print("  %-8s %9.1f%% %9.1f%% %11.1f%% %11.1f%% %10.2f/%.2f" %
              (lab, 100 * w2, 100 * w3, 100 * r2, 100 * r3, rows[-1]["zmed2"], rows[-1]["zmed3"]))
    comp = sum((r["w3"] - r["w2"]) * (r["r2"] + r["r3"]) / 2 for r in rows)
    stru = sum((r["r3"] - r["r2"]) * (r["w2"] + r["w3"]) / 2 for r in rows)
    r2_all = float((Z2 < thr).mean()); r3_all = float((Z3 < thr).mean())
    print("  ── Kitagawa：P(z<%.1f) %.1f%% → %.1f%%（Δ=%+.2f pp）" %
          (thr, 100 * r2_all, 100 * r3_all, 100 * (r3_all - r2_all)))
    print("     组成效应 %+.2f pp (%.0f%%) ; 结构效应 %+.2f pp (%.0f%%)" %
          (100 * comp, 100 * comp / (r3_all - r2_all) if r3_all != r2_all else float("nan"),
           100 * stru, 100 * stru / (r3_all - r2_all) if r3_all != r2_all else float("nan")))

    def wmedian(vals, wts):
        idx = np.argsort(vals); v = np.asarray(vals)[idx]; w = np.asarray(wts)[idx]
        c = np.cumsum(w) / w.sum()
        return float(v[np.searchsorted(c, 0.5)])

    w3_new = []
    for r_, f_ in zip(R3, F3):
        b = band_of(r_)
        wr = next((rr["w2"] / rr["w3"] for rr in rows if rr["band"] == b and rr["w3"] > 0), 1.0)
        w3_new.append(wr)
    med2 = float(np.median(Z2)); med3 = float(np.median(Z3)); med3_rw = wmedian(Z3, w3_new)
    print("     z 中位：P2=%.3f, P3(原始)=%.3f, P3(重加权到 P2 距离构成)=%.3f km" % (med2, med3, med3_rw))
    print("     → 总变化 %+.3f km = 组成 %+.3f + 结构 %+.3f km（组成占 %.0f%%）" %
          (med3 - med2, med3 - med3_rw, med3_rw - med2,
           100 * (med3 - med3_rw) / (med3 - med2) if med3 != med2 else float("nan")))
    dec["distance_bands"] = rows
    dec["kitagawa_zlt45"] = {"thr": thr, "r2_all": r2_all, "r3_all": r3_all,
                             "composition_pp": 100 * comp, "structure_pp": 100 * stru,
                             "total_pp": 100 * (r3_all - r2_all)}
    dec["zmed_decomp"] = {"med2": med2, "med3": med3, "med3_reweighted": med3_rw,
                          "composition_km": med3 - med3_rw, "structure_km": med3_rw - med2,
                          "composition_frac": (med3 - med3_rw) / (med3 - med2) if med3 != med2 else float("nan")}

    print("\n  【按单闪规模档】")
    srows = []
    print("  %-10s %10s %10s %12s %12s %11s" % ("规模档", "P2事件%", "P3事件%", "P2 P(z<4.5)", "P3 P(z<4.5)", "z中位 P2/P3"))
    for lab, lo, hi in SIZE_CLASSES:
        a2 = (F2 >= lo) & (F2 <= hi); a3 = (F3 >= lo) & (F3 <= hi)
        w2 = a2.sum() / len(F2); w3 = a3.sum() / len(F3)
        r2 = float((Z2[a2] < thr).mean()) if a2.sum() else 0.0
        r3 = float((Z3[a3] < thr).mean()) if a3.sum() else 0.0
        srows.append({"size": lab, "w2": float(w2), "w3": float(w3), "r2": r2, "r3": r3,
                      "n2": int(a2.sum()), "n3": int(a3.sum())})
        print("  %-10s %9.1f%% %9.1f%% %11.1f%% %11.1f%% %10.2f/%.2f" %
              (lab, 100 * w2, 100 * w3, 100 * r2, 100 * r3,
               nq(Z2[a2], 50), nq(Z3[a3], 50)))
    comp_s = sum((r["w3"] - r["w2"]) * (r["r2"] + r["r3"]) / 2 for r in srows)
    stru_s = sum((r["r3"] - r["r2"]) * (r["w2"] + r["w3"]) / 2 for r in srows)
    tot_s = comp_s + stru_s
    print("  ── Kitagawa（规模构成）：组成 %+.2f pp (%.0f%%) ; 结构 %+.2f pp (%.0f%%)" %
          (100 * comp_s, 100 * comp_s / tot_s if tot_s else float("nan"),
           100 * stru_s, 100 * stru_s / tot_s if tot_s else float("nan")))
    dec["size_classes"] = srows
    dec["kitagawa_size"] = {"composition_pp": 100 * comp_s, "structure_pp": 100 * stru_s, "total_pp": 100 * tot_s}

    joint = []
    for lo, hi in BANDS:
        lab = "%d-%d" % (lo, hi) if hi < 400 else ">150"
        for slab, slo, shi in SIZE_CLASSES:
            a2 = (R2 >= lo) & (R2 < hi) & (F2 >= slo) & (F2 <= shi)
            a3 = (R3 >= lo) & (R3 < hi) & (F3 >= slo) & (F3 <= shi)
            joint.append({"stratum": lab + "|" + slab,
                          "w2": float(a2.sum() / len(R2)), "w3": float(a3.sum() / len(R3)),
                          "r2": float((Z2[a2] < thr).mean()) if a2.sum() else 0.0,
                          "r3": float((Z3[a3] < thr).mean()) if a3.sum() else 0.0})
    comp_j = sum((r["w3"] - r["w2"]) * (r["r2"] + r["r3"]) / 2 for r in joint)
    stru_j = sum((r["r3"] - r["r2"]) * (r["w2"] + r["w3"]) / 2 for r in joint)
    tot_j = comp_j + stru_j
    print("  ── Kitagawa（距离 × 规模 联合分层）：组成 %+.2f pp (%.0f%%) ; 结构 %+.2f pp (%.0f%%)" %
          (100 * comp_j, 100 * comp_j / tot_j if tot_j else float("nan"),
           100 * stru_j, 100 * stru_j / tot_j if tot_j else float("nan")))
    dec["joint_strata"] = joint
    dec["kitagawa_joint"] = {"composition_pp": 100 * comp_j, "structure_pp": 100 * stru_j, "total_pp": 100 * tot_j}

    json.dump(out, open(os.path.join(RES, "phase_flash_stats.json"), "w"),
              indent=1, ensure_ascii=False, default=float)
    with open(os.path.join(RES, "phase_flash_stats.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["catalog", "phase", "n", "metric", "median", "q25", "q75", "mean"])
        for tag in ("table_A_core", "relax_rho80", "relax_rho150"):
            for name, _, _ in PHASES:
                d = out[tag][name]
                nn = d.get("n_core", d.get("n", 0))
                for key in ("z0", "dz", "L_net", "L_path", "r90", "v_macro_kmh", "v_slide_kmh",
                            "dur_ms", "z_span", "z_min", "z_max", "rho"):
                    if key in d and d[key].get("n"):
                        w.writerow([tag, name, nn, key, d[key]["med"], d[key]["iqr"][0],
                                    d[key]["iqr"][1], d[key]["mean"]])
    with open(os.path.join(RES, "decomposition_dist.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dec["distance_bands"][0].keys()))
        w.writeheader(); w.writerows(dec["distance_bands"])
    print("\nwrote %s/{phase_flash_stats.json, phase_flash_stats.csv, decomposition_dist.csv}" % RES)


if __name__ == "__main__":
    main()
