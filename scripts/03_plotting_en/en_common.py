#!/usr/bin/env python3
"""Shared data / style layer for the ENGLISH (GRAND-facing) figure set.

Design rules
------------
* This module is intentionally pure ASCII on purpose: every string defined here
  can end up drawn on a figure, so it must never contain CJK characters.
* No YAML re-parsing. Everything is read from the already cached products:
      results/_cache/merged_iter3.npz     (t, az, ze, rho, chi, ndu)
      results/timeline_10min.csv
      results/phases.json, part1_storm_evolution.json, part2_summary.json
      results/_cache/rep_flash_points_old_strict.json
* Identical selection criteria as the Chinese reference scripts in the parent
  directory (storm_data.py), so the English figures stay numerically comparable:
      window   2026-08-19 15:00 -> 2026-08-20 02:00 UTC
      cleaning chi2 < 5, 0 < z <= 7.2 km, ~fixed-horizon source, n_du >= 8
      geometry cw90, (x, y) = (y_orig, -x_orig), source = R*(sin ze cos az, ...)

Figures are written to  <base>/figures_en/  and never touch  <base>/figures/.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "aug19_storm_merged_du8_20261207")
RES = os.path.join(BASE, "results")
CACHE = os.path.join(RES, "_cache")
FIG = os.path.join(BASE, "figures_en")
RUN = os.path.join(ROOT, "data/20261207_aug19_storm_merged_du8/run_001")
NPZ = os.path.join(CACHE, "merged_iter3.npz")

GPS_UTC_OFFSET = 18.0
T_START = "2026-08-19T15:00"
T_END = "2026-08-20T02:00"

# name, UTC start, UTC end, figure-ready phase title, figure-ready time span
PH = [
    ("P1", "2026-08-19T15:00", "2026-08-19T19:00",
     "P1 Initiation / SW Precursor", "UTC 15:00-19:00 / UTC+8 23:00-03:00"),
    ("P2", "2026-08-19T19:00", "2026-08-19T21:40",
     "P2 Eastern Near-Field Intensification", "UTC 19:00-21:40 / UTC+8 03:00-05:40"),
    ("P3", "2026-08-19T21:40", "2026-08-19T22:40",
     "P3 Mature / Dual-Core Burst", "UTC 21:40-22:40 / UTC+8 05:40-06:40"),
    ("P4", "2026-08-19T22:40", "2026-08-20T02:00",
     "P4 Decay / SE Retreat", "UTC 22:40-02:00 / UTC+8 06:40-10:00"),
]
PH_NAME = [p[0] for p in PH]
PH_TITLE = {p[0]: p[3] for p in PH}
PH_SPAN = {p[0]: p[4] for p in PH}
PH_SHORT = {"P1": "P1 (initiation)", "P2": "P2 (intensification)",
            "P3": "P3 (burst)", "P4": "P4 (decay)"}

DATASET_TAG = "Full complementary coverage, n$_{du}$\u2265 8 (V7 iter3)"
DATASET_TAG_PLAIN = "Full complementary coverage, n_du>=8 (V7 iter3)"

# Unified palette (identical to the Chinese reference set)
GNBU = LinearSegmentedColormap.from_list("gnbu_t", plt.get_cmap("GnBu")(np.linspace(0.18, 1.0, 256)))
GB = LinearSegmentedColormap.from_list("gb", ["#c7eae5", "#5ab4ac", "#2b8cbe", "#084081"])
TIME = LinearSegmentedColormap.from_list("t", ["#f7fcb9", "#7fcdbb", "#41b6c4", "#225ea8", "#081d58"])
C = {"p1": "#c7eae5", "p2": "#41b6c4", "p3": "#084081", "p4": "#f4c77b",
     "line": "#0868ac", "accent": "#e6550d", "grid": "#bdbdbd",
     "up": "#2ca25f", "flat": "#2b8cbe", "down": "#e05a3f"}
PH_COLS = [C["p1"], C["p2"], C["p3"], C["p4"]]

# Cloud-region palette (figure 06)
CM_SW = LinearSegmentedColormap.from_list("cm_sw", ["#fef0c7", "#f59e0b", "#b45309"])
CM_NEAR = LinearSegmentedColormap.from_list("cm_near", ["#ccfbf1", "#14b8a6", "#115e59"])
CM_MID = LinearSegmentedColormap.from_list("cm_mid", ["#e2e8f0", "#94a3b8", "#475569"])
CM_FAR = LinearSegmentedColormap.from_list("cm_far", ["#dbeafe", "#2563eb", "#0c2c84"])
COL_SW, COL_NEAR, COL_MID, COL_FAR = "#d97706", "#0f766e", "#64748b", "#1d4ed8"
REGION_LABEL = {0: "SW Precursor", 1: "East Near-Field", 2: "East Mid-Range", 3: "SE Far-Field"}


# ----------------------------------------------------------------- style ----
def apply_style(size=10.5):
    """White background, DejaVu Sans, despined axes. No font fallback to CJK."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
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


def callout_box(ec="#0868ac", fc="white", alpha=0.94, lw=0.8, pad=0.22):
    return dict(boxstyle="round,pad=%.2f" % pad, fc=fc, ec=ec, lw=lw, alpha=alpha)


# ------------------------------------------------------------------ time ----
def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def utcs(t, fmt="%H:%M"):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime(fmt)


def bjs(t, fmt="%H:%M"):
    return datetime.fromtimestamp(t + 8 * 3600, tz=timezone.utc).strftime(fmt)


def hours_from_start(E):
    return (E["t"] - ts(T_START)) / 3600.0


def q(v, p):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.percentile(v, p)) if len(v) else float("nan")


# --------------------------------------------------------------- geometry ----
def load_positions(run=RUN):
    """Return {du: (x_km, y_km)}, array centroid (cx, cy) and aperture (km)."""
    pos = {}
    path = os.path.join(run, "inputs/detpos_rtksort_since24May2026.txt")
    for line in open(path):
        s = line.split()
        if len(s) < 4:
            continue
        try:
            du = int(s[0]); x, y = float(s[1]), float(s[2])
        except ValueError:
            continue
        pos[du] = (y / 1000.0, -x / 1000.0)   # cw90 rotation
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


_KEY = ("t", "az", "ze", "rho_r", "chi", "ndu", "x", "y", "z", "rho")


def load_clean(t_lo=None, t_hi=None, chi_max=5.0, ndu_min=8, zlo=0.0, zhi=7.2):
    """Main cleaning recipe shared by figures 01/02/03/05/06/07/08."""
    _, _, cx, cy, _ = load_positions()
    G = _geo(cx, cy)
    t_lo = ts(T_START) if t_lo is None else t_lo
    t_hi = ts(T_END) if t_hi is None else t_hi
    m = (G["t"] >= t_lo) & (G["t"] < t_hi) & (G["chi"] < chi_max) & \
        (G["z"] > 0.0) & (G["z"] <= zhi) & (G["z"] >= zlo) & \
        ~((G["az"] >= 290.0) & (G["az"] <= 325.0) & (G["ze"] >= 88.5)) & (G["ndu"] >= ndu_min)
    i = np.where(m)[0]
    out = {k: G[k][i] for k in _KEY}
    out["cx"] = cx; out["cy"] = cy
    return out


def load_loose(t_lo, t_hi):
    """Loose recipe (base gates only), kept for parity with the Chinese set."""
    _, _, cx, cy, _ = load_positions()
    G = _geo(cx, cy)
    m = (G["t"] >= t_lo) & (G["t"] < t_hi)
    i = np.where(m)[0]
    out = {k: G[k][i] for k in _KEY}
    out["cx"] = cx; out["cy"] = cy
    return out


def make_flashes(E, dtmax=0.4, dmax_km=5.0):
    """Chain-cluster events into single flashes (time + 3D-projected space)."""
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


# ------------------------------------------------- representative flashes ----
# Row titles for figure 04, plus the figure 08 case 1, share these timestamps.
REP_TARGETS = [
    ("1. 20:21:13 UTC \u2014 C-shaped transverse turn", "2026-08-19T20:21:13"),
    ("2. 19:52:23 UTC \u2014 12 km 3-step transverse channel", "2026-08-19T19:52:23"),
    ("3. 21:48:19 UTC \u2014 8 km slender trunk + terminal split", "2026-08-19T21:48:19"),
    ("4. 22:16:12 UTC \u2014 12 km long descending channel", "2026-08-19T22:16:12"),
]
REP_TARGETS_ISO = [t for _, t in REP_TARGETS]


def pick_rep_flashes(E, targets=None, win=(-1.0, 2.0), nmin=20, tol=2.0):
    """Pick the same four near-field flashes as the Chinese reference set.

    Window [tc+win0, tc+win1] on rho < 35 km events, chained with
    dt <= 0.4 s and 5 km spacing; keep the largest cluster starting within
    +-tol seconds of the target instant and containing >= nmin events.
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


def old_strict_counts():
    """Old-baseline point counts per representative flash, keyed by UTC instant.

    Read from the cached probe JSON so that no Chinese label has to be matched.
    """
    import json
    path = os.path.join(CACHE, "rep_flash_points_old_strict.json")
    out = {}
    if not os.path.exists(path):
        return out
    for r in json.load(open(path))["targets"]:
        if r.get("match"):
            out[str(r["t0"]).replace(" ", "T")] = int(r["n"])
    return out


# ------------------------------------------------------- cloud attribution ----
def classify_regions(S):
    """Four real geographic cloud regions (same thresholds as the Chinese set).

    0 SW isolated precursor cell   (x < 0 and y < -15)
    1 east near-field main core    (x >= 0 and rho < 45 km)
    2 east mid-range transition    (x >= 0 and 45 <= rho < 75 km)
    3 SE far-field burst band      (x >= 0 and rho >= 75 km)
    """
    x, y, rho = S["x"], S["y"], S["rho"]
    reg = np.full(len(x), -1, dtype=np.int8)
    reg[(x < 0.0) & (y < -15.0)] = 0
    reg[(x >= 0.0) & (rho < 45.0)] = 1
    reg[(x >= 0.0) & (rho >= 45.0) & (rho < 75.0)] = 2
    reg[(x >= 0.0) & (rho >= 75.0)] = 3
    return reg


def density_scatter_by_region(ax, xv, yv, reg, xb, yb, vmax, max_per_reg, s_base=2.2,
                              alpha=0.86, rng_seed=42, order=(2, 0, 3, 1)):
    """Density-ranked scatter coloured per cloud region (log10 events per bin)."""
    rng = np.random.default_rng(rng_seed)
    cmaps = {0: CM_SW, 1: CM_NEAR, 2: CM_MID, 3: CM_FAR}
    for r_id in order:
        m = (reg == r_id) & (xv >= xb[0]) & (xv <= xb[-1]) & (yv >= yb[0]) & (yv <= yb[-1])
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        xx = xv[idx]; yy = yv[idx]
        H, _, _ = np.histogram2d(xx, yy, bins=[xb, yb])
        xi = np.clip(np.searchsorted(xb, xx, side="right") - 1, 0, H.shape[0] - 1)
        yi = np.clip(np.searchsorted(yb, yy, side="right") - 1, 0, H.shape[1] - 1)
        dens = np.log10(H[xi, yi] + 1.0)
        sel = (rng.choice(len(idx), size=max_per_reg, replace=False)
               if len(idx) > max_per_reg else np.arange(len(idx)))
        o = sel[np.argsort(dens[sel])]
        c_norm = np.clip(dens[o] / vmax, 0.0, 1.0)
        ax.scatter(xx[o], yy[o], c=c_norm, cmap=cmaps[r_id], vmin=0.0, vmax=1.0,
                   s=s_base if r_id != 2 else s_base * 0.85,
                   alpha=alpha if r_id != 2 else 0.55,
                   edgecolors="none", rasterized=True,
                   zorder=3 + (1 if r_id in (0, 1, 3) else 0))


# ------------------------------------------------------------- cached i/o ----
def load_json(name):
    import json
    return json.load(open(os.path.join(RES, name)))


def timeline_rows():
    import csv
    with open(os.path.join(RES, "timeline_10min.csv")) as f:
        return list(csv.DictReader(f))


def timeline_tracks(ulist):
    """Centroid track (cx, cy) from the 10-min timeline rows."""
    by_u = {r["utc"]: r for r in timeline_rows()}
    xs, ys = [], []
    for u in ulist:
        r = by_u.get(u)
        if r and r["cx"] not in ("nan", ""):
            xs.append(float(r["cx"])); ys.append(float(r["cy"]))
    return np.array(xs), np.array(ys)


def phase_med_z():
    """Phase median reconstruction heights (km) used in figure 02 row (3)."""
    ph = load_json("phases.json")
    return [float(p["z_med"]) for p in ph]


def fig_path(name):
    os.makedirs(FIG, exist_ok=True)
    return os.path.join(FIG, name)


def report(name, fig, dpi=230, **kw):
    p = fig_path(name)
    fig.savefig(p, dpi=dpi, **kw)
    plt.close(fig)
    print("wrote %s (%.1f KB)" % (p, os.path.getsize(p) / 1024.0))
    return p
