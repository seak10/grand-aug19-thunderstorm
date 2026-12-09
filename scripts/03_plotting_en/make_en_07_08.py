#!/usr/bin/env python3
"""Multi-angle 3-D figures for the ENGLISH (GRAND-facing) figure set.

Produces two figures into  aug19_storm_merged_du8_20261207/figures_en/ :

  1. 07_storm_3d_multi_angle.png
     Whole-storm 2x2 complementary 3-D scatter views (x, y, z), colour = time
     since 15:00 UTC. The ground plane z = 0 carries the GP65 array star and
     the 35 / 80 / 120 km range rings.

  2. 08_flash_3d_multi_angle.png
     Two representative near-field flashes (19:52:23 UTC stepped main channel;
     21:00:10 UTC bilevel intra-cloud discharge with a 3-D fork), each in three
     complementary 3-D views with a floor projection and a sliding-centroid
     skeleton; colour = time after initiation, dt (ms).

Geometry, data selection and styling follow the Chinese reference script
make_fig_07_08_3d.py in the parent directory; only the drawn text is English.
Bug fix carried over from the reference: per-phase sampling caps are keyed by
phase NAME and the displayed sample total is derived from the number of points
actually drawn (the reference hard-coded 26,000 for a 27,000-point sample).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import en_common as EC

# Whole-storm time colormap: amber gold -> lime -> teal -> ocean blue -> indigo
CM_STORM_T = LinearSegmentedColormap.from_list(
    "storm_time_en",
    ["#d97706", "#84cc16", "#14b8a6", "#0284c7", "#1e3a8a", "#4c1d95"],
)
# Single-flash relative-time colormap: pale yellow-green -> teal -> deep sea blue
CM_FLASH_T = LinearSegmentedColormap.from_list(
    "flash_time_en",
    plt.get_cmap("YlGnBu")(np.linspace(0.22, 0.98, 256)),
)

# Per-phase sampling caps, keyed by phase NAME so the mapping can never drift
# if the phase table in en_common is reordered or extended.
CAPS = {"P1": 5500, "P2": 8500, "P3": 8500, "P4": 4500}
SEED_STORM = 2026          # deterministic stratified sampling + ground shadow

# Core 3-D box shared by figure 07 (selection and axis limits)
XLO, XHI = -55.0, 105.0
YLO, YHI = -145.0, 65.0
ZLO, ZHI = 0.2, 7.3


def _text_bb(txt, fig):
    """Display bbox (pixels) of a text.

    For a Text3D, `get_window_extent` falls back to the un-projected 2-D
    position and is meaningless, so when the text carries a bbox patch we use
    the patch extent, which *is* computed from the projected 3-D location.
    """
    rend = fig.canvas.get_renderer()
    patch = txt.get_bbox_patch()
    if patch is not None:
        return patch.get_window_extent(rend)
    return txt.get_window_extent(rend)


def _gap_v(upper_bb, lower_bb):
    """Vertical white gap in px between two bboxes (negative = overlap)."""
    return float(upper_bb.y0 - lower_bb.y1)


def style_3d_axis(ax):
    """Light grey panes, thin grid, small tick labels (identical to the reference)."""
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.982, 0.990, 0.72))
        axis.pane.set_edgecolor((0.82, 0.85, 0.88, 0.9))
        axis._axinfo["grid"]["color"] = (0.80, 0.83, 0.86, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.55
    ax.tick_params(axis="both", which="major", labelsize=8.3, pad=1.5)
    ax.tick_params(axis="z", which="major", labelsize=8.3, pad=2.5)


# ---------------------------------------------------------------- figure 07 ----
def select_storm_sample(S):
    """Clip to the core 3-D box and draw a stratified, phase-capped sample.

    The caps are looked up by phase name (never by position) and the number of
    points actually drawn is returned so that the caption can use it directly.
    """
    t, x, y, z = S["t"], S["x"], S["y"], S["z"]
    m_box = (x >= XLO) & (x <= XHI) & (y >= YLO) & (y <= YHI) & (z >= ZLO) & (z <= ZHI)

    ph_names = [p[0] for p in EC.PH]
    missing = [n for n in ph_names if n not in CAPS]
    assert not missing, "phase(s) without a sampling cap: %s" % missing
    unknown = [n for n in CAPS if n not in ph_names]
    assert not unknown, "cap(s) for unknown phase(s): %s" % unknown

    rng = np.random.default_rng(SEED_STORM)
    rows, parts = [], []
    for name, ta, tb, _, _ in EC.PH:
        lo, hi = EC.ts(ta), EC.ts(tb)
        mp = m_box & (t >= lo) & (t < hi)
        ii = np.where(mp)[0]
        avail = int(len(ii))
        cap = int(CAPS[name])
        if avail > cap:
            ii = rng.choice(ii, size=cap, replace=False)
        drawn = int(len(ii))
        # every drawn index must belong to its own phase window and to the box
        if drawn:
            assert np.all(t[ii] >= lo) and np.all(t[ii] < hi), \
                "phase %s: drawn index outside its own time window" % name
            assert np.all(m_box[ii]), "phase %s: drawn index outside the core box" % name
        rows.append((name, EC.utcs(lo, "%H:%M"), EC.utcs(hi, "%H:%M"), avail, cap, drawn))
        parts.append(np.asarray(ii, dtype=int))

    sel = np.concatenate(parts) if parts else np.array([], dtype=int)
    assert len(np.unique(sel)) == len(sel), "duplicate events across phase samples"
    # sparse ground shadow, drawn from the same generator after the phase sample
    sel_sh = rng.choice(sel, size=min(4500, len(sel)), replace=False)

    print("[fig07] per-phase stratified sampling inside the core box "
          "x[%.0f, %.0f] y[%.0f, %.0f] z[%.1f, %.1f] km"
          % (XLO, XHI, YLO, YHI, ZLO, ZHI))
    print("[fig07]   %-3s %-13s %10s %6s %8s" % ("ph", "UTC window", "available", "cap", "drawn"))
    for name, a, b, avail, cap, drawn in rows:
        print("[fig07]   %-3s %-13s %10s %6d %8d"
              % (name, "%s-%s" % (a, b), format(avail, ","), cap, drawn))
    print("[fig07] n_drawn = %s (sum of per-phase draws) ; caps sum = %s"
          % (format(int(len(sel)), ","), format(int(sum(CAPS.values())), ",")))
    print("[fig07] in-box events = %s ; cleaned events = %s"
          % (format(int(m_box.sum()), ","), format(int(len(t)), ",")))
    return sel, sel_sh, m_box, rows


def make_storm_3d(S):
    x, y, z, t = S["x"], S["y"], S["z"], S["t"]
    H = (t - EC.ts(EC.T_START)) / 3600.0          # 0 .. 11 h (15:00 -> 02:00 UTC)

    sel, sel_sh, m_box, _ = select_storm_sample(S)
    sel = sel[np.argsort(H[sel], kind="stable")]   # later phases paint on top
    xs, ys, zs, hs = x[sel], y[sel], z[sel], H[sel]
    n_drawn = int(len(sel))
    n_box = int(m_box.sum())
    n_clean = int(len(t))

    ang = np.linspace(0.0, 2.0 * np.pi, 200)
    cx, cy = S["cx"], S["cy"]

    views = [
        ("(a) SW Oblique Overview", 26, -128),
        ("(b) West Side View (Vertical Layers)", 10, -174),
        ("(c) SE Corridor View Looking North", 19, -42),
        ("(d) NE Opposite Oblique", 33, 38),
    ]

    fig = plt.figure(figsize=(15.8, 12.6))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.895, bottom=0.095,
                        wspace=0.04, hspace=0.10)

    last_sc = None
    ptrs = []
    for idx, (ttl, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, idx + 1, projection="3d")
        style_3d_axis(ax)

        # ground z = 0: sparse grey shadow, range rings, GP65 star + short stick
        ax.scatter(x[sel_sh], y[sel_sh], np.zeros_like(x[sel_sh], dtype=float),
                   c="#94a3b8", s=1.0, alpha=0.08, depthshade=False,
                   rasterized=True, zorder=1)
        for r_km, ls, col, lw in [(35, "--", "#0f766e", 1.25),
                                 (80, ":", "#64748b", 0.95),
                                 (120, ":", "#94a3b8", 0.80)]:
            rx = cx + r_km * np.cos(ang)
            ry = cy + r_km * np.sin(ang)
            ok = (rx >= XLO) & (rx <= XHI) & (ry >= YLO) & (ry <= YHI)
            ax.plot(np.where(ok, rx, np.nan), np.where(ok, ry, np.nan),
                    np.zeros_like(rx), ls=ls, lw=lw, color=col, alpha=0.75, zorder=2)
        ax.plot([cx, cx], [cy, cy], [0.0, 1.0], "-", lw=1.3, color="#e31a1c",
                alpha=0.8, zorder=10)
        ax.scatter([cx], [cy], [0.05], marker="*", s=120, color="#e31a1c",
                   edgecolors="white", linewidths=0.6, depthshade=False, zorder=12)

        last_sc = ax.scatter(xs, ys, zs, c=hs, cmap=CM_STORM_T, vmin=0.5, vmax=10.0,
                             s=2.6, alpha=0.62, edgecolors="none", depthshade=False,
                             rasterized=True, zorder=5)

        ax.set_xlim(XLO, XHI)
        ax.set_ylim(YLO, YHI)
        ax.set_zlim(0.0, 7.6)
        ax.set_box_aspect((1.15, 1.50, 0.58))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x (km, east +)", fontsize=9.2, labelpad=6)
        ax.set_ylabel("y (km, north +)", fontsize=9.2, labelpad=8)
        ax.set_zlabel("Altitude z (km)", fontsize=9.2, labelpad=5)
        ax.set_title(ttl, fontsize=11.0, pad=4, color="#111111")

        # spatial pointers, once only (view a), to keep all four panes uncluttered.
        # Each label carries a semi-transparent white backing box and is nudged
        # out of the dense cloud body so that it never sits on top of the points.
        if idx == 0:
            lbl_box = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.62)
            # Positions chosen by projecting the point cloud of this exact view
            # (elev 26 / azim -128) and picking, per label, the least occupied
            # spot next to its own cloud body that is still inside the pane and
            # keeps >= 8 px from every other label.
            ptrs.append(ax.text(2.5, 13.8, 0.40, "GP65 array",
                                color="#b91c1c", fontsize=8.4, fontweight="bold",
                                bbox=lbl_box, zorder=20))
            ptrs.append(ax.text(-55.0, -128.0, 6.20, "P1 SW precursor",
                                color="#b45309", fontsize=8.3, fontweight="bold",
                                bbox=lbl_box, zorder=20))
            ptrs.append(ax.text(34.0, 50.0, 7.20, "P2/P3 near-field core",
                                color="#0f766e", fontsize=8.3, fontweight="bold",
                                bbox=lbl_box, zorder=20))
            ptrs.append(ax.text(84.0, -104.0, 6.90, "P3 SE far-field burst",
                                color="#1e3a8a", fontsize=8.3, fontweight="bold",
                                bbox=lbl_box, zorder=20))

    # shared horizontal time colorbar (UTC + UTC+8 + phase boundaries)
    cax = fig.add_axes([0.16, 0.042, 0.68, 0.020])
    cb = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
    ticks = [1.0, 2.0, 4.0, 6.0, 6.67, 7.67, 9.0, 10.0]
    labels = [
        "16:00\n(UTC+8 00:00 \u00b7 P1)", "17:00\n(UTC+8 01:00)",
        "19:00\n(UTC+8 03:00 \u00b7 P2)", "21:00\n(UTC+8 05:00)",
        "21:40\n(P3 start)", "22:40\n(P4 start)",
        "00:00\n(UTC+8 08:00)", "01:00\n(UTC+8 09:00)",
    ]
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=8.2)
    cb.set_label("Storm evolution time UTC (UTC+8 and phase boundaries in brackets)",
                 fontsize=9.8, labelpad=5)

    # Two separate texts: the long second line used to be clipped at both
    # sides, so it is shortened and drawn smaller (10.5) on its own line.
    fig.text(0.5, 0.982,
             "2026-08-19 near-field storm in four complementary 3-D views "
             "(x-y-z scatter, colour = time)",
             ha="center", va="top", fontsize=12.6)
    sub2 = fig.text(
        0.5, 0.947,
        "Merged complementary + DU\u22658 (V7 iter3): %s stratified / %s cleaned "
        "events; z = 0 shows GP65 star & 35/80/120 km rings"
        % (format(n_drawn, ","), format(n_clean, ",")),
        ha="center", va="top", fontsize=10.5, color="#334155",
    )
    fig.canvas.draw()
    _w = fig.get_window_extent().width
    _b = sub2.get_window_extent(fig.canvas.get_renderer())
    assert _b.x0 > 0.0 and _b.x1 < _w, \
        "fig07 subtitle still clipped: text spans %.0f-%.0f px of %.0f" % (_b.x0, _b.x1, _w)
    print("[fig07] subtitle right edge %.0f / %.0f px (margin %.0f px each side)"
          % (_b.x1, _w, min(_b.x0, _w - _b.x1)))
    print("[fig07] in-box events %s ; drawn %s ; cleaned %s"
          % (format(n_box, ","), format(n_drawn, ","), format(n_clean, ",")))

    # every pointer label must carry its white backing box, stay on the canvas
    # and never overlap another pointer label
    rend = fig.canvas.get_renderer()
    fbb = fig.get_window_extent(rend)
    boxes = [(t.get_text(), _text_bb(t, fig)) for t in ptrs]
    assert len(boxes) == 4, "fig07: expected 4 pointer labels, got %d" % len(boxes)
    for name, bb in boxes:
        assert all(t.get_bbox_patch() is not None for t in ptrs), \
            "fig07: pointer label without a white bbox"
        assert fbb.x0 <= bb.x0 and bb.x1 <= fbb.x1 and fbb.y0 <= bb.y0 and bb.y1 <= fbb.y1, \
            "fig07: pointer label '%s' outside the canvas" % name
        print("[fig07] pointer '%s' bbox [x %.0f-%.0f, y %.0f-%.0f]"
              % (name, bb.x0, bb.x1, bb.y0, bb.y1))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ov = (max(a.x0, b.x0) < min(a.x1, b.x1)) and (max(a.y0, b.y0) < min(a.y1, b.y1))
            assert not ov, "fig07: pointer labels '%s' and '%s' overlap" \
                           % (boxes[i][0], boxes[j][0])
    print("[fig07] PASS: 4 pointer labels all have a semi-transparent white bbox, "
          "lie inside the canvas and do not overlap each other")

    return EC.report("07_storm_3d_multi_angle.png", fig, dpi=240)


# ---------------------------------------------------------------- figure 08 ----
def extract_flash_window(S, t_center_iso, win_before=0.5, win_after=1.8):
    """Isolate one flash with the near-field high-quality recipe used by part2.

    rho < 35 km, chi2 < 5, n_du >= 8, 1.0 <= z <= 7.2 km, chained with
    dt <= 0.4 s and 5 km spacing; keep the largest cluster that starts within
    +-1.5 s of the requested instant.
    """
    tc = EC.ts(t_center_iso)
    m = ((S["rho"] < 35.0) & (S["chi"] < 5.0) & (S["ndu"] >= 8) &
         (S["z"] >= 1.0) & (S["z"] <= 7.2) &
         (S["t"] >= tc - win_before) & (S["t"] <= tc + win_after))
    idx = np.where(m)[0]
    idx = idx[np.argsort(S["t"][idx], kind="stable")]
    flashes = []
    for i in idx:
        if flashes:
            j = flashes[-1][-1]
            if (S["t"][i] - S["t"][j]) <= 0.4 and \
               np.hypot(S["x"][i] - S["x"][j], S["y"][i] - S["y"][j]) <= 5.0:
                flashes[-1].append(int(i))
                continue
        flashes.append([int(i)])
    best = max((f for f in flashes if abs(S["t"][f[0]] - tc) <= 1.5), key=len)
    return np.array(best, dtype=int)


def bilevel_dz(Z, z_split=5.0):
    """Vertical separation of the two layers: median(top) - median(bottom), km."""
    up = Z[Z >= z_split]
    dn = Z[Z < z_split]
    assert len(up) and len(dn), "flash is not bilevel: empty layer at z = %.1f km" % z_split
    return float(np.median(up) - np.median(dn))


def make_flash_3d(S):
    cases = ["2026-08-19T19:52:23", "2026-08-19T21:00:10"]
    views = [
        [("Oblique from above (elev=26\u00b0, azim=-128\u00b0)", 26, -128),
         ("West side elevation (elev=10\u00b0, azim=-175\u00b0)", 10, -175),
         ("SE looking back (elev=22\u00b0, azim=-40\u00b0)", 22, -40)],
        [("Oblique from above (elev=24\u00b0, azim=-130\u00b0)", 24, -130),
         ("South elevation x-z (elev=8\u00b0, azim=-92\u00b0)", 8, -92),
         ("East elevation y-z (elev=10\u00b0, azim=-5\u00b0)", 10, -5)],
    ]

    fig = plt.figure(figsize=(16.0, 10.6))
    # top/hspace opened up so that the two bold row headers get a clear white
    # band above the per-panel titles instead of sitting on top of them.
    fig.subplots_adjust(left=0.025, right=0.925, top=0.845, bottom=0.045,
                        wspace=0.05, hspace=0.28)

    dz_row2 = None
    row_txts = []
    panel_ttls = {0: [], 1: []}
    for row, t_iso in enumerate(cases):
        f = extract_flash_window(S, t_iso)
        X, Y, Z = S["x"][f], S["y"][f], S["z"][f]
        T = (S["t"][f] - S["t"][f[0]]) * 1000.0
        strict = (S["chi"][f] < 2.0) & (S["ndu"][f] >= 12)
        n_ev = int(len(f))
        n_strict = int(strict.sum())
        dur = float(T[-1])
        dz = bilevel_dz(Z)
        if row == 1:
            dz_row2 = dz
            assert abs(dz - 2.47) < 0.02, "row 2 layer separation drifted: %.3f km" % dz

        # sliding-centroid skeleton: only for the continuous row-1 trunk. The
        # row-2 flash is bilevel, so a cross-layer link would be an artefact.
        W = max(45.0, min(65.0, dur / 10.0))
        ed = np.arange(0.0, dur + W, W)
        sx, sy, sz = [], [], []
        for a, b in zip(ed, ed[1:]):
            mm = (T >= a) & (T < b)
            if mm.sum() >= 2:
                sx.append(np.median(X[mm]))
                sy.append(np.median(Y[mm]))
                sz.append(np.median(Z[mm]))

        print("[fig08] row %d | %s UTC | N=%d | strict chi2<2 & n_du>=12 = %d | "
              "dur = %.0f ms | dz = %.2f km | skeleton nodes = %d"
              % (row + 1, EC.utcs(EC.ts(t_iso)), n_ev, n_strict, dur, dz,
                 0 if row else len(sx)))

        xlo, xhi = float(X.min()) - 0.6, float(X.max()) + 0.6
        ylo, yhi = float(Y.min()) - 0.6, float(Y.max()) + 0.6
        zlo, zhi = max(2.0, float(Z.min()) - 0.45), min(7.2, float(Z.max()) + 0.35)

        last_sc = None
        for col, (v_ttl, elev, azim) in enumerate(views[row]):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            style_3d_axis(ax)

            # floor projection at z = zlo for 3-D depth cueing
            ax.scatter(X, Y, np.full_like(Z, zlo), c="#94a3b8", s=7, alpha=0.20,
                       edgecolors="none", depthshade=False, zorder=1)
            # side-wall projection only for the bilevel row (extra vertical read)
            if row == 1:
                ax.scatter(X, np.full_like(Y, yhi), Z, c="#cbd5e1", s=6, alpha=0.22,
                           edgecolors="none", depthshade=False, zorder=1)

            # faint chi2<5 points first, then solid high-precision points
            if (~strict).any():
                ax.scatter(X[~strict], Y[~strict], Z[~strict], c=T[~strict],
                           cmap=CM_FLASH_T, vmin=0, vmax=dur, s=14, alpha=0.45,
                           edgecolors="none", depthshade=False, zorder=3)
            last_sc = ax.scatter(X[strict], Y[strict], Z[strict], c=T[strict],
                                 cmap=CM_FLASH_T, vmin=0, vmax=dur, s=30, alpha=0.95,
                                 edgecolors="#222222", linewidths=0.28,
                                 depthshade=False, zorder=5)

            if row == 0 and len(sx) >= 2:
                ax.plot(sx, sy, sz, "-", lw=2.3, color="#08306b", alpha=0.65, zorder=6)

            # green open circle = start, green triangle = end
            ax.scatter([X[0]], [Y[0]], [Z[0]], marker="o", s=95, facecolors="none",
                       edgecolors="#16a34a", linewidths=2.1, depthshade=False, zorder=8)
            ax.scatter([X[-1]], [Y[-1]], [Z[-1]], marker="^", s=75, color="#16a34a",
                       edgecolors="white", linewidths=0.4, depthshade=False, zorder=8)

            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            ax.set_zlim(zlo, zhi)
            ax.set_box_aspect((1.15, 1.15, 0.72))
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel("x (km)", fontsize=8.8, labelpad=4)
            ax.set_ylabel("y (km)", fontsize=8.8, labelpad=5)
            ax.set_zlabel("z (km)", fontsize=8.8, labelpad=4)
            ax.set_title(v_ttl, fontsize=9.6, pad=2, color="#222222")
            panel_ttls[row].append(ax.title)

        # row title (bold, computed) + per-row dt colorbar on the right.
        # N is quoted exactly once (in `head`); the bracket only carries the
        # strict subset count and the duration.
        if row == 0:
            head = "1. 19:52:23 UTC \u2014 12 km 3-step channel, N=%d" % n_ev
        else:
            head = ("2. 21:00:10 UTC \u2014 Bilevel IC & 3D fork, "
                    "\u0394z=%.2f km, N=%d" % (dz, n_ev))
        y_top = 0.880 if row == 0 else 0.438
        row_txts.append(fig.text(
            0.030, y_top,
            "%s   [strict \u03c7\u00b2<2 & n_du\u226512: %d, dur=%.0f ms]"
            % (head, n_strict, dur),
            fontsize=11.0, fontweight="bold", color="#0f172a"))

        cax = fig.add_axes([0.938, 0.505 if row == 0 else 0.075, 0.014, 0.32])
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label("Time after initiation \u0394t (ms)", fontsize=8.8)
        cb.ax.tick_params(labelsize=8.0)

    assert dz_row2 is not None
    fig.suptitle(
        "2026-08-19 typical near-field flashes in three complementary 3-D views "
        "(colour = time after initiation \u0394t; black-rimmed dots = "
        "\u03c7\u00b2<2 & n$_{du}$\u226512)\n"
        "Green circle = start, green triangle = end, grey floor dots = horizontal "
        "projection; showing the 12 km step channel and the \u0394z = %.2f km "
        "bilevel fork" % dz_row2,
        fontsize=12.4, y=0.968,
    )

    # --- LAYOUT CHECK: both bold row headers must sit in a clear white band
    # above the per-panel titles (this was the reported overlap) -------------
    fig.canvas.draw()
    assert len(row_txts) == 2, "fig08: expected 2 row headers"
    for row, rt in enumerate(row_txts):
        rb = _text_bb(rt, fig)
        top_bb = max((_text_bb(t, fig) for t in panel_ttls[row]),
                     key=lambda b: b.y1)
        gap = _gap_v(rb, top_bb)
        print("[fig08] row %d header bbox [x %.0f-%.0f, y %.0f-%.0f] ; "
              "panel-title top y1 = %.0f ; white gap = %.0f px"
              % (row + 1, rb.x0, rb.x1, rb.y0, rb.y1, top_bb.y1, gap))
        assert gap > 8.0, \
            ("fig08: row %d header still collides with the panel titles "
             "(gap = %.1f px)" % (row + 1, gap))
        assert rt.get_text().count("N=") == 1, \
            "fig08: row %d header repeats the event count: %r" % (row + 1, rt.get_text())
    print("[fig08] PASS: both row headers clear the panel titles by >= 8 px "
          "and quote N exactly once")

    return EC.report("08_flash_3d_multi_angle.png", fig, dpi=240)


def main():
    EC.apply_style(10.0)
    S = EC.load_clean()
    make_storm_3d(S)
    make_flash_3d(S)


if __name__ == "__main__":
    main()
