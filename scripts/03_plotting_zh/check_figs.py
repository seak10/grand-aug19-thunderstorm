#!/usr/bin/env python3
"""无图像渲染检查：对 6 张图做程序化版面体检（不读取图片）。

检查项：
  1. 文字是否溢出画布（suptitle / 轴标题 / 注释卡 / 图例）
  2. 同一坐标系内「带 bbox 的注释卡」两两重叠面积（版面压字）
  3. 每个坐标轴是否有数据（点/线/柱数量 > 0）
  4. 中文字体是否真的可用（不含 tofu 的前提）

用法：MPLCONFIGDIR=/tmp/mplcache <python> check_figs.py
"""
from __future__ import annotations

import importlib
import itertools
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.text as mtext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storm_data as SD

REPORT = []


def _bbox(t, fig):
    """只取「文字本身」的包围盒（Annotation.get_window_extent 会把箭头也算进去）。"""
    r = fig.canvas.get_renderer()
    try:
        return mtext.Text.get_window_extent(t, renderer=r)
    except Exception:
        try:
            return t.get_window_extent(renderer=r)
        except Exception:
            return None


def check_and_report(name, fig, **kw):
    fig.canvas.draw()
    W, H = fig.bbox.width, fig.bbox.height
    # 1) 溢出
    over = []
    texts = []
    fig_texts = set(id(t) for t in fig.texts)
    for t in fig.findobj(match=lambda a: isinstance(a, mtext.Text)):
        if not t.get_visible():
            continue
        # 只检查真正会被绘制的文字：挂在某个 axes 上，或确实是 figure 级 text
        if t.axes is None and id(t) not in fig_texts:
            continue
        s = (t.get_text() or "").strip()
        if not s:
            continue
        bb = _bbox(t, fig)
        if bb is None:
            continue
        texts.append((t, bb))
        if bb.x0 < -1.5 or bb.y0 < -1.5 or bb.x1 > W + 1.5 or bb.y1 > H + 1.5:
            over.append((s[:36], round(bb.x0), round(bb.y0), round(bb.x1), round(bb.y1)))
    # 2) 带 bbox 的注释卡两两重叠（同轴内）
    cards = [(t, bb) for t, bb in texts if t.get_bbox_patch() is not None]
    overlap = []
    for (t1, b1), (t2, b2) in itertools.combinations(cards, 2):
        if t1.axes is not t2.axes:
            continue
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > 0 and iy > 0:
            a1 = b1.width * b1.height
            a2 = b2.width * b2.height
            frac = (ix * iy) / max(1e-9, min(a1, a2))
            if frac > 0.12:
                overlap.append((t1.get_text()[:22].replace("\n", " "),
                                t2.get_text()[:22].replace("\n", " "), round(frac, 2)))
    # 3) 轴是否有数据（纯刻度条轴 = 只有 tick、无任何数据 artist，属于设计意图，跳过）
    empty = []
    for ax in fig.axes:
        n = (len(ax.collections) + len(ax.lines) + len(ax.patches))
        if n == 0 and (ax.get_ylabel() in ("北京", "阶段")):
            continue
        if n == 0:
            empty.append("ax(ylabel=%r)" % ax.get_ylabel())
    REPORT.append((name, W, H, len(over), over, len(overlap), overlap, len(empty), empty))
    fig.savefig(os.path.join("/tmp", "_chk_" + name), dpi=40)   # 触发一次真实绘制
    return os.path.join(SD.FIG, name)


SD.report = check_and_report
import make_figs_01_03 as F13     # noqa: E402
import make_figs_02_04 as F24     # noqa: E402
import make_fig_05 as F5          # noqa: E402
import make_fig_06 as F6          # noqa: E402

F13.fig01()
F13.fig03()
F24.fig02()
F24.fig04()
F5.main()
F6.main()

print("\n================ 版面体检 ================")
font = SD.cjk_font()
print("中文字体:", font)
bad = 0
for (name, W, H, nover, over, nov, ov, nempty, empty) in REPORT:
    flag = "OK " if (nover == 0 and nov == 0 and nempty == 0) else "!! "
    bad += 0 if flag == "OK " else 1
    print("%s%-46s canvas %4.0fx%-4.0f 溢出文字 %d  注释卡重叠 %d  空轴 %d"
          % (flag, name, W, H, nover, nov, nempty))
    for o in over:
        print("      溢出:", o)
    for o in ov:
        print("      重叠:", o)
    for o in empty:
        print("      空轴:", o)
print("结论:", "全部通过" if bad == 0 else "%d 张需要关注" % bad)
