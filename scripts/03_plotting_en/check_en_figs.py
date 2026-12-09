#!/usr/bin/env python3
"""Quality gate for the English (GRAND-facing) figure set.

Two checks, no image rendering required:

1. CJK scan of every ``en_scripts/*.py``.
   The scan is AST based, i.e. it looks at *string literals* (including
   docstrings) which are the only thing that can reach a figure.  CJK inside
   comments is reported as information only, because it cannot be drawn.
   Rationale: comments/docstrings that explain the pipeline may legitimately
   be written in any language, but any string that ends up on a figure must
   be pure English, so only strings are treated as failures.

2. Presence / integrity of the eight deliverable PNGs.
   Each expected file must exist, be a valid PNG, be non-empty and be
   reasonably large.  Image size (px) is read straight from the PNG IHDR
   chunk, so neither PIL nor any image reader is needed.

Exit code 0 only when both checks pass.

Usage:
    MPLCONFIGDIR=/tmp/mplcache python en_scripts/check_en_figs.py
"""
from __future__ import annotations

import ast
import glob
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
FIG = os.path.join(BASE, "figures_en")

EXPECTED = [
    "01_p1_p4_xy_evolution.png",
    "02_storm_evolution_phases.png",
    "03_phase_3d_comparison.png",
    "04_representative_flashes_lofar_style.png",
    "05_flash_growth_curves.png",
    "06_storm_physical_sections_clusters.png",
    "07_storm_3d_multi_angle.png",
    "08_flash_3d_multi_angle.png",
]

MIN_BYTES = 100 * 1024

# CJK blocks: unified ideographs + punctuation + kana + hangul + fullwidth forms
CJK_RANGES = [
    (0x2E80, 0x2EFF), (0x3000, 0x303F), (0x3040, 0x30FF), (0x3100, 0x312F),
    (0x31C0, 0x31EF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA000, 0xA4CF),
    (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0xFE30, 0xFE4F), (0xFF00, 0xFFEF),
]


def cjk_chars(text):
    out = []
    for ch in text:
        o = ord(ch)
        for lo, hi in CJK_RANGES:
            if lo <= o <= hi:
                out.append(ch)
                break
    return out


def scan_strings(path):
    """Return (violations, strings_checked) for one python file."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    bad = []
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            n += 1
            hits = cjk_chars(node.value)
            if hits:
                snippet = node.value.replace("\n", " ")[:70]
                bad.append((getattr(node, "lineno", -1), "".join(sorted(set(hits)))[:20], snippet))
    return bad, n


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def main():
    ok = True
    print("=" * 78)
    print("CHECK 1/2  CJK scan of en_scripts/*.py string literals")
    print("=" * 78)
    files = sorted(glob.glob(os.path.join(HERE, "*.py")))
    total_bad = 0
    for p in files:
        bad, n_str = scan_strings(p)
        comment_cjk = 0
        for line in open(p, encoding="utf-8"):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                comment_cjk += len(cjk_chars(stripped))
        name = os.path.basename(p)
        if bad:
            total_bad += len(bad)
            ok = False
            print("  FAIL %-26s %2d string(s) with CJK  (%d strings scanned)" % (name, len(bad), n_str))
            for lineno, chars, snippet in bad:
                print("        line %-5d chars=%s  %r" % (lineno, chars, snippet))
        else:
            note = "" if comment_cjk == 0 else "  [info: %d CJK chars in comment lines only]" % comment_cjk
            print("  OK   %-26s %3d strings scanned, 0 CJK%s" % (name, n_str, note))
    print("  -> %d file(s) scanned, %d violating string(s)" % (len(files), total_bad))

    print()
    print("=" * 78)
    print("CHECK 2/2  figures_en/01..08 integrity")
    print("=" * 78)
    rows = []
    for name in EXPECTED:
        p = os.path.join(FIG, name)
        if not os.path.exists(p):
            ok = False
            rows.append((name, "MISSING", "-", "-", "FAIL"))
            continue
        size = os.path.getsize(p)
        dim = png_size(p)
        status = "OK"
        if size < MIN_BYTES:
            status = "TOO SMALL"
            ok = False
        if dim is None:
            status = "NOT A PNG"
            ok = False
        rows.append((name, "%d" % size, "%.1f" % (size / 1024.0),
                     ("%dx%d" % dim) if dim else "-", status))
    print("  %-46s %10s %9s %11s %s" % ("file", "bytes", "KB", "pixels", "status"))
    for name, s, kb, dim, st in rows:
        print("  %-46s %10s %9s %11s %s" % (name, s, kb, dim, st))

    extra = [os.path.basename(x) for x in sorted(glob.glob(os.path.join(FIG, "*.png")))
             if os.path.basename(x) not in EXPECTED]
    if extra:
        print("  [info] extra PNG(s) in figures_en/: %s" % ", ".join(extra))

    n_ok = sum(1 for r in rows if r[4] == "OK")
    print()
    print("  -> %d/%d figures OK, %d bytes total"
          % (n_ok, len(EXPECTED),
             sum(int(r[1]) for r in rows if r[1] not in ("MISSING",))))
    print()
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
