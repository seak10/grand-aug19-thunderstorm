#!/usr/bin/env python3
"""合并 DuplicateRejectLog 与 matching_offline_EvtNumNewCD_* 互补匹配日志。

## 背景

线上 matching 程序同时产出两类日志，两者行格式完全一致：

    GPS_SECONDS.FRACTION: [(DU_ID, DU_NANOSECONDS), ...]

* ``DuplicateRejectLog_<RUN>_<stamp>.log``
  去重后**保留**的事件。此前所有重建（含 ``v7_w3`` / ``minA10``）只用这一类。
* ``matching_offline_EvtNumNewCD_<win>_MergeRUN<RUN>.txt``
  未能进入 DuplicateRejectLog 的匹配事件，与前者**互补**，且低 ``n_du`` 占比更高。

本脚本按 UTC 时间窗裁剪、按时间戳排序、去除完全重复记录，并把"每条记录出现在
哪些源文件里"作为旁路信息保留，便于后续做 *仅 DRL* vs *合并互补* 的对照。

## 去重规则（可审计、无模糊参数）

去重键 = ``(GPS 秒, GPS 纳秒, tuple(sorted((du_id, du_ns))))``

即"时间戳精确到 ns + 排序后的 (DU, ns) 对列表"。这等价于**完全重复记录**，
同时对 DU 顺序 / 空白差异免疫。**不做**基于"时间接近"的模糊去重：那会吞掉
真实的相邻事件，且无法审计。

## 时间约定

``UTC = GPS - offset``（默认 18 s）。窗口按 UTC 给出，内部换算成 GPS ns 比较。

## 输出

* ``<label>.log``              合并、排序、去重后的日志（可直接喂给
                               ``beacon_20251028/convert_matching_log_to_reco_yaml.py``）
* ``<label>_drl_only.log``     同上但只含 ``kind=drl`` 的源（对照消融用）
* ``<label>_sources.tsv.gz``   逐记录来源旁路表：
                               ``idx  gps_ts  utc  n_du  labels``（与 <label>.log 行号一一对应）
* ``merge_stats.json``         详细来源统计（行数/重叠/去重/n_du 分布/指纹）
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import gzip
import hashlib
import json
import os
import re
import sys
import time

GPS_UTC_OFFSET_DEFAULT = 18

# (DU_ID, DU_NANOSECONDS) —— 允许逗号两侧有空白
PAIR_RE = re.compile(r"\((\d+)\s*,\s*(\d+)\)")
NS_PER_SECOND = 1_000_000_000

# n_du 直方图上界：> 上界的记进 overflow 桶
NDU_HIST_CAP = 64


class MergeError(RuntimeError):
    """不可继续的输入错误。"""


def parse_utc_ns(text: str) -> int:
    """'2026-08-19T00:00:00' -> unix ns（按 UTC 解释，无时区则视为 UTC）。"""
    stamp = _dt.datetime.fromisoformat(text)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=_dt.timezone.utc)
    return int(round(stamp.timestamp())) * NS_PER_SECOND


def gps_ns_to_utc(gps_ns: int, offset_s: int) -> str:
    seconds = gps_ns / NS_PER_SECOND - offset_s
    return _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def parse_record(line: str) -> tuple[int, tuple[tuple[int, int], ...], bool]:
    """解析一行 -> (gps_ns, sorted pairs, has_duplicate_du_id)。

    格式不合法时抛 MergeError。
    """
    head, sep, tail = line.partition(":")
    if not sep:
        raise MergeError(f"missing ':' separator: {line[:80]!r}")
    head = head.strip()
    sec_text, dot, frac_text = head.partition(".")
    if not sec_text.isdigit():
        raise MergeError(f"bad GPS seconds {sec_text!r}")
    if dot:
        if not frac_text.isdigit():
            raise MergeError(f"bad GPS fraction {frac_text!r}")
        # 精确到 ns；多于 9 位则截断（上游不应出现），少于 9 位右补零
        frac_ns = int((frac_text + "0" * 9)[:9])
    else:
        frac_ns = 0
    gps_ns = int(sec_text) * NS_PER_SECOND + frac_ns

    tail = tail.strip()
    if not (tail.startswith("[") and tail.endswith("]")):
        raise MergeError(f"pair list is not a bracketed list: {tail[:60]!r}")
    pairs = [(int(a), int(b)) for a, b in PAIR_RE.findall(tail)]
    if not pairs:
        raise MergeError("empty pair list")
    # 括号计数自检：正则漏配或夹带垃圾都会被抓住
    if tail.count("(") != len(pairs) or tail.count(")") != len(pairs):
        raise MergeError("malformed (DU, ns) pair list")
    for _du, ns in pairs:
        if not 0 <= ns < NS_PER_SECOND:
            raise MergeError(f"DU nanoseconds out of [0, 1e9): {ns}")
    dup_du_id = len({du for du, _ in pairs}) != len(pairs)
    return gps_ns, tuple(sorted(pairs)), dup_du_id


def du_counts(pairs: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """(原始对数量, 去重后的 DU 数)。

    DuplicateRejectLog 里约 5-14% 的行会让同一个 DU 出现两次（ns 相差几微秒）。
    convert_matching_log_to_reco_yaml.py 遇到这种行会**整条丢弃**
    (``--skip-invalid-lines`` 记为 warning)，所以
      * 原始对数量 = 日志字面列出的对数（本脚本 n_du 分布用这个，忠实于输入）
      * 去重 DU 数 = 转换器真正会看到的 DU 数（n_du_unique 用这个）
    两者都记录，避免"8-DU 事例"口径混淆。
    """
    return len(pairs), len({du for du, _ in pairs})


def ndu_bucket(n: int) -> str:
    return str(n) if n <= NDU_HIST_CAP else f">{NDU_HIST_CAP}"


def quantiles(values: list[int], probs=(0, 10, 25, 50, 75, 90, 100)) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    out = {}
    for p in probs:
        idx = int(p / 100.0 * (len(ordered) - 1))
        out[str(p)] = ordered[idx]
    return out


def file_fingerprint(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    nbytes = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 22)
            if not chunk:
                break
            nbytes += len(chunk)
            digest.update(chunk)
    return nbytes, digest.hexdigest()


class SourceSpec:
    def __init__(self, label: str, path: str, kind: str):
        if kind not in ("drl", "matching"):
            raise MergeError(f"source kind must be drl|matching, got {kind!r}")
        self.label = label
        self.path = path
        self.kind = kind


def split_source_arg(text: str) -> SourceSpec:
    """'label=/path/to/file:kind' -> SourceSpec"""
    label, sep, rest = text.partition("=")
    if not sep or not label:
        raise MergeError(f"--source must be label=PATH:KIND, got {text!r}")
    path, sep2, kind = rest.rpartition(":")
    if not sep2 or not path:
        raise MergeError(f"--source must be label=PATH:KIND, got {text!r}")
    return SourceSpec(label, path, kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--utc-start", required=True, help="窗口起点（UTC, ISO8601）")
    ap.add_argument("--utc-end", required=True, help="窗口终点（UTC, ISO8601，右开）")
    ap.add_argument("--gps-utc-offset", type=int, default=GPS_UTC_OFFSET_DEFAULT)
    ap.add_argument("--source", action="append", required=True,
                    metavar="LABEL=PATH:KIND", help="可重复；KIND = drl|matching")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="merged")
    ap.add_argument("--skip-invalid-lines", action="store_true",
                    help="格式非法行计入统计并跳过（默认直接失败）")
    args = ap.parse_args(argv)

    started = time.time()
    sources = [split_source_arg(s) for s in args.source]
    labels = [s.label for s in sources]
    if len(set(labels)) != len(labels):
        raise MergeError("duplicate --source labels")
    bit = {label: 1 << i for i, label in enumerate(labels)}
    kind_of = {s.label: s.kind for s in sources}

    utc_start_ns = parse_utc_ns(args.utc_start) + args.gps_utc_offset * NS_PER_SECOND
    utc_end_ns = parse_utc_ns(args.utc_end) + args.gps_utc_offset * NS_PER_SECOND
    if utc_end_ns <= utc_start_ns:
        raise MergeError("--utc-end must be after --utc-start")

    os.makedirs(args.out_dir, exist_ok=True)
    out_log = os.path.join(args.out_dir, f"{args.label}.log")
    out_drl = os.path.join(args.out_dir, f"{args.label}_drl_only.log")
    out_src = os.path.join(args.out_dir, f"{args.label}_sources.tsv.gz")
    out_stats = os.path.join(args.out_dir, "merge_stats.json")

    for spec in sources:
        if not os.path.isfile(spec.path):
            raise MergeError(f"source missing: {spec.path}")

    # records[canonical] = [gps_ns, label_mask, original_line]
    records: dict[tuple[int, tuple[tuple[int, int], ...]], list] = {}
    per_source = {}
    overlap_pairs = collections.Counter()
    malformed_examples = collections.defaultdict(list)

    print(f"== merge window UTC {args.utc_start} .. {args.utc_end} "
          f"(GPS offset {args.gps_utc_offset}s)", flush=True)
    for spec in sources:
        nbytes, sha = file_fingerprint(spec.path)
        stats = {
            "label": spec.label,
            "kind": spec.kind,
            "path": os.path.abspath(spec.path),
            "bytes": nbytes,
            "sha256": sha,
            "lines_total": 0,
            "lines_blank": 0,
            "lines_malformed": 0,
            "lines_out_of_window": 0,
            "lines_in_window": 0,
            "lines_dup_du_id": 0,
            "gps_in_window_min": None,
            "gps_in_window_max": None,
            "n_du_histogram": collections.Counter(),
            "n_du_unique_histogram": collections.Counter(),
            "n_du_samples": [],
            "n_du_unique_samples": [],
        }
        t0 = time.time()
        first_ns = None
        last_ns = None
        with open(spec.path, "r", errors="replace") as handle:
            for line in handle:
                stats["lines_total"] += 1
                stripped = line.strip()
                if not stripped:
                    stats["lines_blank"] += 1
                    continue
                try:
                    gps_ns, pairs, dup_du_id = parse_record(stripped)
                except MergeError as exc:
                    stats["lines_malformed"] += 1
                    if len(malformed_examples[spec.label]) < 5:
                        malformed_examples[spec.label].append(str(exc))
                    if not args.skip_invalid_lines:
                        raise MergeError(
                            f"{spec.path}:{stats['lines_total']}: {exc}"
                        ) from exc
                    continue
                if not (utc_start_ns <= gps_ns < utc_end_ns):
                    stats["lines_out_of_window"] += 1
                    continue
                stats["lines_in_window"] += 1
                if dup_du_id:
                    stats["lines_dup_du_id"] += 1
                ndu, ndu_unique = du_counts(pairs)
                stats["n_du_histogram"][ndu_bucket(ndu)] += 1
                stats["n_du_unique_histogram"][ndu_bucket(ndu_unique)] += 1
                stats["n_du_samples"].append(ndu)
                stats["n_du_unique_samples"].append(ndu_unique)
                first_ns = gps_ns if first_ns is None else min(first_ns, gps_ns)
                last_ns = gps_ns if last_ns is None else max(last_ns, gps_ns)

                key = (gps_ns, pairs)
                entry = records.get(key)
                if entry is None:
                    records[key] = [gps_ns, bit[spec.label], stripped,
                                    {spec.label}]
                else:
                    entry[1] |= bit[spec.label]
                    entry[3].add(spec.label)

        stats["gps_in_window_min"] = gps_ns_to_utc(first_ns, args.gps_utc_offset) if first_ns else None
        stats["gps_in_window_max"] = gps_ns_to_utc(last_ns, args.gps_utc_offset) if last_ns else None
        for hist_key in ("n_du_histogram", "n_du_unique_histogram"):
            stats[hist_key] = dict(sorted(
                stats[hist_key].items(),
                key=lambda kv: (kv[0].startswith(">"), int(kv[0].lstrip(">"))),
            ))
        for prefix, sample_key in (("n_du", "n_du_samples"),
                                   ("n_du_unique", "n_du_unique_samples")):
            samples = stats.pop(sample_key)
            stats[f"{prefix}_min"] = min(samples) if samples else None
            stats[f"{prefix}_max"] = max(samples) if samples else None
            stats[f"{prefix}_quantiles"] = quantiles(samples)
            stats[f"{prefix}_ge8"] = sum(1 for n in samples if n >= 8)
            stats[f"{prefix}_ge10"] = sum(1 for n in samples if n >= 10)
        stats["elapsed_seconds"] = round(time.time() - t0, 2)
        if malformed_examples[spec.label]:
            stats["malformed_examples"] = malformed_examples[spec.label]
        per_source[spec.label] = stats
        print(f"   {spec.label:<18} total={stats['lines_total']:>9} "
              f"in_window={stats['lines_in_window']:>8} "
              f"malformed={stats['lines_malformed']:>6} "
              f"dup_du_id={stats['lines_dup_du_id']:>5} "
              f"({stats['elapsed_seconds']}s)", flush=True)

    if not records:
        raise MergeError("no records survived windowing/parsing")

    # --- 排序 ---------------------------------------------------------------
    t0 = time.time()
    ordered = sorted(records.items(), key=lambda kv: (kv[1][0], kv[0][1]))
    sort_seconds = round(time.time() - t0, 2)
    print(f"== sorted {len(ordered)} records in {sort_seconds}s", flush=True)

    # --- 统计 ---------------------------------------------------------------
    drl_mask = 0
    for spec in sources:
        if spec.kind == "drl":
            drl_mask |= bit[spec.label]
    if not drl_mask:
        raise MergeError("no drl-kind source given")
    matching_mask = 0
    for spec in sources:
        if spec.kind == "matching":
            matching_mask |= bit[spec.label]

    category_counts = collections.Counter()
    ndu_all = []
    ndu_unique_all = []
    ndu_by_category = collections.defaultdict(list)
    ndu_unique_by_category = collections.defaultdict(list)
    source_hits = collections.Counter()
    unique_only = collections.Counter()
    for _key, (gps_ns, mask, _line, members) in ordered:
        n, n_unique = du_counts(_key[1])
        ndu_all.append(n)
        ndu_unique_all.append(n_unique)
        has_drl = bool(mask & drl_mask)
        has_match = bool(mask & matching_mask)
        if has_drl and has_match:
            cat = "drl_and_matching"
            for a in sorted(members):
                for b in sorted(members):
                    if a < b:
                        overlap_pairs[f"{a}|{b}"] += 1
        elif has_drl:
            cat = "drl_only"
        else:
            cat = "matching_only"
        category_counts[cat] += 1
        ndu_by_category[cat].append(n)
        ndu_unique_by_category[cat].append(n_unique)
        for lbl in members:
            source_hits[lbl] += 1
            if len(members) == 1:
                unique_only[lbl] += 1

    raw_in_window = sum(s["lines_in_window"] for s in per_source.values())
    merged_records = len(ordered)
    cat_report = {}
    for cat, count in category_counts.items():
        vals = ndu_by_category[cat]
        uniq = ndu_unique_by_category[cat]
        cat_report[cat] = {
            "records": count,
            "n_du_ge8": sum(1 for n in vals if n >= 8),
            "n_du_ge10": sum(1 for n in vals if n >= 10),
            "n_du_quantiles": quantiles(vals),
            "n_du_unique_ge8": sum(1 for n in uniq if n >= 8),
            "n_du_unique_ge10": sum(1 for n in uniq if n >= 10),
            "n_du_unique_quantiles": quantiles(uniq),
        }

    ndu_hist_merged = collections.Counter(ndu_bucket(n) for n in ndu_all)
    ndu_hist_merged = dict(sorted(
        ndu_hist_merged.items(),
        key=lambda kv: (kv[0].startswith(">"), int(kv[0].lstrip(">"))),
    ))
    ndu_uniq_hist_merged = collections.Counter(ndu_bucket(n) for n in ndu_unique_all)
    ndu_uniq_hist_merged = dict(sorted(
        ndu_uniq_hist_merged.items(),
        key=lambda kv: (kv[0].startswith(">"), int(kv[0].lstrip(">"))),
    ))

    # --- 写出合并日志 -------------------------------------------------------
    def write_log(path: str, keep) -> dict:
        digest = hashlib.sha256()
        nbytes = 0
        n = 0
        with open(path, "wb") as handle:
            for key, (gps_ns, mask, line, _members) in ordered:
                if not keep(mask):
                    continue
                payload = (line + "\n").encode("utf-8")
                handle.write(payload)
                digest.update(payload)
                nbytes += len(payload)
                n += 1
        return {"path": os.path.abspath(path), "records": n,
                "bytes": nbytes, "sha256": digest.hexdigest()}

    merged_info = write_log(out_log, lambda m: True)
    drl_only_info = write_log(out_drl, lambda m: bool(m & drl_mask))

    # 来源旁路表（与 merged 日志同序）
    with gzip.open(out_src, "wt", compresslevel=6) as handle:
        handle.write("idx\tgps_ts\tutc\tn_du\tn_du_unique\tlabels\n")
        for idx, (key, (gps_ns, _mask, _line, members)) in enumerate(ordered):
            sec, frac = divmod(key[0], NS_PER_SECOND)
            n, n_unique = du_counts(key[1])
            handle.write(
                f"{idx}\t{sec}.{frac:09d}\t"
                f"{gps_ns_to_utc(key[0], args.gps_utc_offset)}\t"
                f"{n}\t{n_unique}\t{','.join(sorted(members))}\n"
            )

    # DRL 内部重叠窗口的量（回答"10431/10432 是否重复"）
    drl_bounds = {}
    for lbl, st in per_source.items():
        if st["kind"] == "drl" and st["gps_in_window_min"]:
            drl_bounds[lbl] = (st["gps_in_window_min"], st["gps_in_window_max"])

    stats = {
        "method": "merge_complementary_matching_logs_v1",
        "script": os.path.abspath(__file__),
        "generated_utc": _dt.datetime.now(tz=_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": os.uname().nodename,
        "time_convention": f"UTC = GPS - {args.gps_utc_offset} s",
        "window": {
            "utc_start": args.utc_start,
            "utc_end": args.utc_end,
            "gps_start_ns": utc_start_ns,
            "gps_end_ns": utc_end_ns,
        },
        "dedup_rule": ("key = (gps_second, gps_nanosecond, "
                       "tuple(sorted((du_id, du_ns)))) — exact-duplicate removal, "
                       "no fuzzy time-proximity clustering"),
        "sources": [per_source[s.label] for s in sources],
        "overlap": {
            "raw_lines_in_window_total": raw_in_window,
            "merged_records": merged_records,
            "exact_duplicates_removed": raw_in_window - merged_records,
            "dedup_ratio": (round((raw_in_window - merged_records) / raw_in_window, 6)
                            if raw_in_window else None),
            "duplicate_pairs": dict(sorted(overlap_pairs.items())),
            "categories": cat_report,
        },
        "per_source_contribution": {
            lbl: {"records_containing_source": source_hits[lbl],
                  "records_where_source_is_only_source": unique_only[lbl]}
            for lbl in labels
        },
        "merged": {
            **merged_info,
            "n_du_min": min(ndu_all),
            "n_du_max": max(ndu_all),
            "n_du_quantiles": quantiles(ndu_all),
            "n_du_ge8": sum(1 for n in ndu_all if n >= 8),
            "n_du_ge10": sum(1 for n in ndu_all if n >= 10),
            "n_du_histogram": ndu_hist_merged,
            "n_du_unique_min": min(ndu_unique_all),
            "n_du_unique_max": max(ndu_unique_all),
            "n_du_unique_quantiles": quantiles(ndu_unique_all),
            "n_du_unique_ge8": sum(1 for n in ndu_unique_all if n >= 8),
            "n_du_unique_ge10": sum(1 for n in ndu_unique_all if n >= 10),
            "n_du_unique_histogram": ndu_uniq_hist_merged,
            "records_with_duplicate_du_id": sum(
                1 for _k in ordered if du_counts(_k[0][1])[1] != du_counts(_k[0][1])[0]),
        },
        "merged_drl_only": {
            **drl_only_info,
            "n_du_ge8": sum(1 for key, (_g, m, _l, _mb) in ordered
                            if bool(m & drl_mask) and len(key[1]) >= 8),
            "n_du_unique_ge8": sum(1 for key, (_g, m, _l, _mb) in ordered
                                   if bool(m & drl_mask) and du_counts(key[1])[1] >= 8),
        },
        "drl_source_bounds_utc": drl_bounds,
        "sort_seconds": sort_seconds,
        "total_seconds": round(time.time() - started, 2),
    }
    with open(out_stats, "w") as handle:
        json.dump(stats, handle, indent=2, sort_keys=False)
        handle.write("\n")

    print(f"== merged={merged_records} (raw in window {raw_in_window}, "
          f"dup removed {raw_in_window - merged_records})")
    print(f"   categories: {dict(category_counts)}")
    print(f"   n_du>=8: {stats['merged']['n_du_ge8']}  "
          f"n_du>=10: {stats['merged']['n_du_ge10']}")
    print(f"   log={out_log} ({merged_info['bytes']} B)")
    print(f"   drl_only={out_drl} ({drl_only_info['records']} records)")
    print(f"   stats={out_stats}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MergeError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise SystemExit(2)
