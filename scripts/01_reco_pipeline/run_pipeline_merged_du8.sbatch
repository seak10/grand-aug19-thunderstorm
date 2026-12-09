#!/bin/bash
#SBATCH --job-name=aug19_merge_du8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --partition=crr
#SBATCH --output=/sharegp/home/wangyb/grand_works/grands_Calibration/aug19_storm_merged_du8_20261207/logs/pipe_%j.out
#SBATCH --error=/sharegp/home/wangyb/grand_works/grands_Calibration/aug19_storm_merged_du8_20261207/logs/pipe_%j.err

# ============================================================================
# 20261207_aug19_storm_merged_du8 / run_001
#
# 目标：把 DuplicateRejectLog（此前唯一使用的去重后事件）与线上 matching 程序
#       的互补产物 matching_offline_EvtNumNewCD_* 合并，并把 DU 门限从 10 下放到 8，
#       重跑 V7 迭代重建，量化 08-19 近场雷暴的事例数增量。
#
# 时间窗：2026-08-19T00:00:00Z .. 2026-08-20T03:00:00Z（UTC = GPS - 18 s）
#   * 08-19 全天（雷暴全过程）+ 08-20 00:00-03:00（消散尾段）
#
# 源（5 个，格式统一为 "GPS_SECONDS.FRACTION: [(DU, ns), ...]"）：
#   drl_10431       08/18/DuplicateRejectLog_10431_20260818_074320.log
#   drl_10432       08/19/DuplicateRejectLog_10432_20260819_061639.log   （1e6 行上限后
#                   已轮转到 08/21/…_part000001.log，本窗口只用到前半段）
#   match_0819_10431 08/19/matching_offline_EvtNumNewCD_20260819000000_20260819235959_MergeRUN10431.txt
#   match_0819_10432 08/19/matching_offline_EvtNumNewCD_20260819000000_20260819235959_MergeRUN10432.txt
#   match_0820_10432 08/20/matching_offline_EvtNumNewCD_20260820000000_20260820235959_MergeRUN10432.txt
#   注：每种 RUN 只取 *_Merge*.txt 一个变体；同 RUN 的 RUN/Mergesort/
#   20lines5pair20nsMergesort 变体是同一批事件的不同序列化（时间戳集合完全相同），
#   同时纳入会造成非精确重复而虚增事例。
#
# 参数：
#   min-antennas 8  +  V7 --min-detectors 8（源码判据 best.size() < min_detectors
#   才丢弃 → 恰 8 DU 的事例被保留），确保 8-DU 事例完整重建
#   --threads 80（iterative_reconstruction_v7 --help 明确 "maximum 80"）
#   作业申请 128 核（crr 节点 256 核，用户上限 128）
# ============================================================================
set -euo pipefail

REPO=/sharegp/home/wangyb/grand_works/grands_Calibration
STUDY=$REPO/aug19_storm_merged_du8_20261207
RUN=$REPO/data/20261207_aug19_storm_merged_du8/run_001
PY=/share02/crrdata/home/wangyb/anaconda3/bin/python
V7BIN=$REPO/data/20261125_aug_storm_radar/run_001/build_v7/iterative_reconstruction_v7
DET_SRC=$REPO/data/20261125_aug_storm_radar/run_001/inputs/detpos_rtksort_since24May2026.txt
RD=/share07/users/m/mapx/Reco/Package_onSite/Reco_Dir/2026/08
BASE_ITER3=$REPO/data/20261206_aug17_23_near_storm/run_001/results/v7_w3/iter3/SWM_w3_iter3.yaml

SRC_DRL_10431=$RD/18/DuplicateRejectLog_10431_20260818_074320.log
SRC_DRL_10432=$RD/19/DuplicateRejectLog_10432_20260819_061639.log
SRC_M_0819_10431=$RD/19/matching_offline_EvtNumNewCD_20260819000000_20260819235959_MergeRUN10431.txt
SRC_M_0819_10432=$RD/19/matching_offline_EvtNumNewCD_20260819000000_20260819235959_MergeRUN10432.txt
SRC_M_0820_10432=$RD/20/matching_offline_EvtNumNewCD_20260820000000_20260820235959_MergeRUN10432.txt

UTC_START=2026-08-19T00:00:00
UTC_END=2026-08-20T03:00:00
MIN_ANTENNAS=8
MIN_DETECTORS=8
THREADS=80
[[ ${SLURM_CPUS_PER_TASK:-0} -lt $THREADS ]] && THREADS=$SLURM_CPUS_PER_TASK

echo "== 0/7 preflight host=$(hostname) job=${SLURM_JOB_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?} threads=$THREADS start=$(date -Is)"
# Slurm 在脚本执行前就打开了 --output/--error（指向仓库侧 logs/，登录节点已建好）。
# 外部 $RUN 目录可能还没建（受限沙箱下登录节点对 /share02 只读），这里创建并校验。
mkdir -p "$RUN"/{inputs,intermediate,results,figures,logs}
test -d "$RUN" && test -w "$RUN" || { echo "FATAL: $RUN 不可写"; exit 1; }
export MPLCONFIGDIR=$RUN/intermediate/mplconfig
mkdir -p "$MPLCONFIGDIR"
# 外部日志（双写：仓库侧由 --output 负责）
exec > >(tee -a "$RUN/logs/pipe_${SLURM_JOB_ID}.out") 2> >(tee -a "$RUN/logs/pipe_${SLURM_JOB_ID}.err" >&2)

test -d "$REPO/data" || { echo "FATAL: data 软链接失效"; exit 1; }
test -s "$V7BIN" || { echo "FATAL: V7 二进制缺失"; exit 1; }
test -s "$DET_SRC" || { echo "FATAL: det-pos 缺失"; exit 1; }
test -s "$BASE_ITER3" || { echo "FATAL: 基线 iter3 SWM 缺失 $BASE_ITER3"; exit 1; }
for f in "$SRC_DRL_10431" "$SRC_DRL_10432" "$SRC_M_0819_10431" "$SRC_M_0819_10432" "$SRC_M_0820_10432"; do
  test -s "$f" || { echo "FATAL: 源缺失 $f"; exit 1; }
done
cp -f "$DET_SRC" "$RUN/inputs/detpos_rtksort_since24May2026.txt"
DET=$RUN/inputs/detpos_rtksort_since24May2026.txt
echo "   RUN=$RUN"
echo "   df: $(df -h "$RUN" | tail -1)"
echo "   留存原始行给审计：源文件绝对路径写进 merge_stats.json / run.json"

# --- 1/7 合并 + 时间窗 + 去重 + 来源标签 -------------------------------------
echo "== 1/7 merge (window $UTC_START .. $UTC_END, UTC = GPS-18s)"
$PY "$STUDY/merge_complementary_logs.py" \
  --utc-start "$UTC_START" --utc-end "$UTC_END" --gps-utc-offset 18 \
  --source "drl_10431=$SRC_DRL_10431:drl" \
  --source "drl_10432=$SRC_DRL_10432:drl" \
  --source "match_0819_10431=$SRC_M_0819_10431:matching" \
  --source "match_0819_10432=$SRC_M_0819_10432:matching" \
  --source "match_0820_10432=$SRC_M_0820_10432:matching" \
  --out-dir "$RUN/inputs" --label merged_du8 --skip-invalid-lines

MERGED_LOG=$RUN/inputs/merged_du8.log
DRL_LOG=$RUN/inputs/merged_du8_drl_only.log
test -s "$MERGED_LOG" || { echo "FATAL: 合并日志为空"; exit 1; }
test -s "$DRL_LOG" || { echo "FATAL: DRL-only 日志为空"; exit 1; }
ls -l "$RUN"/inputs/*.log "$RUN"/inputs/*.tsv.gz "$RUN"/inputs/merge_stats.json

# --- 2/7 转换 YAML（min-antennas 8） -----------------------------------------
echo "== 2/7 convert (min-antennas $MIN_ANTENNAS)"
conv () { # $1=log $2=yaml $3=suffix
  $PY "$REPO/beacon_20251028/convert_matching_log_to_reco_yaml.py" "$1" \
    --output "$2" --summary-out "${2%.yaml}.summary.json" \
    --min-antennas "$MIN_ANTENNAS" --key-suffix "$3" --skip-invalid-lines --force
}
CPIDS=()
conv "$MERGED_LOG" "$RUN/inputs/merged_minA${MIN_ANTENNAS}.yaml" merged_du8_v1 & CPIDS+=($!)
conv "$DRL_LOG"    "$RUN/inputs/drl_only_minA${MIN_ANTENNAS}.yaml" drl_only_du8_v1 & CPIDS+=($!)
# 必须只 wait 这些 PID：无参 wait 会连 `exec > >(tee ...)` 的 tee 一起等 → 死锁
for p in "${CPIDS[@]}"; do wait "$p" || echo "(convert pid $p exit $?)"; done
ls -l "$RUN"/inputs/*.yaml
for y in merged_minA8 drl_only_minA8; do
  $PY - "$RUN/inputs/$y.summary.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("   %-16s events=%d nonempty=%d warnings=%d ndu=%s/%s/%s utc=%s..%s" % (
    d["input"].rsplit("/", 1)[-1], d["events_written"], d["input_nonempty_lines"],
    d["warnings_count"], d["antennas_per_event"]["min"],
    d["antennas_per_event"]["median"], d["antennas_per_event"]["max"],
    d["first_utc"], d["last_utc"]))
EOF
done

# --- 3/7 V7 迭代重建 ---------------------------------------------------------
echo "== 3/7 V7 reconstruction (threads=$THREADS min-detectors=$MIN_DETECTORS)"
reco () { # $1=yaml $2=outdir $3=prefix
  rm -rf "$2"; mkdir -p "$2"
  "$V7BIN" --input "$1" --det-pos "$DET" \
    --rtk-transform cw90 --origin-offset 0,0,0 \
    --output-dir "$2" --threads "$THREADS" \
    --min-detectors "$MIN_DETECTORS" --min-samples-per-du 5 \
    --convergence-ns 3 --confirmation-iterations 1 --max-iterations 3 \
    --output-prefix "$3" || echo "(V7 $3 exit $? ; 迭代文件仍可用)"
}
reco "$RUN/inputs/merged_minA${MIN_ANTENNAS}.yaml"   "$RUN/results/v7_merged"   merged
reco "$RUN/inputs/drl_only_minA${MIN_ANTENNAS}.yaml" "$RUN/results/v7_drl_only" drl_only

# --- 4/7 迭代收敛摘要 --------------------------------------------------------
echo "== 4/7 convergence summary"
for P in merged drl_only; do
  C=$RUN/results/v7_$P/convergence_summary.json
  H=$RUN/results/v7_$P/iteration_history.csv
  echo "-- $P"
  [[ -s $C ]] && $PY -c "
import json,sys
d=json.load(open(sys.argv[1]))
print('   accepted_iterations=%s final_max_effective_step_ns=%s termination=%s elapsed=%.1fs' % (d['accepted_iterations'], d['final_max_effective_step_ns'], d['termination_reason'], d['elapsed_seconds']))" "$C" || echo "   (缺 convergence_summary.json)"
  [[ -s $H ]] && $PY -c "
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
cols=('iteration','alpha','accepted','input_events','fitted_events','current_median_ns','current_p95_ns','max_effective_step_ns','total_seconds','state','reason')
print('   '+' '.join(c[:11].ljust(11) for c in cols))
for r in rows:
    print('   '+' '.join((r.get(c) or '')[:19].ljust(11) for c in cols))
" "$H" || echo "   (无 iteration_history.csv)"
done

# --- 5/7 增量分析（基线 vs 合并 vs DRL-only） --------------------------------
echo "== 5/7 impact analysis (4 个 SWM 并行解析)"
MERGED_ITER3=$RUN/results/v7_merged/iter3/SWM_merged_iter3.yaml
DRL_ITER3=$RUN/results/v7_drl_only/iter3/SWM_drl_only_iter3.yaml
APIDS=()
ana () { $PY "$STUDY/analyze_du8_impact.py" --yaml "$1" --label "$2" --out-json "$3"; }
ana "$BASE_ITER3"   w3_minA10_iter3      "$RUN/results/impact_baseline_w3_minA10_iter3.json"   & APIDS+=($!)
[[ -s $MERGED_ITER3 ]] && { ana "$MERGED_ITER3" merged_du8_iter3       "$RUN/results/impact_merged_minA8_iter3.json"    & APIDS+=($!); }
[[ -s $DRL_ITER3 ]]    && { ana "$DRL_ITER3"    drl_only_du8_iter3     "$RUN/results/impact_drl_only_minA8_iter3.json"  & APIDS+=($!); }
for p in "${APIDS[@]}"; do wait "$p" || echo "(analyze pid $p exit $?)"; done

docmp () { # $1=candidate json  $2=out
  $PY "$STUDY/analyze_du8_impact.py" --compare \
    "$RUN/results/impact_baseline_w3_minA10_iter3.json" "$1" --out-json "$2"
}
docmp "$RUN/results/impact_merged_minA8_iter3.json"    "$RUN/results/compare_w3minA10_vs_mergedDU8.json"
[[ -s $RUN/results/impact_drl_only_minA8_iter3.json ]] && \
  docmp "$RUN/results/impact_drl_only_minA8_iter3.json" "$RUN/results/compare_w3minA10_vs_drlonlyDU8.json"

$PY - "$RUN/results" <<'EOF'
import json, os, sys
res = sys.argv[1]
KEYS = ("n_events", "n_flash", "size_med", "n_flash_big")
def load(n):
    p = os.path.join(res, n)
    return json.load(open(p)) if os.path.exists(p) else None
for tag, fn in (("merged DU8 vs baseline", "compare_w3minA10_vs_mergedDU8.json"),
                ("drl_only DU8 vs baseline", "compare_w3minA10_vs_drlonlyDU8.json")):
    d = load(fn)
    if not d:
        continue
    print(f"\n--- {tag} ---")
    for row in d["rows"]:
        if row["gate"] not in ("near35|chi5|ndu10", "near35|chi5|ndu8", "near35|chi10|ndu8"):
            continue
        if row["window"] not in ("day_00_24", "peak_15_24"):
            continue
        cells = ["%s %s->%s (%+.1f%%)" % (k, row[k]["baseline"], row[k]["candidate"],
                                         100.0 * (row[k]["ratio"] - 1) if row[k]["ratio"] else float("nan"))
                 if row[k]["delta"] is not None else "%s n/a" % k for k in KEYS]
        print(" %-22s %-11s %s" % (row["gate"], row["window"], " | ".join(cells)))
EOF

# --- 6/7 run.json ------------------------------------------------------------
echo "== 6/7 run.json"
GIT_COMMIT=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=$(git -C "$REPO" status --porcelain 2>/dev/null | wc -l)
STATS_SUMMARY=$($PY - "$RUN/inputs/merge_stats.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
m = s["merged"]
print(json.dumps({
    "raw_lines_in_window_total": s["overlap"]["raw_lines_in_window_total"],
    "merged_records": s["overlap"]["merged_records"],
    "exact_duplicates_removed": s["overlap"]["exact_duplicates_removed"],
    "categories": {k: v["records"] for k, v in s["overlap"]["categories"].items()},
    "duplicate_pairs": s["overlap"]["duplicate_pairs"],
    "merged_n_du_ge8": m["n_du_ge8"],
    "merged_n_du_ge10": m["n_du_ge10"],
    "merged_n_du_unique_ge8": m["n_du_unique_ge8"],
    "records_with_duplicate_du_id": m["records_with_duplicate_du_id"],
    "per_source_in_window": {x["label"]: x["lines_in_window"] for x in s["sources"]},
    "per_source_dup_du_id": {x["label"]: x["lines_dup_du_id"] for x in s["sources"]},
}, indent=2))
EOF
)
ITER_MERGED=$(cat "$RUN/results/v7_merged/convergence_summary.json" 2>/dev/null || echo '{}')
ITER_DRL=$(cat "$RUN/results/v7_drl_only/convergence_summary.json" 2>/dev/null || echo '{}')
cat > "$RUN/run.json" <<JSON
{
  "campaign": "20261207_aug19_storm_merged_du8",
  "run": "run_001",
  "question": "合并 matching_offline_EvtNumNewCD_* 互补文件 + DU 门限 10->8 后，08-19 近场雷暴的重建事例数增加多少",
  "created_by_job": "${SLURM_JOB_ID}",
  "host": "$(hostname)",
  "submitted_from": "login node; external \$RUN 由作业自身创建（登录节点沙箱对 /share02 只读）",
  "partition": "crr",
  "cpus_per_task": ${SLURM_CPUS_PER_TASK:-0},
  "v7_threads": ${THREADS},
  "git_commit": "${GIT_COMMIT}",
  "git_dirty_entries": ${GIT_DIRTY},
  "time_convention": "UTC = GPS - 18 s",
  "window": {"utc_start": "${UTC_START}Z", "utc_end": "${UTC_END}Z", "hours": 27},
  "source_files": {
    "drl_10431": "${SRC_DRL_10431}",
    "drl_10432": "${SRC_DRL_10432}",
    "match_0819_10431": "${SRC_M_0819_10431}",
    "match_0819_10432": "${SRC_M_0819_10432}",
    "match_0820_10432": "${SRC_M_0820_10432}"
  },
  "source_policy": "每种 RUN 只用 *_Merge*.txt 一个变体；RUN/Mergesort/20lines5pair20nsMergesort 是同一批事件的不同序列化",
  "merge": ${STATS_SUMMARY},
  "convert": {"script": "$REPO/beacon_20251028/convert_matching_log_to_reco_yaml.py",
              "min_antennas": ${MIN_ANTENNAS}, "skip_invalid_lines": true,
              "yaml": "$RUN/inputs/merged_minA${MIN_ANTENNAS}.yaml",
              "ablation_yaml": "$RUN/inputs/drl_only_minA${MIN_ANTENNAS}.yaml"},
  "reconstruct": {
    "binary": "$V7BIN",
    "rtk_transform": "cw90", "origin_offset": "0,0,0",
    "min_detectors": ${MIN_DETECTORS},
    "min_detectors_rationale": "v7 源码判据 best.size() < min_detectors 才丢弃，故 min_detectors=8 恰好保留 8 DU 事例，与 min-antennas=8 对齐",
    "min_samples_per_du": 5, "convergence_ns": 3,
    "confirmation_iterations": 1, "max_iterations": 3, "threads": ${THREADS}
  },
  "iterative_convergence": {"merged": ${ITER_MERGED}, "drl_only": ${ITER_DRL}},
  "baseline_for_comparison": {
    "label": "w3_minA10_iter3",
    "yaml": "${BASE_ITER3}",
    "note": "2026-08-19 全天，仅 DuplicateRejectLog，min-antennas 10，--min-detectors 6"
  },
  "outputs": {
    "results": "$RUN/results",
    "merge_stats": "$RUN/inputs/merge_stats.json",
    "source_label_map": "$RUN/inputs/merged_du8_sources.tsv.gz",
    "comparison_merged": "$RUN/results/compare_w3minA10_vs_mergedDU8.json",
    "comparison_drl_only": "$RUN/results/compare_w3minA10_vs_drlonlyDU8.json"
  },
  "script_dir": "$STUDY"
}
JSON
$PY -c "import json,sys; json.load(open(sys.argv[1])); print('   run.json valid JSON')" "$RUN/run.json"

# --- 7/7 完成 ----------------------------------------------------------------
echo "== 7/7 done $(date -Is)"
du -sh "$RUN" 2>/dev/null || true
ls -la "$RUN/results" "$RUN/inputs" | head -40
