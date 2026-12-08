#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

solver_model_path=${1:?solver model path is required}
questioner_model_path=${2:?questioner model path is required}
experiment_name=${3:?experiment name is required}
generate_max_tokens=${4:?generation token limit is required}
evaluate_max_tokens=${5:?evaluation token limit is required}
filtered_output=${6:?final filtered output is required}
removed_problem_output=${7:?removed-problem output is required}

: "${STORAGE_PATH:?STORAGE_PATH must be set}"
: "${LOGICAL_SKILL_SP_LIBRARY_PATH:?logical skill library must be initialized}"

train_target=${LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE:-1920}
dev_target=${LOGICAL_SKILL_SP_SOLVER_DEV_DATASET_SIZE:-256}
total_target=$((train_target + dev_target))
samples_per_shard=${LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD:-500}
probe_samples=${LOGICAL_SKILL_SP_SOLVER_PROBE_SAMPLES:-10}
skill_attempts=${LOGICAL_SKILL_SP_API_BANK_SKILL_ATTEMPTS:-10}
explore_attempts=${LOGICAL_SKILL_SP_API_BANK_EXPLORE_ATTEMPTS:-${LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}}
skill_ratio=${LOGICAL_SKILL_SP_API_BANK_SKILL_RATIO:-0.5}
explore_ratio=${LOGICAL_SKILL_SP_API_BANK_EXPLORE_RATIO:-0.5}
explore_questioner_model=${LOGICAL_SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH:-$questioner_model_path}
required_grid_sizes=${LOGICAL_SKILL_SP_REQUIRED_GRID_SIZES:-}
size_frontier_gate=${LOGICAL_SKILL_SP_SIZE_FRONTIER_GATE:-0}
min_explore_score=${LOGICAL_SKILL_SP_API_BANK_MIN_EXPLORE_PHAT:-0.25}
max_explore_score=${LOGICAL_SKILL_SP_API_BANK_MAX_EXPLORE_PHAT:-0.75}
min_signal_mean=${LOGICAL_SKILL_SP_API_BANK_MIN_SIGNAL_MEAN:-0.70}
min_skill_signal_mean=${LOGICAL_SKILL_SP_API_BANK_MIN_SKILL_SIGNAL_MEAN:-0.80}
min_explore_signal_mean=${LOGICAL_SKILL_SP_API_BANK_MIN_EXPLORE_SIGNAL_MEAN:-0.70}
min_size_signal_mean=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_MEAN:-0.70}
min_size_strict_rate=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_STRICT_RATE:-0.0}
min_size_count=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_COUNT:-1}
strict_frontier_threshold=${LOGICAL_SKILL_SP_STRICT_FRONTIER_THRESHOLD:-0.8}
admission_mode=${LOGICAL_SKILL_SP_ADMISSION_MODE:-ours}

case "$admission_mode" in
  ours|skillsp) ;;
  *)
    echo "LOGICAL_SKILL_SP_ADMISSION_MODE must be ours or skillsp, got: $admission_mode" >&2
    exit 1
    ;;
esac

if [[ "$admission_mode" == "skillsp" ]]; then
  # Paper Skill-SP admission: use the frozen-solver frontier band and the
  # original majority/reference answer-source convention. Exact-size support
  # remains an ours-level mixed-pool gate below.
  min_skill_signal=0.0
  skill_admission_args=(
    --min_score 0.25
    --max_score 0.75
    --score_key full_puzzle_rate
    --answer_source majority
    --require_consistency
    --require_unique_majority
    --reject_perfect_majority
  )
else
  min_skill_signal=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_SIGNAL:-0.8}
  skill_admission_args=(
    --disable_score_filter
    --answer_source majority
    --require_consistency
    --require_unique_majority
    --reject_perfect_majority
    --size_frontier_filter
    --min_size_frontier_signal "$min_skill_signal"
    --balance_exact_sizes
  )
fi

generated_dir="${STORAGE_PATH}/generated_question"
skill_pool="${generated_dir}/${experiment_name}_skill_pool.json"
explore_pool="${generated_dir}/${experiment_name}_explore_pool.json"
mixed_pool="${generated_dir}/${experiment_name}_mixed_pool.json"
mixed_selected="${generated_dir}/${experiment_name}_mixed_selected.json"
mix_report="${generated_dir}/${experiment_name}_api_bank_mix_gate.json"
split_report="${generated_dir}/${experiment_name}_api_bank_split_gate.json"

mkdir -p "$generated_dir"
rm -f "$skill_pool" "$explore_pool" "$mixed_pool" "$mixed_selected" \
  "$filtered_output" "$mix_report" "$split_report"

shard_count=$(wc -w <<< "${LOGICAL_SKILL_SP_SHARD_GPUS:-0 1 2 3 4 5 6 7}")
required_size_args=()
size_gate_args=()
if [[ -n "$required_grid_sizes" ]]; then
  required_size_args=(--required_grid_sizes "$required_grid_sizes")
fi
if [[ "$size_frontier_gate" == "1" ]]; then
  size_gate_args=(
    --size-frontier-gate
    --required-grid-sizes "$required_grid_sizes"
    --min-size-frontier-mean "$min_size_signal_mean"
    --min-size-frontier-strict-rate "$min_size_strict_rate"
    --min-size-frontier-count "$min_size_count"
    --strict-frontier-threshold "$strict_frontier_threshold"
  )
fi

count_pool() {
  python3 - "$1" <<'PY'
import json
import os
import sys
path = sys.argv[1]
if not os.path.exists(path):
    print(0)
else:
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    print(len(records) if isinstance(records, list) else 0)
PY
}

target_source_count() {
  python3 - "$total_target" "$skill_ratio" "$explore_ratio" "$1" <<'PY'
import sys
total = int(sys.argv[1])
skill_ratio = float(sys.argv[2])
explore_ratio = float(sys.argv[3])
skill = round(total * skill_ratio / (skill_ratio + explore_ratio))
print(skill if sys.argv[4] == "skill" else total - skill)
PY
}

choose_exploration_size() {
  python3 - "$skill_pool" "$explore_pool" "$required_grid_sizes" "$1" "$split_report" "$mix_report" "$min_size_count" <<'PY'
import json
import os
import sys
import re
from collections import Counter
from logical_reasoning.size_protocol import parse_size_list, record_size

attempt = max(1, int(sys.argv[4]))
target_round = (attempt + 1) // 2
for report_path in sys.argv[5:7]:
    if not os.path.exists(report_path):
        continue
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    failures = report.get("size_frontier", {}).get("failures", [])
    failed_sizes = []
    for failure in failures:
        match = re.match(r"(\d+\*\d+)_", str(failure))
        if match and match.group(1) not in failed_sizes:
            failed_sizes.append(match.group(1))
    if failed_sizes:
        print(failed_sizes[(target_round - 1) % len(failed_sizes)])
        raise SystemExit
if attempt % 2 == 0:
    print("")
    raise SystemExit
if int(sys.argv[7]) == 0:
    print("")
    raise SystemExit

counts = Counter()
for path in sys.argv[1:3]:
    if not os.path.exists(path):
        continue
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    counts.update(record_size(record) for record in records if isinstance(record, dict))
required = list(parse_size_list(sys.argv[3]))
if not required:
    print("")
    raise SystemExit
minimum = min(counts[size] for size in required)
least_supported = [size for size in required if counts[size] == minimum]
print(least_supported[(target_round - 1) % len(least_supported)])
PY
}

mix_and_split() {
  rm -f "$mixed_pool" "$mixed_selected" "$mix_report" "$split_report"
  python3 question_evaluate/mix_solver_pools.py \
    --dataset_name "${experiment_name}_mixed_stage" \
    --skill_pool "$skill_pool" \
    --explore_pool "$explore_pool" \
    --output_pool "$mixed_pool" \
    --filtered_output "$mixed_selected" \
    --removed_problem_output "$removed_problem_output" \
    --target_size "$total_target" \
    --skill_ratio "$skill_ratio" \
    --explore_ratio "$explore_ratio" \
    --signal_key p_hat \
    --min-signal-mean "$min_signal_mean" \
    --min-skill-signal-mean "$min_skill_signal_mean" \
    --min-explore-signal-mean "$min_explore_signal_mean" \
    --min-skill-record-signal "$min_skill_signal" \
    --no-source-backfill \
    --frontier-report "$mix_report" \
    "${size_gate_args[@]}" || return 1

  python3 -m logical_reasoning.split_mixed_solver_pool \
    --input-pool "$mixed_selected" \
    --filtered-output "$filtered_output" \
    --report "$split_report" \
    --dataset-name "$experiment_name" \
    --train-size "$train_target" \
    --dev-size "$dev_target" \
    --skill-ratio "$skill_ratio" \
    --explore-ratio "$explore_ratio" \
    --required-grid-sizes "$required_grid_sizes" \
    --min-signal-mean "$min_signal_mean" \
    --min-skill-signal-mean "$min_skill_signal_mean" \
    --min-explore-signal-mean "$min_explore_signal_mean" \
    --min-size-frontier-mean "$min_size_signal_mean" \
    --min-size-frontier-strict-rate "$min_size_strict_rate" \
    --min-size-frontier-count "$min_size_count" \
    --strict-frontier-threshold "$strict_frontier_threshold"
}

skill_target=$(target_source_count skill)
explore_target=$(target_source_count explore)
echo "Logical API-Bank quotas: skill=${skill_target}, explore=${explore_target}, total=${total_target}."
echo "Logical admission mode: ${admission_mode} (skill signal floor=${min_skill_signal})."
echo "Collecting majority-answer skill records (up to ${skill_attempts} batches)."
for attempt in $(seq 1 "$skill_attempts"); do
  candidate_name="${experiment_name}_api_skill_${attempt}"
  bash question_generate/logical_question_generate.bash \
    "$questioner_model_path" "$samples_per_shard" "$candidate_name" \
    --max_tokens "$generate_max_tokens" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH"
  bash question_evaluate/logical_evaluate.sh \
    "$solver_model_path" "$candidate_name" \
    --max_tokens "$evaluate_max_tokens" \
    --num_samples "$probe_samples"
  python3 question_evaluate/logical_upload.py \
    --dataset_name "${candidate_name}_filtered" \
    --experiment_name "$candidate_name" \
    --num_shards "$shard_count" \
    --data_source skill \
    --merge_filtered_output \
    --filtered_output "$skill_pool" \
    --removed_problem_output "$removed_problem_output" \
    --allow_empty \
    --update_skill_stats \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --iteration "${SKILL_SP_ITERATION:-0}" \
    "${skill_admission_args[@]}" \
    "${required_size_args[@]}"
  skill_count=$(count_pool "$skill_pool")
  echo "Logical API-Bank skill pool: ${skill_count}/${skill_target} accepted records."
  if (( skill_count >= skill_target )); then
    break
  fi
done

if (( $(count_pool "$skill_pool") < skill_target )); then
  echo "Logical API-Bank skill quota was not reached after ${skill_attempts} batches." >&2
  exit 1
fi

echo "Collecting reference-answer exploration records (up to ${explore_attempts} batches)."
for attempt in $(seq 1 "$explore_attempts"); do
  target_size=$(choose_exploration_size "$attempt")
  candidate_name="${experiment_name}_api_explore_${attempt}"
  if [[ -n "$target_size" ]]; then
    echo "Exploration batch ${attempt} targets least-supported exact size ${target_size}."
  else
    echo "Exploration batch ${attempt} uses unrestricted size generation."
  fi
  LOGICAL_SKILL_SP_ENABLED=0 \
  LOGICAL_SKILL_SP_LIBRARY_PATH= \
  LOGICAL_SKILL_SP_EXPLORE_TARGET_SIZE="$target_size" \
    bash question_generate/logical_question_generate.bash \
      "$explore_questioner_model" "$samples_per_shard" "$candidate_name" \
      --max_tokens "$generate_max_tokens"
  bash question_evaluate/logical_evaluate.sh \
    "$solver_model_path" "$candidate_name" \
    --max_tokens "$evaluate_max_tokens" \
    --num_samples "$probe_samples"
  python3 question_evaluate/logical_upload.py \
    --dataset_name "${candidate_name}_filtered" \
    --experiment_name "$candidate_name" \
    --num_shards "$shard_count" \
    --score_key full_puzzle_rate \
    --min_score "$min_explore_score" \
    --max_score "$max_explore_score" \
    --answer_source reference \
    --require_consistency \
    --require_unique_majority \
    --data_source explore \
    --merge_filtered_output \
    --filtered_output "$explore_pool" \
    --removed_problem_output "$removed_problem_output" \
    --allow_empty \
    --iteration "${SKILL_SP_ITERATION:-0}"
  explore_count=$(count_pool "$explore_pool")
  echo "Logical API-Bank exploration pool: ${explore_count}/${explore_target} accepted records."
  if (( explore_count >= explore_target )) && mix_and_split; then
    echo "Logical API-Bank fixed-quota pool passed after exploration batch ${attempt}."
    exit 0
  fi
  echo "Fixed quotas or frontier gate are not satisfied yet; generating more exploration candidates." >&2
done

echo "Logical API-Bank pool failed fixed quotas/gates after ${explore_attempts} exploration batches." >&2
exit 1
