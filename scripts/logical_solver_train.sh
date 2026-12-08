#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# This run's Base verification owns GPU0 while Q1 uses GPUs1-7. Release
# GPU0 before Solver preparation/training takes the full device set.
if [[ -n "${SKILL_SP_OUTPUT_DIR:-}" && -f "${SKILL_SP_OUTPUT_DIR}/CLEAN_BASE_STATUS.json" ]]; then
  python3 - <<'PY'
import json, os, pathlib, time
path = pathlib.Path(os.environ['SKILL_SP_OUTPUT_DIR']) / 'CLEAN_BASE_STATUS.json'
while True:
    state = json.loads(path.read_text())
    if state['phase'] == 'complete':
        break
    if state['phase'] == 'failed':
        raise RuntimeError('Clean Base verification failed: ' + state.get('error', ''))
    try:
        os.kill(state['pid'], 0)
    except ProcessLookupError:
        raise RuntimeError('Clean Base verification process died')
    print('Waiting for independent clean Base verification and GPU0 release', flush=True)
    time.sleep(20)
PY
fi

solver_model_path=${1:?solver model path is required}
questioner_model_path=${2:?questioner model path is required}
experiment_name=${3:?experiment name is required}
max_prompt_length=${4:-${SKILL_SP_MAX_PROMPT_LENGTH:-8192}}
max_response_length=${5:-${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}}
generate_max_tokens=${6:-${LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS:-$max_response_length}}
evaluate_max_tokens=${7:-${LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${8:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
dataset_target=${LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE:-1920}
dev_dataset_target=${LOGICAL_SKILL_SP_SOLVER_DEV_DATASET_SIZE:-256}
paper_train_val=${LOGICAL_SKILL_SP_PAPER_TRAIN_VAL:-0}
samples_per_shard=${LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD:-500}
max_attempts=${LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}
rollout_batch_size=${LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE:-128}
filtered_output="${STORAGE_PATH}/generated_question/${experiment_name}_filtered.json"
run_solver_prefilter=${LOGICAL_SKILL_SP_RUN_SOLVER_PREFILTER:-0}
api_bank_filter_mode=${LOGICAL_SKILL_SP_API_BANK_FILTER:-0}
dynamic_sampling=${LOGICAL_SKILL_SP_DYNAMIC_SAMPLING:-1}
dynamic_target_groups=${LOGICAL_SKILL_SP_DYNAMIC_TARGET_GROUPS:-$rollout_batch_size}
dynamic_max_refill_batches=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-5}}
removed_problem_output=${LOGICAL_SKILL_SP_SOLVER_REMOVED_PATH:-${STORAGE_PATH}/generated_question/${experiment_name}_removed_problems.jsonl}
dynamic_stats_output=${LOGICAL_SKILL_SP_DYNAMIC_STATS_PATH:-${STORAGE_PATH}/generated_question/${experiment_name}_dynamic_skill_stats.jsonl}
solver_max_steps=${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-5}
solver_rollout_n=${LOGICAL_SKILL_SP_SOLVER_ROLLOUT_N:-5}
solver_probe_samples=${LOGICAL_SKILL_SP_SOLVER_PROBE_SAMPLES:-10}
solver_actor_global_batch_size=${LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE:-}
solver_val_before_train=${LOGICAL_SKILL_SP_SOLVER_VAL_BEFORE_TRAIN:-true}
solver_val_freq=${LOGICAL_SKILL_SP_SOLVER_VAL_FREQ:-5}
solver_cagrad_enabled=${LOGICAL_SKILL_SP_SOLVER_CAGRAD_ENABLED:-0}
solver_gradient_method=${LOGICAL_SKILL_SP_SOLVER_GRADIENT_METHOD:-cagrad}
solver_reward_function=${LOGICAL_SKILL_SP_SOLVER_REWARD_FUNCTION:-./examples/reward_function/logical_reasoning.py:compute_score}
retention_mode=${LOGICAL_SKILL_SP_RETENTION_MODE:-fixed}
retention_size=${LOGICAL_SKILL_SP_RETENTION_SIZE:-256}
retention_cold_start_size=${LOGICAL_SKILL_SP_RETENTION_COLD_START_SIZE:-256}
retention_batch_size=${LOGICAL_SKILL_SP_RETENTION_BATCH_SIZE:-16}
cagrad_conflict_aversion=${LOGICAL_SKILL_SP_CAGRAD_CONFLICT_AVERSION:-0.4}
cagrad_stable_loss_coef=${LOGICAL_SKILL_SP_CAGRAD_STABLE_LOSS_COEF:-1.0}
cagrad_rescale=${LOGICAL_SKILL_SP_CAGRAD_RESCALE:-true}
cagrad_normalize_gradients=${LOGICAL_SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS:-true}
size_frontier_gate=${LOGICAL_SKILL_SP_SIZE_FRONTIER_GATE:-0}
size_frontier_filter=${LOGICAL_SKILL_SP_SIZE_FRONTIER_FILTER:-$size_frontier_gate}
min_size_frontier_signal=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_SIGNAL:-0.8}
required_grid_sizes=${LOGICAL_SKILL_SP_REQUIRED_GRID_SIZES:-}
size_frontier_mean=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_MEAN:-0.8}
size_frontier_strict_rate=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_STRICT_RATE:-1.0}
size_frontier_min_count=${LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_COUNT:-1}
size_frontier_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_size_frontier_gate.json"
retention_path="${STORAGE_PATH}/generated_question/${experiment_name}_retention.json"
retention_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_retention_report.json"
reuse_solver_v1_pool=${LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL:-0}
solver_train_dataset_path="${STORAGE_PATH}/datasets/${experiment_name}"

data_shuffle=true

if [[ "$dynamic_sampling" == "1" ]]; then
  data_shuffle=false
fi

if ! [[ "$solver_max_steps" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_SOLVER_MAX_STEPS must be a positive integer, got: $solver_max_steps" >&2
  exit 1
fi
for numeric_var in solver_rollout_n solver_probe_samples; do
  if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
    echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
    exit 1
  fi
done
if [[ -n "$solver_actor_global_batch_size" && ! "$solver_actor_global_batch_size" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE must be a positive integer, got: $solver_actor_global_batch_size" >&2
  exit 1
fi
if [[ "$size_frontier_gate" == "1" || "$size_frontier_filter" == "1" ]] && [[ "$run_solver_prefilter" != "1" ]]; then
  echo "Exact-size frontier filter/gate requires LOGICAL_SKILL_SP_RUN_SOLVER_PREFILTER=1." >&2
  exit 1
fi
if [[ "$api_bank_filter_mode" == "1" && "${LOGICAL_SKILL_SP_ENABLED:-0}" != "1" ]]; then
  echo "LOGICAL_SKILL_SP_API_BANK_FILTER=1 requires LOGICAL_SKILL_SP_ENABLED=1." >&2
  exit 1
fi
if ! [[ "$dynamic_max_refill_batches" =~ ^[0-9]+$ ]]; then
  echo "LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES must be a non-negative integer, got: $dynamic_max_refill_batches" >&2
  exit 1
fi
for numeric_var in retention_size retention_cold_start_size retention_batch_size; do
  if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
    echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
    exit 1
  fi
done
: "${STORAGE_PATH:?STORAGE_PATH must be set}"
if ! [[ "$paper_train_val" =~ ^[01]$ ]]; then
  echo "LOGICAL_SKILL_SP_PAPER_TRAIN_VAL must be 0 or 1, got: $paper_train_val" >&2
  exit 1
fi
if [[ "$reuse_solver_v1_pool" != "0" && "$reuse_solver_v1_pool" != "1" ]]; then
  echo "LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL must be 0 or 1, got: $reuse_solver_v1_pool" >&2
  exit 1
fi
if ! [[ "$dataset_target" =~ ^[1-9][0-9]*$ ]]; then
  echo "dataset_target must be a positive integer, got: $dataset_target" >&2
  exit 1
fi
if ! [[ "$dev_dataset_target" =~ ^[0-9]+$ ]]; then
  echo "dev_dataset_target must be a non-negative integer, got: $dev_dataset_target" >&2
  exit 1
fi
if [[ "$paper_train_val" == "1" ]]; then
  dev_dataset_target=0
fi

source scripts/trainer_extra_args.sh

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"
export SKILL_SP_PACKAGE_READ_ATTEMPTS="${SKILL_SP_PACKAGE_READ_ATTEMPTS:-10}"

export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"
export SKILL_SP_DYNAMIC_SAMPLING="$dynamic_sampling"
export SKILL_SP_DYNAMIC_TARGET_GROUPS="$dynamic_target_groups"
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches"
export SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG="${LOGICAL_SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG:-0}"
export SKILL_SP_SOLVER_POOL_PATH="$filtered_output"
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"

echo "Logical solver prefilter eval: $run_solver_prefilter"
echo "Logical API-Bank skill/exploration filter: $api_bank_filter_mode"
echo "Logical CAGrad batch sampling: $dynamic_sampling target_groups=$dynamic_target_groups max_refill_batches=$SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES remove_all_wrong=$SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG pool=$SKILL_SP_SOLVER_POOL_PATH removed=$SKILL_SP_SOLVER_REMOVED_PATH"
echo "Logical solver max steps: $solver_max_steps"
echo "Logical paper train-as-validation: $paper_train_val"
echo "Logical exact-size frontier: gate=$size_frontier_gate filter=$size_frontier_filter min_signal=$min_size_frontier_signal required_sizes=${required_grid_sizes:-all-2x6}"
print_trainer_extra_args

generation_skill_args=()
upload_skill_args=()
if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" ]]; then
  export LOGICAL_SKILL_SP_CURRICULUM_STAGE="${LOGICAL_SKILL_SP_CURRICULUM_STAGE:-full-mix}"
  export LOGICAL_SKILL_SP_LIBRARY_PATH=$(
    python3 -c 'import sys; from logical_reasoning.skills import ensure_logical_skill_library; print(ensure_logical_skill_library(sys.argv[1] or None))' \
      "${LOGICAL_SKILL_SP_LIBRARY_PATH:-}"
  )
  export SKILL_SP_DYNAMIC_STATS_PATH="$dynamic_stats_output"
  generation_skill_args=(--skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH")
  upload_skill_args=(--skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH")
  if [[ "$run_solver_prefilter" == "1" ]]; then
    upload_skill_args=(--update_skill_stats "${upload_skill_args[@]}")
  fi
  rm -f "$dynamic_stats_output"
fi

upload_split_args=()
if [[ "$paper_train_val" != "1" ]]; then
  upload_split_args=(--dev_size "$dev_dataset_target")
fi

count_records() {
  python3 - "$filtered_output" <<'PY'
import json
import os
import sys
path = sys.argv[1]
if not os.path.exists(path):
    print(0)
else:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(len(data) if isinstance(data, list) else 0)
PY
}

if [[ -n "${LOGICAL_SKILL_SP_PREPARED_RECOVERY_RECEIPT:-}" ]]; then
  python3 - "$LOGICAL_SKILL_SP_PREPARED_RECOVERY_RECEIPT" "$STORAGE_PATH" "$experiment_name" "$solver_model_path" "$questioner_model_path" <<'RECOVERY'
import sys,json,hashlib
from pathlib import Path
receipt_path,storage,name,solver,qer=sys.argv[1:]
r=json.loads(Path(receipt_path).read_text())
assert r['experiment_name']==name and r['solver_parent']==solver and r['qer']==qer
assert r['restart_from_parent'] and r['prior_unsaved_updates_discarded']
assert not (Path(storage)/'models'/name).exists(), 'Existing Solver checkpoints require explicit continuation'
for item in r['files'].values():
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p)
pool=json.loads((Path(storage)/'generated_question'/(name+'_filtered.json')).read_text())
bank=json.loads((Path(storage)/'generated_question'/(name+'_retention.json')).read_text())
assert len(pool)==1920 and len(bank)==256
print('PREPARED_S2_RECOVERY_ACCEPTED: original1920plastic/256retention; S1 parent; no discarded-update replay',flush=True)
RECOVERY
elif [[ "${LOGICAL_SKILL_SP_RESUME_PREPARED_S1:-0}" == "1" ]]; then
  python3 - "$STORAGE_PATH" "$experiment_name" "$solver_model_path" "$questioner_model_path" <<'PREPARED'
import sys,json,hashlib
from pathlib import Path
storage=Path(sys.argv[1]);name,solver,qer=sys.argv[2:]
assert name.endswith('_solver_v1')
receipt=json.loads((storage.parent/'audit/S1_PREPARATION_ACCEPTANCE.json').read_text())
assert receipt['qer']==qer and receipt['solver_parent']==solver and receipt['completed_solver_updates']==0
assert receipt['induction_added']==10 and receipt['retention_capacity']==256
for entry in receipt['files'].values():
    f=Path(entry['path']);assert hashlib.sha256(f.read_bytes()).hexdigest()==entry['sha256'],f
assert not (storage/'models'/name).exists(),'Existing Solver checkpoints require separate recovery'
assert (storage/'datasets'/name/'dataset_dict.json').exists()
print('Reusing fully accepted S1 pool, Qer retention and induced skill library; starting fresh Solver updates.',flush=True)
PREPARED
else
if [[ "$reuse_solver_v1_pool" == "1" && "$experiment_name" == *_solver_v1 ]]; then
  if [[ ! -s "$filtered_output" || ! -s "$solver_train_dataset_path/dataset_dict.json" ]]; then
    echo "Cannot reuse Solver-v1 pool; filtered JSON or dataset is missing." >&2
    exit 1
  fi
  prepared_count=$(count_records)
  if [[ "$prepared_count" -ne "$dataset_target" ]]; then
    echo "Cannot reuse Solver-v1 pool; expected $dataset_target records, found $prepared_count." >&2
    exit 1
  fi
  echo "Reusing prepared Solver-v1 pool and dataset: $prepared_count records"
elif [[ "$api_bank_filter_mode" == "1" ]]; then
  bash scripts/logical_prepare_api_bank_pool.sh \
    "$solver_model_path" "$questioner_model_path" "$experiment_name" \
    "$generate_max_tokens" "$evaluate_max_tokens" \
    "$filtered_output" "$removed_problem_output"
else
  rm -f "$filtered_output"
  attempt=1
  while [[ "$attempt" -le "$max_attempts" ]]; do
  candidate_name="${experiment_name}_supplement_${attempt}"
  bash question_generate/logical_question_generate.bash \
    "$questioner_model_path" "$samples_per_shard" "$candidate_name" \
    --max_tokens "$generate_max_tokens" \
    "${generation_skill_args[@]}"
  upload_input_args=(--from_generated --disable_score_filter --score_key score)
  if [[ "$run_solver_prefilter" == "1" ]]; then
    bash question_evaluate/logical_evaluate.sh \
      "$solver_model_path" "$candidate_name" \
      --max_tokens "$evaluate_max_tokens" \
      --num_samples "$solver_probe_samples"
    upload_input_args=(--reject_all_full_pass --min_score 0.0 --max_score 0.999999)
    if [[ "$size_frontier_filter" == "1" ]]; then
      upload_input_args+=(--size_frontier_filter --min_size_frontier_signal "$min_size_frontier_signal" --balance_exact_sizes)
      if [[ -n "$required_grid_sizes" ]]; then
        upload_input_args+=(--required_grid_sizes "$required_grid_sizes")
      fi
    elif [[ "$size_frontier_gate" == "1" ]]; then
      upload_input_args+=(--balance_exact_sizes)
    fi
  else
    echo "Skipping logical solver prefilter evaluation; uploading compiler-verified generated samples directly."
  fi
  shard_count=$(wc -w <<< "${LOGICAL_SKILL_SP_SHARD_GPUS:-0 1 2 3 4 5 6 7}")
  python3 question_evaluate/logical_upload.py \
    --dataset_name "$experiment_name" \
    --experiment_name "$candidate_name" \
    --num_shards "$shard_count" \
    --merge_filtered_output \
    --target_size "$dataset_target" \
    "${upload_split_args[@]}" \
    --filtered_output "$filtered_output" \
    --removed_problem_output "$removed_problem_output" \
    --allow_empty \
    "${upload_input_args[@]}" \
    "${upload_skill_args[@]}"
  current_count=$(count_records)
  echo "Filtered logical solver samples: train=$current_count/$dataset_target dev=$dev_dataset_target"
  if [[ "$current_count" -ge "$dataset_target" ]]; then
    if [[ "$size_frontier_gate" == "1" ]]; then
      gate_args=(--input "$filtered_output" --report "$size_frontier_report_path" --min-mean "$size_frontier_mean" --min-strict-rate "$size_frontier_strict_rate" --min-count "$size_frontier_min_count")
      if [[ -n "$required_grid_sizes" ]]; then
        gate_args+=(--required-grid-sizes "$required_grid_sizes")
      fi
      if ! python3 -m logical_reasoning.size_frontier_gate "${gate_args[@]}"; then
        echo "Exact-size frontier gate failed; generating another candidate batch." >&2
      else
        break
      fi
    else
      break
    fi
  fi
  attempt=$((attempt + 1))
done
fi

final_count=$(count_records)
if [[ "$size_frontier_gate" == "1" ]]; then
  gate_args=(--input "$filtered_output" --report "$size_frontier_report_path" --min-mean "$size_frontier_mean" --min-strict-rate "$size_frontier_strict_rate" --min-count "$size_frontier_min_count")
  if [[ -n "$required_grid_sizes" ]]; then
    gate_args+=(--required-grid-sizes "$required_grid_sizes")
  fi
  python3 -m logical_reasoning.size_frontier_gate "${gate_args[@]}"
fi

if [[ "$dynamic_sampling" == "1" ]]; then
  if [[ "$final_count" -le 0 ]]; then
    echo "No logical samples were collected for dynamic solver training." >&2
    exit 1
  fi
elif [[ "$final_count" -lt "$rollout_batch_size" ]]; then
  echo "Only collected $final_count logical samples, fewer than rollout batch size $rollout_batch_size." >&2
  exit 1
fi

dev_count=$(python3 - "$solver_train_dataset_path" <<'PY'
import sys
from datasets import load_from_disk

dataset = load_from_disk(sys.argv[1])
try:
    dev = dataset["dev"]
except (KeyError, TypeError):
    dev = []
print(len(dev))
PY
)
if [[ "$dev_dataset_target" -gt 0 && "$dev_count" -lt "$dev_dataset_target" ]]; then
  echo "Only $dev_count logical dev samples were collected, fewer than requested $dev_dataset_target." >&2
  exit 1
fi
if [[ "$solver_cagrad_enabled" == "1" ]]; then
  if [[ "$retention_mode" == "qer_maintained" ]]; then
    previous_retention_args=()
    if [[ -n "${LOGICAL_SKILL_SP_PREVIOUS_RETENTION:-}" ]]; then
      previous_retention_args=(--previous "$LOGICAL_SKILL_SP_PREVIOUS_RETENTION")
    fi
    CUDA_VISIBLE_DEVICES="${SKILL_SP_EVAL_GPU:-0}" python3 -m logical_reasoning.qer_retention maintain \
      --qer "$questioner_model_path" --solver "$solver_model_path" \
      --output "$retention_path" --round "$(( ${SKILL_SP_ITERATION:-0} + 1 ))" \
      --size "$retention_size" --dataset "${LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH:?local Zebra dataset required}" \
      --plastic "$filtered_output" "${previous_retention_args[@]}"
  else
  required_retention=$retention_cold_start_size
  if [[ "$retention_size" -lt "$required_retention" ]]; then
    echo "Logical retention size $retention_size cannot preserve all $retention_cold_start_size invariant anchors." >&2
    exit 1
  fi
  retention_dataset_args=()
  if [[ -n "${LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH:-}" ]]; then
    retention_dataset_args=(--dataset-path "$LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH")
  fi
  echo "Building fixed logical retention: $retention_cold_start_size balanced Protocol/Grounding/Representation anchors; replay uses only residual capacity."
  python3 -m logical_reasoning.retention \
    --output-path "$retention_path" \
    --report-path "$retention_report_path" \
    --replay-pool "$filtered_output" \
    --size "$retention_size" \
    --cold-start-size "$retention_cold_start_size" \
    --seed 1 \
    "${retention_dataset_args[@]}"
  fi
fi

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "${LOGICAL_SKILL_SP_RUN_INDUCTION:-0}" == "1" ]]; then
  python3 -m logical_reasoning.induce_skills \
    --model "${LOGICAL_SKILL_SP_INDUCTION_MODEL_PATH:-$questioner_model_path}" \
    --input "$filtered_output" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --iteration "${SKILL_SP_ITERATION:-0}" \
    --min_new_skills "${LOGICAL_SKILL_SP_MIN_NEW_SKILLS:-10}" \
    --max_tokens "${LOGICAL_SKILL_SP_INDUCTION_MAX_TOKENS:-8192}"
fi

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "${LOGICAL_SKILL_SP_RUN_REFINEMENT:-0}" == "1" ]]; then
  evidence_path=${LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT:-}
  if [[ -z "$evidence_path" || ! -f "$evidence_path" ]]; then
    echo "LOGICAL_SKILL_SP_RUN_REFINEMENT=1 requires an existing LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT." >&2
    exit 1
  fi
  python3 -m logical_reasoning.refine_skills \
    --model "${LOGICAL_SKILL_SP_REFINEMENT_MODEL_PATH:-$questioner_model_path}" \
    --evidence "$evidence_path" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --max_tokens "${LOGICAL_SKILL_SP_REFINEMENT_MAX_TOKENS:-8192}"
fi
fi # full preparation or accepted S1 recovery
solver_actor_batch_arg=()
if [[ -n "$solver_actor_global_batch_size" ]]; then
  solver_actor_batch_arg=("worker.actor.global_batch_size=$solver_actor_global_batch_size")
fi
solver_val_split=dev
if [[ "$paper_train_val" == "1" ]]; then
  solver_val_split=train
fi
solver_cagrad_args=()
if [[ "$solver_cagrad_enabled" == "1" ]]; then
  solver_cagrad_args=(
    "data.retention_files=$retention_path"
    "data.retention_batch_size=$retention_batch_size"
    "data.retention_target_format=logical"
    "algorithm.enable_solver_cagrad=true"
    "algorithm.solver_gradient_method=$solver_gradient_method"
    "algorithm.cagrad_conflict_aversion=$cagrad_conflict_aversion"
    "algorithm.cagrad_stable_loss_coef=$cagrad_stable_loss_coef"
    "algorithm.cagrad_rescale=$cagrad_rescale"
    "algorithm.cagrad_normalize_gradients=$cagrad_normalize_gradients"
  )
fi
# Allow independent acquisition on idle GPUs while Base evaluation continues.
if [[ -n "${LOGICAL_SKILL_SP_WAIT_FOR_BASE_RESULT:-}" ]]; then
  python3 - "$LOGICAL_SKILL_SP_WAIT_FOR_BASE_RESULT" <<'BASEWAIT'
import sys,time,json,subprocess
from pathlib import Path
p=Path(sys.argv[1]);start=time.monotonic()
print('Waiting for Base evaluation output and GPU0 release before Solver updates.',flush=True)
while True:
    ready=False
    if p.exists():
        try:
            d=json.loads(p.read_text())
            ready=d['max_tokens']==12288 and d['num_samples']==8 and d['temperature']==1 and d['num_puzzles']==1000
        except (OSError,ValueError,KeyError):pass
    usage=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    if ready and int(usage.strip())<100:break
    if time.monotonic()-start>7200:raise RuntimeError('Base evaluation wait exceeded two hours')
    time.sleep(10)
print('Base evaluation saved and GPU0 released; starting Solver updates.',flush=True)
BASEWAIT
fi
if [[ -n "${LOGICAL_SKILL_SP_SOLVER_TRAIN_GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$LOGICAL_SKILL_SP_SOLVER_TRAIN_GPUS"
fi
export SKILL_SP_CHECKPOINT_MODEL_ONLY="${LOGICAL_SKILL_SP_CHECKPOINT_MODEL_ONLY:-${SKILL_SP_CHECKPOINT_MODEL_ONLY:-1}}"
python3 -m verl.trainer.main \
  config=examples/config.yaml \
  data.train_files="${solver_train_dataset_path}@train" \
  data.max_prompt_length="$max_prompt_length" \
  data.val_files="${solver_train_dataset_path}@${solver_val_split}" \
  data.max_response_length="$max_response_length" \
  data.rollout_batch_size="$rollout_batch_size" \
  data.shuffle="$data_shuffle" \
  data.format_prompt=./examples/format_prompt/logical_solver.jinja \
  worker.actor.model.model_path="$solver_model_path" \
  worker.reward.reward_function="$solver_reward_function" \
  worker.rollout.n="$solver_rollout_n" \
  worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
  worker.actor.micro_batch_size_per_device_for_update=1 \
  worker.actor.micro_batch_size_per_device_for_experience=1 \
  trainer.experiment_name="$experiment_name" \
  trainer.save_checkpoint_path="${STORAGE_PATH}/models/${experiment_name}/" \
  trainer.total_epochs=100 \
  trainer.max_steps="$solver_max_steps" \
  trainer.val_freq="$solver_val_freq" \
  trainer.val_before_train="$solver_val_before_train" \
  trainer.save_freq="${LOGICAL_SKILL_SP_SOLVER_SAVE_FREQ:-$solver_max_steps}" \
  trainer.save_limit="${LOGICAL_SKILL_SP_SOLVER_SAVE_LIMIT:-1}" \
  "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
  "${solver_cagrad_args[@]}" \
  "${solver_actor_batch_arg[@]}" \
  trainer.val_generations_to_log=${WANDB_GENERATIONS_TO_LOG:-16}

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "$dynamic_sampling" == "1" && -f "$dynamic_stats_output" ]]; then
  python3 -m logical_reasoning.curriculum \
    --dynamic_stats "$dynamic_stats_output" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --iteration "${SKILL_SP_ITERATION:-0}"
fi

python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor"
if [[ "${LOGICAL_SKILL_SP_SKIP_SOLVER_EVAL:-0}" != "1" ]]; then
  bash evaluation/zebra_evaluate.bash "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor/huggingface"
fi
