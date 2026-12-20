#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Apply reviewed hardware settings at the next phase boundary.
if [[ -n "${SKILL_SP_OUTPUT_DIR:-}" && -f "$SKILL_SP_OUTPUT_DIR/TRAINING_RUNTIME.sh" ]]; then
    source "$SKILL_SP_OUTPUT_DIR/TRAINING_RUNTIME.sh"
fi

solver_model_path=$1
questioner_model_path=$2
save_path=$3
current_iteration=${4:-0}
max_prompt_length=${5:-${SKILL_SP_MAX_PROMPT_LENGTH:-16384}}
max_response_length=${6:-${SKILL_SP_MAX_RESPONSE_LENGTH:-16384}}
reward_max_tokens=${7:-${SKILL_SP_REWARD_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${8:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
questioner_val_before_train=${SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN:-false}
questioner_val_freq=${SKILL_SP_QUESTIONER_VAL_FREQ:-999999}
questioner_val_generations_to_log=${SKILL_SP_QUESTIONER_VAL_GENERATIONS_TO_LOG:-16}
questioner_temperature=${SKILL_SP_QUESTIONER_TEMPERATURE:-1.0}
questioner_top_p=${SKILL_SP_QUESTIONER_TOP_P:-0.99}
questioner_val_temperature=${SKILL_SP_QUESTIONER_VAL_TEMPERATURE:-$questioner_temperature}
questioner_global_batch_size=${SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE:-128}
questioner_rollout_batch_size=${SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE:-512}
questioner_rollout_n=${SKILL_SP_QUESTIONER_ROLLOUT_N:-4}
questioner_max_steps=${SKILL_SP_QUESTIONER_MAX_STEPS:-5}
questioner_n_gpus_per_node=${SKILL_SP_QUESTIONER_N_GPUS_PER_NODE:-4}
api_bank_data_dir="${API_BANK_DATA_DIR:-${REPO_ROOT}/benchmarks/API-Bank}"

for numeric_var in questioner_global_batch_size questioner_rollout_batch_size questioner_rollout_n questioner_max_steps questioner_n_gpus_per_node; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done

source scripts/trainer_extra_args.sh
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"

python3 -m tool_call.validate_api_bank --data_dir "$api_bank_data_dir"

skill_library_path=${SKILL_SP_LIBRARY_PATH:-${STORAGE_PATH}/skill_library/skills.json}
skill_library_path=$(python3 -c 'import sys; from skill_library.library import ensure_skill_library; print(ensure_skill_library(sys.argv[1]))' "$skill_library_path")
python3 - "$skill_library_path" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    skills = json.load(f)
if not isinstance(skills, list) or not skills:
    raise SystemExit(
        "Skill library is empty. Set SKILL_SP_LIBRARY_PATH to a valid runtime tool-call skill library before running skill training."
    )
PY
export SKILL_SP_ENABLED=1
# Dynamic refill/skill-PCGrad is Solver-only; Questioner must use its normal training loop.
export SKILL_SP_DYNAMIC_SAMPLING=0
export SKILL_SP_LIBRARY_PATH="$skill_library_path"
export SKILL_SP_ITERATION="$current_iteration"
export SKILL_SP_USE_QUALITY=${SKILL_SP_USE_QUALITY:-1}
export SKILL_SP_MATERIALIZE_PACKAGES=${SKILL_SP_MATERIALIZE_PACKAGES:-1}
export SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO=${SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO:-0.5}
export SKILL_SP_QUESTIONER_MIX_SEED=${SKILL_SP_QUESTIONER_MIX_SEED:-1}

questioner_lookahead_enabled=${SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING:-false}
case "${questioner_lookahead_enabled,,}" in
    1|true|yes|on) questioner_lookahead_enabled=true ;;
    0|false|no|off) questioner_lookahead_enabled=false ;;
    *)
        echo "SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING must be a boolean, got: $questioner_lookahead_enabled" >&2
        exit 1
        ;;
esac
questioner_lookahead_beta=${SKILL_SP_QUESTIONER_LOOKAHEAD_BETA:-0.5}
questioner_lookahead_min_weight=${SKILL_SP_QUESTIONER_LOOKAHEAD_MIN_WEIGHT:-0.5}
questioner_lookahead_max_weight=${SKILL_SP_QUESTIONER_LOOKAHEAD_MAX_WEIGHT:-2.0}
default_questioner_lookahead_path="${skill_library_path%/*}/router_state.json"
questioner_lookahead_path=${SKILL_SP_QUESTIONER_LOOKAHEAD_UTILITY_PATH:-${SKILL_SP_ROUTER_STATE_PATH:-$default_questioner_lookahead_path}}
questioner_lookahead_args=(
    algorithm.enable_questioner_lookahead_weighting="$questioner_lookahead_enabled"
    algorithm.questioner_lookahead_beta="$questioner_lookahead_beta"
    algorithm.questioner_lookahead_min_weight="$questioner_lookahead_min_weight"
    algorithm.questioner_lookahead_max_weight="$questioner_lookahead_max_weight"
)
questioner_lookahead_source="<disabled>"
if [[ "$questioner_lookahead_enabled" == "true" ]]; then
    if [[ -s "$questioner_lookahead_path" ]]; then
        questioner_lookahead_args+=(algorithm.questioner_lookahead_utility_path="$questioner_lookahead_path")
        questioner_lookahead_source="$questioner_lookahead_path"
    else
        questioner_lookahead_source="<cold-start unity; no saved utility file>"
    fi
fi

python3 -m skill_library.library --path "$SKILL_SP_LIBRARY_PATH"

RUN_ID=$(date +%s%N)
export RUN_ID
runtime_dir="${TMPDIR:-/tmp}/skill-sp-vllm-${RUN_ID}"

cleanup_vllm() {
    shopt -s nullglob
    for pid_file in "$runtime_dir"/service_*.pid; do
        pid=$(cat "$pid_file")
        kill -TERM -- "-${pid}" 2>/dev/null || true
        sleep 1
        kill -KILL -- "-${pid}" 2>/dev/null || true
    done
    shopt -u nullglob
}
trap cleanup_vllm EXIT

echo "RUN_ID=$RUN_ID"
echo "Start skill-guided questioner training: $questioner_model_path -> $save_path"
echo "Skill library: $SKILL_SP_LIBRARY_PATH (iteration=$SKILL_SP_ITERATION)"
echo "Skill disclosure level: ${SKILL_SP_SKILL_DISCLOSURE_LEVEL:-full}"
echo "Questioner skill prompt ratio: $SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO (mix_seed=$SKILL_SP_QUESTIONER_MIX_SEED)"
echo "Lengths: prompt=$max_prompt_length response=$max_response_length reward=$reward_max_tokens max_num_batched_tokens=$max_num_batched_tokens"
echo "Questioner sampling: temperature=$questioner_temperature top_p=$questioner_top_p val_temperature=$questioner_val_temperature"
echo "Questioner validation: before_train=$questioner_val_before_train freq=$questioner_val_freq generations_to_log=$questioner_val_generations_to_log"
echo "Questioner workload: rollout_batch_size=$questioner_rollout_batch_size global_batch_size=$questioner_global_batch_size rollout_n=$questioner_rollout_n max_steps=$questioner_max_steps"
echo "Questioner lookahead: enabled=$questioner_lookahead_enabled beta=$questioner_lookahead_beta clip=[$questioner_lookahead_min_weight,$questioner_lookahead_max_weight] source=$questioner_lookahead_source"
print_trainer_extra_args

if [[ -z "${SKILL_SP_QUESTIONER_PROMPT_DATA:-}" ]]; then
    export SKILL_SP_QUESTIONER_PROMPT_DATA="$STORAGE_PATH/questioner_prompt_rows"
    if [[ ! -f "$SKILL_SP_QUESTIONER_PROMPT_DATA/dataset_dict.json" ]]; then
        python3 experiment_orchestration/full/prepare_prompts.py "$SKILL_SP_QUESTIONER_PROMPT_DATA"
    fi
fi

bash vllm_service_init/start.sh "$solver_model_path" "$RUN_ID" "$reward_max_tokens"

CUDA_VISIBLE_DEVICES="${SKILL_SP_TRAINING_GPUS:-0,1,2,3}" python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="${SKILL_SP_QUESTIONER_PROMPT_DATA:?synthetic Questioner prompt rows required}@train" \
    data.val_files="${SKILL_SP_QUESTIONER_PROMPT_DATA}@train" \
    data.max_prompt_length="$max_prompt_length" \
    data.max_response_length="$max_response_length" \
    data.rollout_batch_size="$questioner_rollout_batch_size" \
    worker.actor.model.model_path="$questioner_model_path" \
    trainer.experiment_name="$save_path" \
    trainer.save_checkpoint_path="${STORAGE_PATH}/models/$save_path" \
    trainer.total_epochs=1000 \
    worker.reward.reward_function=./examples/reward_function/skill_tool_questioner.py:compute_score \
    trainer.n_gpus_per_node="$questioner_n_gpus_per_node" \
    data.format_prompt=./examples/format_prompt/skill_questioner.jinja \
    worker.rollout.n="$questioner_rollout_n" \
    worker.actor.global_batch_size="$questioner_global_batch_size" \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
    trainer.max_steps="$questioner_max_steps" \
    trainer.save_freq="$questioner_max_steps" \
    trainer.save_limit=1 \
    "${questioner_lookahead_args[@]}" \
    "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
    worker.rollout.temperature="$questioner_temperature" \
    worker.rollout.top_p="$questioner_top_p" \
    worker.rollout.val_override_config.temperature="$questioner_val_temperature" \
    trainer.val_before_train="$questioner_val_before_train" \
    trainer.val_freq="$questioner_val_freq" \
    trainer.val_generations_to_log="$questioner_val_generations_to_log"

echo "Merging questioner model"
python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/$save_path/global_step_${questioner_max_steps}/actor"

echo "Skill-guided questioner training finished"
