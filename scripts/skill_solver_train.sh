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
experiment_name=$3
current_iteration=${4:-0}
induction_model_path=${SKILL_SP_INDUCTION_MODEL_PATH:-${5:-$questioner_model_path}}
max_prompt_length=${6:-${SKILL_SP_MAX_PROMPT_LENGTH:-16384}}
max_response_length=${7:-${SKILL_SP_MAX_RESPONSE_LENGTH:-16384}}
generate_max_tokens=${8:-${SKILL_SP_GENERATE_MAX_TOKENS:-$max_response_length}}
evaluate_max_tokens=${9:-${SKILL_SP_EVALUATE_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${10:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
api_bank_data_dir="${API_BANK_DATA_DIR:-${REPO_ROOT}/benchmarks/API-Bank}"
next_iteration=$((current_iteration + 1))

source scripts/trainer_extra_args.sh

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"

python3 -m tool_call.validate_api_bank --data_dir "$api_bank_data_dir"

export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_GENERATE_MAX_TOKENS="$generate_max_tokens"
export SKILL_SP_EVALUATE_MAX_TOKENS="$evaluate_max_tokens"
export SKILL_SP_BENCHMARK_MAX_TOKENS="${SKILL_SP_BENCHMARK_MAX_TOKENS:-$evaluate_max_tokens}"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"

skill_library_path=${SKILL_SP_LIBRARY_PATH:-${STORAGE_PATH}/skill_library/skills.json}
skill_library_path=$(python3 -c 'import sys; from skill_library.library import ensure_skill_library; print(ensure_skill_library(sys.argv[1]))' "$skill_library_path")
verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_verified.json"
skill_verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_skill_verified.json"
explore_verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_explore_verified.json"
explore_induction_path="${STORAGE_PATH}/generated_question/${experiment_name}_explore_induction.json"
induction_report="${STORAGE_PATH}/generated_question/${experiment_name}_skill_induction.json"
refinement_evidence_output=${SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_evidence.jsonl}
refinement_packets_output=${SKILL_SP_REFINEMENT_PACKETS_OUTPUT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_packets.json}
refinement_report=${SKILL_SP_REFINEMENT_REPORT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_report.json}
retired_skill_output="${STORAGE_PATH}/skill_library/retired_skills.jsonl"
solver_pool_path=${SKILL_SP_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_training_pool.json}
skill_solver_pool_path=${SKILL_SP_SKILL_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_skill_pool.json}
explore_solver_pool_path=${SKILL_SP_EXPLORE_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_explore_pool.json}
removed_problem_output=${SKILL_SP_SOLVER_REMOVED_PATH:-${STORAGE_PATH}/generated_question/skill_solver_removed_problems.jsonl}
dynamic_target_groups=${SKILL_SP_DYNAMIC_TARGET_GROUPS:-128}
dynamic_max_refill_batches=${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-64}
solver_dataset_target=${SKILL_SP_SOLVER_DATASET_SIZE:-8000}
solver_generate_samples_per_shard=${SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD:-4000}
explore_generate_samples_per_shard=${SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD:-$solver_generate_samples_per_shard}
solver_dataset_max_attempts=${SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}
explore_dataset_max_attempts=${SKILL_SP_EXPLORE_DATA_MAX_ATTEMPTS:-64}
export SKILL_SP_EXTERNAL_CHUNK_SIZE="${SKILL_SP_QWEN_GENERATION_CHUNK_SIZE:-1000}"
question_generate_temperature=${SKILL_SP_GENERATE_TEMPERATURE:-1.0}
question_generate_top_p=${SKILL_SP_GENERATE_TOP_P:-0.95}
solver_skill_data_ratio=${SKILL_SP_SOLVER_SKILL_DATA_RATIO:-0.5}
solver_explore_data_ratio=${SKILL_SP_SOLVER_EXPLORE_DATA_RATIO:-0.5}
solver_max_steps=${SKILL_SP_SOLVER_MAX_STEPS:-15}
solver_rollout_n=${SKILL_SP_SOLVER_ROLLOUT_N:-5}
solver_probe_samples=${SKILL_SP_SOLVER_PROBE_SAMPLES:-10}
solver_actor_global_batch_size=${SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE:-}
effective_solver_actor_global_batch_size=128
for trainer_arg in "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}"; do
    case "$trainer_arg" in
        worker.actor.global_batch_size=*)
            effective_solver_actor_global_batch_size=${trainer_arg#*=}
            ;;
    esac
done
if [[ -n "$solver_actor_global_batch_size" ]]; then
    effective_solver_actor_global_batch_size=$solver_actor_global_batch_size
fi
run_induction=${SKILL_SP_RUN_INDUCTION:-1}
solver_val_before_train=${SKILL_SP_SOLVER_VAL_BEFORE_TRAIN:-true}
solver_val_freq=${SKILL_SP_SOLVER_VAL_FREQ:-5}
solver_save_freq=${SKILL_SP_SOLVER_SAVE_FREQ:-$solver_max_steps}
solver_save_limit=${SKILL_SP_SOLVER_SAVE_LIMIT:-1}
solver_load_checkpoint_path=${SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH:-}
reuse_prepared_solver_data=${SKILL_SP_REUSE_PREPARED_SOLVER_DATA:-0}
explore_questioner_model_path=${SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH:-${11:-}}
require_fixed_solver_dataset=0
refinement_enabled=${SKILL_SP_REFINEMENT_ENABLED:-0}
refinement_apply=${SKILL_SP_REFINEMENT_APPLY:-1}
dynamic_sampling=1
paper_protocol=${SKILL_SP_PAPER_PROTOCOL:-0}
paper_relaxed_balanced_pool=${SKILL_SP_PAPER_RELAXED_BALANCED_POOL:-0}
if [[ "$paper_protocol" == "1" ]]; then
    # The paper uses the current proposer for both generation streams.
    explore_questioner_model_path="$questioner_model_path"
fi
router_mode=${SKILL_SP_ROUTER_MODE:-heuristic}
router_state_path=${SKILL_SP_ROUTER_STATE_PATH:-${STORAGE_PATH}/skill_library/router_state.json}
router_heuristic_mix=${SKILL_SP_ROUTER_HEURISTIC_MIX:-0.0}
lookahead_probes_per_skill=${SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL:-8}
lookahead_probe_samples=${SKILL_SP_LOOKAHEAD_NUM_SAMPLES:-3}
lookahead_num_shards=${SKILL_SP_LOOKAHEAD_NUM_SHARDS:-2}
lookahead_holdout=${SKILL_SP_LOOKAHEAD_HOLDOUT:-1}
lookahead_max_skills=${SKILL_SP_LOOKAHEAD_MAX_SKILLS:-0}
lookahead_semantic_gate=${SKILL_SP_LOOKAHEAD_SEMANTIC_GATE:-off}
lookahead_probe_name="${experiment_name}_lookahead_probe"
lookahead_manifest_path="${STORAGE_PATH}/generated_question/${experiment_name}_lookahead_manifest.json"
lookahead_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_lookahead_router_v${next_iteration}.json"
myopic_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_myopic_router_v${next_iteration}.json"
lookahead_probe_ready=0

solver_cagrad_default=0
if [[ "$router_mode" == "lookahead_cagrad" ]]; then
    solver_cagrad_default=1
fi
solver_cagrad_enabled=${SKILL_SP_SOLVER_CAGRAD_ENABLED:-$solver_cagrad_default}
retention_size=${SKILL_SP_RETENTION_SIZE:-256}
retention_batch_size=${SKILL_SP_RETENTION_BATCH_SIZE:-16}
retention_mode=${SKILL_SP_RETENTION_MODE:-static_capability}
forgetting_bank_size=${SKILL_SP_FORGETTING_BANK_SIZE:-1024}
forgetting_probe_samples=${SKILL_SP_FORGETTING_PROBE_SAMPLES:-8}
forgetting_num_shards=${SKILL_SP_FORGETTING_NUM_SHARDS:-8}
forgetting_evaluate_max_tokens=${SKILL_SP_FORGETTING_EVALUATE_MAX_TOKENS:-$evaluate_max_tokens}
predictive_tau_known=${SKILL_SP_PREDICTIVE_TAU_KNOWN:-0.70}
predictive_reservoir_max_size=${SKILL_SP_PREDICTIVE_RESERVOIR_MAX_SIZE:-20000}
predictive_bank_pair_count=${SKILL_SP_PREDICTIVE_BANK_PAIR_COUNT:-512}
predictive_num_clusters=${SKILL_SP_PREDICTIVE_NUM_CLUSTERS:-8}
predictive_per_cluster_quota=${SKILL_SP_PREDICTIVE_PER_CLUSTER_QUOTA:-32}
predictive_feature_dimension=${SKILL_SP_PREDICTIVE_FEATURE_DIMENSION:-512}
predictive_pre_samples=${SKILL_SP_PREDICTIVE_PRE_SAMPLES:-10}
predictive_shadow_samples=${SKILL_SP_PREDICTIVE_SHADOW_SAMPLES:-$predictive_pre_samples}
predictive_num_shards=${SKILL_SP_PREDICTIVE_NUM_SHARDS:-8}
predictive_evaluate_max_tokens=${SKILL_SP_PREDICTIVE_EVALUATE_MAX_TOKENS:-2048}
predictive_shadow_steps=${SKILL_SP_PREDICTIVE_SHADOW_STEPS:-3}
predictive_harvest_num_shards=${SKILL_SP_EVALUATE_NUM_SHARDS:-8}
predictive_reservoir_path=${SKILL_SP_PREDICTIVE_RESERVOIR_PATH:-${STORAGE_PATH}/skill_library/predictive_acquired_reservoir.json}
predictive_bank_path=${SKILL_SP_PREDICTIVE_BANK_PATH:-${STORAGE_PATH}/skill_library/${experiment_name}_predictive_retention_bank.json}
predictive_probe_name="${experiment_name}_predictive_retention_probe"
predictive_shadow_experiment="${experiment_name}_predictive_shadow"
predictive_shadow_model_path="${STORAGE_PATH}/models/${predictive_shadow_experiment}/global_step_${predictive_shadow_steps}/actor/huggingface"
predictive_enabled=0
if [[ "$retention_mode" == "predictive_signed" ]]; then
    predictive_enabled=1
fi
cagrad_conflict_aversion=${SKILL_SP_CAGRAD_CONFLICT_AVERSION:-0.4}
cagrad_stable_loss_coef=${SKILL_SP_CAGRAD_STABLE_LOSS_COEF:-1.0}
cagrad_rescale=${SKILL_SP_CAGRAD_RESCALE:-true}
cagrad_normalize_gradients=${SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS:-true}
retention_path="${STORAGE_PATH}/generated_question/${experiment_name}_retention.json"
retention_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_retention_report.json"
forgetting_bank_path=${SKILL_SP_FORGETTING_BANK_PATH:-${STORAGE_PATH}/skill_library/forgetting_retention_bank.json}
forgetting_state_path=${SKILL_SP_FORGETTING_STATE_PATH:-${STORAGE_PATH}/skill_library/forgetting_retention_state.json}
forgetting_probe_name="${experiment_name}_forgetting_probe_v${current_iteration}"
frontier_support_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_frontier_support.json"
exploration_fallback_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_exploration_fallback_frontier_support.json"
accepted_model_marker="${STORAGE_PATH}/models/${experiment_name}/accepted_model_path.txt"
rollback_skill_snapshot="${STORAGE_PATH}/generated_question/${experiment_name}_pre_round_skills.json"
rollback_retired_snapshot="${STORAGE_PATH}/generated_question/${experiment_name}_pre_round_retired_skills.jsonl"
rollback_retired_was_present=0
round_state_rollback_enabled=0
lookahead_model_accepted=1
if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
    lookahead_model_accepted=0
fi
exploration_fallback_enabled=${SKILL_SP_EXPLORATION_FALLBACK:-1}

write_accepted_model_marker() {
    local model_path=$1
    mkdir -p "$(dirname "$accepted_model_marker")"
    printf '%s\n' "$model_path" > "$accepted_model_marker"
}

restore_round_skill_state() {
    if [[ "$round_state_rollback_enabled" != "1" ]]; then
        return
    fi
    cp -p "$rollback_skill_snapshot" "$SKILL_SP_LIBRARY_PATH"
    if [[ "$rollback_retired_was_present" == "1" ]]; then
        cp -p "$rollback_retired_snapshot" "$retired_skill_output"
    else
        rm -f "$retired_skill_output"
    fi
    round_state_rollback_enabled=0
    echo "Restored pre-round skill state after rejecting the candidate Solver."
}

stackelberg_candidates=${SKILL_SP_STACKELBERG_CANDIDATES:-skillsp,frontier,retention,semantic_balanced,exploration}
stackelberg_pilot_size=${SKILL_SP_STACKELBERG_PILOT_SIZE:-384}
stackelberg_pilot_target_groups=${SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS:-$dynamic_target_groups}
stackelberg_pilot_steps=${SKILL_SP_STACKELBERG_PILOT_STEPS:-1}
stackelberg_probe_count=${SKILL_SP_STACKELBERG_PROBE_COUNT:-96}
stackelberg_min_probes=${SKILL_SP_STACKELBERG_MIN_PROBES:-32}
stackelberg_probe_samples=${SKILL_SP_STACKELBERG_PROBE_SAMPLES:-3}
stackelberg_num_shards=${SKILL_SP_STACKELBERG_NUM_SHARDS:-2}
stackelberg_prior_mix=${SKILL_SP_STACKELBERG_PRIOR_MIX:-0.5}
stackelberg_max_kl=${SKILL_SP_STACKELBERG_MAX_KL:-0.12}
stackelberg_retention_lambda=${SKILL_SP_STACKELBERG_RETENTION_LAMBDA:-0.5}
stackelberg_kl_beta=${SKILL_SP_STACKELBERG_KL_BETA:-0.1}
stackelberg_min_improvement=${SKILL_SP_STACKELBERG_MIN_IMPROVEMENT:-0.005}
stackelberg_bootstrap_samples=${SKILL_SP_STACKELBERG_BOOTSTRAP_SAMPLES:-2000}
stackelberg_confidence_level=${SKILL_SP_STACKELBERG_CONFIDENCE_LEVEL:-0.95}
stackelberg_seed=${SKILL_SP_STACKELBERG_SEED:-1}
stackelberg_actor_global_batch_size=${SKILL_SP_STACKELBERG_ACTOR_GLOBAL_BATCH_SIZE:-$effective_solver_actor_global_batch_size}
stackelberg_probe_name="${experiment_name}_stackelberg_probe"
stackelberg_plan_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_plan.json"
stackelberg_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_router_v${next_iteration}.json"
stackelberg_probe_bank_path=${SKILL_SP_STACKELBERG_PROBE_BANK_PATH:-${STORAGE_PATH}/skill_library/stackelberg_capability_probes.json}
stackelberg_pilot_prefix="${experiment_name}_stackelberg"
marginal_rho=${SKILL_SP_STACKELBERG_RHO:-0.15}
marginal_max_pilots=${SKILL_SP_STACKELBERG_MAX_PILOTS:-8}
marginal_max_distribution_tv=${SKILL_SP_STACKELBERG_MAX_DISTRIBUTION_TV:-0.05}
marginal_eta=${SKILL_SP_STACKELBERG_ETA:-2.0}
marginal_utility_clip=${SKILL_SP_STACKELBERG_UTILITY_CLIP:-0.1}
marginal_utility_shrinkage=${SKILL_SP_STACKELBERG_UTILITY_SHRINKAGE:-0.25}
marginal_min_probability=${SKILL_SP_STACKELBERG_MIN_PROBABILITY:-0.005}
marginal_regression_lambda=${SKILL_SP_STACKELBERG_REGRESSION_LAMBDA:-1.0}
marginal_confidence_gate=${SKILL_SP_STACKELBERG_CONFIDENCE_GATE:-0}
marginal_support_multiplier=${SKILL_SP_STACKELBERG_SUPPORT_MULTIPLIER:-1.5}
marginal_support_reserve_per_skill=${SKILL_SP_STACKELBERG_SUPPORT_RESERVE_PER_SKILL:-0}
marginal_require_full_support=${SKILL_SP_STACKELBERG_REQUIRE_FULL_SUPPORT:-0}
marginal_probe_name="${experiment_name}_stackelberg_marginal_probe"
marginal_plan_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_marginal_plan.json"
marginal_report_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_marginal_router_v${next_iteration}.json"
marginal_distribution_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_distribution.json"
marginal_support_plan_path="${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_marginal_support.json"
marginal_probe_bank_path=${SKILL_SP_STACKELBERG_MARGINAL_PROBE_BANK_PATH:-${STORAGE_PATH}/generated_question/${experiment_name}_stackelberg_marginal_probe_bank.json}
marginal_pilot_prefix="${experiment_name}_stackelberg_marginal"

if [[ -z "$explore_questioner_model_path" ]]; then
    echo "Explore/no-skill questioner model is required. Set SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH or pass it as the 11th argument." >&2
    exit 1
fi

for numeric_var in dynamic_target_groups dynamic_max_refill_batches solver_dataset_target solver_generate_samples_per_shard explore_generate_samples_per_shard solver_dataset_max_attempts explore_dataset_max_attempts; do
    if ! [[ "${!numeric_var}" =~ ^[0-9]+$ ]]; then
        echo "$numeric_var must be a non-negative integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
for numeric_var in solver_max_steps solver_rollout_n solver_probe_samples; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
for numeric_var in solver_save_freq solver_save_limit; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
if [[ "$reuse_prepared_solver_data" != "0" && "$reuse_prepared_solver_data" != "1" ]]; then
    echo "SKILL_SP_REUSE_PREPARED_SOLVER_DATA must be 0 or 1, got: $reuse_prepared_solver_data" >&2
    exit 1
fi
for numeric_var in lookahead_probes_per_skill lookahead_probe_samples lookahead_num_shards; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
if [[ "$router_mode" == "stackelberg" || "$router_mode" == "stackelberg_marginal" ]]; then
    for numeric_var in stackelberg_pilot_size stackelberg_pilot_target_groups stackelberg_pilot_steps stackelberg_probe_count stackelberg_min_probes stackelberg_probe_samples stackelberg_num_shards stackelberg_actor_global_batch_size effective_solver_actor_global_batch_size stackelberg_bootstrap_samples; do
        if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
            echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
            exit 1
        fi
    done
    if [[ "$stackelberg_min_probes" -gt "$stackelberg_probe_count" ]]; then
        echo "SKILL_SP_STACKELBERG_MIN_PROBES cannot exceed SKILL_SP_STACKELBERG_PROBE_COUNT." >&2
        exit 1
    fi
    if [[ "$stackelberg_num_shards" -gt 8 ]]; then
        echo "SKILL_SP_STACKELBERG_NUM_SHARDS must be at most 8, got: $stackelberg_num_shards" >&2
        exit 1
    fi
fi
if ! [[ "$lookahead_max_skills" =~ ^[0-9]+$ ]]; then
    echo "SKILL_SP_LOOKAHEAD_MAX_SKILLS must be a non-negative integer, got: $lookahead_max_skills" >&2
    exit 1
fi
case "$lookahead_semantic_gate" in
    off|conservative) ;;
    *) echo "SKILL_SP_LOOKAHEAD_SEMANTIC_GATE must be off or conservative; got: $lookahead_semantic_gate" >&2; exit 1 ;;
esac
if [[ "$lookahead_num_shards" -gt 8 ]]; then
    echo "SKILL_SP_LOOKAHEAD_NUM_SHARDS must be at most 8, got: $lookahead_num_shards" >&2
    exit 1
fi
if [[ "$lookahead_holdout" != "0" && "$lookahead_holdout" != "1" ]]; then
    echo "SKILL_SP_LOOKAHEAD_HOLDOUT must be 0 or 1, got: $lookahead_holdout" >&2
    exit 1
fi
if [[ "$paper_protocol" != "0" && "$paper_protocol" != "1" ]]; then
    echo "SKILL_SP_PAPER_PROTOCOL must be 0 or 1, got: $paper_protocol" >&2
    exit 1
fi
if [[ "$paper_relaxed_balanced_pool" != "0" && "$paper_relaxed_balanced_pool" != "1" ]]; then
    echo "SKILL_SP_PAPER_RELAXED_BALANCED_POOL must be 0 or 1, got: $paper_relaxed_balanced_pool" >&2
    exit 1
fi
if [[ "$paper_relaxed_balanced_pool" == "1" && "$paper_protocol" != "1" ]]; then
    echo "SKILL_SP_PAPER_RELAXED_BALANCED_POOL requires SKILL_SP_PAPER_PROTOCOL=1." >&2
    exit 1
fi
if [[ "$paper_protocol" == "1" && "${SKILL_SP_VALIDATORS_ENABLED:-0}" != "1" ]]; then
    echo "Paper protocol requires SKILL_SP_VALIDATORS_ENABLED=1." >&2
    exit 1
fi
if [[ "$paper_protocol" == "1" && "$refinement_enabled" != "1" ]]; then
    echo "Paper protocol requires SKILL_SP_REFINEMENT_ENABLED=1." >&2
    exit 1
fi
case "$router_mode" in
    heuristic|myopic|lookahead|lookahead_cagrad|stackelberg|stackelberg_marginal) ;;
    *) echo "SKILL_SP_ROUTER_MODE must be heuristic, myopic, lookahead, lookahead_cagrad, stackelberg, or stackelberg_marginal; got: $router_mode" >&2; exit 1 ;;
esac
if [[ "$exploration_fallback_enabled" != "0" && "$exploration_fallback_enabled" != "1" ]]; then
    echo "SKILL_SP_EXPLORATION_FALLBACK must be 0 or 1, got: $exploration_fallback_enabled" >&2
    exit 1
fi
if ! python3 -c 'import math, sys; value = float(sys.argv[1]); assert math.isfinite(value) and 0.0 <= value <= 1.0' "$router_heuristic_mix"; then
    echo "SKILL_SP_ROUTER_HEURISTIC_MIX must be a finite number in [0, 1], got: $router_heuristic_mix" >&2
    exit 1
fi
if [[ -n "$solver_actor_global_batch_size" && ! "$solver_actor_global_batch_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE must be a positive integer, got: $solver_actor_global_batch_size" >&2
    exit 1
fi
if [[ "$solver_cagrad_enabled" != "0" && "$solver_cagrad_enabled" != "1" ]]; then
    echo "SKILL_SP_SOLVER_CAGRAD_ENABLED must be 0 or 1, got: $solver_cagrad_enabled" >&2
    exit 1
fi
if [[ "$router_mode" == "lookahead_cagrad" && "$solver_cagrad_enabled" != "1" ]]; then
    echo "lookahead_cagrad mode requires SKILL_SP_SOLVER_CAGRAD_ENABLED=1." >&2
    exit 1
fi
if [[ "$solver_cagrad_enabled" == "1" ]]; then
    for numeric_var in retention_size retention_batch_size; do
        if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
            echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
            exit 1
        fi
    done
    if [[ "$retention_size" -lt "$retention_batch_size" || "$retention_batch_size" -ge "$dynamic_target_groups" ]]; then
        echo "Retention size must cover one batch, and retention_batch_size must be smaller than dynamic_target_groups." >&2
        exit 1
    fi
    if (( (retention_batch_size * solver_rollout_n) % 8 != 0 || ((dynamic_target_groups - retention_batch_size) * solver_rollout_n) % 8 != 0 )); then
        echo "Plastic and retention rollout trajectories must each divide evenly across 8 Solver GPUs." >&2
        exit 1
    fi
    if ! python3 -c 'import math,sys; c=float(sys.argv[1]); s=float(sys.argv[2]); assert math.isfinite(c) and 0 <= c < 1 and math.isfinite(s) and s > 0' "$cagrad_conflict_aversion" "$cagrad_stable_loss_coef"; then
        echo "Invalid CAGrad conflict-aversion or stable-loss coefficient." >&2
        exit 1
    fi
    case "${cagrad_rescale,,}" in true|false) ;; *) echo "SKILL_SP_CAGRAD_RESCALE must be true or false." >&2; exit 1 ;; esac
    case "${cagrad_normalize_gradients,,}" in true|false) ;; *) echo "SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS must be true or false." >&2; exit 1 ;; esac
    case "$retention_mode" in
        static_capability|forgetting_topk|predictive_signed|qer_maintained|qer_once) ;;
        *) echo "SKILL_SP_RETENTION_MODE must be static_capability, forgetting_topk, predictive_signed, qer_maintained, or qer_once; got: $retention_mode" >&2; exit 1 ;;
    esac
    if [[ "$retention_mode" == "forgetting_topk" ]]; then
        for numeric_var in forgetting_bank_size forgetting_probe_samples forgetting_num_shards forgetting_evaluate_max_tokens; do
            if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
                echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
                exit 1
            fi
        done
        if [[ "$forgetting_bank_size" -lt "$retention_size" || $((forgetting_bank_size % 8)) -ne 0 ]]; then
            echo "Forgetting bank size must cover retention_size and be divisible by 8; got bank=$forgetting_bank_size retention=$retention_size" >&2
            exit 1
        fi
        if [[ "$forgetting_num_shards" -gt 8 ]]; then
            echo "SKILL_SP_FORGETTING_NUM_SHARDS must be at most 8, got: $forgetting_num_shards" >&2
            exit 1
        fi
    fi
    if [[ "$retention_mode" == "predictive_signed" ]]; then
        for numeric_var in predictive_reservoir_max_size predictive_bank_pair_count predictive_num_clusters predictive_per_cluster_quota predictive_feature_dimension predictive_pre_samples predictive_shadow_samples predictive_num_shards predictive_evaluate_max_tokens predictive_shadow_steps predictive_harvest_num_shards; do
            if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
                echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
                exit 1
            fi
        done
        if ! python3 -c 'import math,sys; value=float(sys.argv[1]); assert math.isfinite(value) and 0.0 <= value <= 1.0' "$predictive_tau_known"; then
            echo "SKILL_SP_PREDICTIVE_TAU_KNOWN must be finite and in [0, 1]." >&2
            exit 1
        fi
        if [[ "$predictive_num_shards" -gt 8 || "$predictive_harvest_num_shards" -gt 8 ]]; then
            echo "Predictive evaluation shard counts must be at most 8." >&2
            exit 1
        fi
        if [[ "$predictive_shadow_samples" -ne "$predictive_pre_samples" ]]; then
            echo "Predictive pre/shadow rollout budgets must match exactly." >&2
            exit 1
        fi
        if [[ $((predictive_num_clusters * predictive_per_cluster_quota)) -ne "$retention_size" ]]; then
            echo "Predictive clusters * per-cluster quota must equal retention_size." >&2
            exit 1
        fi
        if [[ $((predictive_bank_pair_count % predictive_num_clusters)) -ne 0 || "$predictive_bank_pair_count" -lt "$retention_size" ]]; then
            echo "Predictive bank pair count must cover retention and divide evenly across clusters." >&2
            exit 1
        fi
    fi
fi
if [[ "$dynamic_target_groups" -le 0 || "$solver_generate_samples_per_shard" -le 0 || "$explore_generate_samples_per_shard" -le 0 || "$solver_dataset_max_attempts" -le 0 || "$explore_dataset_max_attempts" -le 0 ]]; then
    echo "Solver generation targets and attempt limits must be positive." >&2
    exit 1
fi

ratio_info=$(python3 - "$solver_dataset_target" "$solver_skill_data_ratio" "$solver_explore_data_ratio" <<'PY'
import sys

target = int(sys.argv[1])
skill_ratio = float(sys.argv[2])
explore_ratio = float(sys.argv[3])
if skill_ratio < 0 or explore_ratio < 0 or skill_ratio + explore_ratio <= 0:
    raise SystemExit("SKILL_SP_SOLVER_SKILL_DATA_RATIO and SKILL_SP_SOLVER_EXPLORE_DATA_RATIO must be non-negative and sum to a positive value.")

ratio_sum = skill_ratio + explore_ratio
if target > 0:
    skill_target = int(round(target * skill_ratio / ratio_sum))
    skill_target = max(0, min(target, skill_target))
    explore_target = target - skill_target
else:
    skill_target = 0
    explore_target = 0

print(skill_target, explore_target, skill_ratio / ratio_sum, explore_ratio / ratio_sum)
PY
)
read -r skill_dataset_target explore_dataset_target normalized_skill_data_ratio normalized_explore_data_ratio <<< "$ratio_info"
stackelberg_pilot_skill_ratio=${SKILL_SP_STACKELBERG_PILOT_SKILL_RATIO:-$normalized_skill_data_ratio}

if [[ "$router_mode" == "stackelberg" ]]; then
    if ! python3 -c 'import math, sys; ratio, mix, max_kl, retention, beta, margin, confidence = map(float, sys.argv[1:]); assert 0.0 < ratio < 1.0; assert 0.0 <= mix <= 1.0; assert 0.5 < confidence < 1.0; assert all(math.isfinite(v) and v >= 0.0 for v in (max_kl, retention, beta, margin))' \
        "$stackelberg_pilot_skill_ratio" \
        "$stackelberg_prior_mix" \
        "$stackelberg_max_kl" \
        "$stackelberg_retention_lambda" \
        "$stackelberg_kl_beta" \
        "$stackelberg_min_improvement" \
        "$stackelberg_confidence_level"; then
        echo "Invalid Stackelberg ratio or utility/KL configuration." >&2
        exit 1
    fi
    if [[ "$stackelberg_pilot_target_groups" -gt "$stackelberg_pilot_size" ]]; then
        echo "SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS cannot exceed SKILL_SP_STACKELBERG_PILOT_SIZE." >&2
        exit 1
    fi
    if [[ "$stackelberg_pilot_target_groups" -lt "$stackelberg_actor_global_batch_size" || $((stackelberg_pilot_target_groups % stackelberg_actor_global_batch_size)) -ne 0 ]]; then
        echo "SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS must be at least and divisible by the pilot actor global batch size ($stackelberg_actor_global_batch_size)." >&2
        exit 1
    fi
    if [[ "$dynamic_target_groups" -lt "$stackelberg_actor_global_batch_size" || $((dynamic_target_groups % stackelberg_actor_global_batch_size)) -ne 0 ]]; then
        echo "The formal rollout batch size ($dynamic_target_groups) must be at least and divisible by actor global batch size ($stackelberg_actor_global_batch_size) in Stackelberg mode." >&2
        exit 1
    fi
    if [[ "$stackelberg_actor_global_batch_size" -ne "$effective_solver_actor_global_batch_size" ]]; then
        echo "Stackelberg pilots must use the formal Solver actor global batch size ($effective_solver_actor_global_batch_size), got: $stackelberg_actor_global_batch_size" >&2
        exit 1
    fi
    if [[ -n "$solver_load_checkpoint_path" && "$reuse_prepared_solver_data" != "1" ]]; then
        echo "Stackelberg checkpoint resume requires SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1; refusing to rebuild pilots or curriculum under an old dataloader state." >&2
        exit 1
    fi
fi
if [[ "$router_mode" == "stackelberg_marginal" ]]; then
    if ! python3 -c 'import math, sys; ratio, rho, max_tv, eta, clip, shrinkage, floor, regression, confidence, support = map(float, sys.argv[1:]); assert 0.0 < ratio < 1.0; assert 0.0 < rho < 1.0; assert 0.0 <= max_tv <= 1.0; assert eta > 0.0; assert clip > 0.0; assert 0.0 <= shrinkage < 1.0; assert 0.0 <= floor < 1.0; assert regression >= 0.0; assert 0.5 < confidence < 1.0; assert support >= 1.0; assert all(math.isfinite(v) for v in (ratio, rho, max_tv, eta, clip, shrinkage, floor, regression, confidence, support))' \
        "$stackelberg_pilot_skill_ratio" \
        "$marginal_rho" \
        "$marginal_max_distribution_tv" \
        "$marginal_eta" \
        "$marginal_utility_clip" \
        "$marginal_utility_shrinkage" \
        "$marginal_min_probability" \
        "$marginal_regression_lambda" \
        "$stackelberg_confidence_level" \
        "$marginal_support_multiplier"; then
        echo "Invalid marginal-utility Stackelberg configuration." >&2
        exit 1
    fi
    if ! [[ "$marginal_max_pilots" =~ ^[1-9][0-9]*$ ]]; then
        echo "SKILL_SP_STACKELBERG_MAX_PILOTS must be a positive integer, got: $marginal_max_pilots" >&2
        exit 1
    fi
    if [[ "$marginal_confidence_gate" != "0" && "$marginal_confidence_gate" != "1" ]]; then
        echo "SKILL_SP_STACKELBERG_CONFIDENCE_GATE must be 0 or 1, got: $marginal_confidence_gate" >&2
        exit 1
    fi
    if ! [[ "$marginal_support_reserve_per_skill" =~ ^[0-9]+$ ]]; then
        echo "SKILL_SP_STACKELBERG_SUPPORT_RESERVE_PER_SKILL must be a non-negative integer, got: $marginal_support_reserve_per_skill" >&2
        exit 1
    fi
    if [[ "$marginal_require_full_support" != "0" && "$marginal_require_full_support" != "1" ]]; then
        echo "SKILL_SP_STACKELBERG_REQUIRE_FULL_SUPPORT must be 0 or 1, got: $marginal_require_full_support" >&2
        exit 1
    fi
    if [[ "$stackelberg_pilot_target_groups" -gt "$stackelberg_pilot_size" ]]; then
        echo "SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS cannot exceed SKILL_SP_STACKELBERG_PILOT_SIZE." >&2
        exit 1
    fi
    if [[ "$stackelberg_pilot_target_groups" -lt "$stackelberg_actor_global_batch_size" || $((stackelberg_pilot_target_groups % stackelberg_actor_global_batch_size)) -ne 0 ]]; then
        echo "SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS must be at least and divisible by the pilot actor global batch size ($stackelberg_actor_global_batch_size)." >&2
        exit 1
    fi
    if [[ "$dynamic_target_groups" -lt "$stackelberg_actor_global_batch_size" || $((dynamic_target_groups % stackelberg_actor_global_batch_size)) -ne 0 ]]; then
        echo "The formal rollout batch size ($dynamic_target_groups) must be at least and divisible by actor global batch size ($stackelberg_actor_global_batch_size) in marginal Stackelberg mode." >&2
        exit 1
    fi
    if [[ "$stackelberg_actor_global_batch_size" -ne "$effective_solver_actor_global_batch_size" ]]; then
        echo "Marginal Stackelberg pilots must use the formal Solver actor global batch size ($effective_solver_actor_global_batch_size), got: $stackelberg_actor_global_batch_size" >&2
        exit 1
    fi
    if [[ -n "$solver_load_checkpoint_path" && "$reuse_prepared_solver_data" != "1" ]]; then
        echo "Marginal Stackelberg checkpoint resume requires SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1; refusing to rebuild pilots or curriculum under an old dataloader state." >&2
        exit 1
    fi
fi

if [[ "${SKILL_SP_FIXED_SOLVER_DATASET_SIZE:-0}" != "0" || "$solver_dataset_target" -gt 0 ]]; then
    require_fixed_solver_dataset=1
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "$solver_dataset_target" -le 0 ]]; then
    echo "SKILL_SP_SOLVER_DATASET_SIZE must be set to a positive integer when fixed solver dataset size is enabled." >&2
    exit 1
fi

skill_collection_target="$skill_dataset_target"
lookahead_holdout_reserve=0
if [[ ( "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ) && "$lookahead_holdout" == "1" && "$skill_dataset_target" -gt 0 ]]; then
    active_skill_count=$(python3 -m skill_library.lookahead count-skills --library-path "$skill_library_path")
    lookahead_holdout_reserve=$((active_skill_count * lookahead_probes_per_skill))
    skill_collection_target=$((skill_dataset_target + lookahead_holdout_reserve))
fi
stackelberg_holdout_reserve=0
if [[ "$router_mode" == "stackelberg" || "$router_mode" == "stackelberg_marginal" ]]; then
    if [[ "$skill_dataset_target" -le 0 || "$explore_dataset_target" -le 0 ]]; then
        echo "Stackelberg mode requires positive skill and explore targets." >&2
        exit 1
    fi
    stackelberg_holdout_reserve="$stackelberg_probe_count"
    active_stackelberg_probe_bank_path="$stackelberg_probe_bank_path"
    if [[ "$router_mode" == "stackelberg_marginal" ]]; then
        active_stackelberg_probe_bank_path="$marginal_probe_bank_path"
    fi
    if [[ -s "$active_stackelberg_probe_bank_path" ]]; then
        existing_stackelberg_probes=$(python3 -c 'import json, sys; data=json.load(open(sys.argv[1], encoding="utf-8")); assert isinstance(data, list); print(len(data))' "$active_stackelberg_probe_bank_path")
        if [[ "$existing_stackelberg_probes" -gt "$stackelberg_holdout_reserve" ]]; then
            stackelberg_holdout_reserve="$existing_stackelberg_probes"
        fi
    fi
    if [[ "$router_mode" == "stackelberg_marginal" ]]; then
        marginal_supported_skill_target=$(python3 -c 'import math, sys; print(int(math.ceil(int(sys.argv[1]) * float(sys.argv[2]))))' "$skill_dataset_target" "$marginal_support_multiplier")
        skill_collection_target=$((marginal_supported_skill_target + stackelberg_holdout_reserve))
    else
        skill_collection_target=$((skill_dataset_target + stackelberg_holdout_reserve))
    fi
fi
export SKILL_SP_ENABLED=1
export SKILL_SP_LIBRARY_PATH="$skill_library_path"
export SKILL_SP_ITERATION="$current_iteration"
export SKILL_SP_ROUTER_MODE="$router_mode"
export SKILL_SP_ROUTER_STATE_PATH="$router_state_path"
export SKILL_SP_ROUTER_HEURISTIC_MIX="$router_heuristic_mix"
export SKILL_SP_USE_QUALITY=${SKILL_SP_USE_QUALITY:-1}
export SKILL_SP_MATERIALIZE_PACKAGES=${SKILL_SP_MATERIALIZE_PACKAGES:-1}
export SKILL_SP_RETIRED_SKILL_PATH="$retired_skill_output"
export SKILL_SP_DYNAMIC_SAMPLING="$dynamic_sampling"
export SKILL_SP_DYNAMIC_TARGET_GROUPS="$dynamic_target_groups"
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches"
export SKILL_SP_SOLVER_POOL_PATH="$solver_pool_path"
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"
export VLLM_DISABLE_COMPILE_CACHE=1
refinement_extra_args=()
if [[ "$refinement_enabled" == "1" ]]; then
    export SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT="$refinement_evidence_output"
    refinement_extra_args=(--refinement_evidence_output "$refinement_evidence_output")
else
    unset SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT
fi
if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
    mkdir -p "$(dirname "$rollback_skill_snapshot")"
    cp -p "$SKILL_SP_LIBRARY_PATH" "$rollback_skill_snapshot"
    if [[ -f "$retired_skill_output" ]]; then
        cp -p "$retired_skill_output" "$rollback_retired_snapshot"
        rollback_retired_was_present=1
    fi
    round_state_rollback_enabled=1
    echo "Saved pre-round skill state for candidate rollback."
fi


skill_solver_prompt_args=(--skill_mode --skill_library_path "$SKILL_SP_LIBRARY_PATH")
skill_filter_args=(--disable_score_filter)
lookahead_solver_prompt_args=(--skill_mode --skill_library_path "$SKILL_SP_LIBRARY_PATH")
if [[ "$paper_protocol" == "1" ]]; then
    skill_solver_prompt_args=()
    skill_filter_args=()
    lookahead_solver_prompt_args=()
fi

python3 -m skill_library.library --path "$SKILL_SP_LIBRARY_PATH"

echo "Start skill-guided solver iteration $current_iteration -> $next_iteration"
echo "Questioner: $questioner_model_path"
echo "Solver: $solver_model_path"
echo "Skill induction model: $induction_model_path"
echo "Skill library: $SKILL_SP_LIBRARY_PATH"
echo "Paper protocol: enabled=$paper_protocol frontier_filter=$([[ "$paper_protocol" == "1" ]] && echo enabled || echo disabled) solver_skill_context=$([[ "$paper_protocol" == "1" ]] && echo disabled || echo enabled)"
echo "Skill router: mode=$router_mode state=$router_state_path eta=${SKILL_SP_ROUTER_ETA:-4.0} heuristic_mix=$router_heuristic_mix"
echo "Lookahead probes: per_skill=$lookahead_probes_per_skill samples=$lookahead_probe_samples shards=$lookahead_num_shards holdout=$lookahead_holdout reserve=$lookahead_holdout_reserve collection_target=$skill_collection_target"
if [[ "$router_mode" == "stackelberg" ]]; then
    echo "Stackelberg: candidates=$stackelberg_candidates pilot_pool=$stackelberg_pilot_size pilot_target_groups=$stackelberg_pilot_target_groups pilot_steps=$stackelberg_pilot_steps actor_batch=$stackelberg_actor_global_batch_size probes=$stackelberg_probe_count probe_samples=$stackelberg_probe_samples shards=$stackelberg_num_shards prior_mix=$stackelberg_prior_mix max_kl=$stackelberg_max_kl retention_lambda=$stackelberg_retention_lambda kl_beta=$stackelberg_kl_beta min_improvement=$stackelberg_min_improvement reserve=$stackelberg_holdout_reserve"
elif [[ "$router_mode" == "stackelberg_marginal" ]]; then
    echo "Marginal Stackelberg: rho=$marginal_rho max_pilots=$marginal_max_pilots pilot_pool=$stackelberg_pilot_size pilot_target_groups=$stackelberg_pilot_target_groups pilot_steps=$stackelberg_pilot_steps actor_batch=$stackelberg_actor_global_batch_size probes=$stackelberg_probe_count probe_samples=$stackelberg_probe_samples shards=$stackelberg_num_shards eta=$marginal_eta utility_clip=$marginal_utility_clip shrinkage=$marginal_utility_shrinkage min_probability=$marginal_min_probability regression_lambda=$marginal_regression_lambda confidence_gate=$marginal_confidence_gate support_reserve_per_skill=$marginal_support_reserve_per_skill require_full_support=$marginal_require_full_support support_multiplier=$marginal_support_multiplier reserve=$stackelberg_holdout_reserve collection_target=$skill_collection_target"
fi
echo "Skill disclosure level: ${SKILL_SP_SKILL_DISCLOSURE_LEVEL:-full}"
echo "Skill package materialization: ${SKILL_SP_MATERIALIZE_PACKAGES:-0} validators=${SKILL_SP_VALIDATORS_ENABLED:-0}"
echo "Solver training pool: $SKILL_SP_SOLVER_POOL_PATH"
echo "Skill solver sub-pool: $skill_solver_pool_path"
echo "Explore solver sub-pool: $explore_solver_pool_path"
echo "Removed solver problems: $SKILL_SP_SOLVER_REMOVED_PATH"
echo "Dynamic solver target groups: $SKILL_SP_DYNAMIC_TARGET_GROUPS"
echo "Dynamic solver sampling: $SKILL_SP_DYNAMIC_SAMPLING"
echo "Dynamic solver max refill batches: $SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES"
echo "Solver dataset target: $solver_dataset_target"
echo "Solver mix target: skill=$skill_dataset_target explore=$explore_dataset_target ratio=${normalized_skill_data_ratio}/${normalized_explore_data_ratio}"
echo "Exploration fallback: enabled=$exploration_fallback_enabled (lookahead frontier-gate rejection only)"
echo "Solver generate samples per shard: $solver_generate_samples_per_shard"
echo "Explore generate samples per shard: $explore_generate_samples_per_shard"
echo "Solver data max attempts: $solver_dataset_max_attempts"
echo "Explore data max attempts: $explore_dataset_max_attempts"
echo "Question generation sampling: temperature=$question_generate_temperature top_p=$question_generate_top_p"
echo "Explore questioner: $explore_questioner_model_path"
echo "Skill refinement: enabled=$refinement_enabled apply=$refinement_apply evidence=$refinement_evidence_output"
echo "Solver workload: rollout_n=$solver_rollout_n probe_samples=$solver_probe_samples max_steps=$solver_max_steps induction=$run_induction"
echo "Solver checkpointing: save_freq=$solver_save_freq save_limit=$solver_save_limit"
if [[ -n "$solver_load_checkpoint_path" ]]; then
    if [[ ! -d "$solver_load_checkpoint_path" || "$(basename "$solver_load_checkpoint_path")" != global_step_* ]]; then
        echo "Invalid Solver checkpoint path: $solver_load_checkpoint_path" >&2
        exit 1
    fi
    echo "Resuming Solver trainer from: $solver_load_checkpoint_path"
fi
echo "Reuse prepared solver data: $reuse_prepared_solver_data"
echo "Lengths: prompt=$max_prompt_length response=$max_response_length generate=$generate_max_tokens evaluate=$evaluate_max_tokens max_num_batched_tokens=$max_num_batched_tokens"

if [[ "$solver_cagrad_enabled" == "1" ]]; then
    echo "Solver CAGrad: plastic_groups=$((dynamic_target_groups - retention_batch_size)) retention_groups=$retention_batch_size retention_size=$retention_size retention_mode=$retention_mode c=$cagrad_conflict_aversion stable_loss_coef=$cagrad_stable_loss_coef rescale=$cagrad_rescale normalize_gradients=$cagrad_normalize_gradients"
    if [[ "$retention_mode" == "qer_maintained" || "$retention_mode" == "qer_once" ]]; then
        echo "Qer retention is deferred until the plastic pool is frozen, so overlaps can be excluded."
    elif [[ "$retention_mode" == "predictive_signed" ]]; then
        echo "Predictive retention is deferred until the final plastic pool and held-out probes are ready."
    elif [[ "$retention_mode" != "forgetting_topk" && "$reuse_prepared_solver_data" == "1" && -s "$retention_path" ]]; then
        echo "Reusing prepared retention set: $retention_path"
    elif [[ "$retention_mode" == "forgetting_topk" ]]; then
        echo "Scoring forgetting bank with current Solver checkpoint: iteration=$current_iteration bank=$forgetting_bank_size samples=$forgetting_probe_samples"
        python3 -m skill_library.forgetting_retention prepare-eval \
            --bank-path "$forgetting_bank_path" \
            --bank-size "$forgetting_bank_size" \
            --api-bank-eval-data-dir "$api_bank_data_dir" \
            --storage-path "$STORAGE_PATH" \
            --save-name "$forgetting_probe_name" \
            --num-shards "$forgetting_num_shards"
        SKILL_SP_EVALUATE_NUM_SHARDS="$forgetting_num_shards" \
            bash question_evaluate/evaluate.sh \
                "$solver_model_path" \
                "$forgetting_probe_name" \
                --max_tokens "$forgetting_evaluate_max_tokens" \
                --num_samples "$forgetting_probe_samples"
        python3 -m skill_library.forgetting_retention record-select \
            --bank-path "$forgetting_bank_path" \
            --state-path "$forgetting_state_path" \
            --storage-path "$STORAGE_PATH" \
            --save-name "$forgetting_probe_name" \
            --num-shards "$forgetting_num_shards" \
            --num-samples "$forgetting_probe_samples" \
            --iteration "$current_iteration" \
            --model-path "$solver_model_path" \
            --top-k "$retention_size" \
            --output-path "$retention_path" \
            --report-path "$retention_report_path"
    else
        retention_replay_args=()
        retention_train_args=()
        if [[ -n "${API_BANK_TRAIN_DATA_DIR:-}" ]]; then
            retention_train_args=(--api-bank-train-data-dir "$API_BANK_TRAIN_DATA_DIR")
        fi
        if [[ "$current_iteration" -gt 0 && -s "$solver_pool_path" ]]; then
            retention_replay_args=(--replay-pool "$solver_pool_path")
        fi
        python3 -m skill_library.retention \
            --api-bank-eval-data-dir "$api_bank_data_dir" \
            --output-path "$retention_path" \
            --report-path "$retention_report_path" \
            --size "$retention_size" \
            --seed "$((current_iteration + 1))" \
            "${retention_train_args[@]}" \
            "${retention_replay_args[@]}"
    fi
fi

local_removed_problem_path=""
removed_problem_sync_enabled=0

prepare_local_removed_problem_log() {
    local local_removed_dir
    local_removed_dir=${SKILL_SP_LOCAL_REMOVED_DIR:-${TMPDIR:-/tmp}/skill-sp-removed-${experiment_name}-$$}
    mkdir -p "$local_removed_dir"
    local_removed_problem_path="${local_removed_dir}/$(basename "$removed_problem_output")"

    if [[ -f "$removed_problem_output" ]]; then
        if [[ -n "$solver_load_checkpoint_path" ]]; then
            local resume_step
            resume_step=${solver_load_checkpoint_path##*/global_step_}
            python3 - "$removed_problem_output" "$local_removed_problem_path" "$resume_step" <<'PY'
import json
import sys

source_path, output_path, resume_step_text = sys.argv[1:]
resume_step = int(resume_step_text)
kept = 0
skipped = 0
with open(source_path, "r", encoding="utf-8") as source, open(output_path, "w", encoding="utf-8") as output:
    for line in source:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            output.write(line if line.endswith("\n") else line + "\n")
            kept += 1
            continue
        removed_at_step = record.get("removed_at_step")
        if removed_at_step is not None and int(removed_at_step) > resume_step:
            skipped += 1
            continue
        output.write(line if line.endswith("\n") else line + "\n")
        kept += 1
print(
    f"Restored removed-problem state through checkpoint step {resume_step}: "
    f"kept={kept} skipped_post_checkpoint={skipped}"
)
PY
        else
            cp "$removed_problem_output" "$local_removed_problem_path"
        fi
    else
        : > "$local_removed_problem_path"
    fi

    removed_problem_sync_enabled=1
    export SKILL_SP_SOLVER_REMOVED_PATH="$local_removed_problem_path"
    echo "Trainer removed solver problems local copy: $SKILL_SP_SOLVER_REMOVED_PATH"
    echo "Trainer removed solver problems sync target: $removed_problem_output"
}

sync_local_removed_problem_log() {
    if [[ "$removed_problem_sync_enabled" -ne 1 || -z "$local_removed_problem_path" || ! -f "$local_removed_problem_path" ]]; then
        return
    fi

    python3 - "$removed_problem_output" "$local_removed_problem_path" "$([[ -n "$solver_load_checkpoint_path" ]] && echo 1 || echo 0)" <<'PY'
import json
import os
import sys

output_path, local_path, resume_mode = sys.argv[1], sys.argv[2], sys.argv[3] == "1"


def record_key(line):
    line = line.strip()
    if not line:
        return None
    try:
        item = json.loads(line)
    except json.JSONDecodeError:
        return ("raw", line)
    problem_key = str(item.get("problem_key") or "").strip()
    if problem_key:
        return ("problem", problem_key)
    system = str(item.get("system") or "").strip()
    user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
    key = f"{system}\n\n{user}".strip()
    if key:
        return ("problem", key)
    return ("raw", line)


merged = []
seen = set()
paths = (local_path,) if resume_mode else (output_path, local_path)
for path in paths:
    if not path or not os.path.exists(path):
        continue
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            key = record_key(line)
            if key is None or key in seen:
                continue
            seen.add(key)
            merged.append(line.rstrip("\n"))

os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
tmp_path = f"{output_path}.tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    for line in merged:
        f.write(line)
        f.write("\n")
os.replace(tmp_path, output_path)
print(f"Synced {len(merged)} removed solver problems to {output_path}")
PY
}

trap sync_local_removed_problem_log EXIT

count_json_samples() {
    python3 - "$1" <<'PY'
import json
import os
import sys

path = sys.argv[1]
if not os.path.exists(path):
    print(0)
    raise SystemExit

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
print(len(data) if isinstance(data, list) else 0)
PY
}

count_solver_pool_samples() {
    count_json_samples "$solver_pool_path"
}

generation_seed_for_batch() {
    local source_offset=$1
    local attempt_id=$2
    echo $(( (current_iteration + 1) * 100000000 + source_offset + attempt_id * 1000 ))
}

record_stackelberg_evaluation() {
    local candidate_id=$1
    local model_path=$2

    echo "Evaluating Stackelberg capability probes: candidate=$candidate_id model=$model_path"
    SKILL_SP_EVALUATE_NUM_SHARDS="$stackelberg_num_shards" bash question_evaluate/evaluate.sh \
        "$model_path" \
        "$stackelberg_probe_name" \
        --max_tokens "$evaluate_max_tokens" \
        "${lookahead_solver_prompt_args[@]}" \
        --num_samples "$stackelberg_probe_samples" \
        --keep_input_file
    python3 -m skill_library.stackelberg record \
        --plan-path "$stackelberg_plan_path" \
        --candidate-id "$candidate_id" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$stackelberg_probe_name" \
        --num-shards "$stackelberg_num_shards" \
        --num-samples "$stackelberg_probe_samples" \
        --model-path "$model_path" \
        --remove-result-files
}

record_marginal_evaluation() {
    local evaluation_id=$1
    local model_path=$2

    echo "Evaluating marginal-utility capability holdout: evaluation=$evaluation_id model=$model_path"
    SKILL_SP_EVALUATE_NUM_SHARDS="$stackelberg_num_shards" bash question_evaluate/evaluate.sh \
        "$model_path" \
        "$marginal_probe_name" \
        --max_tokens "$evaluate_max_tokens" \
        "${lookahead_solver_prompt_args[@]}" \
        --num_samples "$stackelberg_probe_samples" \
        --keep_input_file
    python3 -m skill_library.stackelberg_marginal record \
        --plan-path "$marginal_plan_path" \
        --evaluation-id "$evaluation_id" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$marginal_probe_name" \
        --num-shards "$stackelberg_num_shards" \
        --num-samples "$stackelberg_probe_samples" \
        --model-path "$model_path" \
        --remove-result-files
}

train_stackelberg_pilot() {
    local pilot_experiment=$1
    local pilot_dataset_path="${STORAGE_PATH}/datasets/${pilot_experiment}"
    local pilot_checkpoint_root="${STORAGE_PATH}/models/${pilot_experiment}"

    if [[ ! -d "$pilot_dataset_path/train" ]]; then
        echo "Stackelberg pilot dataset is missing: $pilot_dataset_path/train" >&2
        exit 1
    fi

    echo "Training isolated Stackelberg follower: $pilot_experiment"
    SKILL_SP_DYNAMIC_SAMPLING=1 \
    SKILL_SP_DYNAMIC_TARGET_GROUPS="$stackelberg_pilot_target_groups" \
    SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches" \
    SKILL_SP_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/${pilot_experiment}_verified.json" \
    SKILL_SP_SOLVER_REMOVED_PATH="" \
    python3 -m verl.trainer.main \
        config=examples/config.yaml \
        "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
        data.max_prompt_length="$max_prompt_length" \
        data.max_response_length="$max_response_length" \
        worker.actor.model.model_path="$solver_model_path" \
        trainer.experiment_name="$pilot_experiment" \
        trainer.logger='["console"]' \
        trainer.save_checkpoint_path="${pilot_checkpoint_root}/" \
        trainer.load_checkpoint_path=null \
        data.train_files="${pilot_dataset_path}@train" \
        data.val_files="${api_bank_data_dir}@train" \
        data.rollout_batch_size="$stackelberg_pilot_size" \
        data.shuffle=false \
        trainer.total_epochs=100 \
        trainer.max_steps="$stackelberg_pilot_steps" \
        data.format_prompt=./examples/format_prompt/tool_call_solver.jinja \
        worker.reward.reward_function=./examples/reward_function/tool_call.py:compute_score \
        worker.rollout.n="$solver_rollout_n" \
        trainer.val_freq=-1 \
        trainer.val_before_train=false \
        trainer.save_freq="$stackelberg_pilot_steps" \
        trainer.save_limit=1 \
        worker.actor.global_batch_size="$stackelberg_actor_global_batch_size" \
        worker.actor.micro_batch_size_per_device_for_update=1 \
        worker.actor.micro_batch_size_per_device_for_experience=1 \
        worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
        trainer.val_generations_to_log=0

    python3 scripts/model_merger.py \
        --local_dir "${pilot_checkpoint_root}/global_step_${stackelberg_pilot_steps}/actor"
}


harvest_predictive_results() {
    local save_name=$1
    local answer_source=$2

    if [[ "$predictive_enabled" != "1" ]]; then
        return
    fi

    echo "Harvesting benchmark-disjoint acquired examples: source=$save_name answer=$answer_source tau=$predictive_tau_known"
    python3 -m skill_library.predictive_retention harvest-results \
        --storage-path "$STORAGE_PATH" \
        --save-name "$save_name" \
        --num-shards "$predictive_harvest_num_shards" \
        --answer-source "$answer_source" \
        --tau-known "$predictive_tau_known" \
        --source-round "$current_iteration" \
        --reservoir-path "$predictive_reservoir_path" \
        --max-size "$predictive_reservoir_max_size" \
        --api-bank-eval-data-dir "$api_bank_data_dir" \
        --require-unique-majority
}

train_predictive_shadow() {
    local shadow_checkpoint_root="${STORAGE_PATH}/models/${predictive_shadow_experiment}"
    local shadow_actor_dir="${shadow_checkpoint_root}/global_step_${predictive_shadow_steps}/actor"

    if [[ ! -d "${STORAGE_PATH}/datasets/${experiment_name}/train" ]]; then
        echo "Predictive shadow dataset is missing: ${STORAGE_PATH}/datasets/${experiment_name}/train" >&2
        exit 1
    fi
    if [[ -e "$shadow_checkpoint_root" ]]; then
        echo "Predictive shadow directory already exists; refusing unverified checkpoint reuse: $shadow_checkpoint_root" >&2
        exit 1
    fi

    echo "Training one isolated ${predictive_shadow_steps}-step plastic-only future from: $solver_model_path"
    SKILL_SP_DYNAMIC_SAMPLING=1 \
    SKILL_SP_DYNAMIC_TARGET_GROUPS="$dynamic_target_groups" \
    SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches" \
    SKILL_SP_SOLVER_POOL_PATH="$solver_pool_path" \
    SKILL_SP_SOLVER_REMOVED_PATH="" \
    python3 -m verl.trainer.main \
        config=examples/config.yaml \
        "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
        data.max_prompt_length="$max_prompt_length" \
        data.max_response_length="$max_response_length" \
        worker.actor.model.model_path="$solver_model_path" \
        trainer.experiment_name="$predictive_shadow_experiment" \
        trainer.logger='["console"]' \
        trainer.save_checkpoint_path="${shadow_checkpoint_root}/" \
        trainer.load_checkpoint_path=null \
        data.train_files="${STORAGE_PATH}/datasets/${experiment_name}@train" \
        data.val_files="${api_bank_data_dir}@train" \
        data.rollout_batch_size="$dynamic_target_groups" \
        data.shuffle=false \
        trainer.total_epochs=100 \
        trainer.max_steps="$predictive_shadow_steps" \
        data.format_prompt=./examples/format_prompt/tool_call_solver.jinja \
        worker.reward.reward_function=./examples/reward_function/tool_call.py:compute_score \
        worker.rollout.n="$solver_rollout_n" \
        trainer.val_freq=-1 \
        trainer.val_before_train=false \
        trainer.save_freq="$predictive_shadow_steps" \
        trainer.save_limit=1 \
        worker.actor.global_batch_size="$effective_solver_actor_global_batch_size" \
        worker.actor.micro_batch_size_per_device_for_update=1 \
        worker.actor.micro_batch_size_per_device_for_experience=1 \
        worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
        trainer.val_generations_to_log=0 \
        algorithm.enable_solver_cagrad=false

    python3 scripts/model_merger.py --local_dir "$shadow_actor_dir"
    if [[ ! -s "$predictive_shadow_model_path/config.json" ]]; then
        echo "Predictive shadow merge did not produce a usable model: $predictive_shadow_model_path" >&2
        exit 1
    fi
}


run_predictive_signed_lookahead() {
    if [[ "$predictive_enabled" != "1" ]]; then
        return
    fi
    if [[ "$lookahead_probe_ready" -ne 1 ]]; then
        echo "Predictive signed Lookahead requires held-out skill probes; refusing an unmeasured future update." >&2
        exit 1
    fi
    if [[ ! -s "$predictive_reservoir_path" ]]; then
        echo "Predictive acquired reservoir is missing: $predictive_reservoir_path" >&2
        exit 1
    fi

    local avoid_args=(--avoid-path "$solver_pool_path")
    if [[ -s "$lookahead_manifest_path" ]]; then
        avoid_args+=(--avoid-path "$lookahead_manifest_path")
    fi
    local heldout_shard
    for ((heldout_shard = 0; heldout_shard < lookahead_num_shards; heldout_shard++)); do
        local heldout_path="${STORAGE_PATH}/generated_question/${lookahead_probe_name}_${heldout_shard}.json"
        if [[ -s "$heldout_path" ]]; then
            avoid_args+=(--avoid-path "$heldout_path")
        fi

    done
    echo "Building automatic balanced competence clusters (backend=hashed_prompt_target_feature_v1)"
    python3 -m skill_library.predictive_retention build-bank \
        --reservoir-path "$predictive_reservoir_path" \
        --bank-path "$predictive_bank_path" \
        --pair-count "$predictive_bank_pair_count" \
        --num-clusters "$predictive_num_clusters" \
        --feature-dimension "$predictive_feature_dimension" \
        --seed "$((current_iteration + 1))" \
        --api-bank-eval-data-dir "$api_bank_data_dir" \
        "${avoid_args[@]}"

    python3 -m skill_library.predictive_retention prepare-eval \
        --bank-path "$predictive_bank_path" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$predictive_probe_name" \
        --num-shards "$predictive_num_shards"

    echo "Scoring acquired probes at the current Solver: samples=$predictive_pre_samples"
    SKILL_SP_EVALUATE_NUM_SHARDS="$predictive_num_shards" bash question_evaluate/evaluate.sh \
        "$solver_model_path" \
        "$predictive_probe_name" \
        --max_tokens "$predictive_evaluate_max_tokens" \
        "${lookahead_solver_prompt_args[@]}" \
        --num_samples "$predictive_pre_samples" \
        --keep_input_file
    python3 -m skill_library.predictive_retention record-pre \
        --bank-path "$predictive_bank_path" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$predictive_probe_name" \
        --num-shards "$predictive_num_shards" \
        --num-samples "$predictive_pre_samples" \
        --model-path "$solver_model_path" \
        --remove-result-files

    train_predictive_shadow

    echo "Scoring the same acquired probes at the plastic-only retention shadow"
    SKILL_SP_EVALUATE_NUM_SHARDS="$predictive_num_shards" bash question_evaluate/evaluate.sh \
        "$predictive_shadow_model_path" \
        "$predictive_probe_name" \
        --max_tokens "$predictive_evaluate_max_tokens" \
        "${lookahead_solver_prompt_args[@]}" \
        --num_samples "$predictive_shadow_samples"
    python3 -m skill_library.predictive_retention record-shadow-select \
        --bank-path "$predictive_bank_path" \
        --shadow-steps "$predictive_shadow_steps" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$predictive_probe_name" \
        --num-shards "$predictive_num_shards" \
        --num-samples "$predictive_shadow_samples" \
        --shadow-model-path "$predictive_shadow_model_path" \
        --per-cluster-quota "$predictive_per_cluster_quota" \
        --total-budget "$retention_size" \
        --output-path "$retention_path" \
        --report-path "$retention_report_path" \
        --remove-result-files

    local selected_retention_count
    selected_retention_count=$(count_json_samples "$retention_path")
    if [[ "$selected_retention_count" -ne "$retention_size" ]]; then
        echo "Predictive retention size mismatch: $selected_retention_count/$retention_size" >&2
        exit 1
    fi

    echo "Predictive retention complete: retention=$selected_retention_count; positive skill routing is deferred to the realized formal Solver post-score"
}



if [[ "$reuse_prepared_solver_data" == "1" ]]; then
    echo "Reusing prepared solver data; skipping question generation, frozen-solver filtering, and pool rebuilding."
    for required_path in "$verified_path" "$skill_verified_path" "$explore_verified_path" "$solver_pool_path"; do
        if [[ ! -s "$required_path" ]]; then
            echo "Prepared solver-data file is missing or empty: $required_path" >&2
            exit 1
        fi
    done
    prepared_dataset_path="${STORAGE_PATH}/datasets/${experiment_name}/train"
    if [[ ! -d "$prepared_dataset_path" ]]; then
        echo "Prepared local solver dataset is missing: $prepared_dataset_path" >&2
        exit 1
    fi
    if [[ "$router_mode" == "stackelberg" ]]; then
        if [[ ! -s "$stackelberg_plan_path" || ! -s "$stackelberg_report_path" ]]; then
            echo "Prepared Stackelberg plan/report is missing; refusing an incoherent resume." >&2
            exit 1
        fi
        if ! python3 -c 'import json, sys; plan=json.load(open(sys.argv[1], encoding="utf-8")); assert plan.get("selection_status") == "pending_formal_training" and isinstance(plan.get("pending_router_state"), dict)' "$stackelberg_plan_path"; then
            echo "Prepared Stackelberg plan is not pending the same formal training commit." >&2
            exit 1
        fi
    elif [[ "$router_mode" == "stackelberg_marginal" ]]; then
        if [[ ! -s "$marginal_plan_path" || ! -s "$marginal_report_path" || ! -s "$marginal_distribution_path" ]]; then
            echo "Prepared marginal Stackelberg plan/report/distribution is missing; refusing an incoherent resume." >&2
            exit 1
        fi
        if ! python3 -c 'import json, sys; plan=json.load(open(sys.argv[1], encoding="utf-8")); assert plan.get("mode") == "stackelberg_marginal_utility" and plan.get("selection_status") == "pending_formal_training" and isinstance(plan.get("pending_router_state"), dict)' "$marginal_plan_path"; then
            echo "Prepared marginal Stackelberg plan is not pending the same formal training commit." >&2
            exit 1
        fi
    fi
    if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
        if [[ -s "$lookahead_manifest_path" ]] && compgen -G "${STORAGE_PATH}/generated_question/${lookahead_probe_name}_*.json" >/dev/null; then
            lookahead_probe_ready=1
            echo "Reusing prepared Lookahead manifest and probe shards."
        else
            echo "Prepared Lookahead probes are incomplete; post-training router update will be skipped." >&2
        fi
    fi
else
if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
    echo "Fixed solver dataset size enabled: target=$solver_dataset_target, max_attempts=$solver_dataset_max_attempts"
    if [[ "${SKILL_SP_CONTINUE_ACQUISITION:-0}" != "1" ]]; then
    rm -f "$verified_path"
    rm -f "$skill_verified_path"
    rm -f "$explore_verified_path"
    rm -f "$explore_induction_path"
    fi
fi
if [[ "$refinement_enabled" == "1" ]]; then
    if [[ "${SKILL_SP_CONTINUE_ACQUISITION:-0}" != "1" ]]; then rm -f "$refinement_evidence_output"; fi
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "$skill_dataset_target" -le 0 ]]; then
    echo "Skipping skill-guided solver data collection because skill target is $skill_dataset_target."
else
    attempt=${SKILL_SP_SKILL_START_ATTEMPT:-1}
    while true; do
        if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
            candidate_name="${experiment_name}_skill_supplement_${attempt}"
            upload_extra_args=(--merge_filtered_output --target_size "$skill_collection_target" --preserve_over_target)
            echo "Generating skill-guided questions (attempt $attempt/$solver_dataset_max_attempts)"
        else
            candidate_name="${experiment_name}_skill"
            upload_extra_args=()
            echo "Generating skill-guided questions"
        fi

        marginal_generation_args=()
        if [[ "$router_mode" == "stackelberg_marginal" && "$attempt" -gt 1 && -s "$skill_verified_path" ]]; then
            python3 -m skill_library.stackelberg_marginal support-plan \
                --skill-pool "$skill_verified_path" \
                --library-path "$SKILL_SP_LIBRARY_PATH" \
                --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
                --output-path "$marginal_support_plan_path" \
                --iteration "$current_iteration" \
                --full-skill-target "$skill_dataset_target" \
                --pilot-size "$stackelberg_pilot_size" \
                --skill-ratio "$stackelberg_pilot_skill_ratio" \
                --rho "$marginal_rho" \
                --eta "$marginal_eta" \
                --utility-clip "$marginal_utility_clip" \
                --min-probability "$marginal_min_probability" \
                --probe-count "$stackelberg_probe_count" \
                --support-reserve-per-skill "$marginal_support_reserve_per_skill"
            marginal_support_deficit=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1], encoding=\"utf-8\"))[\"total_deficit\"]))" "$marginal_support_plan_path")
            if [[ "$marginal_support_deficit" -gt 0 ]]; then
                marginal_generation_args=(--skill_distribution_path "$marginal_support_plan_path")
                echo "Targeting rare-skill support deficit: $marginal_support_deficit records"
            fi
        fi

        python3 full_run_audit.py phase --phase "generate_skill_s${next_iteration}_attempt${attempt}"
        SKILL_SP_GENERATION_SEED_BASE="$(generation_seed_for_batch 100000 "$attempt")" \
        bash question_generate/question_generate.bash \
            "$questioner_model_path" \
            "$solver_generate_samples_per_shard" \
            "$candidate_name" \
            --max_tokens "$generate_max_tokens" \
            --temperature "$question_generate_temperature" \
            --top_p "$question_generate_top_p" \
            --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
            --iteration "$current_iteration" \
            "${marginal_generation_args[@]}" \
            "${refinement_extra_args[@]}"

        python3 full_run_audit.py phase --phase "probe_skill_s${next_iteration}_attempt${attempt}"
        echo "Evaluating skill-guided generated questions with frozen solver (paper_protocol=$paper_protocol)"
        bash question_evaluate/evaluate.sh \
            "$solver_model_path" \
            "$candidate_name" \
            --max_tokens "$evaluate_max_tokens" \
            "${skill_solver_prompt_args[@]}" \
            --num_samples "$solver_probe_samples"

        harvest_predictive_results "$candidate_name" majority
        echo "Preparing skill-guided consistency-verified local dataset"
        python3 question_evaluate/upload.py \
            --dataset_name "${experiment_name}_skill_stage" \
            --max_score 0.75 \
            --min_score 0.25 \
            --experiment_name "$candidate_name" \
            --score_key p_hat \
            --answer_source majority \
            --require_consistency \
            --require_unique_majority \
            --reject_perfect_majority \
            "${skill_filter_args[@]}" \
            --filtered_output "$skill_verified_path" \
            --update_skill_stats \
            --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
            --iteration "$current_iteration" \
            --prune_easy_skills \
            --easy_skill_min_attempts "${SKILL_SP_EASY_SKILL_MIN_ATTEMPTS:-8}" \
            --easy_skill_avg_p_hat_threshold "${SKILL_SP_EASY_SKILL_AVG_PHAT_THRESHOLD:-0.75}" \
            --easy_skill_too_easy_rate_threshold "${SKILL_SP_EASY_SKILL_TOO_EASY_RATE_THRESHOLD:-0.6}" \
            --retired_skill_output "$retired_skill_output" \
            --cumulative_output "$skill_solver_pool_path" \
            --removed_problem_output "$removed_problem_output" \
            --data_source skill \
            --log_wandb \
            "${refinement_extra_args[@]}" \
            "${upload_extra_args[@]}"

        if [[ "$require_fixed_solver_dataset" -ne 1 ]]; then
            break
        fi

        current_count=$(count_json_samples "$skill_verified_path")
        marginal_support_deficit=0
        if [[ "$router_mode" == "stackelberg_marginal" ]]; then
            python3 -m skill_library.stackelberg_marginal support-plan \
                --skill-pool "$skill_verified_path" \
                --library-path "$SKILL_SP_LIBRARY_PATH" \
                --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
                --output-path "$marginal_support_plan_path" \
                --iteration "$current_iteration" \
                --full-skill-target "$skill_dataset_target" \
                --pilot-size "$stackelberg_pilot_size" \
                --skill-ratio "$stackelberg_pilot_skill_ratio" \
                --rho "$marginal_rho" \
                --eta "$marginal_eta" \
                --utility-clip "$marginal_utility_clip" \
                --min-probability "$marginal_min_probability" \
                --probe-count "$stackelberg_probe_count" \
                --support-reserve-per-skill "$marginal_support_reserve_per_skill"
            marginal_support_deficit=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1], encoding=\"utf-8\"))[\"total_deficit\"]))" "$marginal_support_plan_path")
        fi
        echo "Verified skill-guided solver training samples: $current_count/$skill_collection_target; support_deficit=$marginal_support_deficit"
        if [[ "$current_count" -ge "$skill_collection_target" && "$marginal_support_deficit" -eq 0 ]]; then
            break
        fi

        if [[ "$attempt" -ge "$solver_dataset_max_attempts" ]]; then
            if [[ "$marginal_require_full_support" == "1" && "$marginal_support_deficit" -gt 0 ]]; then
                echo "Rare-skill support remains short by $marginal_support_deficit records after $attempt attempts; refusing a coverage-reducing run." >&2
                exit 1
            fi
            echo "Warning: collected $current_count/$skill_collection_target samples with support_deficit=$marginal_support_deficit after $attempt attempts; continuing with current dataset." >&2
            break
        fi

        attempt=$((attempt + 1))
    done
fi
if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
    skill_candidate_count=$(count_json_samples "$skill_verified_path")
    if [[ "$skill_candidate_count" -le 0 ]]; then
        echo "Warning: no skill-guided records are available for lookahead probes; router update will be skipped." >&2
    else
        lookahead_holdout_args=()
        if [[ "$lookahead_holdout" == "1" ]]; then
            lookahead_holdout_args=(--remaining-output "$skill_verified_path" --remove-from "$skill_solver_pool_path")
        fi
        echo "Preparing balanced lookahead probes from $skill_candidate_count skill records"
        python3 -m skill_library.lookahead prepare \
            --records "$skill_verified_path" \
            --library-path "$SKILL_SP_LIBRARY_PATH" \
            --storage-path "$STORAGE_PATH" \
            --save-name "$lookahead_probe_name" \
            --manifest-path "$lookahead_manifest_path" \
            --iteration "$current_iteration" \
            --probes-per-skill "$lookahead_probes_per_skill" \
            --max-skills "$lookahead_max_skills" \
            --semantic-gate "$lookahead_semantic_gate" \
            --num-shards "$lookahead_num_shards" \
            --seed "${SKILL_SP_LOOKAHEAD_SEED:-1}" \
            "${lookahead_holdout_args[@]}"
        lookahead_probe_count=$(count_json_samples "$lookahead_manifest_path")
        if [[ "$lookahead_probe_count" -gt 0 ]]; then
            lookahead_probe_ready=1
            echo "Prepared $lookahead_probe_count held-out lookahead probes."
        else
            echo "Warning: no valid per-skill lookahead probes were prepared; router update will be skipped." >&2
        fi
    fi
elif [[ "$router_mode" == "myopic" ]]; then
    echo "Updating myopic KL-mirror skill router"
    python3 -m skill_library.lookahead update-myopic \
        --library-path "$SKILL_SP_LIBRARY_PATH" \
        --iteration "$next_iteration" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --report-path "$myopic_report_path"
fi


if [[ "$require_fixed_solver_dataset" -eq 1 && "$explore_dataset_target" -le 0 ]]; then
    echo "Skipping explore solver data collection because explore target is $explore_dataset_target."
else
    attempt=${SKILL_SP_EXPLORE_START_ATTEMPT:-1}
    while true; do
        if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
            candidate_name="${experiment_name}_explore_supplement_${attempt}"
            upload_extra_args=(--merge_filtered_output --target_size "$explore_dataset_target" --preserve_over_target)
            echo "Generating explore questions without skill (attempt $attempt/$explore_dataset_max_attempts)"
        else
            candidate_name="${experiment_name}_explore"
            upload_extra_args=()
            echo "Generating explore questions without skill"
        fi

        python3 full_run_audit.py phase --phase "generate_explore_s${next_iteration}_attempt${attempt}"
        SKILL_SP_GENERATION_SEED_BASE="$(generation_seed_for_batch 200000 "$attempt")" \
        SKILL_SP_ENABLED=0 bash question_generate/question_generate.bash \
            "$explore_questioner_model_path" \
            "$explore_generate_samples_per_shard" \
            "$candidate_name" \
            --max_tokens "$generate_max_tokens" \
            --temperature "$question_generate_temperature" \
            --top_p "$question_generate_top_p"

        python3 full_run_audit.py phase --phase "probe_explore_s${next_iteration}_attempt${attempt}"
        echo "Evaluating explore generated questions with no-skill frozen solver"
        bash question_evaluate/evaluate.sh \
            "$solver_model_path" \
            "$candidate_name" \
            --max_tokens "$evaluate_max_tokens" \
            --num_samples "$solver_probe_samples"

        harvest_predictive_results "$candidate_name" reference
        echo "Preparing explore consistency-verified local dataset"
        python3 question_evaluate/upload.py \
            --dataset_name "${experiment_name}_explore_stage" \
            --max_score 0.75 \
            --min_score 0.25 \
            --experiment_name "$candidate_name" \
            --score_key p_hat \
            --answer_source reference \
            --require_consistency \
            --require_unique_majority \
            --filtered_output "$explore_verified_path" \
            --cumulative_output "$explore_solver_pool_path" \
            --removed_problem_output "$removed_problem_output" \
            --data_source explore \
            --log_wandb \
            "${upload_extra_args[@]}"

        if [[ "$require_fixed_solver_dataset" -ne 1 ]]; then
            break
        fi

        current_count=$(count_json_samples "$explore_verified_path")
        echo "Verified explore solver training samples: $current_count/$explore_dataset_target"
        if [[ "$current_count" -ge "$explore_dataset_target" ]]; then
            break
        fi

        if [[ "$attempt" -ge "$explore_dataset_max_attempts" ]]; then
            echo "Warning: only collected $current_count/$explore_dataset_target explore solver training samples after $attempt attempts; continuing to the fixed-dataset safety check." >&2
            break
        fi

        attempt=$((attempt + 1))
    done
fi

if [[ "$router_mode" == "stackelberg" ]]; then
    stackelberg_round_seed=$((stackelberg_seed + current_iteration * 104729))
    echo "Preparing black-box Stackelberg candidate curricula"
    python3 -m skill_library.stackelberg prepare \
        --skill-pool "$skill_verified_path" \
        --explore-pool "$explore_verified_path" \
        --library-path "$SKILL_SP_LIBRARY_PATH" \
        --storage-path "$STORAGE_PATH" \
        --plan-path "$stackelberg_plan_path" \
        --probe-bank-path "$stackelberg_probe_bank_path" \
        --probe-save-name "$stackelberg_probe_name" \
        --pilot-prefix "$stackelberg_pilot_prefix" \
        --iteration "$current_iteration" \
        --candidates "$stackelberg_candidates" \
        --pilot-size "$stackelberg_pilot_size" \
        --skill-ratio "$stackelberg_pilot_skill_ratio" \
        --full-skill-target "$skill_dataset_target" \
        --probe-count "$stackelberg_probe_count" \
        --min-probes "$stackelberg_min_probes" \
        --num-shards "$stackelberg_num_shards" \
        --prior-mix "$stackelberg_prior_mix" \
        --max-kl "$stackelberg_max_kl" \
        --seed "$stackelberg_round_seed" \
        --pilot-train-steps "$stackelberg_pilot_steps" \
        --pilot-rollout-batch-size "$stackelberg_pilot_size" \
        --pilot-train-group-target "$stackelberg_pilot_target_groups" \
        --pilot-rollout-n "$solver_rollout_n" \
        --pilot-actor-global-batch-size "$stackelberg_actor_global_batch_size" \
        --full-train-steps "$solver_max_steps" \
        --full-rollout-batch-size "$dynamic_target_groups" \
        --full-rollout-n "$solver_rollout_n" \
        --full-actor-global-batch-size "$stackelberg_actor_global_batch_size"

    record_stackelberg_evaluation "current" "$solver_model_path"

    stackelberg_candidate_listing=$(python3 -m skill_library.stackelberg list-candidates \
        --plan-path "$stackelberg_plan_path")
    while IFS=$'\t' read -r candidate_id pilot_experiment; do
        if [[ -z "$candidate_id" || -z "$pilot_experiment" ]]; then
            echo "Invalid Stackelberg candidate listing entry." >&2
            exit 1
        fi
        train_stackelberg_pilot "$pilot_experiment"
        pilot_model_path="${STORAGE_PATH}/models/${pilot_experiment}/global_step_${stackelberg_pilot_steps}/actor/huggingface"
        record_stackelberg_evaluation "$candidate_id" "$pilot_model_path"
        python3 -m skill_library.stackelberg cleanup-pilot \
            --storage-path "$STORAGE_PATH" \
            --experiment-name "$pilot_experiment"
    done <<< "$stackelberg_candidate_listing"

    echo "Selecting the full-round curriculum from observed follower responses"
    python3 -m skill_library.stackelberg select \
        --plan-path "$stackelberg_plan_path" \
        --skill-output "$skill_verified_path" \
        --avoid-pool "$explore_verified_path" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --report-path "$stackelberg_report_path" \
        --retention-lambda "$stackelberg_retention_lambda" \
        --kl-beta "$stackelberg_kl_beta" \
        --min-improvement "$stackelberg_min_improvement" \
        --bootstrap-samples "$stackelberg_bootstrap_samples" \
        --confidence-level "$stackelberg_confidence_level" \
        --seed "$((stackelberg_round_seed + 7919))"

    selected_skill_count=$(count_json_samples "$skill_verified_path")
    if [[ "$selected_skill_count" -ne "$skill_dataset_target" ]]; then
        echo "Stackelberg selected $selected_skill_count/$skill_dataset_target skill samples; refusing to change the formal Skill-SP mix." >&2
        exit 1
    fi
    echo "Stackelberg selected exactly $selected_skill_count skill samples; formal training remains ${skill_dataset_target}+${explore_dataset_target}."
elif [[ "$router_mode" == "stackelberg_marginal" ]]; then
    stackelberg_round_seed=$((stackelberg_seed + current_iteration * 104729))
    echo "Preparing baseline and marginal skill-intervention curricula"
    python3 -m skill_library.stackelberg_marginal prepare \
        --skill-pool "$skill_verified_path" \
        --explore-pool "$explore_verified_path" \
        --library-path "$SKILL_SP_LIBRARY_PATH" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --storage-path "$STORAGE_PATH" \
        --plan-path "$marginal_plan_path" \
        --probe-bank-path "$marginal_probe_bank_path" \
        --probe-save-name "$marginal_probe_name" \
        --pilot-prefix "$marginal_pilot_prefix" \
        --iteration "$current_iteration" \
        --pilot-size "$stackelberg_pilot_size" \
        --skill-ratio "$stackelberg_pilot_skill_ratio" \
        --full-skill-target "$skill_dataset_target" \
        --probe-count "$stackelberg_probe_count" \
        --min-probes "$stackelberg_min_probes" \
        --num-shards "$stackelberg_num_shards" \
        --rho "$marginal_rho" \
        --max-pilots "$marginal_max_pilots" \
        --max-distribution-tv "$marginal_max_distribution_tv" \
        --seed "$stackelberg_round_seed" \
        --pilot-train-steps "$stackelberg_pilot_steps" \
        --pilot-rollout-batch-size "$stackelberg_pilot_size" \
        --pilot-train-group-target "$stackelberg_pilot_target_groups" \
        --pilot-rollout-n "$solver_rollout_n" \
        --pilot-actor-global-batch-size "$stackelberg_actor_global_batch_size" \
        --full-train-steps "$solver_max_steps" \
        --full-rollout-batch-size "$dynamic_target_groups" \
        --full-rollout-n "$solver_rollout_n" \
        --full-actor-global-batch-size "$stackelberg_actor_global_batch_size"

    record_marginal_evaluation "pre" "$solver_model_path"

    marginal_pilot_listing=$(python3 -m skill_library.stackelberg_marginal list-pilots \
        --plan-path "$marginal_plan_path")
    while IFS=$'\t' read -r evaluation_id pilot_experiment; do
        if [[ -z "$evaluation_id" || -z "$pilot_experiment" ]]; then
            echo "Invalid marginal Stackelberg pilot listing entry." >&2
            exit 1
        fi
        train_stackelberg_pilot "$pilot_experiment"
        pilot_model_path="${STORAGE_PATH}/models/${pilot_experiment}/global_step_${stackelberg_pilot_steps}/actor/huggingface"
        record_marginal_evaluation "$evaluation_id" "$pilot_model_path"
        python3 -m skill_library.stackelberg_marginal cleanup-pilot \
            --storage-path "$STORAGE_PATH" \
            --experiment-name "$pilot_experiment"
    done <<< "$marginal_pilot_listing"

    marginal_confidence_args=()
    if [[ "$marginal_confidence_gate" == "0" ]]; then
        marginal_confidence_args=(--disable-confidence-gate)
    fi
    echo "Estimating marginal utilities and applying the closed-form KL update"
    python3 -m skill_library.stackelberg_marginal finalize \
        --plan-path "$marginal_plan_path" \
        --skill-output "$skill_verified_path" \
        --avoid-pool "$explore_verified_path" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --report-path "$marginal_report_path" \
        --distribution-path "$marginal_distribution_path" \
        --eta "$marginal_eta" \
        --utility-clip "$marginal_utility_clip" \
        --utility-shrinkage "$marginal_utility_shrinkage" \
        --min-probability "$marginal_min_probability" \
        --regression-lambda "$marginal_regression_lambda" \
        --bootstrap-samples "$stackelberg_bootstrap_samples" \
        --confidence-level "$stackelberg_confidence_level" \
        --seed "$((stackelberg_round_seed + 7919))" \
        "${marginal_confidence_args[@]}"

    selected_skill_count=$(count_json_samples "$skill_verified_path")
    if [[ "$selected_skill_count" -ne "$skill_dataset_target" ]]; then
        echo "Marginal Stackelberg selected $selected_skill_count/$skill_dataset_target skill samples; refusing to change the formal Skill-SP mix." >&2
        exit 1
    fi
    echo "Marginal Stackelberg selected exactly $selected_skill_count skill samples; formal training remains ${skill_dataset_target}+${explore_dataset_target}."
fi

mixed_target_size="$solver_dataset_target"
mixed_skill_ratio="$solver_skill_data_ratio"
mixed_explore_ratio="$solver_explore_data_ratio"
if [[ "$paper_relaxed_balanced_pool" == "1" ]]; then
    available_skill_count=$(count_json_samples "$skill_verified_path")
    available_explore_count=$(count_json_samples "$explore_verified_path")
    balanced_per_source="$available_skill_count"
    if [[ "$available_explore_count" -lt "$balanced_per_source" ]]; then
        balanced_per_source="$available_explore_count"
    fi
    if [[ "$skill_dataset_target" -lt "$balanced_per_source" ]]; then
        balanced_per_source="$skill_dataset_target"
    fi
    if [[ "$explore_dataset_target" -lt "$balanced_per_source" ]]; then
        balanced_per_source="$explore_dataset_target"
    fi
    if [[ "$balanced_per_source" -le 0 ]]; then
        echo "Balanced paper pool has no usable pair: skill=$available_skill_count explore=$available_explore_count" >&2
        exit 1
    fi
    mixed_target_size=$((2 * balanced_per_source))
    mixed_skill_ratio=1
    mixed_explore_ratio=1
    echo "Relaxed paper pool: selecting exact 1:1 mix with $balanced_per_source records per source (total=$mixed_target_size)."
fi

frontier_support_args=()
if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
    frontier_support_args=(
        --min-signal-mean "${SKILL_SP_MIN_FRONTIER_SUPPORT_MEAN:-0.0}"
        --min-skill-signal-mean "${SKILL_SP_MIN_SKILL_FRONTIER_SUPPORT_MEAN:-0.0}"
        --min-explore-signal-mean "${SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN:-0.0}"
        --min-skill-record-signal "${SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT:-0.0}"
        --frontier-report "$frontier_support_report_path"
    )
fi
echo "Building mixed solver pool"
if ! python3 question_evaluate/mix_solver_pools.py \
    --dataset_name "$experiment_name" \
    --skill_pool "$skill_verified_path" \
    --explore_pool "$explore_verified_path" \
    --output_pool "$solver_pool_path" \
    --filtered_output "$verified_path" \
    --removed_problem_output "$removed_problem_output" \
    --target_size "$mixed_target_size" \
    --skill_ratio "$mixed_skill_ratio" \
    --explore_ratio "$mixed_explore_ratio" \
    "${frontier_support_args[@]}"; then
    frontier_gate_rejected=0
    fallback_used=0
    if [[ -s "$frontier_support_report_path" ]] && python3 -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("accepted") is False else 1)' "$frontier_support_report_path"; then
        frontier_gate_rejected=1
    fi
    if [[ "$frontier_gate_rejected" == "1" && "$exploration_fallback_enabled" == "1" && "$explore_dataset_target" -gt 0 && ( "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ) ]]; then
        restore_round_skill_state
        fallback_explore_count=$(count_json_samples "$explore_verified_path")
        if [[ "$fallback_explore_count" -lt "$explore_dataset_target" ]]; then
            write_accepted_model_marker "$solver_model_path"
            echo "Exploration fallback has only $fallback_explore_count/$explore_dataset_target records; retaining current Solver: $solver_model_path" >&2
            echo "Skill-guided solver training finished (rollback: frontier gate; fallback unavailable)."
            exit 0
        fi
        fallback_frontier_args=(
            --min-signal-mean "${SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN:-0.0}"
            --min-skill-signal-mean "0.0"
            --min-explore-signal-mean "${SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN:-0.0}"
            --frontier-report "$exploration_fallback_report_path"
        )
        echo "Mixed solver pool failed frontier-support gate; switching to exploration-only fallback ($fallback_explore_count records)." >&2
        if python3 question_evaluate/mix_solver_pools.py \
            --dataset_name "$experiment_name" \
            --skill_pool "$skill_verified_path" \
            --explore_pool "$explore_verified_path" \
            --output_pool "$solver_pool_path" \
            --filtered_output "$verified_path" \
            --removed_problem_output "$removed_problem_output" \
            --target_size "$explore_dataset_target" \
            --skill_ratio 0 \
            --explore_ratio 1 \
            "${fallback_frontier_args[@]}"; then
            fallback_pool_count=$(count_solver_pool_samples)
            if [[ "$fallback_pool_count" -lt "$dynamic_target_groups" ]]; then
                write_accepted_model_marker "$solver_model_path"
                echo "Exploration fallback produced only $fallback_pool_count samples, below dynamic target $dynamic_target_groups; retaining current Solver." >&2
                echo "Skill-guided solver training finished (rollback: frontier gate; fallback too small)."
                exit 0
            fi
            fallback_used=1
            echo "Exploration-only fallback accepted: pool=$fallback_pool_count; continuing Solver training." >&2
        else
            write_accepted_model_marker "$solver_model_path"
            echo "Exploration-only fallback failed its own frontier-support gate; retaining current Solver: $solver_model_path" >&2
            echo "Skill-guided solver training finished (rollback: frontier gate; fallback rejected)."
            exit 0
        fi
    fi
    if [[ "$fallback_used" == "1" ]]; then
        echo "Exploration-only fallback accepted; continuing candidate Solver training." >&2
    elif [[ "$frontier_gate_rejected" == "1" ]]; then
        restore_round_skill_state
        write_accepted_model_marker "$solver_model_path"
        echo "Skipping candidate Solver because its training pool failed the frontier-support gate." >&2
        echo "Skill-guided solver training finished (rollback: frontier-support gate)."
        exit 0
    else
        restore_round_skill_state
        echo "Mixed-pool construction failed for a reason other than the configured frontier gate." >&2
        exit 1
    fi
fi
fi

if [[ "$paper_relaxed_balanced_pool" == "1" ]]; then
    balanced_pool_counts=$(python3 -c 'import json,sys; from collections import Counter; records=json.load(open(sys.argv[1], encoding="utf-8")); counts=Counter(str(x.get("data_source") or "") for x in records); print(counts["skill"], counts["explore"], len(records)-counts["skill"]-counts["explore"])' "$solver_pool_path")
    read -r balanced_skill_count balanced_explore_count balanced_other_count <<< "$balanced_pool_counts"
    if [[ "$balanced_skill_count" -le 0 || "$balanced_skill_count" -ne "$balanced_explore_count" || "$balanced_other_count" -ne 0 ]]; then
        echo "Balanced pool audit failed: skill=$balanced_skill_count explore=$balanced_explore_count other=$balanced_other_count" >&2
        exit 1
    fi
    echo "BALANCED_POOL_AUDIT=pass skill=$balanced_skill_count explore=$balanced_explore_count"
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "${SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET:-0}" == "0" ]]; then
    skill_final_count=$(count_json_samples "$skill_verified_path")
    explore_final_count=$(count_json_samples "$explore_verified_path")

    if [[ "$skill_dataset_target" -gt 0 && "$skill_final_count" -lt "$skill_dataset_target" ]]; then
        echo "Only collected $skill_final_count/$skill_dataset_target skill-guided solver training samples; aborting before trainer startup." >&2
        echo "Inspect questioner contract metrics and generated samples, or set SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=1 for an explicit debugging run." >&2
        exit 1
    fi
    if [[ "$explore_dataset_target" -gt 0 && "$explore_final_count" -lt "$explore_dataset_target" ]]; then
        echo "Only collected $explore_final_count/$explore_dataset_target explore solver training samples; aborting before trainer startup." >&2
        echo "Inspect questioner contract metrics and generated samples, or set SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=1 for an explicit debugging run." >&2
        exit 1
    fi
fi

solver_pool_count=$(count_solver_pool_samples)
if [[ "$solver_pool_count" -le 0 ]]; then
    echo "No solver training samples are available in $solver_pool_path; aborting before trainer startup." >&2
    exit 1
fi
if [[ "$solver_pool_count" -lt "$SKILL_SP_DYNAMIC_TARGET_GROUPS" ]]; then
    echo "Only $solver_pool_count solver training samples are available in $solver_pool_path, fewer than dynamic target groups $SKILL_SP_DYNAMIC_TARGET_GROUPS; aborting before trainer startup." >&2
    exit 1
fi
echo "Solver training pool samples available: $solver_pool_count"

if [[ "$router_mode" == "stackelberg" || "$router_mode" == "stackelberg_marginal" ]]; then
    # Keep this validation as a single Python command. The previous nested
    # heredoc/command-substitution form was vulnerable to an in-flight script
    # replacement and produced a misleading `unexpected token '('` at the
    # end of an otherwise successful pool build.
    mixed_pool_counts=$(python3 -c 'import json, sys; from collections import Counter; records = json.load(open(sys.argv[1], encoding="utf-8")); counts = Counter(str(record.get("data_source") or "") for record in records); print(counts["skill"], counts["explore"], len(records) - counts["skill"] - counts["explore"])' "$solver_pool_path")
    read -r mixed_skill_count mixed_explore_count mixed_other_count <<< "$mixed_pool_counts"
    if [[ "$solver_pool_count" -ne "$solver_dataset_target" || "$mixed_skill_count" -ne "$skill_dataset_target" || "$mixed_explore_count" -ne "$explore_dataset_target" || "$mixed_other_count" -ne 0 ]]; then
        echo "Stackelberg formal pool violates the fixed Skill-SP mix: total=$solver_pool_count/$solver_dataset_target skill=$mixed_skill_count/$skill_dataset_target explore=$mixed_explore_count/$explore_dataset_target other=$mixed_other_count" >&2
        exit 1
    fi
    echo "Verified exact Stackelberg formal pool: total=$solver_pool_count skill=$mixed_skill_count explore=$mixed_explore_count"
fi

if [[ ( "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ) && "$lookahead_probe_ready" -eq 1 ]]; then
    if python3 -m skill_library.lookahead verify-pre --manifest-path "$lookahead_manifest_path" >/dev/null 2>&1; then
        echo "Reusing verified independent frozen-solver pre-rescore."
    else
        echo "Independently rescoring held-out probes with the frozen pre-training solver ($lookahead_num_shards vLLM shards)"
        SKILL_SP_EVALUATE_NUM_SHARDS="$lookahead_num_shards" bash question_evaluate/evaluate.sh \
            "$solver_model_path" \
            "$lookahead_probe_name" \
            --max_tokens "$evaluate_max_tokens" \
            "${lookahead_solver_prompt_args[@]}" \
            --num_samples "$lookahead_probe_samples" \
            --keep_input_file
        python3 -m skill_library.lookahead record-pre \
            --manifest-path "$lookahead_manifest_path" \
            --storage-path "$STORAGE_PATH" \
            --save-name "$lookahead_probe_name" \
            --num-shards "$lookahead_num_shards" \
            --num-samples "$lookahead_probe_samples" \
            --model-path "$solver_model_path" \
            --remove-result-files
    fi
    python3 -m skill_library.lookahead verify-pre --manifest-path "$lookahead_manifest_path"
fi

run_predictive_signed_lookahead

if [[ "$solver_cagrad_enabled" == "1" && "$retention_mode" == "qer_once" ]]; then
    if [[ ! -s "$SKILL_SP_FIXED_BANK_PATH" ]]; then
        if [[ "$current_iteration" != "0" ]]; then echo "Initial fixed bank missing after S1" >&2; exit 1; fi
        bash scripts/maintain_qer_retention.sh "$questioner_model_path" "$solver_model_path" "$SKILL_SP_FIXED_BANK_PATH" 1 "$retention_size" "" "$solver_pool_path"
    fi
    python3 -m skill_library.fixed_bank --bank "$SKILL_SP_FIXED_BANK_PATH" --output "$retention_path" --plastic "$solver_pool_path" --round "$((current_iteration + 1))"
elif [[ "$solver_cagrad_enabled" == "1" && "$retention_mode" == "qer_maintained" ]]; then
        previous_qer_bank="${STORAGE_PATH}/skill_library/qer_retention_previous.json"
        previous_qer_args=""
        if [[ -s "$previous_qer_bank" ]]; then previous_qer_args="$previous_qer_bank"; fi
        if [[ "$retention_mode" == "qer_once" && -n "$previous_qer_args" ]]; then
            python -m skill_library.qer_retention check --input "$previous_qer_args" --size "$retention_size" --api-bank "$api_bank_data_dir" --plastic-pool "$solver_pool_path"
            cp "$previous_qer_args" "$retention_path"
            python -c 'import json,sys; from collections import Counter; records=json.load(open(sys.argv[1])); json.dump({"mode":"qer_once", "size":len(records),"family_counts":dict(Counter(r["capability"] for r in records)),"retained_previous":len(records),"newly_admitted":0},open(sys.argv[2],"w"),indent=2)' "$retention_path" "$retention_report_path"
        else
            bash scripts/maintain_qer_retention.sh "$questioner_model_path" "$solver_model_path" "$retention_path" "$((current_iteration + 1))" "$retention_size" "$previous_qer_args" "$solver_pool_path"
            cp "${retention_path}.report.json" "$retention_report_path"
        fi
fi

python3 full_run_audit.py freeze --round "$((current_iteration + 1))" --name "$experiment_name" --parent "$solver_model_path" --qer "$questioner_model_path" --bank "$retention_path"
python3 full_run_audit.py phase --phase "train_s$((current_iteration + 1))"
echo "Training solver"
print_trainer_extra_args
prepare_local_removed_problem_log
solver_actor_batch_arg=()
if [[ -n "$solver_actor_global_batch_size" ]]; then
    solver_actor_batch_arg=("worker.actor.global_batch_size=$solver_actor_global_batch_size")
fi
solver_load_checkpoint_arg=()
if [[ -n "$solver_load_checkpoint_path" ]]; then
    solver_load_checkpoint_arg=("trainer.load_checkpoint_path=$solver_load_checkpoint_path")
fi
solver_cagrad_args=()
solver_method=${SKILL_SP_SOLVER_GRADIENT_METHOD:-cagrad}
solver_reward_function=${SKILL_SP_SOLVER_REWARD_FUNCTION:-./examples/reward_function/tool_call.py:compute_score}
solver_disable_kl=${SKILL_SP_SOLVER_DISABLE_KL:-false}
if [[ "$solver_cagrad_enabled" == "1" ]]; then
    solver_cagrad_args=(
        "data.retention_files=$retention_path"
        "data.retention_batch_size=$retention_batch_size"
        "algorithm.enable_solver_cagrad=true"
        "algorithm.cagrad_conflict_aversion=$cagrad_conflict_aversion"
        "algorithm.cagrad_stable_loss_coef=$cagrad_stable_loss_coef"
        "algorithm.cagrad_rescale=$cagrad_rescale"
        "algorithm.cagrad_normalize_gradients=$cagrad_normalize_gradients"
        "algorithm.solver_gradient_method=$solver_method"
    )
fi
solver_train_dataset_path="${STORAGE_PATH}/datasets/${experiment_name}"
solver_val_dataset_path="$solver_train_dataset_path"
python3 -m verl.trainer.main \
    config=examples/config.yaml \
    "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
    data.max_prompt_length="$max_prompt_length" \
    data.max_response_length="$max_response_length" \
    worker.actor.model.model_path="$solver_model_path" \
    trainer.experiment_name="$experiment_name" \
    trainer.save_checkpoint_path="${STORAGE_PATH}/models/${experiment_name}/" \
    data.train_files="${solver_train_dataset_path}@train" \
    data.val_files="${solver_val_dataset_path}@train" \
    data.rollout_batch_size="$SKILL_SP_DYNAMIC_TARGET_GROUPS" \
    data.shuffle=false \
    trainer.total_epochs=100 \
    trainer.max_steps="$solver_max_steps" \
    data.format_prompt=./examples/format_prompt/tool_call_solver.jinja \
    worker.reward.reward_function="$solver_reward_function" \
    algorithm.disable_kl="$solver_disable_kl" \
    worker.rollout.n="$solver_rollout_n" \
    trainer.val_freq="$solver_val_freq" \
    trainer.val_before_train="$solver_val_before_train" \
    trainer.save_freq="$solver_save_freq" \
    trainer.save_limit="$solver_save_limit" \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
    trainer.val_generations_to_log=${WANDB_GENERATIONS_TO_LOG:-16} \
    "${solver_cagrad_args[@]}" \
    "${solver_load_checkpoint_arg[@]}" \
    "${solver_actor_batch_arg[@]}"
sync_local_removed_problem_log
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"

python3 full_run_audit.py phase --phase "merge_s$((current_iteration + 1))"
echo "Merging solver model"
python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor"
merged_solver_model_path="${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor/huggingface"

if [[ ( "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ) && "$lookahead_probe_ready" -eq 1 ]]; then
    echo "Evaluating held-out skill probes with the updated solver ($lookahead_num_shards vLLM shards)"
    SKILL_SP_EVALUATE_NUM_SHARDS="$lookahead_num_shards" bash question_evaluate/evaluate.sh \
        "$merged_solver_model_path" \
        "$lookahead_probe_name" \
        --max_tokens "$evaluate_max_tokens" \
        "${lookahead_solver_prompt_args[@]}" \
        --num_samples "$lookahead_probe_samples"
    lookahead_update_args=()
    if [[ "$router_mode" == "lookahead_cagrad" ]]; then
        lookahead_update_args=(--aggressive-softmax)
        echo "Updating aggressive Lookahead router: q_i proportional to exp(beta * Delta_i)"
    else
        echo "Updating lookahead KL-mirror skill router"
    fi
    python3 -m skill_library.lookahead update-lookahead \
        --manifest-path "$lookahead_manifest_path" \
        --library-path "$SKILL_SP_LIBRARY_PATH" \
        --storage-path "$STORAGE_PATH" \
        --save-name "$lookahead_probe_name" \
        --num-shards "$lookahead_num_shards" \
        --iteration "$next_iteration" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --report-path "$lookahead_report_path" \
        --post-model-path "$merged_solver_model_path" \
        --post-score-role realized_post \
        --remove-result-files \
        "${lookahead_update_args[@]}"
    lookahead_model_accepted=$(python3 -c 'import json,sys; print(int(bool(json.load(open(sys.argv[1], encoding="utf-8")).get("model_accepted", False))))' "$lookahead_report_path")
fi
if [[ "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ]]; then
    if [[ "$lookahead_model_accepted" == "1" ]]; then
        write_accepted_model_marker "$merged_solver_model_path"
        round_state_rollback_enabled=0
        echo "Accepted candidate Solver and committed its router update."
    else
        restore_round_skill_state
        write_accepted_model_marker "$solver_model_path"
        echo "Rejected candidate Solver; future rounds will keep using: $solver_model_path" >&2
    fi
else
    write_accepted_model_marker "$merged_solver_model_path"
fi


echo "Running solver evaluation"
python3 full_run_audit.py phase --phase "eval_s$((current_iteration + 1))"
bash evaluation/evaluate.bash "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor/huggingface" "$SKILL_SP_BENCHMARK_MAX_TOKENS"
if [[ -n "${SKILL_SP_OUTPUT_DIR:-}" && -s "$SKILL_SP_OUTPUT_DIR/temperature1/REQUEST.json" ]]; then
    if ! python3 -m evaluation.temperature1_queue; then
        echo "Temperature1 comparison reported an error; see temperature1/ERROR.json." >&2
    fi
fi
if [[ ( "$router_mode" == "lookahead" || "$router_mode" == "lookahead_cagrad" ) && "$lookahead_model_accepted" != "1" ]]; then
    echo "Skipping skill induction/refinement for the rejected candidate Solver."
    echo "Skill-guided solver training finished (rollback: negative lookahead gain)."
    exit 0
fi

explore_induction_count=$(count_json_samples "$explore_verified_path")
if [[ "$run_induction" != "1" ]]; then
    echo "Skipping skill induction."
elif [[ "$explore_induction_count" -le 0 ]]; then
    echo "No newly accepted explore samples for skill induction; skill library unchanged."
else
    python3 - "$explore_verified_path" "$explore_induction_path" "$removed_problem_output" <<'PY'
import json
import os
import sys

input_path, output_path, removed_path = sys.argv[1], sys.argv[2], sys.argv[3]


def record_key(record):
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    return f"{system}\n\n{user}".strip()


removed = set()
if removed_path and os.path.exists(removed_path):
    with open(removed_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("problem_key") or "").strip() or record_key(item)
            if key:
                removed.add(key)
            raw_user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
            if raw_user:
                removed.add(raw_user)

with open(input_path, "r", encoding="utf-8") as f:
    records = json.load(f)
if not isinstance(records, list):
    records = []

filtered = [record for record in records if record_key(record) not in removed]
os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(filtered, f, indent=2, ensure_ascii=False)
    f.write("\n")

print(f"Filtered explore induction samples: {len(filtered)}/{len(records)} kept after removing {len(removed)} removed problem keys.")
PY
    explore_induction_count=$(count_json_samples "$explore_induction_path")
fi

if [[ "$explore_induction_count" -le 0 ]]; then
    echo "No explore samples remain for skill induction after removed-problem filtering; skill library unchanged."
else
    python3 full_run_audit.py phase --phase "evolve_s$((current_iteration + 1))"
    echo "Inducing new skills from $explore_induction_count newly accepted explore samples"
    CUDA_VISIBLE_DEVICES=${SKILL_SP_INDUCTION_GPU:-0} python3 -m tool_call.induce_skills \
        --model "$induction_model_path" \
        --input "$explore_induction_path" \
        --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
        --iteration "$next_iteration" \
        --min_new_skills "${SKILL_SP_MIN_NEW_SKILLS:-20}" \
        --candidate_batch_size "${SKILL_SP_INDUCTION_BATCH_SIZE:-50}" \
        --max_samples "${SKILL_SP_INDUCTION_MAX_SAMPLES:-0}" \
        --output_report "$induction_report"
fi

if [[ "$refinement_enabled" == "1" ]]; then
    if [[ ! -s "$refinement_evidence_output" ]]; then
        echo "No per-sample refinement evidence found; running package-only refinement review."
    fi
    refinement_model_path=${SKILL_SP_REFINEMENT_MODEL_PATH:-$induction_model_path}
    refinement_run_args=()
    if [[ "$refinement_apply" == "1" ]]; then
        refinement_run_args=(--apply)
    fi
    echo "Refining active skill packages with evidence path: $refinement_evidence_output"
    CUDA_VISIBLE_DEVICES=${SKILL_SP_REFINEMENT_GPU:-${SKILL_SP_INDUCTION_GPU:-0}} python3 -m tool_call.refine_skills \
        --model "$refinement_model_path" \
        --evidence "$refinement_evidence_output" \
        --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
        --output_packets "$refinement_packets_output" \
        --output_report "$refinement_report" \
        "${refinement_run_args[@]}"
fi

if [[ "$router_mode" == "stackelberg" ]]; then
    echo "Committing Stackelberg router state after formal round completion"
    python3 -m skill_library.stackelberg commit \
        --plan-path "$stackelberg_plan_path" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --solver-pool "$solver_pool_path" \
        --model-path "$merged_solver_model_path"
elif [[ "$router_mode" == "stackelberg_marginal" ]]; then
    echo "Committing marginal-utility router state after formal round completion"
    python3 -m skill_library.stackelberg_marginal commit \
        --plan-path "$marginal_plan_path" \
        --state-path "$SKILL_SP_ROUTER_STATE_PATH" \
        --solver-pool "$solver_pool_path" \
        --model-path "$merged_solver_model_path"
fi

if [[ ( "$retention_mode" == "qer_maintained" || "$retention_mode" == "qer_once" ) && "$lookahead_model_accepted" == "1" ]]; then
    mkdir -p "${STORAGE_PATH}/skill_library"
    cp "$retention_path" "${STORAGE_PATH}/skill_library/qer_retention_previous.json"
fi

echo "Skill-guided solver training finished"
