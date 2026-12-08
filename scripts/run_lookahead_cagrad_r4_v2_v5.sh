#!/usr/bin/env bash
set -euo pipefail

# Continue only the completed retention+CAGrad lineage. Solver v1 and
# Questioner v2 were both produced by the same aggressive Lookahead + Solver
# CAGrad run; no pure-Lookahead checkpoint is accepted here.

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
RUN_ROOT="${SKILL_SP_RUN_ROOT:?SKILL_SP_RUN_ROOT must identify the corrected continuation run}"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
SOURCE_ROOT="/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-cagrad-20260825-r4-retention-frontier-rollback/Skill-SP"
BASE_MODEL="/home/jovyan1/models/Qwen3-4B-Instruct-2507"
MODEL_ABBR="qwen3-4b-ins"
SOURCE_S1="$SOURCE_ROOT/models/${MODEL_ABBR}_solver_v1/global_step_15/actor/huggingface"
SOURCE_Q2="$SOURCE_ROOT/models/${MODEL_ABBR}_questioner_v2/global_step_5/actor/huggingface"
SOURCE_PRE_V2_SKILLS="$SOURCE_ROOT/generated_question/${MODEL_ABBR}_solver_v2_pre_round_skills.json"
SOURCE_ROUTER_STATE="$SOURCE_ROOT/skill_library/router_state.json"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

if [[ -e "$STORAGE_PATH" ]]; then
    echo "Refusing to reuse a non-clean continuation output: $STORAGE_PATH" >&2
    exit 1
fi
for required_path in \
    "$BASE_MODEL" \
    "$SOURCE_S1/model.safetensors" \
    "$SOURCE_Q2/model.safetensors" \
    "$SOURCE_PRE_V2_SKILLS" \
    "$SOURCE_ROUTER_STATE"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing corrected CAGrad continuation input: $required_path" >&2
        exit 1
    fi
done

export STORAGE_PATH
export SKILL_SP_OUTPUT_DIR="$RUN_ROOT"
export SKILL_SP_MODEL_ROOT="/home/jovyan1/models"
export API_BANK_DATA_DIR="$REPO_ROOT/benchmarks/API-Bank"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"

# Match the completed historical Skill-SP baseline protocol and budgets. The
# intended treatment differences are the router, retention+CAGrad objective,
# frontier gate, fallback, and rollback only.
export SKILL_SP_PAPER_PROTOCOL=0
export SKILL_SP_VALIDATORS_ENABLED=0
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_REFINEMENT_OBSERVE_VALIDATORS=0
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_REFINEMENT_APPLY=0
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_QUESTIONER_DENSE_REWARD=0

export SKILL_SP_ROUTER_MODE=lookahead_cagrad
export SKILL_SP_ROUTER_ETA=4.0
export SKILL_SP_ROUTER_UTILITY_CLIP=1.0
export SKILL_SP_ROUTER_MIN_PROBABILITY=0.005
export SKILL_SP_ROUTER_EMA_BETA=0.0
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.0
export SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING=false
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_HOLDOUT=1
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH=0.0
export SKILL_SP_LOOKAHEAD_MAX_SKILLS=0
export SKILL_SP_LOOKAHEAD_SEMANTIC_GATE=off

export SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export SKILL_SP_RETENTION_SIZE=256
export SKILL_SP_RETENTION_BATCH_SIZE=16
export SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
export SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export SKILL_SP_CAGRAD_RESCALE=true
export SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=0.0
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SUPPORT=0.25
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SKILLS=1
export SKILL_SP_MIN_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_MIN_SKILL_FRONTIER_SUPPORT_MEAN=0.60
export SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_EXPLORATION_FALLBACK=1

export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_SOLVER_SAVE_FREQ=15
export SKILL_SP_SOLVER_SAVE_LIMIT=1

export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE=4
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=128
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=512
export SKILL_SP_QUESTIONER_ROLLOUT_N=4

export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_DATASETS=api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS=16384

export SKILL_SP_RAY_NUM_CPUS="${SKILL_SP_RAY_NUM_CPUS:-64}"
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export SKILL_SP_RAY_SPILL_DIR="${SKILL_SP_RAY_SPILL_DIR:-$RUN_ROOT/ray_spill}"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
export RAY_object_spilling_config="{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-1}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export TOKENIZERS_PARALLELISM=false
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"

mkdir -p "$STORAGE_PATH"/{models,datasets,generated_question,evaluation,temp_results,skill_library}
cp -p "$SOURCE_PRE_V2_SKILLS" "$STORAGE_PATH/skill_library/skills.json"
cp -p "$SOURCE_ROUTER_STATE" "$STORAGE_PATH/skill_library/router_state.json"
export SKILL_SP_LIBRARY_PATH="$STORAGE_PATH/skill_library/skills.json"
export SKILL_SP_ROUTER_STATE_PATH="$STORAGE_PATH/skill_library/router_state.json"
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export SKILL_SP_SOLVER_REMOVED_PATH="$STORAGE_PATH/generated_question/skill_solver_removed_problems.jsonl"
export SKILL_SP_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_training_pool.json"
export SKILL_SP_SKILL_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_skill_pool.json"
export SKILL_SP_EXPLORE_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_explore_pool.json"

resolve_accepted_solver() {
    local experiment_name=$1
    local candidate_path=$2
    local marker="$STORAGE_PATH/models/${experiment_name}/accepted_model_path.txt"
    local accepted_path="$candidate_path"
    if [[ -s "$marker" ]]; then
        IFS= read -r accepted_path < "$marker"
    fi
    if [[ ! -s "$accepted_path/model.safetensors" ]]; then
        echo "Accepted Solver is missing or invalid: $accepted_path" >&2
        exit 1
    fi
    printf '%s\n' "$accepted_path"
}

echo "Corrected retention+CAGrad continuation: Solver v2 through v5"
echo "Self-play schedule: iterations=4 questioner_steps=5 solver_steps=15"
echo "Lineage: solver_v1=$SOURCE_S1 questioner_v2=$SOURCE_Q2"
echo "Fair protocol: historical Skill-SP schedule, 8000 candidates (4000 skill + 4000 explore), Q=5 steps, S=15 steps"
echo "Retention contract: 8 synthetic capabilities x 32 anchors = 256 reserved before replay"
echo "CAGrad: 112 plastic groups + 16 retention groups, rollout_n=5, c=0.4"
echo "Safety: frontier-support gate -> exploration fallback; held-out non-positive gain -> model/router rollback"

# The old run's S1 evaluation missed two BFCL subsets. Re-evaluate it with the
# same current evaluator that all corrected candidates use.
echo "Re-evaluating accepted CAGrad Solver v1 on the complete task suite"
bash evaluation/evaluate.bash "$SOURCE_S1" "$SKILL_SP_BENCHMARK_MAX_TOKENS"

prev_solver="$SOURCE_S1"
prev_questioner="$SOURCE_Q2"

echo "Starting corrected Solver v2 from CAGrad Solver v1 and its Questioner v2"
bash scripts/skill_solver_train.sh \
    "$prev_solver" \
    "$prev_questioner" \
    "${MODEL_ABBR}_solver_v2" \
    1 \
    "$BASE_MODEL" \
    8192 8192 8192 8192 16384
prev_solver=$(resolve_accepted_solver \
    "${MODEL_ABBR}_solver_v2" \
    "$STORAGE_PATH/models/${MODEL_ABBR}_solver_v2/global_step_15/actor/huggingface")
echo "Accepted Solver after v2: $prev_solver"

for i in 3 4 5; do
    prev=$((i - 1))
    q_name="${MODEL_ABBR}_questioner_v${i}"
    s_name="${MODEL_ABBR}_solver_v${i}"
    q_path="$STORAGE_PATH/models/${q_name}/global_step_5/actor/huggingface"
    s_path="$STORAGE_PATH/models/${s_name}/global_step_15/actor/huggingface"

    echo "Starting Questioner v${i} from accepted Solver after v${prev}"
    bash scripts/skill_questioner_train_penalty.sh \
        "$prev_solver" \
        "$prev_questioner" \
        "$q_name" \
        "$prev" \
        8192 8192 8192 16384

    echo "Starting retention+CAGrad Solver v${i}"
    bash scripts/skill_solver_train.sh \
        "$prev_solver" \
        "$q_path" \
        "$s_name" \
        "$prev" \
        "$BASE_MODEL" \
        8192 8192 8192 8192 16384

    prev_solver=$(resolve_accepted_solver "$s_name" "$s_path")
    prev_questioner="$q_path"
    echo "Accepted Solver after v${i}: $prev_solver"
done

printf '%s\n' "$prev_solver" > "$RUN_ROOT/final_accepted_solver.txt"
echo "Corrected retention+CAGrad v2-v5 continuation completed. Final accepted Solver: $prev_solver"
