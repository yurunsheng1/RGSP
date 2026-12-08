#!/usr/bin/env bash
set -euo pipefail

# Continue the validated sampled-skill soft-worst Solver from its good v2
# checkpoint.  Everything outside the Solver policy-gradient update follows
# the Skill-SP source snapshot used by the completed paired experiment.

RUN_ROOT="${SKILL_SP_OUTPUT_DIR:?SKILL_SP_OUTPUT_DIR must be set}"
SOURCE_RUN=/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-v1-solver-pcgrad-skills-20260905-r1
SRC_ROOT="$SOURCE_RUN/source_snapshot"
OFFICIAL_ROOT=/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-official-bb693c8-20260821-r3/Skill-SP
BASE_MODEL=/home/jovyan1/models/Qwen3-4B-Instruct-2507
PYTHON_BIN=/home/jovyan1/skill-self-play/.conda-env/bin/python

GOOD_SOLVER_V2="$SOURCE_RUN/models/qwen3-4b-skillsp-v1-soft-worst-k4-solver-v2/global_step_15/actor/huggingface"
OFFICIAL_QUESTIONER_V3="$OFFICIAL_ROOT/models/qwen3-4b-ins_questioner_v3/global_step_5/actor/huggingface"
OFFICIAL_SOLVER_V3_DATA="$OFFICIAL_ROOT/datasets/qwen3-4b-ins_solver_v3"
OFFICIAL_SOLVER_V3_POOL="$OFFICIAL_ROOT/generated_question/qwen3-4b-ins_solver_v3_verified.json"
API_BANK="$SRC_ROOT/benchmarks/API-Bank"
STORAGE_PATH="$RUN_ROOT/Skill-SP"

for required_path in \
    "$SRC_ROOT/examples/config.yaml" \
    "$GOOD_SOLVER_V2/model.safetensors" \
    "$OFFICIAL_QUESTIONER_V3/model.safetensors" \
    "$OFFICIAL_SOLVER_V3_DATA" \
    "$OFFICIAL_SOLVER_V3_POOL" \
    "$OFFICIAL_ROOT/skill_library/skills.json" \
    "$API_BANK"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing required clean-lineage artifact: $required_path" >&2
        exit 1
    fi
done

if [[ -e "$STORAGE_PATH" ]]; then
    echo "Refusing to reuse non-clean output: $STORAGE_PATH" >&2
    exit 1
fi

mkdir -p \
    "$STORAGE_PATH/evaluation" \
    "$STORAGE_PATH/models" \
    "$STORAGE_PATH/datasets" \
    "$STORAGE_PATH/generated_question" \
    "$STORAGE_PATH/temp_results"

cd "$SRC_ROOT"
export PATH=/home/jovyan1/skill-self-play/.conda-env/bin:"$PATH"
export PYTHONPATH="$SRC_ROOT"
export STORAGE_PATH
export API_BANK_DATA_DIR="$API_BANK"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_DISABLE_COMPILE_CACHE=1
export SKILL_SP_PROGRESS_BARS=0
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_ROLLOUT_SEED=1
export SKILL_SP_DYNAMIC_SAMPLING=1
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=64
export SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG=1
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384

# These are the only algorithmic overrides.  They are passed only to Solver
# calls, never to Questioner calls.
SOLVER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false worker.actor.enable_reward_pcgrad=true worker.actor.pcgrad_grouping=skill_id worker.actor.pcgrad_max_tasks=4 worker.actor.pcgrad_soft_worst_tau=10.0"
QUESTIONER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip"

echo "Self-play schedule: iterations=3 questioner_steps=5 solver_steps=15"
echo "Lineage: validated soft-worst Solver v2 -> Solver v3 -> Solver v4 -> Solver v5"
echo "Method delta: Solver sampled-skill soft-worst gradient selector only"
echo "Disabled by construction: lookahead retention frontier_gate rollback q_moo r8"

# v3 is a controlled continuation: same frozen official Skill-SP v3 pool and
# data, but initialized from the validated treatment Solver v2.
SOLVER_V3_ROOT="$STORAGE_PATH/models/qwen3-4b-ins_solver_v3"
REMOVED_V3="$STORAGE_PATH/generated_question/qwen3-4b-ins_solver_v3_removed_problems.jsonl"
touch "$REMOVED_V3"
export SKILL_SP_SOLVER_POOL_PATH="$OFFICIAL_SOLVER_V3_POOL"
export SKILL_SP_SOLVER_REMOVED_PATH="$REMOVED_V3"

echo "Training controlled Solver v3 from the good treatment Solver v2"
"$PYTHON_BIN" -m verl.trainer.main \
    config=examples/config.yaml \
    data.max_prompt_length=8192 \
    data.max_response_length=8192 \
    worker.actor.model.model_path="$GOOD_SOLVER_V2" \
    trainer.experiment_name=qwen3-4b-ins_solver_v3 \
    trainer.save_checkpoint_path="$SOLVER_V3_ROOT" \
    data.train_files="$OFFICIAL_SOLVER_V3_DATA@train" \
    data.val_files="$API_BANK@train" \
    data.seed=1 \
    data.rollout_batch_size=128 \
    data.shuffle=false \
    trainer.total_epochs=100 \
    trainer.max_steps=15 \
    data.format_prompt=./examples/format_prompt/tool_call_solver.jinja \
    worker.reward.reward_function=./examples/reward_function/tool_call.py:compute_score \
    worker.rollout.n=5 \
    worker.rollout.seed=1 \
    trainer.val_freq=5 \
    trainer.val_before_train=true \
    trainer.save_freq=15 \
    trainer.save_final=true \
    trainer.save_limit=1 \
    worker.actor.global_batch_size=128 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.rollout.max_num_batched_tokens=16384 \
    trainer.val_generations_to_log=16 \
    $SOLVER_EXTRA_ARGS

"$PYTHON_BIN" scripts/model_merger.py \
    --local_dir "$SOLVER_V3_ROOT/global_step_15/actor"
bash evaluation/evaluate.bash \
    "$SOLVER_V3_ROOT/global_step_15/actor/huggingface" \
    8192
echo "Skill-guided solver training finished"

# The official run stopped immediately after Solver-v3 induction.  Its active
# library is therefore the exact post-v3 Skill-SP state needed by Questioner v4.
cp -a "$OFFICIAL_ROOT/skill_library" "$STORAGE_PATH/skill_library"
export SKILL_SP_LIBRARY_PATH="$STORAGE_PATH/skill_library/skills.json"
unset SKILL_SP_SOLVER_POOL_PATH
export SKILL_SP_SOLVER_REMOVED_PATH="$STORAGE_PATH/generated_question/skill_solver_removed_problems.jsonl"

previous_solver="$SOLVER_V3_ROOT/global_step_15/actor/huggingface"
previous_questioner="$OFFICIAL_QUESTIONER_V3"

for version_id in 4 5; do
    current_iteration=$((version_id - 1))
    questioner_name="qwen3-4b-ins_questioner_v${version_id}"
    solver_name="qwen3-4b-ins_solver_v${version_id}"

    SKILL_SP_TRAINER_EXTRA_ARGS="$QUESTIONER_EXTRA_ARGS" \
        bash scripts/skill_questioner_train_penalty.sh \
        "$previous_solver" \
        "$previous_questioner" \
        "$questioner_name" \
        "$current_iteration" \
        8192 \
        8192 \
        8192 \
        16384

    current_questioner="$STORAGE_PATH/models/$questioner_name/global_step_5/actor/huggingface"

    SKILL_SP_TRAINER_EXTRA_ARGS="$SOLVER_EXTRA_ARGS" \
        bash scripts/skill_solver_train.sh \
        "$previous_solver" \
        "$current_questioner" \
        "$solver_name" \
        "$current_iteration" \
        "$BASE_MODEL" \
        8192 \
        8192 \
        8192 \
        8192 \
        16384

    previous_solver="$STORAGE_PATH/models/$solver_name/global_step_15/actor/huggingface"
    previous_questioner="$current_questioner"
done

echo "SOFT_WORST_SKILLSP_V3_V5_COMPLETE"
