#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OLD_RUN_ROOT="${LOGICAL_MATCHED_SOURCE_RUN:?set LOGICAL_MATCHED_SOURCE_RUN}"
RUN_ROOT="${SKILL_SP_OUTPUT_DIR:?set SKILL_SP_OUTPUT_DIR}"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
export STORAGE_PATH
MODEL_ABBR=qwen3-4b-ins
EXPERIMENT_NAME=${LOGICAL_MATCHED_EXPERIMENT_NAME:-qwen3-4b-ins_skill_logical_solver_v3_4inv_matched}

cd "$REPO_ROOT"
export SKILL_SP_ENV_ROOT=/home/jovyan1/skill-self-play
source "$REPO_ROOT/activate_env.sh"

SOURCE_STORAGE="$OLD_RUN_ROOT/Skill-SP"
SOURCE_SOLVER="$SOURCE_STORAGE/models/${MODEL_ABBR}_skill_logical_solver_v2/global_step_5/actor/huggingface"
SOURCE_POOL="$SOURCE_STORAGE/generated_question/${MODEL_ABBR}_skill_logical_solver_v3_filtered.json"
SOURCE_DATASET="$SOURCE_STORAGE/datasets/${MODEL_ABBR}_skill_logical_solver_v3"

required_paths=(
    "$SOURCE_SOLVER/model.safetensors"
    "$SOURCE_POOL"
    "$SOURCE_DATASET/dataset_dict.json"
)
for required in "${required_paths[@]}"; do
    [[ -s "$required" ]] || { echo "Missing matched V3 source artifact: $required" >&2; exit 1; }
done

mkdir -p "$STORAGE_PATH/generated_question" "$STORAGE_PATH/datasets" "$STORAGE_PATH/models" "$STORAGE_PATH/evaluation" "$RUN_ROOT/ray_spill"

POOL="$STORAGE_PATH/generated_question/${EXPERIMENT_NAME}_filtered.json"
DATASET="$STORAGE_PATH/datasets/$EXPERIMENT_NAME"
RETENTION="$STORAGE_PATH/generated_question/${EXPERIMENT_NAME}_retention.json"
RETENTION_REPORT="$STORAGE_PATH/generated_question/${EXPERIMENT_NAME}_retention_report.json"
DYNAMIC_STATS="$STORAGE_PATH/generated_question/${EXPERIMENT_NAME}_dynamic_skill_stats.jsonl"
REMOVED="$STORAGE_PATH/generated_question/${EXPERIMENT_NAME}_removed_problems.jsonl"

cp -p "$SOURCE_POOL" "$POOL"
ln -s "$SOURCE_DATASET" "$DATASET"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_EVAL_GPU=0
export SKILL_SP_MODEL_ROOT=/home/jovyan1/models
export WANDB_MODE=offline
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=12288
export LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS=12288
export LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES=8
export LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_P=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_K=40
export LOGICAL_SKILL_SP_BENCHMARK_SEED=0
export SKILL_SP_REWARD_MAX_TOKENS=12288
export SKILL_SP_MAX_MODEL_LEN=20480
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=20480
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_DEEP_GEMM_WARMUP=skip
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.03
export SKILL_SP_RAY_SPILL_DIR="$RUN_ROOT/ray_spill"
export RAY_object_spilling_config="{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$RUN_ROOT/ray_spill\"}}"
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=131072

export SKILL_SP_DYNAMIC_SAMPLING=1
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=16
export SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG=0
export SKILL_SP_SOLVER_POOL_PATH="$POOL"
export SKILL_SP_SOLVER_REMOVED_PATH="$REMOVED"
export SKILL_SP_DYNAMIC_STATS_PATH="$DYNAMIC_STATS"
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"
source scripts/trainer_extra_args.sh

retention_args=(
    --output-path "$RETENTION"
    --report-path "$RETENTION_REPORT"
    --replay-pool "$POOL"
    --size 256
    --cold-start-size 256
    --natural-prompt-ratio 0.5
    --seed 1
)
python3 -m logical_reasoning.retention "${retention_args[@]}"

python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert len(d)==1920, len(d)' "$POOL"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert len(d)==256; assert sorted({x["capability"] for x in d}) == ["constraint_consistency","protocol_compliance","reference_grounding","representation_fidelity"]' "$RETENTION"
if [[ "${LOGICAL_MATCHED_PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "Matched V3 preflight completed successfully."
    exit 0
fi

echo "Matched V3 ablation: same good V2 checkpoint and same 1920-record V3 plastic pool."
echo "Treatment: 256 fixed synthetic anchors = 64 each Protocol/Grounding/Representation/Constraint."

trainer_args=(
    config=examples/config.yaml
    "data.train_files=$DATASET@train"
    data.max_prompt_length=8192
    "data.val_files=$DATASET@train"
    data.max_response_length=12288
    data.rollout_batch_size=128
    data.shuffle=false
    data.format_prompt=./examples/format_prompt/logical_solver.jinja
    "worker.actor.model.model_path=$SOURCE_SOLVER"
    worker.reward.reward_function=./examples/reward_function/logical_reasoning.py:compute_score
    worker.rollout.n=5
    worker.rollout.max_num_batched_tokens=20480
    worker.actor.micro_batch_size_per_device_for_update=1
    worker.actor.micro_batch_size_per_device_for_experience=1
    worker.actor.global_batch_size=128
    "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.save_checkpoint_path=$STORAGE_PATH/models/$EXPERIMENT_NAME/"
    trainer.total_epochs=100
    trainer.max_steps=5
    trainer.val_freq=5
    trainer.val_before_train=true
    trainer.save_freq=5
    trainer.save_limit=1
    "data.retention_files=$RETENTION"
    data.retention_batch_size=16
    data.retention_target_format=logical
    algorithm.enable_solver_cagrad=true
    algorithm.cagrad_conflict_aversion=0.4
    algorithm.cagrad_stable_loss_coef=1.0
    algorithm.cagrad_rescale=true
    algorithm.cagrad_normalize_gradients=true
    trainer.val_generations_to_log=16
)
python3 -m verl.trainer.main "${trainer_args[@]}" "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}"

ACTOR="$STORAGE_PATH/models/$EXPERIMENT_NAME/global_step_5/actor"
python3 scripts/model_merger.py --local_dir "$ACTOR"
bash evaluation/zebra_evaluate.bash "$ACTOR/huggingface" 12288

echo "Matched four-invariant V3 completed successfully."
