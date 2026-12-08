#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ "${PIXI_ENVIRONMENT_NAME:-}" != default ]]; then
    echo "This model requires this project's default Pixi environment (Transformers 5 / vLLM 0.20)." >&2
    exit 1
fi
source "$ROOT/activate_env.sh"
set -a
source "$ROOT/.wandb.local.env"
set +a
export MINISTRAL3_MODEL_PATH="$(python3 -c 'import json; print(json.load(open(".runtime/ministral_model.json"))["snapshot"])')"
export HF_HOME=/data/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export API_BANK_DATA_DIR="$ROOT/benchmarks/API-Bank"
export SKILL_SP_OUTPUT_DIR="${SKILL_SP_OUTPUT_DIR:?Set a new experiment output directory}"
export WANDB_PROJECT=skill-rsi-ministral3-8b-official-2k-lookahead-cagrad
export WANDB_MODE="${WANDB_MODE:-online}"
export SKILL_SP_NOTIFY_ROUNDS=1
export SKILL_SP_AUDIT_MINISTRAL_POOL=1

# Official released protocol. No paper-text alignment or r8 curriculum gates.
export SKILL_SP_PAPER_PROTOCOL=0
export SKILL_SP_PAPER_RELAXED_BALANCED_POOL=0
export SKILL_SP_VALIDATORS_ENABLED=0
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_REFINEMENT_APPLY=0
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_SOLVER_DATASET_SIZE=4000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_EXPLORE_DATA_MAX_ATTEMPTS=10
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=64
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN=false
export SKILL_SP_QUESTIONER_VAL_FREQ=5
export SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=0
export SKILL_SP_EXPLORATION_FALLBACK=0
export SKILL_SP_MIN_FRONTIER_SUPPORT_MEAN=0
export SKILL_SP_MIN_SKILL_FRONTIER_SUPPORT_MEAN=0
export SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN=0
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0
export SKILL_SP_MIN_QUESTION_PARSE_RATE=0

# Delayed held-out skill routing. Disable all candidate acceptance/frontier gates.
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
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1.0
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SUPPORT=0.0
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SKILLS=0
export SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export SKILL_SP_RETENTION_SIZE=256
export SKILL_SP_RETENTION_BATCH_SIZE=16
export SKILL_SP_RETENTION_MODE=static_capability
export SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
export SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export SKILL_SP_CAGRAD_RESCALE=true
export SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

# Local runtime-only compatibility settings, without changing losses/sampling.
export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
# Torch 2.11 requires newer NCCL symbols than the Torch 2.6 override provides.
# Use the NCCL installed with this environment; do not preload the legacy shim.
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Use the verified in-process V1 engine for short-lived Ministral batch jobs.
# The trainer's external_launcher continues to own its distributed workers.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export SKILL_SP_VLLM_BATCH_TIMEOUT_SECONDS=7200
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0
export SKILL_SP_RAY_SPILL_DIR="$SKILL_SP_OUTPUT_DIR/ray_spill"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
export MALLOC_ARENA_MAX=1
export VLLM_DEEP_GEMM_WARMUP=skip
export SKILL_SP_MAX_MODEL_LEN=16384
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.actor.model.attn_implementation=sdpa worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false trainer.project_name=$WANDB_PROJECT worker.actor.model.freeze_vision_tower=true worker.actor.padding_free=false worker.actor.ulysses_sequence_parallel_size=1 worker.actor.use_torch_compile=false worker.actor.fsdp.torch_dtype=bf16 worker.rollout.dtype=bf16 worker.rollout.tensor_parallel_size=2 worker.rollout.enforce_eager=true worker.rollout.enable_chunked_prefill=true worker.rollout.deep_gemm_warmup=skip worker.rollout.limit_images=0 worker.rollout.max_model_len=16384"
if [[ "${SKILL_SP_RUNTIME_RESUME_QUESTIONER_V2:-0}" == "1" ]]; then
    python3 scripts/runtime/validate_round_resume.py --run-dir "$SKILL_SP_OUTPUT_DIR"
    export SKILL_SP_RESUME_FROM_QUESTIONER_V2=1
    unset SKILL_SP_RESUME_FROM_SOLVER_V1 SKILL_SP_REUSE_PREPARED_SOLVER_DATA \
        SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH SKILL_SP_RUNTIME_CANDIDATE_RESUME_MANIFEST
    export SKILL_SP_RUNTIME_RESUME_TAG="${SKILL_SP_RUNTIME_RESUME_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
elif [[ "${SKILL_SP_RUNTIME_RESUME_SOLVER_V1:-0}" == "1" ]]; then
    questioner_checkpoint="$SKILL_SP_OUTPUT_DIR/Skill-SP/models/ministral3-8b-bf16_questioner_v1/global_step_5/actor/huggingface"
    test -s "$questioner_checkpoint/model.safetensors"
    test -s "$questioner_checkpoint/config.json"
    export SKILL_SP_RESUME_FROM_SOLVER_V1=1
    # No final prepared pool exists. A validated candidate manifest, when set,
    # skips only its completed generation batch and resumes at scoring.
    export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=0
    export SKILL_SP_RUNTIME_RESUME_TAG="${SKILL_SP_RUNTIME_RESUME_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
elif [[ -e "$SKILL_SP_OUTPUT_DIR/Skill-SP" ]]; then
    echo "Refusing to overwrite existing run: $SKILL_SP_OUTPUT_DIR" >&2
    exit 1
fi
python3 - <<'PY'
import json, os
from pathlib import Path
keys = [k for k in os.environ if k.startswith(('SKILL_SP_', 'MINISTRAL3_')) or k in ('VLLM_ENABLE_V1_MULTIPROCESSING', 'VLLM_WORKER_MULTIPROC_METHOD')]
payload = {k: os.environ[k] for k in sorted(keys)}
run = Path(os.environ['SKILL_SP_OUTPUT_DIR'])
run.mkdir(parents=True, exist_ok=True)
tag = os.environ.get('SKILL_SP_RUNTIME_RESUME_TAG')
filename = f'resume_{tag}_effective_config.json' if tag else 'effective_config.json'
(run / filename).write_text(json.dumps(payload, indent=2) + '\n')
assert payload['SKILL_SP_SOLVER_DATASET_SIZE'] == '4000'
assert payload['SKILL_SP_PAPER_PROTOCOL'] == '0'
assert payload['SKILL_SP_EXPLORATION_FALLBACK'] == '0'
assert payload['SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT'] == '0'
print('Configuration verified: official protocol; 2000+2000; Lookahead+CAGrad; no frontier/fallback gates.', flush=True)
PY
exec bash "$ROOT/train-tool-call-skill-ministral3-8b-bf16.sh"
