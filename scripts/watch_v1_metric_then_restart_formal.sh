#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
DIAG_SESSION="hybrid-lookahead-recover"
DIAG_OUTPUT="${REPO_ROOT}/outputs/qwen3-4b-hybrid-lookahead-independent-pre-20260819"
DIAG_STORAGE="${DIAG_OUTPUT}/Skill-SP"
FORMAL_SESSION="hybrid-lookahead-formal"
FORMAL_OUTPUT="${REPO_ROOT}/outputs/qwen3-4b-hybrid-lookahead-formal-fullstate-20260819"
FORMAL_STORAGE="${FORMAL_OUTPUT}/Skill-SP"
WATCH_LOG="${DIAG_OUTPUT}/restart_after_v1.log"

mkdir -p "$FORMAL_OUTPUT"
printf '%s Waiting for the diagnostic Solver v1 benchmark.\n' "$(date -u +%FT%TZ)" >> "$WATCH_LOG"

while :; do
    metric_path=$(find "$DIAG_STORAGE/evaluation" -type f -path '*qwen3-4b-ins_solver_v1*' -name accuracy.md -size +0c -print -quit 2>/dev/null || true)
    if [[ -n "$metric_path" ]]; then
        printf '%s Solver v1 benchmark complete: %s\n' "$(date -u +%FT%TZ)" "$metric_path" >> "$WATCH_LOG"
        break
    fi
    if ! tmux has-session -t "$DIAG_SESSION" 2>/dev/null; then
        printf '%s Diagnostic session ended before the Solver v1 benchmark completed; formal restart aborted.\n' "$(date -u +%FT%TZ)" >> "$WATCH_LOG"
        exit 1
    fi
    sleep 20
done

# Prevent the non-comparable diagnostic Solver v1 from becoming Solver v2 input.
tmux send-keys -t "$DIAG_SESSION" C-c
for _ in $(seq 1 12); do
    if ! pgrep -f "$DIAG_OUTPUT" >/dev/null; then
        break
    fi
    sleep 5
done
tmux kill-session -t "$DIAG_SESSION" 2>/dev/null || true

if pgrep -f "$DIAG_OUTPUT" >/dev/null; then
    printf '%s Old diagnostic processes are still alive; formal restart aborted to avoid GPU overlap.\n' "$(date -u +%FT%TZ)" >> "$WATCH_LOG"
    exit 1
fi
if tmux has-session -t "$FORMAL_SESSION" 2>/dev/null; then
    printf '%s Formal session already exists; refusing a duplicate launch.\n' "$(date -u +%FT%TZ)" >> "$WATCH_LOG"
    exit 1
fi

tmux new-session -d -s "$FORMAL_SESSION" \
    "env \
    SKILL_SP_OUTPUT_DIR=$FORMAL_OUTPUT \
    STORAGE_PATH=$FORMAL_STORAGE \
    SKILL_SP_LIBRARY_PATH=$FORMAL_STORAGE/skill_library/skills.json \
    SKILL_SP_ROUTER_STATE_PATH=$FORMAL_STORAGE/skill_library/router_state.json \
    SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256 \
    SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=20 \
    SKILL_SP_ROUTER_MODE=lookahead \
    SKILL_SP_ROUTER_HEURISTIC_MIX=0.25 \
    SKILL_SP_PAPER_PROTOCOL=1 \
    SKILL_SP_VALIDATORS_ENABLED=1 \
    SKILL_SP_REFINEMENT_ENABLED=1 \
    SKILL_SP_REFINEMENT_APPLY=1 \
    SKILL_SP_NUM_ITERATIONS=5 \
    SKILL_SP_QUESTIONER_MAX_STEPS=5 \
    SKILL_SP_SOLVER_MAX_STEPS=15 \
    SKILL_SP_SOLVER_SAVE_FREQ=5 \
    SKILL_SP_SOLVER_SAVE_LIMIT=1 \
    SKILL_SP_SOLVER_DATASET_SIZE=8000 \
    SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128 \
    SKILL_SP_DYNAMIC_TARGET_GROUPS=128 \
    SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20 \
    SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10 \
    SKILL_SP_LOOKAHEAD_NUM_SHARDS=2 \
    SKILL_SP_LOOKAHEAD_HOLDOUT=1 \
    SKILL_SP_USE_QUALITY=1 \
    SKILL_SP_USE_EXPLORATION=1 \
    SKILL_SP_USE_DECAY=0 \
    SKILL_SP_CHECKPOINT_MODEL_ONLY=0 \
    SKILL_SP_BENCHMARK_DATASETS=api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_live_simple \
    WANDB_MODE=offline \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    bash $REPO_ROOT/run-lookahead-ram-safe.sh >> $FORMAL_OUTPUT/run.log 2>&1"

printf '%s Formal full-state run started in tmux session %s.\n' "$(date -u +%FT%TZ)" "$FORMAL_SESSION" >> "$WATCH_LOG"
