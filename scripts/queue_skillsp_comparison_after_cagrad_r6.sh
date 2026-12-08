#!/usr/bin/env bash
set -euo pipefail

TRAINING_SESSION="${SKILL_SP_TRAINING_SESSION:-lookahead_cagrad_r6_v2_v5}"
QUEUE_SESSION="${SKILL_SP_COMPARISON_SESSION:-lookahead_cagrad_r6_skillsp_compare}"
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-cagrad-20260826-r6-retention-quota-frontier-fallback-full-eval}"
REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
LOG="$RUN_ROOT/skillsp_fair_reeval.log"

if tmux has-session -t "=$QUEUE_SESSION" 2>/dev/null; then
    echo "Comparison queue already exists: $QUEUE_SESSION" >&2
    exit 1
fi
if ! tmux has-session -t "=$TRAINING_SESSION" 2>/dev/null; then
    echo "Training session is not active: $TRAINING_SESSION" >&2
    exit 1
fi

tmux new-session -d -s "$QUEUE_SESSION" \
    "while tmux has-session -t '=$TRAINING_SESSION' 2>/dev/null; do sleep 30; done; if [[ -s '$RUN_ROOT/exit_code' ]] && [[ \"\$(< '$RUN_ROOT/exit_code')\" == 0 ]] && [[ -s '$RUN_ROOT/final_accepted_solver.txt' ]]; then cd '$REPO_ROOT'; exec bash scripts/evaluate_skillsp_baseline_for_cagrad_r6.sh >> '$LOG' 2>&1; else echo 'Corrected CAGrad run was not successful; comparison skipped.' >> '$LOG'; exit 1; fi"

echo "comparison_queue=$QUEUE_SESSION"
echo "waits_for=$TRAINING_SESSION"
echo "log=$LOG"
