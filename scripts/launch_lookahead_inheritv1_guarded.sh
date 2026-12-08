#!/usr/bin/env bash
set -euo pipefail

# Guarded inherited-v1 Lookahead-Lite continuation launcher.
REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-lite-inheritv1-20260821-r2}"
SESSION="${SKILL_SP_SESSION:-lookahead_lite_inheritv1_r2}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
RUN_SCRIPT="$REPO_ROOT/scripts/run_lookahead_from_official_v1.sh"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"
GATE_DIR=$(mktemp -d /tmp/lookahead-lite-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

if [[ ! -x "$RUN_SCRIPT" ]]; then
    echo "Missing executable continuation script: $RUN_SCRIPT" >&2
    exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null ||
   tmux has-session -t "=$GUARD_SESSION" 2>/dev/null ||
   tmux has-session -t "=$STATUS_SESSION" 2>/dev/null; then
    echo "Refusing to reuse active Lookahead-Lite tmux session." >&2
    exit 1
fi
if [[ -e "$RUN_ROOT/Skill-SP" || -e "$RUN_LOG" || -e "$RUN_ROOT/status.json" ]]; then
    echo "Refusing to reuse non-empty run root: $RUN_ROOT" >&2
    exit 1
fi
current=$(< /sys/fs/cgroup/memory.current)
read -r anon inactive_file active_file shmem < <(awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat)
working_set=$((current - inactive_file - active_file + shmem))
(( working_set < 0 )) && working_set=0
if (( anon >= START_MAX_ANON || working_set >= START_MAX_WORKING_SET )); then
    echo "Refusing to start with cgroup anon=$anon working_set=$working_set (limits anon=$START_MAX_ANON working_set=$START_MAX_WORKING_SET; raw_current=$current is cache-sensitive)." >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"

tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$REPO_ROOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=256; export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS=16384; export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384; export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=107374182400; export SKILL_SP_MEMORY_GUARD_RAW_CURRENT_BYTES=136000000000; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=107374182400; export SKILL_SP_MEMORY_GUARD_RAW_CURRENT_BYTES=136000000000; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"
tmux has-session -t "=$GUARD_SESSION"
tmux has-session -t "=$STATUS_SESSION"
touch "$GATE"
trap - ERR

echo "training_session=$SESSION"
echo "guard_session=$GUARD_SESSION"
echo "status_session=$STATUS_SESSION"
echo "run_root=$RUN_ROOT"
echo "resource_profile=chunked_prefill_16384 solver_generation_per_shard=2000 raw_current_emergency=136000000000"
