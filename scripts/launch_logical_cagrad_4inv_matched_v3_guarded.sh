#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
SOURCE_RUN=/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-skillsp-cagrad-3inv-train12k-v2-v5-20260910-r1
RUN_ROOT=${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-cagrad-4inv-matched-v3-from-good-v2-20260911-r1}
SESSION=${SKILL_SP_SESSION:-logical_cagrad_4inv_matched_v3_20260911_r1}
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"

[[ ! -e "$RUN_ROOT" ]] || { echo "Refusing to reuse run root: $RUN_ROOT" >&2; exit 1; }
for candidate in "$SESSION" "$GUARD_SESSION" "$STATUS_SESSION"; do
    ! tmux has-session -t "=$candidate" 2>/dev/null || { echo "Active tmux session: $candidate" >&2; exit 1; }
done
active_gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' | sort -u || true)
[[ -z "$active_gpu_pids" ]] || { echo "GPU processes are still active: $active_gpu_pids" >&2; exit 1; }

mkdir -p "$RUN_ROOT/source_snapshot"
SOURCE_SNAPSHOT="$RUN_ROOT/source_snapshot"
snapshot_sources=(
    "$REPO_ROOT/assets"
    "$REPO_ROOT/benchmarks"
    "$REPO_ROOT/evaluation"
    "$REPO_ROOT/examples"
    "$REPO_ROOT/logical_reasoning"
    "$REPO_ROOT/question_evaluate"
    "$REPO_ROOT/question_generate"
    "$REPO_ROOT/scripts"
    "$REPO_ROOT/skill_library"
    "$REPO_ROOT/tests"
    "$REPO_ROOT/tool_call"
    "$REPO_ROOT/utils"
    "$REPO_ROOT/verl"
    "$REPO_ROOT/vllm_service_init"
)
cp -a "${snapshot_sources[@]}" "$SOURCE_SNAPSHOT/"
find "$REPO_ROOT" -maxdepth 1 -type f -exec cp -p {} "$SOURCE_SNAPSHOT/" \;
git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_ROOT/source_git_head.txt"
git -C "$REPO_ROOT" status --short > "$RUN_ROOT/source_git_status.txt"
sha256sum "$SOURCE_SNAPSHOT/logical_reasoning/retention.py" "$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_4inv_matched_v3_from_good_v2.sh" > "$RUN_ROOT/source_method_sha256.txt"

tmux new-session -d -s "$SESSION" "cd '$SOURCE_SNAPSHOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export LOGICAL_MATCHED_SOURCE_RUN='$SOURCE_RUN'; exec bash '$RUNTIME/run_with_exit_status.sh' '$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_4inv_matched_v3_from_good_v2.sh' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"

echo "training_session=$SESSION"
echo "guard_session=$GUARD_SESSION"
echo "status_session=$STATUS_SESSION"
echo "run_root=$RUN_ROOT"
echo "matched_source=$SOURCE_RUN"
