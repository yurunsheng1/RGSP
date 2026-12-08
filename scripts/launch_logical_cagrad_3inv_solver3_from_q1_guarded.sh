#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
PIPELINE_SOURCE=/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-skillsp-cagrad-3inv-train12k-v2-v5-20260910-r1/source_snapshot
Q1_SOURCE=/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-skillsp-cagrad-3inv-train12k-step5-v1-20260909-r1
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-cagrad-3inv-solver3-from-q1-20260911-r1}"
SESSION="${SKILL_SP_SESSION:-logical_cagrad_3inv_solver3_q1_20260911_r1}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
MONITOR_SESSION="${SESSION}_logical_monitor"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
GATE_DIR=$(mktemp -d /tmp/logical-cagrad-3inv-solver3-q1-gate-XXXXXX)
GATE="$GATE_DIR/start"

Q1_MODEL="$Q1_SOURCE/Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1"
V1_POOL="$Q1_SOURCE/Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1_filtered.json"
V1_DATASET="$Q1_SOURCE/Skill-SP/datasets/qwen3-4b-ins_skill_logical_solver_v1"
INITIAL_LIBRARY="$PIPELINE_SOURCE/logical_reasoning/initial_skills.json"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$MONITOR_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

for required in \
    "$Q1_MODEL/global_step_3/actor/huggingface/model.safetensors" \
    "$V1_POOL" \
    "$V1_DATASET/dataset_dict.json" \
    "$INITIAL_LIBRARY" \
    "$PIPELINE_SOURCE/logical_reasoning/retention.py"; do
    [[ -s "$required" ]] || { echo "Missing required Q1 artifact: $required" >&2; exit 1; }
done

python3 - "$V1_POOL" "$INITIAL_LIBRARY" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    pool = json.load(handle)
with open(sys.argv[2], "r", encoding="utf-8") as handle:
    skills = json.load(handle)
if len(pool) != 1920:
    raise SystemExit(f"Expected frozen V1 pool size 1920, got {len(pool)}")
if len(skills) != 8 or any(int(skill.get("added_iteration", -1)) != 0 for skill in skills):
    raise SystemExit("Initial library must contain exactly 8 canonical iteration-0 skills")
allowed = {str(skill.get("id")) for skill in skills}
used = {str(row.get("skill_id") or row.get("skill", {}).get("id") or "") for row in pool}
unexpected = sorted(item for item in used if item and item not in allowed)
if unexpected:
    raise SystemExit(f"Frozen V1 pool contains future skills: {unexpected}")
PY

for candidate in "$SESSION" "$GUARD_SESSION" "$STATUS_SESSION" "$MONITOR_SESSION"; do
    if tmux has-session -t "=$candidate" 2>/dev/null; then
        echo "Refusing to reuse active tmux session: $candidate" >&2
        exit 1
    fi
done
[[ ! -e "$RUN_ROOT" ]] || { echo "Refusing to reuse run root: $RUN_ROOT" >&2; exit 1; }

active_gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' | sort -u || true)
[[ -z "$active_gpu_pids" ]] || { echo "Refusing to start while GPU jobs are active: $active_gpu_pids" >&2; exit 1; }

mkdir -p "$RUN_ROOT/Skill-SP/models" "$RUN_ROOT/Skill-SP/generated_question" \
    "$RUN_ROOT/Skill-SP/datasets" "$RUN_ROOT/Skill-SP/logical_skill_library"
ln -s "$Q1_MODEL" "$RUN_ROOT/Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1"
ln -s "$V1_POOL" "$RUN_ROOT/Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1_filtered.json"
ln -s "$V1_DATASET" "$RUN_ROOT/Skill-SP/datasets/qwen3-4b-ins_skill_logical_solver_v1"
cp -p "$INITIAL_LIBRARY" "$RUN_ROOT/Skill-SP/logical_skill_library/skills.json"

# Freeze the exact source used by the successful three-invariant 12K run.
SOURCE_SNAPSHOT="$RUN_ROOT/source_snapshot"
cp -a "$PIPELINE_SOURCE" "$SOURCE_SNAPSHOT"
cp -p "$REPO_ROOT/scripts/run_logical_cagrad_3inv_solver3_from_q1.sh" \
    "$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_solver3_from_q1.sh"
chmod +x "$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_solver3_from_q1.sh"

sha256sum \
    "$V1_POOL" \
    "$INITIAL_LIBRARY" \
    "$SOURCE_SNAPSHOT/logical_reasoning/retention.py" \
    "$SOURCE_SNAPSHOT/scripts/logical_solver_train.sh" \
    "$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_solver3_from_q1.sh" \
    > "$RUN_ROOT/lineage_sha256.txt"

RUN_SCRIPT="$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_solver3_from_q1.sh"
tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$SOURCE_SNAPSHOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$MONITOR_SESSION" \
    "exec bash '$SOURCE_SNAPSHOT/scripts/monitor_logical_run.sh' '$RUN_ROOT' '$SESSION' 604800 60"
tmux has-session -t "=$GUARD_SESSION"
tmux has-session -t "=$STATUS_SESSION"
tmux has-session -t "=$MONITOR_SESSION"
touch "$GATE"
trap - ERR

echo "training_session=$SESSION"
echo "guard_session=$GUARD_SESSION"
echo "status_session=$STATUS_SESSION"
echo "monitor_session=$MONITOR_SESSION"
echo "run_root=$RUN_ROOT"
echo "source_snapshot=$SOURCE_SNAPSHOT"
echo "lineage=Q1 + frozen V1 pool + 8 canonical initial skills -> new S1..S5"
echo "method=official_skillsp_pool + 3-invariant retention/CAGrad + Solver 3 steps"
