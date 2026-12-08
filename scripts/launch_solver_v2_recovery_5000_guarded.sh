#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
RUNTIME="/home/jovyan1/skillsp-official-runtime"
SOURCE_ROOT="${SKILL_SP_SOURCE_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r3}"
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r4-solverv2-5000}"
SESSION="${SKILL_SP_SESSION:-lookahead_full_original_r4_solverv2_5000}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
MONITOR_SESSION="${SESSION}_monitor"
RUN_SCRIPT="$REPO_ROOT/scripts/run_solver_v2_recovery_5000.sh"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
MONITOR_LOG="$RUN_ROOT/persistent_monitor.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
SOURCE_STORAGE="$SOURCE_ROOT/Skill-SP"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"
MIN_CPUS="${SKILL_SP_MIN_RECOVERY_CPUS:-32}"
MIN_MEMORY_BYTES="${SKILL_SP_MIN_RECOVERY_MEMORY_BYTES:-274877906944}"
GATE_DIR=$(mktemp -d /tmp/lookahead-r4-solverv2-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$MONITOR_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

for script_path in \
    "$RUN_SCRIPT" \
    "$RUNTIME/run_with_exit_status.sh" \
    "$RUNTIME/watch_memory_safe.sh" \
    "$RUNTIME/watch_status.sh" \
    "$REPO_ROOT/scripts/monitor_full_original.sh"; do
    if [[ ! -f "$script_path" ]]; then
        echo "Missing runtime script: $script_path" >&2
        exit 1
    fi
done
for session_name in "$SESSION" "$GUARD_SESSION" "$STATUS_SESSION" "$MONITOR_SESSION"; do
    if tmux has-session -t "=$session_name" 2>/dev/null; then
        echo "Refusing to reuse active tmux session: $session_name" >&2
        exit 1
    fi
done
if [[ -e "$RUN_ROOT" ]]; then
    echo "Refusing to reuse an existing run root: $RUN_ROOT" >&2
    exit 1
fi

read -r cpu_quota cpu_period < /sys/fs/cgroup/cpu.max
if [[ "$cpu_quota" == "max" ]]; then
    effective_cpus=$(nproc)
else
    effective_cpus=$((cpu_quota / cpu_period))
fi
memory_limit=$(< /sys/fs/cgroup/memory.max)
if (( effective_cpus < MIN_CPUS )); then
    echo "Need at least $MIN_CPUS CPUs, found $effective_cpus" >&2
    exit 1
fi
if [[ "$memory_limit" != "max" ]] && (( memory_limit < MIN_MEMORY_BYTES )); then
    echo "Need at least $MIN_MEMORY_BYTES bytes of RAM, found $memory_limit" >&2
    exit 1
fi

current=$(< /sys/fs/cgroup/memory.current)
read -r anon inactive_file active_file < <(
    awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} END {printf "%s %s %s\n", anon+0, inactive_file+0, active_file+0}' /sys/fs/cgroup/memory.stat
)
working_set=$((current - inactive_file - active_file))
(( working_set < 0 )) && working_set=0
if (( anon >= START_MAX_ANON || working_set >= START_MAX_WORKING_SET )); then
    echo "Refusing to start with anon=$anon working_set=$working_set current=$current" >&2
    exit 1
fi

for required_path in \
    "$SOURCE_STORAGE/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface/model.safetensors" \
    "$SOURCE_STORAGE/models/qwen3-4b-ins_questioner_v2/global_step_5/actor/huggingface/model.safetensors" \
    "$SOURCE_STORAGE/skill_library/skills.json" \
    "$SOURCE_STORAGE/skill_library/router_state.json" \
    "$SOURCE_STORAGE/datasets/qwen3-4b-ins_solver_v1_skill_stage/dataset_dict.json"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing source recovery state: $required_path" >&2
        exit 1
    fi
done

mkdir -p "$STORAGE_PATH/models" "$STORAGE_PATH/skill_library" "$STORAGE_PATH/generated_question" "$RUN_ROOT/ray_spill"
ln -s "$SOURCE_STORAGE/models/qwen3-4b-ins_solver_v1" "$STORAGE_PATH/models/qwen3-4b-ins_solver_v1"
ln -s "$SOURCE_STORAGE/models/qwen3-4b-ins_questioner_v2" "$STORAGE_PATH/models/qwen3-4b-ins_questioner_v2"
cp -a "$SOURCE_STORAGE/skill_library/packages" "$STORAGE_PATH/skill_library/packages"
cp "$SOURCE_STORAGE/skill_library/skills.json" "$STORAGE_PATH/skill_library/skills.json"
cp "$SOURCE_STORAGE/skill_library/router_state.json" "$STORAGE_PATH/skill_library/router_state.json"

source "$REPO_ROOT/activate_env.sh"
SKILL_SP_MATERIALIZE_PACKAGES=1 python3 - "$SOURCE_STORAGE/datasets/qwen3-4b-ins_solver_v1_skill_stage" "$STORAGE_PATH/skill_library/skills.json" "$RUN_ROOT/recovery_manifest.json" <<'PYSTATS'
import json
import os
import sys
from collections import Counter

from datasets import load_from_disk
from skill_library.library import (
    load_skill_library,
    normalize_skill_stats,
    save_skill_library,
    update_skill_stats_from_records,
)

dataset_path, library_path, manifest_path = sys.argv[1:]
skills = load_skill_library(library_path, create=False)
for skill in skills:
    skill["stats"] = normalize_skill_stats({})
save_skill_library(skills, library_path)

records = list(load_from_disk(dataset_path)["train"])
summary = update_skill_stats_from_records(records, path=library_path, iteration=0)
rebuilt = load_skill_library(library_path, create=False)
attempts = sum(int(skill["stats"]["attempts"]) for skill in rebuilt)
new_skill_attempts = sum(
    int(skill["stats"]["attempts"])
    for skill in rebuilt
    if int(skill.get("added_iteration", 0)) == 1
)
if attempts != len(records):
    raise SystemExit(f"stats reconstruction mismatch: attempts={attempts} records={len(records)}")
if new_skill_attempts != 0:
    raise SystemExit(f"iteration-1 skills unexpectedly received Q1 stats: {new_skill_attempts}")

manifest = {
    "schema_version": 1,
    "source_dataset": dataset_path,
    "skill_library": library_path,
    "skill_count": len(rebuilt),
    "skills_by_added_iteration": dict(sorted(Counter(str(s.get("added_iteration", 0)) for s in rebuilt).items())),
    "reconstructed_records": len(records),
    "reconstructed_attempts": attempts,
    "updated_skill_count": len(summary),
    "iteration_1_attempts": new_skill_attempts,
    "solver_generate_samples_per_shard": 5000,
    "explore_generate_samples_per_shard": 5000,
    "final_solver_mix": {"skill": 4000, "explore": 4000},
}
tmp = manifest_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(tmp, manifest_path)
print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
PYSTATS

tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$REPO_ROOT'; export SKILL_SP_RUN_ROOT='$RUN_ROOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export SKILL_SP_RAY_NUM_CPUS='$effective_cpus'; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=386547056640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=343597383680; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$MONITOR_SESSION" \
    "exec bash '$REPO_ROOT/scripts/monitor_full_original.sh' '$RUN_ROOT' '$MONITOR_LOG'"

tmux has-session -t "=$SESSION"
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
echo "resource_profile=cpu_${effective_cpus}_memory_${memory_limit} generation_per_shard_5000 final_mix_4000_4000"
