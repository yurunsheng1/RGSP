#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
RUN_DIR="${SKILL_SP_OUTPUT_DIR:?Set the experiment directory}"
mkdir -p "$RUN_DIR"
exec 9> "$RUN_DIR/launch.lock"
flock -n 9 || { echo 'Another launcher owns this run.' >&2; exit 1; }
for pid_file in supervisor.pid watcher.pid; do
    if [[ -s "$RUN_DIR/$pid_file" ]]; then
        prior_pid=$(tr -d '\n' < "$RUN_DIR/$pid_file")
        prior_command=$(ps -p "$prior_pid" -o args= || true)
        if [[ "$prior_command" == *supervise_ministral* || "$prior_command" == *watch_ministral.py* ]]; then
            echo "Refusing duplicate launch: $pid_file process $prior_pid is still active." >&2
            exit 1
        fi
    fi
done
if [[ "${SKILL_SP_RUNTIME_RESUME_QUESTIONER_V2:-0}" == 1 ]]; then
    "$ROOT/.pixi/envs/default/bin/python" scripts/runtime/validate_round_resume.py --run-dir "$RUN_DIR"
elif [[ "${SKILL_SP_RUNTIME_RESUME_SOLVER_V1:-0}" == 1 ]]; then
    test -s "$RUN_DIR/Skill-SP/models/ministral3-8b-bf16_questioner_v1/global_step_5/actor/huggingface/model.safetensors"
else
    test ! -e "$RUN_DIR/train.log"
fi
export SKILL_SP_RUNTIME_RESUME_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
export SKILL_SP_RUNTIME_REPO_ROOT="$ROOT"
export SKILL_SP_RUNTIME_SNAPSHOT_ROOT="$RUN_DIR/runtime_snapshots/$SKILL_SP_RUNTIME_RESUME_TAG"
"$ROOT/.pixi/envs/default/bin/python" scripts/runtime/freeze_runtime.py \
    --root "$ROOT" --destination "$SKILL_SP_RUNTIME_SNAPSHOT_ROOT"
if [[ -f "$RUN_DIR/exit_code" ]]; then
    mv -n "$RUN_DIR/exit_code" "$RUN_DIR/exit_code_before_$SKILL_SP_RUNTIME_RESUME_TAG"
    test ! -e "$RUN_DIR/exit_code"
fi
# Do not inherit the launch lock into the long-lived supervisor.
nohup setsid bash "$SKILL_SP_RUNTIME_SNAPSHOT_ROOT/scripts/runtime/supervise_ministral.sh" \
    >> "$RUN_DIR/supervisor.log" 2>&1 < /dev/null 9>&- &
echo "$!" > "$RUN_DIR/launch.pid"
echo "snapshot=$SKILL_SP_RUNTIME_SNAPSHOT_ROOT"
