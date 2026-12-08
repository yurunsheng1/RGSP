#!/usr/bin/env bash
set -euo pipefail
ROOT="${SKILL_SP_RUNTIME_REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"
RUN_DIR="${SKILL_SP_OUTPUT_DIR:?Set the experiment output directory}"
mkdir -p "$RUN_DIR"
echo "$$" > "$RUN_DIR/supervisor.pid"
SNAPSHOT="${SKILL_SP_RUNTIME_SNAPSHOT_ROOT:-$ROOT}"
nohup pixi run -e default python "$SNAPSHOT/scripts/runtime/watch_ministral.py" \
    >> "$RUN_DIR/watcher.log" 2>&1 < /dev/null &
set +e
printf '\n=== Training launch %s; resume_solver_v1=%s; resume_questioner_v2=%s ===\n' "$(date -u +%FT%TZ)" "${SKILL_SP_RUNTIME_RESUME_SOLVER_V1:-0}" "${SKILL_SP_RUNTIME_RESUME_QUESTIONER_V2:-0}" >> "$RUN_DIR/train.log"
pixi run -e default bash "$SNAPSHOT/scripts/runtime/run_ministral3_8b_official_2k.sh" >> "$RUN_DIR/train.log" 2>&1
result=$?
set -e
echo "$result" > "$RUN_DIR/exit_code"
if [[ "$result" != 0 ]]; then
    pixi run -e default python scripts/runtime/notify_feishu.py "Ministral-3-8B 训练异常退出，正在等待检查。" || true
elif [[ -f "$RUN_DIR/round_5_complete.json" ]]; then
    pixi run -e default python scripts/runtime/notify_feishu.py "Ministral-3-8B 五轮训练已结束。" || true
else
    pixi run -e default python scripts/runtime/notify_feishu.py "Ministral-3-8B 流程已退出，但缺少第五轮完成记录，需要检查。" || true
fi
exit "$result"
