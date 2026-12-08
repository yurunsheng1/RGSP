#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PID_FILE="${1:?usage: watch_training_exit.sh PID_FILE LOG_FILE RUN_NAME}"
LOG_FILE="${2:?usage: watch_training_exit.sh PID_FILE LOG_FILE RUN_NAME}"
RUN_NAME="${3:?usage: watch_training_exit.sh PID_FILE LOG_FILE RUN_NAME}"

while [[ ! -s "$PID_FILE" ]]; do
  sleep 5
done
PID="$(tr -d '[:space:]' < "$PID_FILE")"

while kill -0 "$PID" 2>/dev/null; do
  sleep 60
done

if grep -qE 'All tasks have finished|training finished|Self-play training completed' "$LOG_FILE" \
  && ! grep -qE 'Traceback \(most recent call last\)|Error executing job|SIGSEGV|OutOfMemoryError' "$LOG_FILE"; then
  MESSAGE="${RUN_NAME} 已正常完成。日志：${LOG_FILE}"
else
  ERROR_SUMMARY="$(grep -E 'Traceback \(most recent call last\)|Error executing job|SIGSEGV|OutOfMemoryError|CUDA error|ImportError' "$LOG_FILE" | tail -n 3 | tr '\n' ' ' || true)"
  MESSAGE="${RUN_NAME} 已退出，需检查。日志：${LOG_FILE}；错误摘要：${ERROR_SUMMARY:-未匹配到已知错误模式}"
fi

cd "$ROOT"
pixi run -e gpu python scripts/runtime/notify_feishu.py "$MESSAGE"
