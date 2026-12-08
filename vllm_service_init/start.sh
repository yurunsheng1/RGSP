#!/bin/bash
set -euo pipefail

model_path=$1
run_id=${2:-}
max_tokens=${3:-${SKILL_SP_REWARD_MAX_TOKENS:-16384}}

export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${SKILL_SP_VLLM_SERVICE_ENABLE_V1_MULTIPROCESSING:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

read -r -a ports <<< "${SKILL_SP_VLLM_SERVICE_PORTS:-6000 6001 6002 6003}"
read -r -a gpus <<< "${SKILL_SP_VLLM_SERVICE_GPUS:-4 5 6 7}"
gpu_mem_util="${SKILL_SP_VLLM_SERVICE_GPU_MEMORY_UTILIZATION:-0.8}"
max_retries="${SKILL_SP_VLLM_SERVICE_MAX_RETRIES:-3}"
health_timeout_secs="${SKILL_SP_VLLM_SERVICE_HEALTH_TIMEOUT_SECONDS:-300}"
runtime_dir="${TMPDIR:-/tmp}/skill-sp-vllm-${run_id:-$$}"
startup_failed=0
startup_jobs=()

mkdir -p "$runtime_dir"
if [[ "${#ports[@]}" -ne "${#gpus[@]}" ]]; then
    echo "[start.sh] SKILL_SP_VLLM_SERVICE_PORTS and SKILL_SP_VLLM_SERVICE_GPUS must have the same length." >&2
    exit 1
fi
for numeric_name in max_retries health_timeout_secs; do
    if ! [[ "${!numeric_name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "[start.sh] ${numeric_name} must be a positive integer, got: ${!numeric_name}" >&2
        exit 1
    fi
done

for port in "${ports[@]}"; do
    rm -f "$runtime_dir"/service_"${port}".pid
done

check_health() {
    local port=$1
    local expected_run_id=$2

    python3 - "$port" "$expected_run_id" <<'PY'
import json
import sys
import urllib.request

port = sys.argv[1]
expected_run_id = sys.argv[2]

try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
        data = json.load(response)
except Exception:
    sys.exit(1)

if data.get("status") != "ok":
    sys.exit(1)

if expected_run_id and data.get("run_id") != expected_run_id:
    sys.exit(1)

sys.exit(0)
PY
}

cleanup_started_services() {
    local pid_file
    shopt -s nullglob
    for pid_file in "$runtime_dir"/service_*.pid; do
        local pid
        pid=$(cat "$pid_file")
        stop_process_group "$pid"
    done
    shopt -u nullglob
}

trap 'if [[ "$startup_failed" -ne 0 ]]; then cleanup_started_services; fi' EXIT

stop_process_group() {
    local pgid=$1

    if [[ -z "$pgid" ]]; then
        return 0
    fi

    kill -TERM -- "-${pgid}" 2>/dev/null || true
    sleep 2

    if kill -0 -- "-${pgid}" 2>/dev/null; then
        kill -KILL -- "-${pgid}" 2>/dev/null || true
    fi

    wait "$pgid" 2>/dev/null || true
}

start_one_service() {
    local gpu=$1
    local port=$2
    local pid_file=$3
    local attempt=1

    sleep $((RANDOM % 3))

    while [[ "$attempt" -le "$max_retries" ]]; do
        local child_pid
        local elapsed=0

        echo "[start.sh] Launching vLLM service on GPU ${gpu}, port ${port} (attempt ${attempt}/${max_retries})"
        env RUN_ID="$run_id" CUDA_VISIBLE_DEVICES="$gpu" setsid python3 vllm_service_init/start_vllm_server.py --port "$port" --model_path "$model_path" --max_tokens "$max_tokens" --gpu_mem_util "$gpu_mem_util" &
        child_pid=$!

        while [[ "$elapsed" -lt "$health_timeout_secs" ]]; do
            if check_health "$port" "$run_id"; then
                echo "$child_pid" > "$pid_file"
                echo "[start.sh] vLLM service on port ${port} is ready."
                return 0
            fi

            if ! kill -0 "$child_pid" 2>/dev/null; then
                break
            fi

            sleep 2
            elapsed=$((elapsed + 2))
        done

        if kill -0 "$child_pid" 2>/dev/null; then
            echo "[start.sh] Health check timed out for port ${port}; restarting service."
            stop_process_group "$child_pid"
        else
            echo "[start.sh] vLLM service on port ${port} exited before becoming ready."
            stop_process_group "$child_pid"
        fi

        rm -f "$pid_file"

        if [[ "$attempt" -lt "$max_retries" ]]; then
            local backoff=$((attempt + (RANDOM % 5) + 1))
            echo "[start.sh] Retrying port ${port} after ${backoff}s backoff."
            sleep "$backoff"
        fi

        attempt=$((attempt + 1))
    done

    echo "[start.sh] Failed to start vLLM service on GPU ${gpu}, port ${port} after ${max_retries} attempts."
    return 1
}

for i in "${!ports[@]}"; do
    pid_file="${runtime_dir}/service_${ports[$i]}.pid"
    start_one_service "${gpus[$i]}" "${ports[$i]}" "$pid_file" &
    startup_jobs+=("$!")
done

for job_pid in "${startup_jobs[@]}"; do
    if ! wait "$job_pid"; then
        startup_failed=1
    fi
done

if [[ "$startup_failed" -ne 0 ]]; then
    echo "[start.sh] One or more vLLM services failed to become ready."
    exit 1
fi

echo "[start.sh] All vLLM services are healthy."
