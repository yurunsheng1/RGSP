#!/usr/bin/env bash
set -euo pipefail

run_dir=${1:?usage: monitor_skillsp_run_24h.sh RUN_DIR MAIN_TMUX_SESSION [SECONDS] [INTERVAL]}
main_session=${2:?usage: monitor_skillsp_run_24h.sh RUN_DIR MAIN_TMUX_SESSION [SECONDS] [INTERVAL]}
duration_seconds=${3:-86400}
interval_seconds=${4:-60}

launcher_log="${run_dir}.launcher.log"
monitor_log="${run_dir}.monitor.log"
status_file="${run_dir}.monitor.status"
deadline=$((SECONDS + duration_seconds))

mkdir -p "$run_dir"

report() {
    local now
    now=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
    printf '[%s] %s\n' "$now" "$*" | tee -a "$monitor_log"
}

report "monitor_started duration_seconds=${duration_seconds} interval_seconds=${interval_seconds} main_session=${main_session}"

while (( SECONDS < deadline )); do
    now=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
    session_state=dead
    if tmux has-session -t "$main_session" 2>/dev/null; then
        session_state=alive
    fi

    process_count=$(ps -eo args | rg -c --fixed-strings "$run_dir" || true)
    gpu_state=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';' || true)
    recent_log=$(tail -n 800 "$launcher_log" 2>/dev/null || true)
    fatal_lines=$(printf '%s\n' "$recent_log" | rg -i 'Traceback|ModuleNotFoundError|CUDA out of memory|OutOfMemoryError|Killed|Segmentation fault' | tail -5 || true)
    cagrad_lines=$(printf '%s\n' "$recent_log" | rg 'Solver CAGrad:|enable_solver_cagrad|enable_cagrad|actor/cagrad_' | tail -10 || true)
    questioner_process=''
    solver_process=''
    for candidate_pid in $(pgrep -f 'skill_questioner_train_penalty\.sh' || true); do
        if tr '\0' '\n' < "/proc/${candidate_pid}/environ" 2>/dev/null | rg -qx "STORAGE_PATH=${run_dir}/Skill-SP"; then
            questioner_process=$(ps -p "$candidate_pid" -o args=)
            break
        fi
    done
    for candidate_pid in $(pgrep -f 'skill_solver_train\.sh' || true); do
        if tr '\0' '\n' < "/proc/${candidate_pid}/environ" 2>/dev/null | rg -qx "STORAGE_PATH=${run_dir}/Skill-SP"; then
            solver_process=$(ps -p "$candidate_pid" -o args=)
            break
        fi
    done
    latest_checkpoint=$(find "$run_dir/Skill-SP/models" -type f -name model.safetensors -printf '%TY-%Tm-%TdT%TH:%TM:%TS %p\n' 2>/dev/null | sort | tail -1 || true)
    if [[ -n "$questioner_process" ]]; then
        stage='questioner_active'
    elif [[ -n "$solver_process" ]]; then
        stage='solver_active'
    elif [[ -n "$latest_checkpoint" ]]; then
        stage='between_rounds'
    else
        stage='initializing_or_unknown'
    fi

    {
        printf 'timestamp=%s\n' "$now"
        printf 'tmux_session=%s\n' "$session_state"
        printf 'matching_processes=%s\n' "$process_count"
        printf 'gpu=%s\n' "$gpu_state"
        printf 'stage=%s\n' "$stage"
        printf 'latest_checkpoint=%s\n' "$latest_checkpoint"
        printf 'cagrad=%s\n' "${cagrad_lines//$'\n'/ | }"
        printf 'fatal=%s\n' "${fatal_lines//$'\n'/ | }"
    } > "$status_file"

    if [[ -n "$fatal_lines" ]]; then
        report "fatal_detected session=${session_state} lines=${fatal_lines//$'\n'/ | }"
    elif [[ "$session_state" != alive ]]; then
        report "main_session_missing matching_processes=${process_count}"
    else
        report "healthy processes=${process_count} stage=${stage} checkpoint=${latest_checkpoint} cagrad=${cagrad_lines//$'\n'/ | }"
    fi

    sleep "$interval_seconds"
done

report "monitor_finished reason=duration_elapsed"
