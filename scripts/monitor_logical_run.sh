#!/usr/bin/env bash
set -euo pipefail

run_root=${1:?run root required}
main_session=${2:?main tmux session required}
duration_seconds=${3:-604800}
interval_seconds=${4:-60}
run_log="$run_root/run.log"
monitor_log="$run_root/logical_monitor.log"
status_file="$run_root/logical_monitor.status"
deadline=$((SECONDS + duration_seconds))

report() {
    printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "$monitor_log"
}

owned_commands() {
    local env_path pid
    for env_path in /proc/[0-9]*/environ; do
        [[ -r "$env_path" ]] || continue
        if tr '\0' '\n' < "$env_path" 2>/dev/null | grep -Fqx -- "SKILL_SP_OUTPUT_DIR=$run_root"; then
            pid=${env_path#/proc/}
            pid=${pid%/environ}
            ps -p "$pid" -o args= 2>/dev/null || true
        fi
    done
}

report "monitor_started session=$main_session duration=$duration_seconds interval=$interval_seconds"
while (( SECONDS < deadline )); do
    now=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
    state=dead
    tmux has-session -t "=$main_session" 2>/dev/null && state=alive
    commands=$(owned_commands)
    stage=initializing
    if grep -q 'evaluation.zebra_generate' <<< "$commands"; then
        stage=zebra_evaluation
    elif grep -q 'logical_questioner_train' <<< "$commands"; then
        stage=questioner_training
    elif grep -q 'logical_question_generate' <<< "$commands"; then
        stage=solver_pool_generation
    elif grep -q 'logical_solver_train' <<< "$commands"; then
        stage=solver_pipeline
    elif grep -q 'logical_reasoning.induce_skills' <<< "$commands"; then
        stage=skill_induction
    fi
    q_checkpoints=$(find "$run_root/Skill-SP/models" -type d -path '*questioner_v*/global_step_3/actor/huggingface' 2>/dev/null | wc -l || true)
    s_checkpoints=$(find "$run_root/Skill-SP/models" -type d -path '*solver_v*/global_step_10/actor/huggingface' 2>/dev/null | wc -l || true)
    eval_files=$(find "$run_root/Skill-SP/evaluation" -type f 2>/dev/null | wc -l || true)
    recent=$(tail -n 1200 "$run_log" 2>/dev/null || true)
    fatal=$(printf '%s\n' "$recent" | grep -Eai 'Traceback|RuntimeError:|ValueError:|CUDA out of memory|OutOfMemoryError|Killed$|Segmentation fault|No space left on device' | tail -3 || true)
    cagrad=$(printf '%s\n' "$recent" | grep -Ea 'Solver CAGrad:|cagrad_(cosine|lambda|conflict)|enable_solver_cagrad' | tail -3 || true)
    {
        printf 'timestamp=%s\n' "$now"
        printf 'session=%s\n' "$state"
        printf 'stage=%s\n' "$stage"
        printf 'questioner_checkpoints=%s\n' "$q_checkpoints"
        printf 'solver_checkpoints=%s\n' "$s_checkpoints"
        printf 'evaluation_files=%s\n' "$eval_files"
        printf 'fatal=%s\n' "${fatal//$'\n'/ | }"
        printf 'cagrad=%s\n' "${cagrad//$'\n'/ | }"
    } > "$status_file"
    if [[ -n "$fatal" ]]; then
        report "fatal_detected state=$state stage=$stage q=$q_checkpoints s=$s_checkpoints evidence=${fatal//$'\n'/ | }"
    else
        report "healthy state=$state stage=$stage q=$q_checkpoints s=$s_checkpoints eval_files=$eval_files cagrad=${cagrad//$'\n'/ | }"
    fi
    if [[ "$state" == dead ]]; then
        report "monitor_finished reason=main_session_ended"
        exit 0
    fi
    sleep "$interval_seconds"
done
report "monitor_finished reason=duration_elapsed"
