#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
STORAGE_PATH="${REPO_ROOT}/outputs/qwen3-4b-lookahead-paper-aligned-20260818/Skill-SP"
GEN_DIR="${STORAGE_PATH}/generated_question"
LIBRARY="${STORAGE_PATH}/skill_library/skills.json"
SOLVER="${STORAGE_PATH}/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface"
QUESTIONER="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v2/global_step_5/actor/huggingface"
SKILL_VERIFIED="${GEN_DIR}/qwen3-4b-ins_solver_v2_skill_verified.json"
SKILL_POOL="${GEN_DIR}/skill_solver_skill_pool.json"
EXPLORE_VERIFIED="${GEN_DIR}/qwen3-4b-ins_solver_v2_explore_verified.json"
REMOVED="${GEN_DIR}/skill_solver_removed_problems.jsonl"
REFINEMENT="${GEN_DIR}/qwen3-4b-ins_solver_v2_skill_refinement_evidence.jsonl"
cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"
export STORAGE_PATH VLLM_DISABLE_COMPILE_CACHE=1
count_json() { python3 - "$1" <<'PY'
import json,sys
try:
    with open(sys.argv[1],encoding='utf-8') as f: d=json.load(f)
except FileNotFoundError: d=[]
print(len(d) if isinstance(d,list) else 0)
PY
}
target=4000
attempt=1
max_attempts="${SKILL_SP_RECOVERY_MAX_ATTEMPTS:-6}"
while [[ "$(count_json "$SKILL_VERIFIED")" -lt "$target" && "$attempt" -le "$max_attempts" ]]; do
  candidate="qwen3-4b-ins_solver_v2_skill_recovery_${attempt}"
  echo "RECOVERY_ATTEMPT=${attempt}/${max_attempts} current_skill=$(count_json "$SKILL_VERIFIED")/$target"
  bash question_generate/question_generate.bash "$QUESTIONER" 4000 "$candidate" \
    --max_tokens 8192 --temperature 1.0 --top_p 0.95 --skill_library_path "$LIBRARY" --iteration 1 \
    --refinement_evidence_output "$REFINEMENT"
  bash question_evaluate/evaluate.sh "$SOLVER" "$candidate" --max_tokens 8192 --num_samples 10
  python3 question_evaluate/upload.py --dataset_name qwen3-4b-ins_solver_v2_skill_stage \
    --max_score 0.75 --min_score 0.25 --experiment_name "$candidate" --score_key p_hat --answer_source majority \
    --require_consistency --require_unique_majority --reject_perfect_majority \
    --filtered_output "$SKILL_VERIFIED" --update_skill_stats --skill_library_path "$LIBRARY" --iteration 1 \
    --prune_easy_skills --easy_skill_min_attempts 8 --easy_skill_avg_p_hat_threshold 0.75 \
    --easy_skill_too_easy_rate_threshold 0.6 --retired_skill_output "${STORAGE_PATH}/skill_library/retired_skills.jsonl" \
    --cumulative_output "$SKILL_POOL" --removed_problem_output "$REMOVED" --data_source skill --log_wandb \
    --merge_filtered_output --target_size 4700 --preserve_over_target --refinement_evidence_output "$REFINEMENT"
  echo "RECOVERY_SKILL_COUNT=$(count_json "$SKILL_VERIFIED")/$target"
  attempt=$((attempt + 1))
done
skill_count=$(count_json "$SKILL_VERIFIED")
explore_count=$(count_json "$EXPLORE_VERIFIED")
if [[ "$skill_count" -lt "$target" || "$explore_count" -lt 4000 ]]; then
  echo "RECOVERY_DATA_INCOMPLETE skill=${skill_count}/${target} explore=${explore_count}/4000" >&2
  exit 1
fi
python3 question_evaluate/mix_solver_pools.py --dataset_name qwen3-4b-ins_solver_v2 \
  --skill_pool "$SKILL_VERIFIED" --explore_pool "$EXPLORE_VERIFIED" \
  --output_pool "${GEN_DIR}/skill_solver_training_pool.json" \
  --filtered_output "${GEN_DIR}/qwen3-4b-ins_solver_v2_verified.json" \
  --removed_problem_output "$REMOVED" --target_size 8000 --skill_ratio 0.5 --explore_ratio 0.5
pool_count=$(count_json "${GEN_DIR}/skill_solver_training_pool.json")
echo "RECOVERY_DATA_READY skill=${skill_count} explore=${explore_count} pool=${pool_count}"
[[ "$pool_count" -ge 8000 ]]
