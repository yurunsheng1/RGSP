#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
num_samples=${2:?num_samples is required}
save_name=${3:?save_name is required}
extra_args=("${@:4}")
: "${STORAGE_PATH:?STORAGE_PATH must be set}"
mkdir -p "$STORAGE_PATH/generated_question"

# Execute requested comparison jobs only before launching this batch's GPUs.
if [[ -n "${SKILL_SP_OUTPUT_DIR:-}" && -s "$SKILL_SP_OUTPUT_DIR/temperature1/REQUEST.json" ]]; then
  if ! python3 -m evaluation.temperature1_queue; then
    echo "Temperature1 comparison reported an error; see temperature1/ERROR.json." >&2
  fi
fi

export VLLM_DISABLE_COMPILE_CACHE=1
max_attempts=${SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS:-1}
retry_delay_seconds=${SKILL_SP_VLLM_RETRY_DELAY_SECONDS:-30}
retry_jitter_seconds=${SKILL_SP_VLLM_RETRY_JITTER_SECONDS:-10}
chunk_size=${SKILL_SP_EXTERNAL_CHUNK_SIZE:-256}
if [[ "${model_name,,}" == *qwen3-4b* ]]; then chunk_size=${SKILL_SP_QWEN_GENERATION_CHUNK_SIZE:-1000}; fi
generation_seed_base=${SKILL_SP_GENERATION_SEED_BASE:-100101000}
min_parse_rate=${SKILL_SP_MIN_QUESTION_PARSE_RATE:-0.90}

for v in max_attempts retry_delay_seconds retry_jitter_seconds chunk_size; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "$v must be positive" >&2; exit 1; }
done
[[ "$num_samples" =~ ^[1-9][0-9]*$ ]] || { echo "num_samples must be positive" >&2; exit 1; }

prepare_skill_library() {
  local path="" mode="${SKILL_SP_ENABLED:-0}" i=0
  while [[ "$i" -lt "${#extra_args[@]}" ]]; do
    if [[ "${extra_args[$i]}" == "--skill_library_path" && $((i+1)) -lt "${#extra_args[@]}" ]]; then
      mode=1; path="${extra_args[$((i+1))]}"
    fi
    i=$((i+1))
  done
  if [[ "$mode" == 1 ]]; then
    python3 - "$path" <<'PY'
import sys
from skill_library.library import ensure_skill_library
print(f"Prepared skill library: {ensure_skill_library(sys.argv[1] or None)}")
PY
  fi
}
prepare_skill_library

run_one_chunk() {
  local gpu=$1 chunk_index=$2 chunk_samples=$3 chunk_save=$4 chunk_suffix=$5 seed=$6
  local diag="$STORAGE_PATH/generated_question/${chunk_save}_${chunk_suffix}_diagnostics.json"
  local attempt=1 status=0 sleep_seconds=0
  while [[ "$attempt" -le "$max_attempts" ]]; do
    echo "Generation shard=$gpu chunk=$chunk_index samples=$chunk_samples seed=$seed attempt=$attempt/$max_attempts"
    set +e
    VLLM_PORT="$((28000 + gpu * 100))" CUDA_VISIBLE_DEVICES="$gpu" python3 -m question_generate.question_generate \
      --model "$model_name" --suffix "$chunk_suffix" --num_samples "$chunk_samples" \
      --save_name "$chunk_save" "${extra_args[@]}" --seed "$seed" \
      --min_parse_rate "$min_parse_rate" --diagnostics_output "$diag"
    status=$?
    set -e
    [[ "$status" -eq 0 ]] && return 0
    [[ "$attempt" -ge "$max_attempts" ]] && return "$status"
    sleep_seconds=$retry_delay_seconds
    [[ "$retry_jitter_seconds" -gt 0 ]] && sleep_seconds=$((sleep_seconds + RANDOM % (retry_jitter_seconds + 1)))
    sleep "$sleep_seconds"
    attempt=$((attempt+1))
  done
  return 1
}

merge_shard() {
  local gpu=$1 chunk_save=$2 chunk_count=$3
  python3 - "$STORAGE_PATH/generated_question" "$save_name" "$gpu" "$chunk_save" "$chunk_count" "$chunk_size" <<'PY'
import json, os, sys
root, final_name, gpu, chunk_name, count = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
chunk_size=int(sys.argv[6])
merged=[]; parsed=failed=exceptions=contracts=0; examples=[]
for j in range(count):
    suffix=f"{gpu}_{j}"
    path=os.path.join(root, f"{chunk_name}_{suffix}.json")
    with open(path, encoding="utf-8") as f: data=json.load(f)
    if not isinstance(data,list): raise RuntimeError(f"chunk is not a list: {path}")
    merged.extend(data)
    dpath=os.path.join(root, f"{chunk_name}_{suffix}_diagnostics.json")
    if os.path.exists(dpath):
        with open(dpath, encoding="utf-8") as f: d=json.load(f)
        parsed += int(d.get("parsed",0)); failed += int(d.get("parse_failed",0)); exceptions += int(d.get("parse_exceptions",0)); contracts += int(d.get("contract_valid",0))
        if len(examples)<4: examples.extend(d.get("examples",[])[:4-len(examples)])
out=os.path.join(root, f"{final_name}_{gpu}.json")
with open(out,"w",encoding="utf-8") as f: json.dump(merged,f,ensure_ascii=False,indent=2)
diag={"num_samples":len(merged),"parsed":parsed,"parse_failed":failed,"parse_exceptions":exceptions,"contract_valid":contracts,"parse_rate":parsed/len(merged) if merged else 0.0,"chunk_size":chunk_size,"chunks":count,"examples":examples}
with open(os.path.join(root,f"{final_name}_{gpu}_diagnostics.json"),"w",encoding="utf-8") as f: json.dump(diag,f,ensure_ascii=False,indent=2)
if len(merged) != sum(len(json.load(open(os.path.join(root,f"{chunk_name}_{gpu}_{j}.json"),encoding="utf-8"))) for j in range(count)):
    raise RuntimeError("merged chunk count mismatch")
print(f"Merged shard {gpu}: {len(merged)} samples, parsed={parsed}, rate={diag['parse_rate']:.4f}")
PY
}

run_shard() {
  local gpu=$1 chunk_count=$(( (num_samples + chunk_size - 1) / chunk_size ))
  local chunk_save="${save_name}_chunk${chunk_size}"
  local j start remaining n seed
  if (( chunk_count > 100 )); then
    echo "Generation needs $chunk_count chunks; seed layout supports at most 100 per shard." >&2
    return 1
  fi
  for ((j=0;j<chunk_count;j++)); do
    start=$((j*chunk_size)); remaining=$((num_samples-start)); n=$((remaining<chunk_size ? remaining : chunk_size))
    # Keep all eight shards inside one 1000-wide attempt block. The extra
    # namespace avoids seeds already used by the old overlapping layout.
    seed=$((generation_seed_base + 10000000 + gpu*100 + j))
    run_one_chunk "$gpu" "$j" "$n" "$chunk_save" "${gpu}_${j}" "$seed" || return $?
  done
  merge_shard "$gpu" "$chunk_save" "$chunk_count"
}

# Keep shard IDs, seeds and sample counts; bound simultaneous model copies.
max_concurrent=${SKILL_SP_INFERENCE_MAX_CONCURRENT_SHARDS:-4}
[[ "$max_concurrent" =~ ^[1-8]$ ]] || { echo "Invalid inference concurrency: $max_concurrent" >&2; exit 1; }
pids=(); failed=0
for gpu in {0..7}; do
  run_shard "$gpu" & pids+=("$!")
  if (( ${#pids[@]} >= max_concurrent )); then
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    pids=()
    [[ "$failed" -eq 0 ]] || exit 1
  fi
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" -eq 0 ]] || exit 1
