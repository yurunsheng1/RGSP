#!/usr/bin/env bash
#SBATCH --job-name=questioner-dynamic-dispatch
#SBATCH --gpus-per-task=nvidia.com/gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd /home/jovyan/workspace/skill_rsi
exec .pixi/envs/gpu/bin/python -u scripts/runtime/benchmark_questioner_sharing.py \
  --output "${Q_DISPATCH_BENCHMARK_OUTPUT:-/home/jovyan/workspace/skill_rsi/runs/q_dispatch_benchmark_$(date -u +%Y%m%dT%H%M%SZ)}" \
  --tp 1 --rollout-only --dispatch-batch-size 8
