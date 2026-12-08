#!/usr/bin/env bash
#SBATCH --job-name=skill-rsi-8gpu
#SBATCH --gpus-per-task=nvidia.com/gpu:8
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
echo "Skill-RSI 8-GPU node ready: $(hostname)"
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
while true; do sleep 3600; done
