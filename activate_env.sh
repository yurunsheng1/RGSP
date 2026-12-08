#!/usr/bin/env bash
# Reuse the installed Skill-SP environment while importing this worktree first.

if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
    export SKILL_SP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
    export SKILL_SP_ROOT="/home/jovyan1/skill-self-play-lookahead"
fi
export SKILL_SP_ENV_ROOT="${SKILL_SP_ENV_ROOT:-/home/jovyan1/skill-self-play}"

export PATH="$SKILL_SP_ENV_ROOT/.conda-env/bin:$SKILL_SP_ENV_ROOT/.conda-env/nvvm/bin:$PATH"
# Honor an explicit launcher interpreter in training subprocesses too.
if [[ -n "${SKILL_SP_PYTHON:-}" ]]; then
    export PATH="$(dirname -- "$SKILL_SP_PYTHON"):$PATH"
fi
export CUDA_HOME="$SKILL_SP_ENV_ROOT/.conda-env/targets/x86_64-linux"
export PYTHONPATH="$SKILL_SP_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
