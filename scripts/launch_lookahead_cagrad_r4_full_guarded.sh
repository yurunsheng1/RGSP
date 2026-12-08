#!/usr/bin/env bash
set -euo pipefail

export SKILL_SP_RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-cagrad-20260825-r4-retention-frontier-rollback}"
export SKILL_SP_SESSION="${SKILL_SP_SESSION:-lookahead_cagrad_r4_full}"

exec bash /home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_cagrad_v0_guarded.sh

