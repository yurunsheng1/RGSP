#!/usr/bin/env bash
set -euo pipefail

# Full original Lookahead plus the official recovery refill ceiling.
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-256}"
exec bash /home/jovyan1/skill-self-play-lookahead/scripts/run_lookahead_full_original.sh
