#!/usr/bin/env bash
set -euo pipefail

# Full-coverage Lookahead run. This keeps the existing v0/batch512 protocol
# and resource safeguards, but restores the original Lookahead probe scope:
# every active skill and up to 20 held-out probes per skill.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL="${SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL:-20}"
export SKILL_SP_LOOKAHEAD_MAX_SKILLS="${SKILL_SP_LOOKAHEAD_MAX_SKILLS:-0}"
# `off` matches the original Lookahead configuration. Set this to
# `conservative` for the stricter semantic-gated variant.
export SKILL_SP_LOOKAHEAD_SEMANTIC_GATE="${SKILL_SP_LOOKAHEAD_SEMANTIC_GATE:-off}"

exec bash "$REPO_ROOT/scripts/run_lookahead_v0_batch512_with_eval.sh"
