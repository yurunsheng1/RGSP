# Tool-Call Skill Packages

This directory is the source-of-truth initial Agent-Skill-style library for the
tool-call route.

Each package directory contains:

- `SKILL.md`: metadata and routing instructions loaded at discovery time.
- `rules.md`: procedural trigger/evidence/tool/parameter/check rules.
- `solver_rules.md`: solver-facing oracle rules used only by offline generated-sample filtering.
- `examples.jsonl`: optional examples and notes.
- `generator_hints.md`: compact questioner generation guidance.
- `validator.py`: executable validator exposing `validate_sample(sample)` when a deterministic check is available.
- `stats.json`: curriculum and sampling statistics.

At runtime, `ensure_skill_library()` syncs these packages into
`$STORAGE_PATH/skill_library/packages` and generation reads that runtime package
root when `SKILL_SP_USE_PACKAGES` is not disabled. The JSON skill library
under `$STORAGE_PATH/skill_library/skills.json` remains only as a mutable state
and compatibility file for stats and induced skills.
