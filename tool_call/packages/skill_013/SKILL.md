---
{
  "id": "skill_013",
  "name": "Nested object argument construction",
  "description": "A tool-call pattern where the selected tool requires a nested object or array parameter built from several natural-language preferences. The pattern tests grouping values into the correct nested field rather than flattening them or scattering them across unrelated arguments.",
  "added_iteration": 0
}
---

# Nested object argument construction

A tool-call pattern where the selected tool requires a nested object or array parameter built from several natural-language preferences. The pattern tests grouping values into the correct nested field rather than flattening them or scattering them across unrelated arguments.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules used only by offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: curriculum and sampling statistics.
