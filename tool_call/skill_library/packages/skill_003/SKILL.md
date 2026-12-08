---
{
  "id": "skill_003",
  "name": "Appointment lifecycle disambiguation",
  "description": "A tool-call pattern where the next call must be chosen from appointment registration, query, modification, or cancellation tools. The pattern focuses on intent verbs, appointment IDs, and date normalization.",
  "added_iteration": 0
}
---

# Appointment lifecycle disambiguation

A tool-call pattern where the next call must be chosen from appointment registration, query, modification, or cancellation tools. The pattern focuses on intent verbs, appointment IDs, and date normalization.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
