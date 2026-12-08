---
{
  "id": "skill_004",
  "name": "Health intent routing",
  "description": "A tool-call pattern that distinguishes symptom search, emergency knowledge, health-data query, and health-data recording. The pattern tests choosing the medical tool from intent rather than from generic health keywords.",
  "added_iteration": 0
}
---

# Health intent routing

A tool-call pattern that distinguishes symptom search, emergency knowledge, health-data query, and health-data recording. The pattern tests choosing the medical tool from intent rather than from generic health keywords.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
