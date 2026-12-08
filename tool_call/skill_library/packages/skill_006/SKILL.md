---
{
  "id": "skill_006",
  "name": "Geocoding observation to coordinate service",
  "description": "A tool-call pattern where Geocoding has already returned coordinates and the next call must use those coordinates in a location-dependent API. The pattern tests observation-field propagation and avoiding redundant geocoding.",
  "added_iteration": 0
}
---

# Geocoding observation to coordinate service

A tool-call pattern where Geocoding has already returned coordinates and the next call must use those coordinates in a location-dependent API. The pattern tests observation-field propagation and avoiding redundant geocoding.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
