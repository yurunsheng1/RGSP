---
{
  "id": "skill_001",
  "name": "Credentials to immediate token call",
  "description": "A tool-call pattern where the user ultimately wants an authenticated action, but the immediate next correct call is GetUserToken because no token observation exists yet. The pattern tests next-step selection, not final-goal completion.",
  "added_iteration": 0
}
---

# Credentials to immediate token call

A tool-call pattern where the user ultimately wants an authenticated action, but the immediate next correct call is GetUserToken because no token observation exists yet. The pattern tests next-step selection, not final-goal completion.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
