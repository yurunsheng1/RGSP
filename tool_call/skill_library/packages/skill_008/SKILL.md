---
{
  "id": "skill_008",
  "name": "Meeting observation to email reminder",
  "description": "A tool-call pattern where QueryMeeting has already returned meeting details and the next call sends an email reminder. The pattern tests copying fields from an observation and making deterministic reminder content.",
  "added_iteration": 0
}
---

# Meeting observation to email reminder

A tool-call pattern where QueryMeeting has already returned meeting details and the next call sends an email reminder. The pattern tests copying fields from an observation and making deterministic reminder content.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
