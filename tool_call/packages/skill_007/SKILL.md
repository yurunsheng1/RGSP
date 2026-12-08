---
{
  "id": "skill_007",
  "name": "Organization travel status to meeting attendees",
  "description": "A multi-observation tool-call pattern where prior OrganizationMembers and TravelStatus observations determine which members can attend a meeting. The next call is AddMeeting with only non-traveling attendees.",
  "added_iteration": 0
}
---

# Organization travel status to meeting attendees

A multi-observation tool-call pattern where prior OrganizationMembers and TravelStatus observations determine which members can attend a meeting. The next call is AddMeeting with only non-traveling attendees.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `stats.json`: sampling and curriculum statistics.
